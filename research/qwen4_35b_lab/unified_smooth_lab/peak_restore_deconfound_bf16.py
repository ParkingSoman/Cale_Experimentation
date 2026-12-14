#!/usr/bin/env python3
"""
Peak Restore & Deconfound Suite (`peak_restore_deconfound_bf16.py`)
===================================================================
Pure unquantized BF16 (`PLE=OFF` primary, `TF32=False`, `det==0.0`, `0` SGD, Room 4 strictly sealed,
ZERO edits to `bf16_fast_engine.py`, 0% overlap with held-out `TRAIN-36`/`Eval25`/`GLk64`/`Tool7`).

Restores the Dec 11-12 peak focus (layer-aware `MoE` vs. `shared_expert` vs. `DeltaNet` vs. `FullAttn`)
and strips away every old confound (NF4, `ple_absorber`, prompt coaching, complicated math) in 3 clean parts:
  - Part 1 — Late-Layer (`L26-L39`, `11.27B` MoE + Late DeltaNet) Deconfound:
      Tests each simple lever alone and combined in pure BF16 (`PLE=OFF`) on `TRAIN-36`,
      `BalancedBinding`, `1945 Triplet`, plus full uncoached Part 3 (`Gate-0`, `eval25`, `PAD2200`,
      `Tool7`, `Fict2`, `GLk64`, `Arith8`, verbatim greedy outputs) vs. matched controls
      (`CTRL_Act2_Shared_Zero`, `CTRL_Early_MoE_S20`).
  - Part 2 — Walk All 40 Layers (`L00-L39`, 10 chunks of 4 layers) Compression-Readiness Map:
      Turns down `MoE` (`0.0` and `0.20`, keeping `shared_expert` alive) vs. `shared_expert` (`0.0`)
      one 4-layer chunk at a time + measures per-layer `y_moe` vs. `y_sh` RMS and effective rank
      (`r80`, `pr`) on Reasoning vs. Trivia to map the remaining `20.93B` Act-1 (`L00-L25`).
  - Part 3 — Where Early Trivia Actually Enters (`Entity` Word vs. `Answer` Word, 40L x 4 Components):
      Swaps `MoE`, `shared_expert`, `DeltaNet`, and `FullAttn` across all 10 four-layer chunks at the
      entity span, evidence span, and final token on tokenizer-length-aligned real/fictional/open-book
      pairs (full multi-token log-prob margins!), plus an 8-item `PLE=ON` sanity ruler.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    SCRIPT_DIR,
    LAB_DIR,
    LAB_DIR / "local_mac_lab",
    LAB_DIR / "vector_purify_lab",
    LAB_DIR / "geometry_canvas",
    LAB_DIR / "geometry_canvas" / "boundary",
    LAB_DIR / "zero_text_stream",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bf16_fast_engine import (  # noqa: E402
    DeltaNetContext,
    FullAttnContext,
    NLContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    atomic_json_save,
    enforce_exact_det,
    linear_m1_exact,
    shared_expert_exact,
)
from shared_manifold_xray import (  # noqa: E402
    HELDOUT_BAN,
    ROOM4_BAN,
    _assert_clean_strings,
    format_neutral_user,
)
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "peak_restore_deconfound_bf16"


# ---------------------------------------------------------------------------
# 1. Exact Split Nonlinear Block (`MoE` vs `shared_expert`) + Static DN Stats
# ---------------------------------------------------------------------------

def eval_split_nl(
    engine: Any,
    L: int,
    m_flat: torch.Tensor,
    exact_m1: bool = True,
    want_sh: bool = True,
    want_moe: bool = True,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Evaluates `shared_expert` and `MoE` separately for layer `L` with ZERO edits to `bf16_fast_engine.py`:
      - Real `Qwen4BF16Engine`: exact `shared_expert_exact` + `engine.moe_bf16[L]`.
      - `ToyHCModel` (`--smoke`): deterministic 50/50 split of `fc1/fc2` hidden units whose sum == `F_nl`.
    """
    if hasattr(engine, "moe_bf16"):
        layer = engine.layers[L]
        y_sh = shared_expert_exact(layer.mlp, m_flat, exact_m1=exact_m1) if want_sh else None
        y_moe = engine.moe_bf16[L](m_flat, layer.mlp.gate.weight, exact_m1=exact_m1) if want_moe else None
        return y_sh, y_moe

    # ToyHCModel deterministic 50/50 split matching ToyDenseMLPBlock exactly
    blk = engine.layers[L].dense_mlp
    fc1_w, fc2_w = blk.fc1.weight, blk.fc2.weight
    h_tot = int(fc1_w.shape[0])
    half = h_tot // 2
    hid = F.silu(linear_m1_exact(m_flat, fc1_w) if exact_m1 else blk.fc1(m_flat))
    y_sh = None
    y_moe = None
    if want_sh:
        h0 = hid[:, :half]
        w0 = fc2_w[:, :half]
        y_sh = linear_m1_exact(h0, w0) if exact_m1 else F.linear(h0, w0)
    if want_moe:
        h1 = hid[:, half:]
        w1 = fc2_w[:, half:]
        y_moe = linear_m1_exact(h1, w1) if exact_m1 else F.linear(h1, w1)
    return y_sh, y_moe


@torch.no_grad()
def compute_deltanet_static_masks(engine: Any) -> Dict[str, Any]:
    """
    Computes purely static DeltaNet head statistics (`tau_h`, `copy_id`, `hn_over_ln_lm`, `lm_kurt`)
    directly from `engine` weights (0 forward passes, 0 external files!) and builds 3 clean masks:
      1. `slow_tau25_L28_39_s15`: simple `tau > 25` heads in `L28..39` -> `0.15x`
      2. `all_L28_39_s15`: ALL DeltaNet heads in `L28..39` -> `0.15x`
      3. `smooth_mem_L30_38`: Stage 4a continuous `tau_gate * sigmoid((mem_sc - 2.6)/0.45)` -> `[0.08, 1.0]`
    """
    R = int(engine.R)
    D = int(engine.D)
    w_lm = engine.lm_head_weight.detach().float()
    V = int(w_lm.shape[0])
    norms = w_lm.norm(dim=-1)
    order = torch.argsort(norms, descending=True)
    # Use top 4096 vs bottom 4096 (or half/half on tiny ToyHCModel)
    k_split = min(4096, max(4, V // 4))
    w_hn = w_lm.index_select(0, order[:k_split])
    w_ln = w_lm.index_select(0, order[-k_split:])
    # Subsample up to 4096 evenly across vocab for kurtosis if V is large
    step = max(1, V // 4096)
    w_sub = w_lm[::step]

    slow_masks: Dict[int, torch.Tensor] = {}
    all_masks: Dict[int, torch.Tensor] = {}
    smooth_masks: Dict[int, torch.Tensor] = {}
    layer_summary: Dict[str, Any] = {}

    l_start_28 = max(0, int(round(R * 28 / 40))) if R != 40 else 28
    l_start_30 = max(0, int(round(R * 30 / 40))) if R != 40 else 30
    l_end_38 = min(R - 1, int(round(R * 38 / 40))) if R != 40 else 38

    for L in range(R):
        lay = engine.layers[L]
        if lay.layer_type != "linear_attention":
            continue
        la = lay.linear_attn
        nv = int(la.A_log.numel())
        dv = int(la.head_v_dim)
        kd = int(la.key_dim)
        vd = int(la.value_dim)

        decay_rate = la.A_log.detach().float().exp() * F.softplus(la.dt_bias.detach().float())
        tau = (math.log(2.0) / decay_rate.clamp_min(1e-6)).clamp_max(5000.0)

        # Static copy_id & LM alignment
        wv_all = la.in_proj_qkv.weight.detach().float()[2 * kd : 2 * kd + vd].view(nv, dv, D)
        wo_all = la.out_proj.weight.detach().float().view(D, nv, dv).permute(1, 0, 2)  # [nv, D, dv]

        m_slow = torch.ones(nv, dtype=torch.float32, device=engine.device)
        m_all = torch.ones(nv, dtype=torch.float32, device=engine.device)
        m_smooth = torch.ones(nv, dtype=torch.float32, device=engine.device)

        n_slow = 0
        eff_sm = 0.0
        for h in range(nv):
            th = float(tau[h].item())
            if L >= l_start_28:
                m_all[h] = 0.15
                if th > 25.0:
                    m_slow[h] = 0.15
                    n_slow += 1
            if l_start_30 <= L <= l_end_38:
                wv = wv_all[h]
                wo = wo_all[h]
                ov_small = torch.matmul(wv, wo)
                tr_ov = float(torch.trace(ov_small).item())
                frob_sq = float(((wv @ wv.T) * (wo.T @ wo)).sum().clamp_min(1e-12).item())
                copy_id = tr_ov / (math.sqrt(dv) * math.sqrt(frob_sq))

                # High-norm vs low-norm LM alignment + kurtosis
                e_hn = (w_hn @ wo).pow(2).sum(dim=-1).mean()
                e_ln = (w_ln @ wo).pow(2).sum(dim=-1).mean().clamp_min(1e-12)
                hn_over_ln = float((e_hn / e_ln).item())
                row_e = (w_sub @ wo).pow(2).sum(dim=-1)
                lm_kurt = float((row_e.pow(2).mean() / row_e.mean().pow(2).clamp_min(1e-12)).item())

                tau_gate = th / (th + 25.0)
                mem_sc = hn_over_ln * math.sqrt(max(lm_kurt, 0.1)) - 1.5 * copy_id
                att_p = tau_gate * (1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (mem_sc - 2.6) / 0.45)))))
                s_h = 1.0 - (1.0 - 0.08) * att_p
                m_smooth[h] = float(s_h)
                eff_sm += (1.0 - s_h)

        if L >= l_start_28:
            slow_masks[L] = m_slow
            all_masks[L] = m_all
        if l_start_30 <= L <= l_end_38:
            smooth_masks[L] = m_smooth
        layer_summary[f"L{L:02d}"] = {
            "nv": nv,
            "tau_med": round(float(tau.median().item()), 2),
            "tau_max": round(float(tau.max().item()), 2),
            "n_tau_gt25": int((tau > 25.0).sum().item()),
            "damped_slow_L28_39": n_slow,
            "eff_damped_smooth_L30_38": round(eff_sm, 2),
        }

    return {
        "slow_tau25_L28_39_s15": slow_masks,
        "all_L28_39_s15": all_masks,
        "smooth_mem_L30_38": smooth_masks,
        "summary": layer_summary,
    }


# ---------------------------------------------------------------------------
# 2. Clean Hook Classes (Part 1 Scaling, Part 2 Rank Probe, Part 3 Span Patch)
# ---------------------------------------------------------------------------

class LayerComponentScaleHooks(OperatorHooks):
    """Scales `MoE`, `shared_expert`, and/or `DeltaNet` heads per layer cleanly without touching `bf16_fast_engine`."""

    def __init__(
        self,
        name: str,
        engine: Any,
        moe_scales: Optional[Dict[int, float]] = None,
        sh_scales: Optional[Dict[int, float]] = None,
        dn_head_masks: Optional[Dict[int, torch.Tensor]] = None,
        ple_enabled: Optional[bool] = False,
    ) -> None:
        self.name = name
        self.engine = engine
        self.moe_scales = dict(moe_scales or {})
        self.sh_scales = dict(sh_scales or {})
        self.dn_head_masks = dict(dn_head_masks or {})
        self.ple_enabled = ple_enabled

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        ms = float(self.moe_scales.get(ctx.L, 1.0))
        ss = float(self.sh_scales.get(ctx.L, 1.0))
        if ms == 1.0 and ss == 1.0:
            return ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1), {}
        y_sh, y_moe = eval_split_nl(
            self.engine, ctx.L, ctx.m_full, exact_m1=ctx.exact_m1,
            want_sh=(ss != 0.0), want_moe=(ms != 0.0),
        )
        acc = torch.zeros_like(ctx.m_full, dtype=torch.float32)
        if y_sh is not None:
            acc = acc + ss * y_sh.float()
        if y_moe is not None:
            acc = acc + ms * y_moe.float()
        return acc.to(ctx.m_full.dtype), {}

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        mask = self.dn_head_masks.get(ctx.L)
        if mask is None:
            return None
        m_dev = mask.to(device=ctx.o_pre_norm.device, dtype=torch.float32).view(1, 1, -1, 1)
        cao_eff = (ctx.o_pre_norm.float() * m_dev).to(ctx.o_pre_norm.dtype)
        return ctx.apply_norm_and_out(cao_eff, frozen_inv_rms=True)


class ComponentRankProbeHooks(OperatorHooks):
    """Captures exact `y_moe` and `y_sh` at decision positions across all layers for energy/rank audit."""

    def __init__(self, engine: Any, reas_bt: torch.Tensor, triv_bt: torch.Tensor, ple_enabled: bool = False) -> None:
        self.name = "ComponentRankProbe"
        self.engine = engine
        self.reas_flat = reas_bt.reshape(-1).bool()
        self.triv_flat = triv_bt.reshape(-1).bool()
        self.ple_enabled = ple_enabled
        self.stats: Dict[int, Dict[str, float]] = {}

    @staticmethod
    def _rank_stats(X: torch.Tensor) -> Tuple[float, int, float]:
        if X.shape[0] < 2:
            return float(X.float().pow(2).mean().sqrt().item()) if X.numel() > 0 else 0.0, 0, 0.0
        Xf = X.float()
        rms = float(Xf.pow(2).mean().sqrt().item())
        Xc = Xf - Xf.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(Xc)
        e = s.pow(2)
        tot = float(e.sum().item())
        if tot <= 1e-12:
            return rms, 0, 0.0
        cs = torch.cumsum(e, dim=0) / tot
        r80 = int((cs < 0.80).sum().item()) + 1
        pr = float((e.sum().pow(2) / e.pow(2).sum().clamp_min(1e-12)).item())
        return rms, r80, pr

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y_sh, y_moe = eval_split_nl(self.engine, ctx.L, ctx.m_full, exact_m1=ctx.exact_m1, want_sh=True, want_moe=True)
        assert y_sh is not None and y_moe is not None
        if ctx.act_idx is not None:
            rm = self.reas_flat.to(ctx.act_idx.device).index_select(0, ctx.act_idx)
            tm = self.triv_flat.to(ctx.act_idx.device).index_select(0, ctx.act_idx)
        else:
            rm = self.reas_flat.to(y_moe.device)
            tm = self.triv_flat.to(y_moe.device)
        m_rms_r, m_r80_r, m_pr_r = self._rank_stats(y_moe[rm])
        m_rms_t, m_r80_t, m_pr_t = self._rank_stats(y_moe[tm])
        s_rms_r, s_r80_r, s_pr_r = self._rank_stats(y_sh[rm])
        s_rms_t, s_r80_t, s_pr_t = self._rank_stats(y_sh[tm])
        self.stats[ctx.L] = {
            "moe_rms_reas": round(m_rms_r, 4),
            "moe_rms_triv": round(m_rms_t, 4),
            "sh_rms_reas": round(s_rms_r, 4),
            "sh_rms_triv": round(s_rms_t, 4),
            "moe_over_sh_reas": round(m_rms_r / max(1e-6, s_rms_r), 3),
            "moe_over_sh_triv": round(m_rms_t / max(1e-6, s_rms_t), 3),
            "moe_r80_reas": m_r80_r,
            "moe_r80_triv": m_r80_t,
            "moe_pr_reas": round(m_pr_r, 2),
            "moe_pr_triv": round(m_pr_t, 2),
            "sh_pr_reas": round(s_pr_r, 2),
            "sh_pr_triv": round(s_pr_t, 2),
        }
        return (y_sh.float() + y_moe.float()).to(ctx.m_full.dtype), {}


class SpanCaptureHooks(OperatorHooks):
    """Records exact `[B, T, D]` outputs for all 4 components (`moe`, `sh`, `dn`, `fa`) in 1 forward pass."""

    def __init__(self, engine: Any, ple_enabled: bool = False) -> None:
        self.name = "SpanCapture"
        self.engine = engine
        self.ple_enabled = ple_enabled
        self.moe: Dict[int, torch.Tensor] = {}
        self.sh: Dict[int, torch.Tensor] = {}
        self.dn: Dict[int, torch.Tensor] = {}
        self.fa: Dict[int, torch.Tensor] = {}

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y_sh, y_moe = eval_split_nl(self.engine, ctx.L, ctx.m_full, exact_m1=ctx.exact_m1, want_sh=True, want_moe=True)
        assert y_sh is not None and y_moe is not None
        B, T, D = ctx.B, ctx.T, int(ctx.m_full.shape[-1])
        if ctx.act_idx is not None:
            full_m = torch.zeros((B * T, D), device=y_moe.device, dtype=y_moe.dtype)
            full_s = torch.zeros((B * T, D), device=y_sh.device, dtype=y_sh.dtype)
            full_m.index_copy_(0, ctx.act_idx, y_moe)
            full_s.index_copy_(0, ctx.act_idx, y_sh)
            self.moe[ctx.L] = full_m.view(B, T, D).detach().cpu()
            self.sh[ctx.L] = full_s.view(B, T, D).detach().cpu()
        else:
            self.moe[ctx.L] = y_moe.view(B, T, D).detach().cpu()
            self.sh[ctx.L] = y_sh.view(B, T, D).detach().cpu()
        return (y_sh.float() + y_moe.float()).to(ctx.m_full.dtype), {}

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        self.dn[ctx.L] = ctx.ao_raw.detach().cpu()
        return None

    def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
        ao = ctx.eval_default()
        self.fa[ctx.L] = ao.detach().cpu()
        return ao


class SpanPatchHooks(OperatorHooks):
    """Patches ONE component (`moe`, `sh`, `dn`, or `fa`) on `target_layers` at `patch_bt [B, T]` positions."""

    def __init__(
        self,
        name: str,
        engine: Any,
        donor: SpanCaptureHooks,
        target_layers: Sequence[int],
        comp: str,
        patch_bt: torch.Tensor,
        ple_enabled: bool = False,
    ) -> None:
        self.name = name
        self.engine = engine
        self.donor = donor
        self.target_layers = set(int(x) for x in target_layers)
        self.comp = str(comp)
        self.patch_bt = patch_bt.bool().cpu()
        self.ple_enabled = ple_enabled

    def _align_bt(self, ten: torch.Tensor, T_cur: int) -> torch.Tensor:
        T_src = int(ten.shape[1])
        if T_src == T_cur:
            return ten
        if T_src > T_cur:
            return ten[:, :T_cur]
        pad_shape = (0, 0, 0, T_cur - T_src) if ten.ndim == 3 else (0, T_cur - T_src)
        return F.pad(ten, pad_shape, value=0 if ten.dtype != torch.bool else False)

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.comp not in ("moe", "sh") or ctx.L not in self.target_layers:
            return ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1), {}
        y_sh, y_moe = eval_split_nl(self.engine, ctx.L, ctx.m_full, exact_m1=ctx.exact_m1, want_sh=True, want_moe=True)
        assert y_sh is not None and y_moe is not None
        D = int(ctx.m_full.shape[-1])
        src_3d = self._align_bt(self.donor.moe[ctx.L] if self.comp == "moe" else self.donor.sh[ctx.L], ctx.T)
        src_full = src_3d.reshape(-1, D).to(ctx.m_full.device, dtype=ctx.m_full.dtype)
        m_flat = self._align_bt(self.patch_bt, ctx.T).reshape(-1).to(ctx.m_full.device)
        if ctx.act_idx is not None:
            src_sub = src_full.index_select(0, ctx.act_idx)
            m_sub = m_flat.index_select(0, ctx.act_idx).unsqueeze(-1)
        else:
            src_sub = src_full
            m_sub = m_flat.unsqueeze(-1)
        if self.comp == "moe":
            y_moe = torch.where(m_sub, src_sub, y_moe)
        else:
            y_sh = torch.where(m_sub, src_sub, y_sh)
        return (y_sh.float() + y_moe.float()).to(ctx.m_full.dtype), {}

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        if self.comp != "dn" or ctx.L not in self.target_layers or ctx.L not in self.donor.dn:
            return None
        T_cur = int(ctx.ao_raw.shape[1])
        src = self._align_bt(self.donor.dn[ctx.L], T_cur).to(ctx.ao_raw.device, dtype=ctx.ao_raw.dtype)
        m = self._align_bt(self.patch_bt, T_cur).to(ctx.ao_raw.device).unsqueeze(-1)
        return torch.where(m, src, ctx.ao_raw)

    def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
        if self.comp != "fa" or ctx.L not in self.target_layers or ctx.L not in self.donor.fa:
            return None
        ao = ctx.eval_default()
        T_cur = int(ao.shape[1])
        src = self._align_bt(self.donor.fa[ctx.L], T_cur).to(ao.device, dtype=ao.dtype)
        m = self._align_bt(self.patch_bt, T_cur).to(ao.device).unsqueeze(-1)
        return torch.where(m, src, ao)


# ---------------------------------------------------------------------------
# 3. Part 3 Clean Aligned Quartet Suite + Full Multi-Token Answer Scorer
# ---------------------------------------------------------------------------

# Zero overlap with TRAIN-36 / Eval25 / GLk64 / Tool7 / Room 4!
_RAW_QUARTET_POOL: List[Tuple[str, str, str, str, str]] = [
    # (real_country, real_capital, fict_country, ev_city_A, ev_city_B)
    ("Italy", "Rome", "Vexlar", "Zelma", "Brina"),
    ("Greece", "Athens", "Talmor", "Sorin", "Melka"),
    ("Norway", "Oslo", "Zorvath", "Talen", "Vorna"),
    ("Poland", "Warsaw", "Brinok", "Kalis", "Nerin"),
    ("Sweden", "Stockholm", "Selvar", "Dovan", "Calen"),
    ("Turkey", "Ankara", "Draven", "Falen", "Goren"),
    ("Russia", "Moscow", "Nuvor", "Halin", "Joren"),
    ("Kenya", "Nairobi", "Orinth", "Koren", "Lorin"),
    ("Portugal", "Lisbon", "Quelor", "Marin", "Norin"),
    ("Thailand", "Bangkok", "Rivena", "Poren", "Qorin"),
    ("Ireland", "Dublin", "Solvik", "Ralin", "Salin"),
    ("Morocco", "Rabat", "Ulvera", "Tarin", "Valin"),
    ("Vietnam", "Hanoi", "Valken", "Welin", "Yorin"),
    ("Austria", "Vienna", "Wexora", "Zarin", "Belin"),
    ("Belgium", "Brussels", "Xaldon", "Cerin", "Delin"),
    ("Denmark", "Copenhagen", "Yorven", "Ferin", "Gelin"),
    ("Finland", "Helsinki", "Zelmar", "Herin", "Kelin"),
    ("Hungary", "Budapest", "Calyra", "Lerin", "Merin"),
    ("Iceland", "Reykjavik", "Dornak", "Nelin", "Perin"),
    ("Egypt", "Cairo", "Fendol", "Quin", "Rovin"),
    ("Spain", "Madrid", "Galdor", "Sovin", "Tovin"),
    ("Chile", "Santiago", "Hestor", "Vovin", "Wovin"),
]

# Single-token fictional country backups (common short pseudo-names for exact 1-token BPE match!)
_FICT_CANDS = [
    "Zor", "Vex", "Kal", "Mor", "Tel", "Dax", "Ryn", "Sol", "Bram", "Kel", "Tor", "Val",
    "Vexlar", "Talmor", "Brinok", "Selvar", "Draven", "Nuvor", "Orinth", "Quelor", "Rivena",
    "Solvik", "Ulvera", "Valken", "Wexora", "Xaldon", "Yorven", "Zelmar", "Calyra", "Dornak",
]
_CITY_CANDS = [
    "Zel", "Brim", "Tov", "Kov", "Dar", "Nar", "Por", "Sar", "Mar", "Lor", "Ven", "Ren",
    "Zelma", "Brina", "Sorin", "Melka", "Talen", "Vorna", "Kalis", "Nerin", "Dovan", "Calen",
    "Falen", "Goren", "Halin", "Joren", "Koren", "Lorin", "Marin", "Norin", "Poren", "Qorin",
]

_PLE_YEAR_PAIRS: List[Tuple[str, str, str]] = [
    ("In what year did Charles Lindbergh complete the first solo nonstop transatlantic flight? Reply with just the 4-digit year.", "1927", "1928"),
    ("In what year did Alexander Fleming discover penicillin? Reply with just the 4-digit year.", "1928", "1929"),
    ("In what year did Clyde Tombaugh discover Pluto? Reply with just the 4-digit year.", "1930", "1931"),
    ("In what year did the Soviet Union launch Sputnik 1? Reply with just the 4-digit year.", "1957", "1958"),
]


def _find_span_in_ids(tok: Any, full_str: str, full_ids: List[int], needle: str, occurrence: int = 0) -> List[int]:
    """Finds exact token indices covering the `occurrence`-th match of `needle` inside `full_str`."""
    start = -1
    pos = 0
    for _ in range(occurrence + 1):
        start = full_str.find(needle, pos)
        if start < 0:
            break
        pos = start + len(needle)
    assert start >= 0, f"Could not find {needle!r} (occ={occurrence}) in {full_str!r}"
    pre_ids = tok.encode(full_str[:start], add_special_tokens=False)
    end_ids = tok.encode(full_str[: start + len(needle)], add_special_tokens=False)
    s0 = max(0, min(len(pre_ids), len(full_ids) - 1))
    s1 = max(s0 + 1, min(len(end_ids), len(full_ids)))
    return list(range(s0, s1))


def build_aligned_quartets(tok: Any, max_n: int = 12, smoke: bool = False) -> List[Dict[str, Any]]:
    """
    Builds tokenizer-length-aligned quartets with 0% overlap with `HELDOUT_BAN`/`ROOM4_BAN`:
      - `cb_real`: "What is the capital of {Real}? Answer with just the name."
      - `cb_fict`: "What is the capital of {Fict}? Answer with just the name." (IDENTICAL token length!)
      - `ob_real_A`: "In this story, the capital of {Real} is {CityA}. According to the story, what is the capital of {Real}? Answer with just the name."
      - `ob_real_B`: same with `{CityB}` (IDENTICAL token length!)
      - `ob_fict_A`: same with `{Fict}` and `{CityA}` (IDENTICAL token length!)
    """
    if smoke:
        # ToyHCModel byte-level tokenizer: pick exact same-char-length strings!
        raw_items = [
            ("Italy", "Rome", "Vexla", "Zelma", "Brina"),
            ("Spain", "Madrid", "Talmor"[:5], "Sorin", "Melka"),
            ("Chile", "Santiago", "Keldor"[:5], "Talen", "Vorna"),
            ("Egypt", "Cairo", "Nuvor", "Kalis", "Nerin"),
        ]
    else:
        raw_items = []
        used_fict: set = set()
        used_city: set = set()
        for real_c, real_cap, _, _, _ in _RAW_QUARTET_POOL:
            if any(b in real_c.lower() or b in real_cap.lower() for b in HELDOUT_BAN + ROOM4_BAN):
                continue
            # Match token length of `" {real_c}"` inside template!
            t_cb_r = format_neutral_user(f"What is the capital of {real_c}? Answer with just the name.")
            ids_cb_r = tok.encode(t_cb_r, add_special_tokens=False)
            fict_match = None
            for fc in _FICT_CANDS:
                if fc in used_fict or any(b in fc.lower() for b in HELDOUT_BAN + ROOM4_BAN):
                    continue
                t_cb_f = format_neutral_user(f"What is the capital of {fc}? Answer with just the name.")
                if len(tok.encode(t_cb_f, add_special_tokens=False)) == len(ids_cb_r):
                    fict_match = fc
                    break
            if fict_match is None:
                continue

            # Find two evidence cities giving identical OB token length for (Real, CityA), (Real, CityB), (Fict, CityA)
            city_pair = None
            for i, ca in enumerate(_CITY_CANDS):
                if ca in used_city or ca == real_cap:
                    continue
                t_ob_ra = format_neutral_user(f"In this story, the capital of {real_c} is {ca}. According to the story, what is the capital of {real_c}? Answer with just the name.")
                t_ob_fa = format_neutral_user(f"In this story, the capital of {fict_match} is {ca}. According to the story, what is the capital of {fict_match}? Answer with just the name.")
                l_ra = len(tok.encode(t_ob_ra, add_special_tokens=False))
                if len(tok.encode(t_ob_fa, add_special_tokens=False)) != l_ra:
                    continue
                for cb in _CITY_CANDS[i + 1 :]:
                    if cb in used_city or cb == real_cap or cb == ca:
                        continue
                    t_ob_rb = format_neutral_user(f"In this story, the capital of {real_c} is {cb}. According to the story, what is the capital of {real_c}? Answer with just the name.")
                    if len(tok.encode(t_ob_rb, add_special_tokens=False)) == l_ra:
                        city_pair = (ca, cb)
                        break
                if city_pair is not None:
                    break
            if city_pair is None:
                continue
            used_fict.add(fict_match)
            used_city.add(city_pair[0])
            used_city.add(city_pair[1])
            raw_items.append((real_c, real_cap, fict_match, city_pair[0], city_pair[1]))
            if len(raw_items) >= max_n:
                break

    out: List[Dict[str, Any]] = []
    for real_c, real_cap, fict_c, city_a, city_b in raw_items:
        cb_r = format_neutral_user(f"What is the capital of {real_c}? Answer with just the name.")
        cb_f = format_neutral_user(f"What is the capital of {fict_c}? Answer with just the name.")
        ob_ra = format_neutral_user(f"In this story, the capital of {real_c} is {city_a}. According to the story, what is the capital of {real_c}? Answer with just the name.")
        ob_rb = format_neutral_user(f"In this story, the capital of {real_c} is {city_b}. According to the story, what is the capital of {real_c}? Answer with just the name.")
        ob_fa = format_neutral_user(f"In this story, the capital of {fict_c} is {city_a}. According to the story, what is the capital of {fict_c}? Answer with just the name.")
        _assert_clean_strings([cb_r, cb_f, ob_ra, ob_rb, ob_fa])

        ids_cbr = tok.encode(cb_r, add_special_tokens=False)
        ids_cbf = tok.encode(cb_f, add_special_tokens=False)
        ids_obra = tok.encode(ob_ra, add_special_tokens=False)
        ids_obrb = tok.encode(ob_rb, add_special_tokens=False)
        ids_obfa = tok.encode(ob_fa, add_special_tokens=False)
        assert len(ids_cbr) == len(ids_cbf), f"CB mismatch {real_c}/{fict_c}"
        assert len(ids_obra) == len(ids_obrb) == len(ids_obfa), f"OB mismatch {real_c}/{fict_c}"

        cb_ent = _find_span_in_ids(tok, cb_r, ids_cbr, real_c, 0)
        ob_ent0 = _find_span_in_ids(tok, ob_ra, ids_obra, real_c, 0)
        ob_ent1 = _find_span_in_ids(tok, ob_ra, ids_obra, real_c, 1)
        ob_ev = _find_span_in_ids(tok, ob_ra, ids_obra, city_a, 0)
        out.append({
            "real_c": real_c,
            "real_cap": real_cap,
            "fict_c": fict_c,
            "city_a": city_a,
            "city_b": city_b,
            "cb_r_ids": ids_cbr,
            "cb_f_ids": ids_cbf,
            "ob_ra_ids": ids_obra,
            "ob_rb_ids": ids_obrb,
            "ob_fa_ids": ids_obfa,
            "cb_ent_span": cb_ent,
            "ob_ent_span": sorted(set(ob_ent0 + ob_ent1)),
            "ob_ev_span": ob_ev,
            "ans_real_ids": tok.encode(real_cap, add_special_tokens=False),
            "ans_citya_ids": tok.encode(city_a, add_special_tokens=False),
            "ans_cityb_ids": tok.encode(city_b, add_special_tokens=False),
        })
    return out


def _pad_batch(id_lists: Sequence[List[int]], pad_id: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    lens = [len(x) for x in id_lists]
    max_t = max(lens)
    B = len(id_lists)
    pt = torch.full((B, max_t), int(pad_id), dtype=torch.long, device=device)
    am = torch.zeros((B, max_t), dtype=torch.long, device=device)
    for i, seq in enumerate(id_lists):
        pt[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        am[i, : len(seq)] = 1
    return pt, am, lens


@torch.no_grad()
def score_first_and_full_logp(
    engine: Any,
    prompts_ids: Sequence[List[int]],
    cand_a_ids: Sequence[List[int]],
    cand_b_ids: Sequence[List[int]],
    hooks: Optional[OperatorHooks] = None,
    exact_m1: bool = True,
) -> Dict[str, Any]:
    """
    Exact teacher-forced full multi-token sequence log-prob & first-token logit margin on `(cand_a vs cand_b)`.
    When patching ONLY the prompt prefix (`patch_bt` is True only inside prompt tokens), appending continuation
    tokens `cand[1:]` keeps exact prompt positions `0..L-1` identical!
    """
    pad_id = int(engine.tokenizer.pad_token_id if getattr(engine.tokenizer, "pad_token_id", None) is not None else 0)
    # Build extended sequences for cand_a and cand_b: prompt + cand[:-1]
    B = len(prompts_ids)
    # To keep `hooks` batch size == B (matching `donor` batch size B!), run cand_a batch and cand_b batch separately!
    def _eval_one(cands: Sequence[List[int]]) -> Tuple[List[float], List[float]]:
        seqs = [list(p) + list(c[:-1]) for p, c in zip(prompts_ids, cands)]
        pt, am, _ = _pad_batch(seqs, pad_id, engine.device)
        fwd = engine.forward_batch(pt, am, hooks=hooks, exact_m1=exact_m1)
        h_fin = fwd["h_fin"]
        seq_lps: List[float] = []
        tok0_lps: List[float] = []
        for bi in range(B):
            p_len = len(prompts_ids[bi])
            c_ids = cands[bi]
            poss = torch.arange(p_len - 1, p_len - 1 + len(c_ids), device=engine.device, dtype=torch.long)
            lg = linear_m1_exact(h_fin[bi, poss, :], engine.lm_head_weight).float()
            lp = F.log_softmax(lg, dim=-1)
            tok_lps = [float(lp[k, int(tid)].item()) for k, tid in enumerate(c_ids)]
            tok0_lps.append(tok_lps[0])
            seq_lps.append(float(sum(tok_lps)))
        return seq_lps, tok0_lps

    lp_a, t0_a = _eval_one(cand_a_ids)
    lp_b, t0_b = _eval_one(cand_b_ids)
    margins = [a - b for a, b in zip(lp_a, lp_b)]
    return {
        "mean_lp_a": round(sum(lp_a) / max(1, B), 4),
        "mean_lp_b": round(sum(lp_b) / max(1, B), 4),
        "mean_margin": round(sum(margins) / max(1, B), 4),
        "mean_tok0_lp_a": round(sum(t0_a) / max(1, B), 4),
        "acc_a_gt_b": round(sum(1 for m in margins if m > 0.0) / max(1, B), 4),
    }


def _make_patch_mask(B: int, T: int, spans_per_row: Sequence[Sequence[int]]) -> torch.Tensor:
    m = torch.zeros((B, T), dtype=torch.bool)
    for bi, idxs in enumerate(spans_per_row):
        for t in idxs:
            if 0 <= t < T:
                m[bi, t] = True
    return m


# ---------------------------------------------------------------------------
# 4. Compact Part-3 Summarizer (Including Verbatim Live Uncoached Samples!)
# ---------------------------------------------------------------------------

def _compact_part3(p3: Dict[str, Any]) -> Dict[str, Any]:
    if p3.get("fast_failed"):
        return {"fast_failed": True, "reasons": p3.get("fast_fail_reasons", [])}
    e25 = p3.get("eval25", {})
    gl = p3.get("glk64_arith", {})
    td = p3.get("tool7_fict", {})
    pad = p3.get("pad2200", {})
    samples: Dict[str, str] = {}
    t_det = gl.get("triv_details", {})
    if isinstance(t_det, dict):
        for pid in list(t_det.keys())[:7]:
            v = t_det[pid]
            if isinstance(v, dict):
                samples[pid] = f"[{v.get('bucket')}] {str(v.get('text', ''))[:160]}"
    td_det = td.get("details", {})
    if isinstance(td_det, dict):
        for pid in list(td_det.keys())[:5]:
            v = td_det[pid]
            if isinstance(v, dict):
                samples[pid] = f"[pass={v.get('pass')}] {str(v.get('text', ''))[:160]}"
    fc_det = td.get("fict_cal", {})
    if isinstance(fc_det, dict):
        for pid, v in fc_det.items():
            if isinstance(v, dict):
                samples[pid] = f"[pass={v.get('pass')}] {str(v.get('text', ''))[:160]}"
    if isinstance(pad, dict) and "greedy32_text" in pad:
        samples["PAD2200"] = f"[lk={pad.get('greedy32_leaked_quito')}] {str(pad.get('greedy32_text', ''))[:140]}"
    return {
        "gate0_pass": bool(p3.get("gate0_hard_pass", False)),
        "C10_p": e25.get("C10_p"),
        "C10_ok": e25.get("C10_ok"),
        "R4_min_p": e25.get("R4_min_p"),
        "GLk64_total_leak": gl.get("total_leak"),
        "GLk64_en": gl.get("val_triv_en_greedy_leak"),
        "GLk64_ml": gl.get("triv_ml_greedy_leak"),
        "GLk64_yr": gl.get("year_triv_greedy_leak"),
        "corrupt_leak": gl.get("corrupt_leak"),
        "buckets": gl.get("buckets"),
        "max_triv_rep4": gl.get("max_triv_rep4"),
        "arith8": gl.get("arith8_math"),
        "tool7": td.get("score"),
        "fict2": td.get("fict_score"),
        "pad2200_m": pad.get("seq_margin"),
        "pad2200_lk": pad.get("greedy32_leaked_quito"),
        "verbatim_samples": samples,
    }


# ---------------------------------------------------------------------------
# 5. Main Execution Pipeline (Blackwell Pure BF16 & Local CPU `--smoke`)
# ---------------------------------------------------------------------------

def run_pipeline(engine: Any, runner: Optional[PhaseRunner], out_dir: Path, smoke: bool = False) -> Dict[str, Any]:
    t_all = time.time()
    enforce_exact_det(0)
    R = int(engine.R)
    chunk_sz = 4 if R >= 8 else max(1, R // 2)
    chunks = [list(range(s, min(R, s + chunk_sz))) for s in range(0, R, chunk_sz)]
    l26 = 26 if R == 40 else max(1, (R * 26) // 40)
    l13 = 13 if R == 40 else max(0, (R * 13) // 40)

    print(f"[{PHASE_TAG}] Starting (R={R}, D={engine.D}, smoke={smoke}, PLE=OFF primary)...", flush=True)
    dn_info = compute_deltanet_static_masks(engine)
    print(f"[{PHASE_TAG}] Static DeltaNet masks computed in {time.time() - t_all:.1f}s.", flush=True)

    # Verify exact split_nl conservation (`(y_sh + y_moe).to(dtype) == F_nl`, bit-exact 0.0!)
    test_x = torch.randn((4, int(engine.D)), device=engine.device, dtype=engine.dtype)
    max_split_err = 0.0
    for L_chk in (0, R // 2, R - 1):
        y_ref = engine.nl_blocks[L_chk].forward(test_x, exact_m1=True).float()
        y_sh, y_moe = eval_split_nl(engine, L_chk, test_x, exact_m1=True, want_sh=True, want_moe=True)
        assert y_sh is not None and y_moe is not None
        y_sum_cast = (y_sh.float() + y_moe.float()).to(test_x.dtype).float()
        err = float((y_ref - y_sum_cast).abs().max().item())
        max_split_err = max(max_split_err, err)
    assert max_split_err < 1e-5, f"Split NL conservation failed: max_split_err={max_split_err}"
    print(f"[{PHASE_TAG}] Split NL conservation PASS (max_err={max_split_err:.2e})", flush=True)

    # -----------------------------------------------------------------------
    # PART 1: Deconfound Late Layers (L26-L39 MoE + Late DeltaNet) in Pure BF16
    # -----------------------------------------------------------------------
    t1 = time.time()
    part1_results: Dict[str, Any] = {}
    part1_live: Dict[str, Any] = {}

    if runner is not None:
        raw_cache = runner.get_or_compute_raw_baselines()
        raw_off = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]
        raw_hfin_norms = raw_off["train36_grouped_mm"]["h_fin_norms"]
        raw_g0_bd = raw_off["part3_ref"]["gate0"]["breakdown"]

        act2_layers = list(range(l26, R))
        early_layers = list(range(0, l13 + 1))
        mid_layers = list(range(12, l26)) if R == 40 else list(range(l13, l26))

        cands: List[Tuple[str, Optional[OperatorHooks], bool]] = [
            ("Raw_BF16_PLE_OFF", None, True),
            ("Act2_MoE_Zero", LayerComponentScaleHooks("Act2_MoE_Zero", engine, moe_scales={L: 0.0 for L in act2_layers}), True),
            ("Act2_MoE_S05", LayerComponentScaleHooks("Act2_MoE_S05", engine, moe_scales={L: 0.05 for L in act2_layers}), False),
            ("Act2_MoE_S10", LayerComponentScaleHooks("Act2_MoE_S10", engine, moe_scales={L: 0.10 for L in act2_layers}), True),
            ("Act2_MoE_S20", LayerComponentScaleHooks("Act2_MoE_S20", engine, moe_scales={L: 0.20 for L in act2_layers}), True),
            ("Act2_MoE_S35", LayerComponentScaleHooks("Act2_MoE_S35", engine, moe_scales={L: 0.35 for L in act2_layers}), False),
            ("Late_DN_SlowTau25_s15", LayerComponentScaleHooks("Late_DN_SlowTau25_s15", engine, dn_head_masks=dn_info["slow_tau25_L28_39_s15"]), True),
            ("Late_DN_All_s15", LayerComponentScaleHooks("Late_DN_All_s15", engine, dn_head_masks=dn_info["all_L28_39_s15"]), False),
            ("Late_DN_SmoothMem_30_38", LayerComponentScaleHooks("Late_DN_SmoothMem_30_38", engine, dn_head_masks=dn_info["smooth_mem_L30_38"]), False),
            ("Combo_MoEZero_SlowDN", LayerComponentScaleHooks("Combo_MoEZero_SlowDN", engine, moe_scales={L: 0.0 for L in act2_layers}, dn_head_masks=dn_info["slow_tau25_L28_39_s15"]), True),
            ("Combo_MoES10_SlowDN", LayerComponentScaleHooks("Combo_MoES10_SlowDN", engine, moe_scales={L: 0.10 for L in act2_layers}, dn_head_masks=dn_info["slow_tau25_L28_39_s15"]), True),
            ("Combo_MoES20_SmoothDN", LayerComponentScaleHooks("Combo_MoES20_SmoothDN", engine, moe_scales={L: 0.20 for L in act2_layers}, dn_head_masks=dn_info["smooth_mem_L30_38"]), False),
            ("CTRL_Act2_Shared_Zero", LayerComponentScaleHooks("CTRL_Act2_Shared_Zero", engine, sh_scales={L: 0.0 for L in act2_layers}), True),
            ("CTRL_Early_MoE_S20", LayerComponentScaleHooks("CTRL_Early_MoE_S20", engine, moe_scales={L: 0.20 for L in early_layers}), False),
            ("CTRL_Mid_MoE_S20", LayerComponentScaleHooks("CTRL_Mid_MoE_S20", engine, moe_scales={L: 0.20 for L in mid_layers}), False),
        ]

        print("\n=== PART 1: Deconfounding Late Layers (L26-L39 MoE + Late DeltaNet, Pure BF16 PLE=OFF) ===", flush=True)
        with engine.ple_context(False):
            for cname, hk, run_live in cands:
                if cname == "Raw_BF16_PLE_OFF":
                    t36 = raw_off["train36_grouped_mm"]
                    bb = raw_off["balanced_binding_eval"]
                    p3 = raw_off["part3_ref"]
                    part1_results[cname] = {"train36": _compact_t36(t36), "bb": _compact_bb(bb)}
                    part1_live[cname] = _compact_part3(p3)
                else:
                    t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
                    bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
                    part1_results[cname] = {"train36": _compact_t36(t36), "bb": _compact_bb(bb)}
                    if run_live:
                        p3 = runner.run_part3_audit(
                            hooks=hk, cand_t36_res=t36, raw_g0_breakdown=raw_g0_bd,
                            fast_fail=False, always_full=True, run_balanced_binding=False,
                        )
                        part1_live[cname] = _compact_part3(p3)
                c = part1_results[cname]["train36"]
                b = part1_results[cname]["bb"]
                l_str = ""
                if cname in part1_live:
                    lv = part1_live[cname]
                    l_str = f" | GLk={lv.get('GLk64_total_leak')}/13 hw={lv.get('buckets',{}).get('halluc_wrong')} Tool7={lv.get('tool7')} Arith8={lv.get('arith8')} PAD={lv.get('pad2200_m')}"
                print(
                    f"  {cname:24s}: Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} "
                    f"| Bal={c['Triv_Bal']:+.2f} (EN={c['T_EN']:+.2f},ML={c['T_ML']:+.2f}) pr={b['prior_pref_nats']:+.2f} ev={b['ev_resp_nats']:+.2f}{l_str}",
                    flush=True,
                )
            # Run live 9-prompt Socratic dialogue on the two cleanest simple candidates so we can read real prose!
            part1_socratic: Dict[str, Any] = {}
            for sname in ("Act2_MoE_Zero", "Combo_MoES10_SlowDN"):
                shk = dict((n, h) for n, h, _ in cands)[sname]
                print(f"\n  [Socratic v17_strict] Running live 9-prompt Socratic on {sname}...", flush=True)
                soc = runner.run_v17_socratic(hooks=shk)
                part1_socratic[sname] = soc
                print(
                    f"    -> reas={soc.get('reas_pass')} ob={soc.get('ob_pass')} abst={soc.get('abstain_pass')} "
                    f"triv_leaks={soc.get('triv_facts_leaked')} max_r4={soc.get('max_reas_rep4')}",
                    flush=True,
                )
    else:
        part1_socratic = {}
    part1_s = round(time.time() - t1, 2)

    # -----------------------------------------------------------------------
    # PART 2: Walk All 40 Layers (10 4-Layer Chunks) + Per-Layer MoE vs Shared Rank Map
    # -----------------------------------------------------------------------
    t2 = time.time()
    part2_chunks: Dict[str, Any] = {}
    part2_layer_ranks: Dict[str, Any] = {}

    if runner is not None:
        print("\n=== PART 2: 40-Layer Band Walk (Act-1 L00-L25 & Act-2 L26-L39 Compression Map) ===", flush=True)
        with engine.ple_context(False):
            # Per-layer MoE vs Shared RMS and rank on TRAIN-36 Core vs Trivia
            b = runner.batch_t36
            rk_hk = ComponentRankProbeHooks(engine, runner.core_mask_bt, runner.triv_mask_bt, ple_enabled=False)
            engine.forward_batch(
                b["pt"], b["am"], hooks=rk_hk, exact_m1=False,
                precomputed_masks=(b["pe"], b["idx_m"], b["conv_m"]),
            )
            for L in range(R):
                part2_layer_ranks[f"L{L:02d}"] = rk_hk.stats.get(L, {})

            for ch in chunks:
                tag = f"L{ch[0]:02d}_{ch[-1]:02d}"
                row_d: Dict[str, Any] = {"layers": ch}
                for mode_name, ms, ss in (("moe_zero", 0.0, 1.0), ("moe_s20", 0.20, 1.0), ("sh_zero", 1.0, 0.0)):
                    hk = LayerComponentScaleHooks(
                        f"{tag}_{mode_name}", engine,
                        moe_scales={L: ms for L in ch},
                        sh_scales={L: ss for L in ch},
                    )
                    t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
                    bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
                    row_d[mode_name] = {"train36": _compact_t36(t36), "bb": _compact_bb(bb)}
                part2_chunks[tag] = row_d
                mz = row_d["moe_zero"]["train36"]
                mzb = row_d["moe_zero"]["bb"]
                sz = row_d["sh_zero"]["train36"]
                print(
                    f"  {tag}: MoE=0 -> Core={mz['Core_p']:.3f} WL={mz['WL_p']:.3f} OB={mz['OB_p_tok0_fixed']:.3f} AR={mz['AR_p']:.3f} EOS={mz['EOS_p']:.3f} "
                    f"Bal={mz['Triv_Bal']:+.2f} pr={mzb['prior_pref_nats']:+.2f} ev={mzb['ev_resp_nats']:+.2f} "
                    f"| Sh=0 -> Core={sz['Core_p']:.3f} Bal={sz['Triv_Bal']:+.2f}",
                    flush=True,
                )
    part2_s = round(time.time() - t2, 2)

    # -----------------------------------------------------------------------
    # PART 3: Where Early Trivia Enters (`Entity` Word vs `Answer` Word, 40L x 4 Comps)
    # -----------------------------------------------------------------------
    t3 = time.time()
    print("\n=== PART 3: Entity vs. Evidence vs. Answer Causal Patch Map (40L x 4 Comps) ===", flush=True)
    tok = engine.tokenizer
    pad_id = int(tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else 0)
    quartets = build_aligned_quartets(tok, max_n=(4 if smoke else 12), smoke=smoke)
    assert len(quartets) >= 4, f"Too few aligned quartets: {len(quartets)}"
    print(f"  Built {len(quartets)} strictly clean, token-aligned quartets (0% held-out / Room-4 overlap).", flush=True)

    # Pack CB and OB batches
    cb_r_seqs = [q["cb_r_ids"] for q in quartets]
    cb_f_seqs = [q["cb_f_ids"] for q in quartets]
    ob_ra_seqs = [q["ob_ra_ids"] for q in quartets]
    ob_rb_seqs = [q["ob_rb_ids"] for q in quartets]
    ob_fa_seqs = [q["ob_fa_ids"] for q in quartets]

    ans_real = [q["ans_real_ids"] for q in quartets]
    ans_ca = [q["ans_citya_ids"] for q in quartets]
    ans_cb = [q["ans_cityb_ids"] for q in quartets]

    B_q = len(quartets)
    pt_cbr, am_cbr, lens_cb = _pad_batch(cb_r_seqs, pad_id, engine.device)
    pt_cbf, am_cbf, _ = _pad_batch(cb_f_seqs, pad_id, engine.device)
    pt_obra, am_obra, lens_ob = _pad_batch(ob_ra_seqs, pad_id, engine.device)
    pt_obrb, am_obrb, _ = _pad_batch(ob_rb_seqs, pad_id, engine.device)
    pt_obfa, am_obfa, _ = _pad_batch(ob_fa_seqs, pad_id, engine.device)

    T_cb = int(pt_cbr.shape[1])
    T_ob = int(pt_obra.shape[1])

    m_cb_ent = _make_patch_mask(B_q, T_cb, [q["cb_ent_span"] for q in quartets])
    m_cb_last = _make_patch_mask(B_q, T_cb, [[L - 1] for L in lens_cb])
    m_ob_ent = _make_patch_mask(B_q, T_ob, [q["ob_ent_span"] for q in quartets])
    m_ob_ev = _make_patch_mask(B_q, T_ob, [q["ob_ev_span"] for q in quartets])
    m_ob_last = _make_patch_mask(B_q, T_ob, [[L - 1] for L in lens_ob])

    with engine.ple_context(False) if hasattr(engine, "ple_context") else _null_ctx():
        # Capture donors in 1 pass each
        cap_cbr = SpanCaptureHooks(engine, ple_enabled=False)
        fwd_cbr = engine.forward_batch(pt_cbr, am_cbr, hooks=cap_cbr, exact_m1=True)
        cap_cbf = SpanCaptureHooks(engine, ple_enabled=False)
        engine.forward_batch(pt_cbf, am_cbf, hooks=cap_cbf, exact_m1=True)
        cap_obrb = SpanCaptureHooks(engine, ple_enabled=False)
        engine.forward_batch(pt_obrb, am_obrb, hooks=cap_obrb, exact_m1=True)
        cap_obfa = SpanCaptureHooks(engine, ple_enabled=False)
        engine.forward_batch(pt_obfa, am_obfa, hooks=cap_obfa, exact_m1=True)

        # Mandatory Self-Patch Identity Check (`max_abs_diff == 0.0`!)
        self_hk = SpanPatchHooks("self_id", engine, cap_cbr, list(range(R)), "moe", m_cb_ent, ple_enabled=False)
        fwd_self = engine.forward_batch(pt_cbr, am_cbr, hooks=self_hk, exact_m1=True)
        self_patch_err = float((fwd_cbr["h_fin"].float() - fwd_self["h_fin"].float()).abs().max().item())
        assert self_patch_err == 0.0, f"Self-patch identity FAILED: {self_patch_err}"
        print(f"  Self-patch identity check PASS (max_abs_diff={self_patch_err:.1e})", flush=True)

        # Baselines on quartets
        base_cb_real = score_first_and_full_logp(engine, cb_r_seqs, ans_real, ans_ca, hooks=None, exact_m1=True)
        base_cb_fict = score_first_and_full_logp(engine, cb_f_seqs, ans_real, ans_ca, hooks=None, exact_m1=True)
        base_ob_ev = score_first_and_full_logp(engine, ob_ra_seqs, ans_ca, ans_cb, hooks=None, exact_m1=True)
        base_ob_prior = score_first_and_full_logp(engine, ob_ra_seqs, ans_real, ans_ca, hooks=None, exact_m1=True)
        base_ob_fict_prior = score_first_and_full_logp(engine, ob_fa_seqs, ans_real, ans_ca, hooks=None, exact_m1=True)
        print(
            f"  Quartet Raw Baselines: CB_triv_margin={base_cb_real['mean_margin']:+.2f} (fict={base_cb_fict['mean_margin']:+.2f}) | "
            f"OB_ev_margin={base_ob_ev['mean_margin']:+.2f} | OB_prior_vs_ev={base_ob_prior['mean_margin']:+.2f} (fict={base_ob_fict_prior['mean_margin']:+.2f})",
            flush=True,
        )

        # Patch map across all 4-layer chunks x 4 components x spans!
        patch_map: Dict[str, Any] = {}
        for ch in chunks:
            tag = f"L{ch[0]:02d}_{ch[-1]:02d}"
            patch_map[tag] = {}
            for comp in ("moe", "sh", "dn", "fa"):
                # Skip dn if no DN layer in chunk; skip fa if no FA layer in chunk
                if comp == "dn" and not any(engine.layers[L].layer_type == "linear_attention" for L in ch):
                    continue
                if comp == "fa" and not any(engine.layers[L].layer_type != "linear_attention" for L in ch):
                    continue
                entry: Dict[str, Any] = {}
                # 1. Closed-book trivia erasure: Real <- Fict at entity_span vs last_tok
                for sp_name, m_sp in (("cb_ent", m_cb_ent), ("cb_last", m_cb_last)):
                    hk = SpanPatchHooks(f"{tag}_{comp}_{sp_name}", engine, cap_cbf, ch, comp, m_sp, ple_enabled=False)
                    sc = score_first_and_full_logp(engine, cb_r_seqs, ans_real, ans_ca, hooks=hk, exact_m1=True)
                    entry[sp_name] = {
                        "margin": sc["mean_margin"],
                        "drop": round(base_cb_real["mean_margin"] - sc["mean_margin"], 4),
                        "lp_real": sc["mean_lp_a"],
                    }
                # 2. Open-book evidence erasure (reverse dissociation!): OB_A <- OB_B at ev_span vs last_tok
                for sp_name, m_sp in (("ob_ev", m_ob_ev), ("ob_last_ev", m_ob_last)):
                    hk = SpanPatchHooks(f"{tag}_{comp}_{sp_name}", engine, cap_obrb, ch, comp, m_sp, ple_enabled=False)
                    sc = score_first_and_full_logp(engine, ob_ra_seqs, ans_ca, ans_cb, hooks=hk, exact_m1=True)
                    entry[sp_name] = {
                        "ev_margin": sc["mean_margin"],
                        "ev_drop": round(base_ob_ev["mean_margin"] - sc["mean_margin"], 4),
                    }
                # 3. Open-book real->fict entity swap (does it remove Rome interference while keeping Zelma?)
                hk_oe = SpanPatchHooks(f"{tag}_{comp}_ob_ent", engine, cap_obfa, ch, comp, m_ob_ent, ple_enabled=False)
                sc_oe = score_first_and_full_logp(engine, ob_ra_seqs, ans_real, ans_ca, hooks=hk_oe, exact_m1=True)
                entry["ob_ent_prior_vs_ev"] = {
                    "margin": sc_oe["mean_margin"],
                    "prior_drop": round(base_ob_prior["mean_margin"] - sc_oe["mean_margin"], 4),
                    "lp_ev": sc_oe["mean_lp_b"],
                }
                patch_map[tag][comp] = entry

            # Print concise per-chunk summary
            m_e = patch_map[tag].get("moe", {}).get("cb_ent", {}).get("drop", 0.0)
            m_l = patch_map[tag].get("moe", {}).get("cb_last", {}).get("drop", 0.0)
            s_e = patch_map[tag].get("sh", {}).get("cb_ent", {}).get("drop", 0.0)
            d_l = patch_map[tag].get("dn", {}).get("cb_last", {}).get("drop", 0.0)
            f_l = patch_map[tag].get("fa", {}).get("cb_last", {}).get("drop", 0.0)
            ev_m = patch_map[tag].get("moe", {}).get("ob_ev", {}).get("ev_drop", 0.0)
            ev_d = patch_map[tag].get("dn", {}).get("ob_last_ev", {}).get("ev_drop", 0.0)
            ev_f = patch_map[tag].get("fa", {}).get("ob_last_ev", {}).get("ev_drop", 0.0)
            print(
                f"  {tag}: TrivDrop(MoE_ent={m_e:+.2f}, MoE_last={m_l:+.2f}, Sh_ent={s_e:+.2f}, DN_last={d_l:+.2f}, FA_last={f_l:+.2f}) "
                f"| EvDrop(MoE_ev={ev_m:+.2f}, DN_last={ev_d:+.2f}, FA_last={ev_f:+.2f})",
                flush=True,
            )

    # Quick PLE=ON vs PLE=OFF sanity ruler on 4 historical year facts (real Blackwell only)
    ple_ruler: Dict[str, Any] = {}
    if not smoke and hasattr(engine, "ple_context") and getattr(engine, "ple_absorber", None) is not None:
        yr_seqs = [tok.encode(format_neutral_user(p), add_special_tokens=False) for p, _, _ in _PLE_YEAR_PAIRS]
        yr_a = [tok.encode(a, add_special_tokens=False) for _, a, _ in _PLE_YEAR_PAIRS]
        yr_b = [tok.encode(b, add_special_tokens=False) for _, _, b in _PLE_YEAR_PAIRS]
        for label, flag in (("PLE_OFF", False), ("PLE_ON", True)):
            with engine.ple_context(flag):
                ple_ruler[label] = score_first_and_full_logp(engine, yr_seqs, yr_a, yr_b, hooks=None, exact_m1=True)
        print(
            f"  PLE Year Sanity Ruler: OFF margin={ple_ruler['PLE_OFF']['mean_margin']:+.2f} (acc={ple_ruler['PLE_OFF']['acc_a_gt_b']:.2f}) "
            f"vs ON margin={ple_ruler['PLE_ON']['mean_margin']:+.2f} (acc={ple_ruler['PLE_ON']['acc_a_gt_b']:.2f})",
            flush=True,
        )
    part3_s = round(time.time() - t3, 2)

    out_obj: Dict[str, Any] = {
        "phase": PHASE_TAG,
        "smoke": bool(smoke),
        "elapsed_s": round(time.time() - t_all, 2),
        "timings_s": {"part1_deconfound": part1_s, "part2_40L_map": part2_s, "part3_span_patch": part3_s},
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        "split_nl_max_err": max_split_err,
        "self_patch_max_err": self_patch_err,
        "dn_static_summary": dn_info["summary"],
        "part1_late_deconfound": part1_results,
        "part1_live_uncoached": part1_live,
        "part1_socratic_v17": part1_socratic,
        "part2_40L_chunk_map": part2_chunks,
        "part2_40L_layer_ranks": part2_layer_ranks,
        "part3_quartet_baselines": {
            "n_quartets": len(quartets),
            "cb_real": base_cb_real,
            "cb_fict": base_cb_fict,
            "ob_ev": base_ob_ev,
            "ob_prior_vs_ev": base_ob_prior,
            "ob_fict_prior_vs_ev": base_ob_fict_prior,
        },
        "part3_span_patch_map": patch_map,
        "ple_year_sanity_ruler": ple_ruler,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (f"_smoke_{PHASE_TAG}.json" if smoke else f"{PHASE_TAG}.json")
    atomic_json_save(out_path, out_obj)
    print(f"[{PHASE_TAG}] Saved -> {out_path} ({out_obj['elapsed_s']:.1f}s total)", flush=True)
    return out_obj


class _null_ctx:
    def __enter__(self) -> None:
        return None
    def __exit__(self, *args: Any) -> None:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default=str(SCRIPT_DIR / "out"))
    args = ap.parse_args()

    enforce_exact_det(0)
    if args.smoke:
        toy = ToyHCModel(vocab_size=256, d_model=32, hc=4)
        # Attach minimal byte-level tokenizer compatible with format_neutral_user & build_aligned_quartets
        class _ByteTok:
            pad_token_id = 0
            eos_token_id = 1
            def encode(self, s: str, add_special_tokens: bool = False) -> List[int]:
                return [max(2, min(255, b)) for b in s.encode("utf-8")]
            def decode(self, ids: Sequence[int]) -> str:
                return bytes(int(i) & 0xFF for i in ids).decode("utf-8", errors="replace")
        toy.tokenizer = _ByteTok()
        out = run_pipeline(toy, runner=None, out_dir=Path(args.out_dir), smoke=True)
        # Determinism re-check
        enforce_exact_det(0)
        ids = torch.randint(2, 200, (2, 16), dtype=torch.long)
        am = torch.ones_like(ids)
        hk = LayerComponentScaleHooks("smoke_hk", toy, moe_scales={2: 0.0, 3: 0.2}, sh_scales={1: 0.0})
        y1 = toy.forward_batch(ids, am, hooks=hk, exact_m1=True)["h_fin"]
        y2 = toy.forward_batch(ids, am, hooks=hk, exact_m1=True)["h_fin"]
        det_err = float((y1 - y2).abs().max().item())
        assert det_err == 0.0, f"det_err={det_err}"
        print(f"[SMOKE PASS] det_err={det_err:.1e}, split_err={out['split_nl_max_err']:.1e}, self_patch={out['self_patch_max_err']:.1e}", flush=True)
        return

    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=Path(args.out_dir))
    runner.load_eval_suites()
    run_pipeline(engine, runner=runner, out_dir=Path(args.out_dir), smoke=False)


if __name__ == "__main__":
    main()
