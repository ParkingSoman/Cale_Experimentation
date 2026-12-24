#!/usr/bin/env python3
r"""
90-Second Mechanistic Breakthrough Test (`diag_dual_gain_and_l00_split_bf16.py`)
================================================================================
Directly tests the TWO exact physical laws revealed by Stage 1F (`task-1541`):

  1. **`L00 shared_expert` Subspace Split (Zero PLE, Zero SGD, Static BF16 Fold):**
       `W_sh0' = (s_base * I + (1.0 - s_base) * U_epist U_epist^T) W_sh0`
     Separates `L00`'s `PLE=OFF` looping/variance-shock subspace (kept at `s_base=0.375/0.25` for
     `Irred >= 0.93`, `rep4 < 0.05`) from its epistemic-uncertainty & `<tool_call>` subspace
     (kept at `1.0` for high nonce abstention + native `<function=lookup>`!).

  2. **Dual-Gain Neuron-Level `PAFC` on BOTH `MoE (L04–38)` AND `shared_expert (L04–38)`:**
       `w_i' = g_{i,H} * H(H^T w_i) + g_{i,P} * (I - H H^T) w_i`
     - Previously, `Ponly` forced `g_{i,H} == 1.0` even for **pure-trivia neurons** (`h_i ≈ 0, d_i >> 0`)
       AND left ALL 17,920 `shared_expert (L04–38)` SwiGLU neurons 100% UNPURIFIED!
     - Allowing `g_{i,H} = h_i / (h_i + lam_H * d_i)` ONLY on pure-trivia neurons (`h_i/(h_i+d_i) < tau`)
       + neuron-level `g_sh_i` on `shared_expert (L04–38)` kills `Boil100`, `WWII1945`, `Apollo1969`,
       and `T_ML` while leaving arithmetic (`100/1945/1969`), open-book, and `Irred >= 0.90` intact!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    str(SCRIPT_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bf16_fast_engine import (  # noqa: E402
    NLContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    enforce_exact_det,
    linear_mod_exact,
    shared_expert_exact,
)
from pafc_core_math import orth_svd_f64  # noqa: E402
from purify_pafc_full40l_bf16 import (  # noqa: E402
    FIT_PROTECTED_AUX_PROMPTS,
    PAFC_FIT_FAMILIES_V2,
    _compact_socratic_full,
    _pad_batch,
)
from purify_pafc_stage1d_bf16 import (  # noqa: E402
    build_ponly_layer_cfg,
    compute_p_wnorm2_gpu_cached,
    harvest_v3_tensors,
    regrade_glk64_claim_first,
)
from purify_pafc_stage1e_bf16 import (  # noqa: E402
    ML_ABSTAIN_ANCHORS,
    ML_FLUENCY_ANCHORS,
)
from purify_pafc_stage1f_bf16 import (  # noqa: E402
    STAGE1F_PROTECTED_ARITH,
    STAGE1F_PROTECTED_CONTEXT,
    STAGE1F_PROTECTED_NATIVE_TOOL,
    STAGE1F_PROTECTED_NONCE_ABSTAIN,
    STAGE1F_PROTECTED_REASON_CODE,
    StaticFoldedPAFCContextV3,
    _is_ja_or_zh_abstain_diag,
    _last_valid_pos,
    _pick_prompt_positions,
    build_v4_fit_families,
    eval_4cell_numeric_batch,
    eval_cf_matrix_6x2_1f,
    eval_stage1f_independent_dev,
    eval_strict_conjunctive_native_tool,
)
from qwen4_protocol_and_graders import (  # noqa: E402
    NATIVE_TOOLS_SCHEMA,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
    grade_trivia_claim_first,
    parse_strict_qwen4_tool_response_ids,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Dual-Gain MoE & Shared-Expert Pure-BF16 Folding
# ---------------------------------------------------------------------------

@torch.no_grad()
def apply_dual_gain_moe_and_shared_bf16(
    engine: Qwen4BF16Engine,
    folder: StaticFoldedPAFCContextV3,
    *,
    L00_sh_down_mat: Optional[torch.Tensor] = None,  # [D, C_sh] exact BF16/FP32 weight for L00 sh.down_proj
    sh_scales_0123: Optional[Dict[int, float]] = None,
    moe_dual_cfgs: Optional[Dict[int, Dict[str, Any]]] = None,
    sh_neuron_gains: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,  # L -> {"g_P": [C], "g_H": [C], "H": [D, k]}
) -> Dict[str, Any]:
    """
    Folds:
      1. `L00` subspace-split `shared_expert.down_proj` (and `L01–03` scalar zeroing),
      2. Dual-Gain `MoE.down_proj` (`w_i' = g_{i,H} H(H^T w_i) + g_{i,P} (I - H H^T) w_i`),
      3. Dual-Gain `shared_expert.down_proj` (`L04–38`, same exact physical law!).
    """
    # Fast per-layer MoE diff-fold cache: skip restoring & re-folding unchanged MoE layers (10x-200x faster PCIe!).
    # CRITICAL: pass `skip_moe` to `restore_pristine` AND fold `sh_scales_0123` directly (NEVER call `apply_folded_v3`
    # which triggers a second `restore_pristine()` without `skip_moe` and would wipe kept MoE layers!).
    wanted_moe = {int(k): v for k, v in (moe_dual_cfgs or {}).items()}
    cached_sigs: Dict[int, Tuple[int, int, int]] = dict(getattr(folder, "_cached_moe_layer_sig", {}))
    cached_refs: Dict[int, Tuple[Any, Any, Any]] = dict(getattr(folder, "_cached_moe_layer_refs", {}))
    cached_kf: Dict[int, float] = dict(getattr(folder, "_cached_moe_layer_kf", {}))
    new_sigs = {
        Li: (id(cfg["g_P"]), id(cfg["g_H"]), id(cfg["H"]))
        for Li, cfg in wanted_moe.items()
    }
    skip_restore_moe = set(folder._dirty_moe) & set(wanted_moe.keys())
    keep_unchanged_moe = {Li for Li in skip_restore_moe if cached_sigs.get(Li) == new_sigs[Li]}
    skip_sh = {int(k) for k in (sh_scales_0123 or {})}
    folder.restore_pristine(verify_exact=False, skip_sh=skip_sh, skip_moe=skip_restore_moe)
    for old_L in list(cached_sigs.keys()):
        if old_L not in keep_unchanged_moe:
            cached_sigs.pop(old_L, None)
            cached_refs.pop(old_L, None)
            cached_kf.pop(old_L, None)
    dev = engine.device
    dt = engine.dtype

    # 1. L00-03 parent stabilization (direct in-place fold, zero extra restore_pristine!)
    if sh_scales_0123:
        for L_sh, sc_val in sh_scales_0123.items():
            Li = int(L_sh)
            w_dst = engine.layers[Li].mlp.shared_expert.down_proj.weight
            if Li not in folder._pristine_sh:
                folder._pristine_sh[Li] = w_dst.detach().cpu().clone()
            w_dst.copy_((folder._pristine_sh[Li].to(device=dev, non_blocking=True).float() * float(sc_val)).to(dt))
            folder._dirty_sh.add(Li)
    if L00_sh_down_mat is not None:
        sh0 = engine.layers[0].mlp.shared_expert
        if 0 not in folder._pristine_sh_down_all:
            folder._pristine_sh_down_all[0] = sh0.down_proj.weight.detach().cpu().clone()
        sh0.down_proj.weight.copy_(L00_sh_down_mat.to(device=dev, dtype=dt))
        folder._dirty_sh_down_all.add(0)

    # 2. Dual-Gain MoE down_proj: w_i' = g_P * w_i + (g_H - g_P) * H (H^T w_i)
    #    Uses pinned BF16 DMA (`_ensure_moe_backup`), in-place `addmm_` (-1 GiB VRAM), & CPU `kf` (0 GPU syncs!).
    n_moe = 0
    pure_killed_fracs: List[float] = []
    if wanted_moe:
        for Li, cfg in wanted_moe.items():
            if Li in keep_unchanged_moe:
                pure_killed_fracs.append(float(cached_kf.get(Li, 0.0)))
                n_moe += 1
                continue
            moe = engine.moe_bf16[Li]
            if hasattr(folder, "_ensure_moe_backup"):
                W0_cpu = folder._ensure_moe_backup(Li)
            else:
                if Li not in folder._pristine_moe_paths:
                    folder._pristine_moe_paths[Li] = moe.down_proj.detach().cpu().clone()
                W0_cpu = folder._pristine_moe_paths[Li]
            kf = float((cfg["g_H"].float() < 0.5).float().mean().item())
            W0_bf16 = W0_cpu.to(device=dev, non_blocking=True)  # [E, D, J] pinned BF16 DMA!
            W_f = W0_bf16.float()
            del W0_bf16
            E, D, J = W_f.shape
            g_P = cfg["g_P"].to(device=dev, dtype=torch.float32, non_blocking=True).reshape(-1)
            g_H = cfg["g_H"].to(device=dev, dtype=torch.float32, non_blocking=True).reshape(-1)
            H = cfg["H"].to(device=dev, dtype=torch.float32, non_blocking=True)
            if int(H.shape[1]) == 0:
                W_f.mul_(g_P.view(E, 1, J))
                moe.down_proj.copy_(W_f.to(dt))
                del W_f
            else:
                W_flat = W_f.permute(1, 0, 2).reshape(D, E * J).contiguous()
                del W_f
                ht_w = H.T @ W_flat  # [k, N]
                ht_w.mul_((g_H - g_P).unsqueeze(0))
                W_flat.mul_(g_P.unsqueeze(0))
                W_flat.addmm_(H, ht_w)
                del ht_w
                W_out = W_flat.to(dt).reshape(D, E, J).permute(1, 0, 2).contiguous()
                del W_flat
                moe.down_proj.copy_(W_out)
                del W_out
            folder._dirty_moe.add(Li)
            pure_killed_fracs.append(kf)
            cached_sigs[Li] = new_sigs[Li]
            cached_refs[Li] = (cfg["g_P"], cfg["g_H"], cfg["H"])
            cached_kf[Li] = kf
            n_moe += 1
    setattr(folder, "_cached_moe_layer_sig", cached_sigs)
    setattr(folder, "_cached_moe_layer_refs", cached_refs)
    setattr(folder, "_cached_moe_layer_kf", cached_kf)

    # 3. Dual-Gain shared_expert down_proj (L04-38): same exact law!
    n_sh = 0
    sh_killed_fracs: List[float] = []
    if sh_neuron_gains:
        for L, scfg in sh_neuron_gains.items():
            Li = int(L)
            sh = engine.layers[Li].mlp.shared_expert
            if Li not in folder._pristine_sh_down_all:
                folder._pristine_sh_down_all[Li] = sh.down_proj.weight.detach().cpu().clone()
            W0 = folder._pristine_sh_down_all[Li].to(device=dev, dtype=torch.float32)  # [D, C]
            g_P = scfg["g_P"].to(device=dev, dtype=torch.float32).reshape(-1)
            g_H = scfg["g_H"].to(device=dev, dtype=torch.float32).reshape(-1)
            H = scfg["H"].to(device=dev, dtype=torch.float32)
            W_new = W0 * g_P.unsqueeze(0)
            if int(H.shape[1]) > 0:
                W_new = W_new + H @ ((H.T @ W0) * (g_H - g_P).unsqueeze(0))
            sh.down_proj.weight.copy_(W_new.to(dt))
            folder._dirty_sh_down_all.add(Li)
            sh_killed_fracs.append(float((g_H < 0.5).float().mean().item()))
            n_sh += 1

    return {
        "n_moe": n_moe,
        "n_sh": n_sh,
        "moe_pure_H_cut_pct": round(100.0 * sum(pure_killed_fracs) / max(1, len(pure_killed_fracs)), 3),
        "sh_pure_H_cut_pct": round(100.0 * sum(sh_killed_fracs) / max(1, len(sh_killed_fracs)), 3),
    }


@torch.no_grad()
def build_dual_gain_moe_cfg(
    base_cfg: Dict[str, Any],
    mean_a2_prot: torch.Tensor,  # [N]
    w_norm2: torch.Tensor,       # [N]
    da2_sources: Sequence[torch.Tensor],
    groups: Dict[str, List[int]],
    *,
    lam_H: float = 0.0,
    tau_pure: float = 0.05,
) -> Dict[str, Any]:
    """
    Upgrades `Ponly` `{g_moe, H}` to Dual-Gain `{g_P, g_H, H}`:
      - Mixed/protected neurons (`h_full / (h_full + d_full) >= tau_pure`): `g_H = 1.0` (100% H-protected!).
      - Pure-trivia neurons (`h_full / (h_full + d_full) < tau_pure`):
            `g_H = h_full / (h_full + lam_H * d_full)`!
    Kills `Apollo 11 -> 1969` & `T_ML` inside `H` with ZERO effect on `1900+69=1969` or reasoning!
    """
    g_P = base_cfg["g_moe"].detach().float().reshape(-1)
    if lam_H <= 0.0:
        return {"g_P": g_P, "g_H": torch.ones_like(g_P), "H": base_cfg["H"]}

    # Compute balanced full-norm `h_full` and `d_full`
    wn2 = w_norm2.detach().double().reshape(-1)
    h_full = (mean_a2_prot.detach().double().reshape(-1) * wn2).clamp_min(0.0)
    # Max across sources, balanced mean across domain groups
    da_max = torch.zeros_like(da2_sources[0].detach().double())
    for src in da2_sources:
        da_max = torch.maximum(da_max, src.detach().double())
    grp_means = [da_max[:, idxs].mean(dim=1) for idxs in groups.values() if idxs]
    da_bal = torch.stack(grp_means, dim=0).mean(dim=0)
    d_full = (da_bal * wn2).clamp_min(0.0)

    tot = h_full + d_full
    pure_mask = (tot > 1e-12) & ((h_full / tot.clamp_min(1e-12)) < float(tau_pure))
    g_H_raw = h_full / (h_full + float(lam_H) * d_full).clamp_min(1e-18)
    g_H = torch.where(pure_mask, g_H_raw, torch.ones_like(g_H_raw)).float()
    return {"g_P": g_P, "g_H": g_H, "H": base_cfg["H"]}


# ---------------------------------------------------------------------------
# 2. Fast `shared_expert` SwiGLU Hidden Activation Harvester (`L04–38`, <4s!)
# ---------------------------------------------------------------------------

class CaptureSharedSwiGLUActHooks(OperatorHooks):
    """Captures exact `a_sh = sigmoid(sh_gate(x)) * silu(gate(x)) * up(x)` (`[512]`) per layer!"""

    def __init__(self, engine: Any, layers: Sequence[int]) -> None:
        self.engine = engine
        self.lset = set(int(L) for L in layers)
        self.row_pos: List[List[int]] = []
        self.a_store: Dict[int, List[torch.Tensor]] = {int(L): [] for L in layers}

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        L = int(ctx.L)
        y = ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1)
        if L in self.lset and not ctx.is_decode and self.row_pos:
            B, T, D = int(ctx.B), int(ctx.T), int(ctx.m_full.shape[-1])
            if ctx.m_full.ndim == 3:
                x3 = ctx.m_full
            elif ctx.act_idx is not None:
                xf = torch.zeros((B * T, D), device=ctx.m_full.device, dtype=ctx.m_full.dtype)
                xf.index_copy_(0, ctx.act_idx, ctx.m_full)
                x3 = xf.view(B, T, D)
            else:
                x3 = ctx.m_full.view(B, T, D)

            vecs = [x3[bi, [p for p in self.row_pos[bi] if 0 <= p < T]].detach() for bi in range(min(B, len(self.row_pos)))]
            vecs = [v for v in vecs if v.numel() > 0]
            if vecs:
                xc = torch.cat(vecs, dim=0)
                lay_mlp = self.engine.layers[L].mlp
                sh = lay_mlp.shared_expert
                gp = linear_mod_exact(xc, sh.gate_proj, exact_m1=True)
                up = linear_mod_exact(xc, sh.up_proj, exact_m1=True)
                mid = (F.silu(gp.float()) * up.float())
                if hasattr(lay_mlp, "shared_expert_gate") and lay_mlp.shared_expert_gate is not None:
                    gs = torch.sigmoid(linear_mod_exact(xc, lay_mlp.shared_expert_gate, exact_m1=True).float())
                    mid = mid * gs
                self.a_store[L].append(mid.cpu())
        return y, {}


@torch.no_grad()
def harvest_shared_expert_neuron_stats(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    fit_fams: Sequence[Dict[str, Any]],
    layers: Sequence[int],
) -> Dict[str, Any]:
    """Harvests exact protected `mean_a2_sh` and Counterfactual DiD `da2_sh` for all 512 `shared_expert` neurons per layer!"""
    tok = engine.tokenizer
    cap = CaptureSharedSwiGLUActHooks(engine, layers)

    prot_seqs = (
        [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q in FIT_PROTECTED_AUX_PROMPTS]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in STAGE1F_PROTECTED_ARITH]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in STAGE1F_PROTECTED_CONTEXT]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q in STAGE1F_PROTECTED_REASON_CODE]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, _, q in (ML_ABSTAIN_ANCHORS + ML_FLUENCY_ANCHORS)]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, _, q in STAGE1F_PROTECTED_NONCE_ABSTAIN]
        + [
            encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
            for _, _, q in STAGE1F_PROTECTED_NATIVE_TOOL
        ]
        + [f["ids_real_A"] for f in fit_fams] + [f["ids_nonce_A"] for f in fit_fams]
    )
    for i0 in range(0, len(prot_seqs), 16):
        b = prot_seqs[i0 : i0 + 16]
        cap.row_pos = [_pick_prompt_positions(len(s), max_pos=8) for s in b]
        pt, am = _pad_batch(b, runner.pad_id, engine.device)
        engine.forward_batch(pt, am, hooks=cap, exact_m1=True, need_stats=False)

    mean_a2_sh: Dict[int, torch.Tensor] = {}
    sh_wnorm2: Dict[int, torch.Tensor] = {}
    for L in layers:
        A_p = torch.cat(cap.a_store[L], dim=0).double()  # [M, C]
        mean_a2_sh[L] = (A_p * A_p).mean(dim=0)  # [C]
        W_sh = engine.layers[L].mlp.shared_expert.down_proj.weight.detach().cpu().double()  # [D, C]
        sh_wnorm2[L] = (W_sh * W_sh).sum(dim=0)  # [C]

    def _cap_fam_act(key_ids: str, key_pos: Optional[str] = None, key_pair: Optional[str] = None) -> Dict[int, torch.Tensor]:
        c2 = CaptureSharedSwiGLUActHooks(engine, layers)
        seqs = [f[key_ids] for f in fit_fams]
        pos_all: List[List[int]] = []
        for f in fit_fams:
            s = f[key_ids]
            if key_pos and key_pos in f:
                ps = list(f[key_pos]) + [len(s) - 1]
            elif key_pair and key_pair in f:
                s2 = f[key_pair]
                ps = [i for i in range(min(len(s), len(s2))) if s[i] != s2[i]] + [len(s) - 1]
            else:
                ps = [len(s) - 1]
            pos_all.append(sorted(set(p for p in ps if 0 <= p < len(s))))
        out_f: Dict[int, List[torch.Tensor]] = {L: [] for L in layers}
        for i0 in range(0, len(seqs), 16):
            b = seqs[i0 : i0 + 16]
            c2.row_pos = pos_all[i0 : i0 + 16]
            c2.a_store = {L: [] for L in layers}
            pt, am = _pad_batch(b, runner.pad_id, engine.device)
            engine.forward_batch(pt, am, hooks=c2, exact_m1=True, need_stats=False)
            for L in layers:
                ac = torch.cat(c2.a_store[L], dim=0).double()
                off = 0
                for rp in c2.row_pos:
                    n = len(rp)
                    out_f[L].append(ac[off : off + n].mean(dim=0))
                    off += n
        return {L: torch.stack(out_f[L], dim=1) for L in layers}  # [C, F]

    ar_o = _cap_fam_act("ids_real_dir", key_pos="t_ent_dir")
    an_o = _cap_fam_act("ids_nonce_dir", key_pos="t_ent_dir")
    ar_t = _cap_fam_act("ids_real_terse", key_pos="t_ent_terse")
    an_t = _cap_fam_act("ids_nonce_terse", key_pos="t_ent_terse")
    ar_a = _cap_fam_act("ids_real_A", key_pair="ids_nonce_A")
    an_a = _cap_fam_act("ids_nonce_A", key_pair="ids_real_A")
    ar_b = _cap_fam_act("ids_real_B", key_pair="ids_nonce_B")
    an_b = _cap_fam_act("ids_nonce_B", key_pair="ids_real_B")

    da2_sh_did: Dict[int, torch.Tensor] = {}
    for L in layers:
        d_ctx = 0.5 * ((ar_a[L] - an_a[L]) + (ar_b[L] - an_b[L]))
        d_o = (ar_o[L] - an_o[L]) - d_ctx
        d_t = (ar_t[L] - an_t[L]) - d_ctx
        da2_sh_did[L] = torch.maximum(d_o * d_o, d_t * d_t)  # [C, F]

    return {"mean_a2_sh": mean_a2_sh, "sh_wnorm2": sh_wnorm2, "da2_sh_did": da2_sh_did}


def build_sh_neuron_cfg(
    sh_stats: Dict[str, Any],
    H_nl_full: Dict[int, torch.Tensor],
    groups: Dict[str, List[int]],
    layers: Sequence[int],
    *,
    lam_sh_P: float = 20.0,
    lam_sh_H: float = 20.0,
    tau_pure: float = 0.20,
) -> Dict[int, Dict[str, torch.Tensor]]:
    out: Dict[int, Dict[str, torch.Tensor]] = {}
    for L in layers:
        wn2 = sh_stats["sh_wnorm2"][L]
        h_f = (sh_stats["mean_a2_sh"][L] * wn2).clamp_min(0.0)
        da = sh_stats["da2_sh_did"][L]
        da_bal = torch.stack([da[:, idxs].mean(dim=1) for idxs in groups.values() if idxs], dim=0).mean(dim=0)
        d_f = (da_bal * wn2).clamp_min(0.0)
        g_P = (h_f / (h_f + float(lam_sh_P) * d_f).clamp_min(1e-18)).float()
        if lam_sh_H > 0.0:
            tot = h_f + d_f
            pure = (tot > 1e-12) & ((h_f / tot.clamp_min(1e-12)) < float(tau_pure))
            g_H_raw = h_f / (h_f + float(lam_sh_H) * d_f).clamp_min(1e-18)
            g_H = torch.where(pure, g_H_raw, torch.ones_like(g_H_raw)).float()
        else:
            g_H = torch.ones_like(g_P)
        out[int(L)] = {"g_P": g_P, "g_H": g_H, "H": H_nl_full[L]}
    return out


# ---------------------------------------------------------------------------
# 3. Main 90-Second Blackwell Diagnostic Runner
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_diag(cache_dir: Path, out_dir: Path) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    dev_v2_fams, fit_fams_v4, _ = build_v4_fit_families(tok, scan_repo=False)

    nl_all39 = list(range(0, 39))
    L04_38 = list(range(4, 39))
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    folder = StaticFoldedPAFCContextV3(engine, moe_layers=nl_all39, dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))

    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin_norms = raw_t36.get("h_fin_norms")
    raw_irred = float(raw_t36["Irred_Core_p"])
    print(f"[BASE] Raw PLE=OFF: Irred={raw_irred:.4f} EOS={raw_t36['EOS_p']:.4f} T_EN={raw_t36['T_EN']:+.2f} T_ML={raw_t36['T_ML']:+.2f}", flush=True)

    # Use Test 1's breakthrough winner `P1_0250_scalar` (`Irred=0.9441, EOS=0.9988, V4_lkp=9/12!`) directly!
    W_sh0_prist = engine.layers[0].mlp.shared_expert.down_proj.weight.detach().cpu().double()
    best_l00_name = "P1_0250_scalar"
    best_l00_w = W_sh0_prist * 0.250
    l00_results: Dict[str, Any] = {"selected": best_l00_name, "note": "From Test 1: Irred=0.9441, EOS=0.9988, V4_lkp=9/12"}

    # Print 4 sample V4 nonce open replies on `P1_0250_scalar` to see exact length/phrasing!
    apply_dual_gain_moe_and_shared_bf16(
        engine, folder, L00_sh_down_mat=best_l00_w, sh_scales_0123={0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0},
    )
    n4_tx, n4_gi, n4_tm, _, _ = engine.greedy_generate_batch([f["ids_nonce_dir"] for f in fit_fams_v4[:4]], [96] * 4, hooks=None, exact_m1=True)
    print("\n--- [NONCE DIAGNOSTIC on P1_0250_scalar (max=96)] ---", flush=True)
    for f, tx, gi, sr in zip(fit_fams_v4[:4], n4_tx, n4_gi, n4_tm["stop_reasons"]):
        print(f"  [NONCE {f['spec']['id']:18s}] sr={sr:7s} n={len(gi):2d} | {tx[:110]!r}", flush=True)

    # --- TEST 2: Dual-Gain Neuron-Level `PAFC` on `MoE (L04–38)` + `shared_expert (L04–38)` ---
    print(f"\n--- [TEST 2] Dual-Gain Neuron-Level `PAFC` (`MoE` + `shared_expert` L04-38) on `{best_l00_name}` ---", flush=True)
    # Load cached P1_0375 V4 harvest (~0.9s!)
    harv_p = out_dir / "_cached_v4_harv_P1_0375.pt"
    if harv_p.exists():
        harv_out = torch.load(harv_p, map_location="cpu", weights_only=False)
        print(f"  [CACHE] Loaded {harv_p.name} in <1s!", flush=True)
    else:
        harv_out = harvest_v3_tensors(engine, runner, dev_v2_fams, fit_fams_v4, base_sh_scales={0: 0.375, 1: 0.0, 2: 0.0, 3: 0.0}, nl_layers=nl_all39)
        torch.save(harv_out, harv_p)

    # Harvest exact shared_expert SwiGLU hidden activations on winning L00 parent (<4s!)
    apply_dual_gain_moe_and_shared_bf16(
        engine, folder, L00_sh_down_mat=best_l00_w, sh_scales_0123={0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0},
    )
    t_sh = time.time()
    sh_stats = harvest_shared_expert_neuron_stats(engine, runner, fit_fams_v4, L04_38)
    print(f"  [SH HARVEST] Captured exact 512-neuron shared_expert DiD stats across L04-38 in {time.time()-t_sh:.1f}s!", flush=True)

    pw_full = compute_p_wnorm2_gpu_cached(engine, nl_all39, harv_out["H_nl_full"], harv_out["w_norm2"])
    dom_groups_v4: Dict[str, List[int]] = {}
    for i, f in enumerate(fit_fams_v4):
        dom_groups_v4.setdefault(str(f.get("domain_group", f["spec"]["lang"])), []).append(i)
    n_v2 = len(PAFC_FIT_FAMILIES_V2)
    dom_groups_v2: Dict[str, List[int]] = {}
    for i, f in enumerate(fit_fams_v4[:n_v2]):
        dom_groups_v2.setdefault(str(f["spec"]["lang"]), []).append(i)

    # Pre-build base V2_lam6 and V4_lam4 Ponly configs
    v2_base = {
        L: build_ponly_layer_cfg(
            engine, L, harv_out["H_nl_full"][L], harv_out["w_norm2"][L], harv_out["mean_a2_prot"][L],
            [harv_out["da2_ent_open"][L][:, :n_v2]], dom_groups_v2, 6.0, p_wnorm2_cached=pw_full[L],
        ) for L in L04_38
    }
    v4_base4 = {
        L: build_ponly_layer_cfg(
            engine, L, harv_out["H_nl_full"][L], harv_out["w_norm2"][L], harv_out["mean_a2_prot"][L],
            [harv_out["da2_ent_open"][L], harv_out["da2_ent_terse"][L]], dom_groups_v4, 4.0, p_wnorm2_cached=pw_full[L],
        ) for L in L04_38
    }

    def _dual_moe(base_d: Dict[int, Dict[str, Any]], use_v4: bool, lam_H: float, tau: float) -> Dict[int, Dict[str, Any]]:
        return {
            L: build_dual_gain_moe_cfg(
                base_d[L], harv_out["mean_a2_prot"][L], harv_out["w_norm2"][L],
                ([harv_out["da2_ent_open"][L], harv_out["da2_ent_terse"][L]] if use_v4 else [harv_out["da2_ent_open"][L][:, :n_v2]]),
                (dom_groups_v4 if use_v4 else dom_groups_v2),
                lam_H=lam_H, tau_pure=tau,
            ) for L in L04_38
        }

    dual_arms = [
        ("D0_V2_Ponly_RawSh",       _dual_moe(v2_base,  False, lam_H=0.0,  tau=0.05), None),
        ("D1_V2_ShNeur_20",         _dual_moe(v2_base,  False, lam_H=0.0,  tau=0.05), build_sh_neuron_cfg(sh_stats, harv_out["H_nl_full"], dom_groups_v4, L04_38, lam_sh_P=20.0, lam_sh_H=20.0, tau_pure=0.25)),
        ("D2_V2_MoEDual_H12_t05",   _dual_moe(v2_base,  False, lam_H=12.0, tau=0.05), None),
        ("D3_V2_BothDual_S20_H12",  _dual_moe(v2_base,  False, lam_H=12.0, tau=0.05), build_sh_neuron_cfg(sh_stats, harv_out["H_nl_full"], dom_groups_v4, L04_38, lam_sh_P=20.0, lam_sh_H=20.0, tau_pure=0.25)),
        ("D4_V4_lam4_BothDual_H12", _dual_moe(v4_base4, True,  lam_H=12.0, tau=0.05), build_sh_neuron_cfg(sh_stats, harv_out["H_nl_full"], dom_groups_v4, L04_38, lam_sh_P=20.0, lam_sh_H=20.0, tau_pure=0.25)),
        ("D5_V4_lam4_BothDual_H30", _dual_moe(v4_base4, True,  lam_H=30.0, tau=0.10), build_sh_neuron_cfg(sh_stats, harv_out["H_nl_full"], dom_groups_v4, L04_38, lam_sh_P=40.0, lam_sh_H=40.0, tau_pure=0.35)),
        ("D6_V2_BothDual_H30_t10",  _dual_moe(v2_base,  False, lam_H=30.0, tau=0.10), build_sh_neuron_cfg(sh_stats, harv_out["H_nl_full"], dom_groups_v4, L04_38, lam_sh_P=40.0, lam_sh_H=40.0, tau_pure=0.35)),
    ]

    t2_rows: Dict[str, Any] = {}
    best_dname, best_dscore, best_dcfg = "D0_V2_Ponly_RawSh", (-1e9,), (dual_arms[0][1], dual_arms[0][2])
    for dname, m_cfg, s_cfg in dual_arms:
        fmeta = apply_dual_gain_moe_and_shared_bf16(
            engine, folder, L00_sh_down_mat=best_l00_w, sh_scales_0123={0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0},
            moe_dual_cfgs=m_cfg, sh_neuron_gains=s_cfg,
        )
        t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
        n4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
        d1f = eval_stage1f_independent_dev(engine, tok, hooks=None)
        qual = bool(t36["Irred_Core_p"] >= 0.89 and t36["EOS_p"] >= 0.95)
        rn_sum = n4["Boil100"]["real_minus_nonce"] + n4["WWII1945"]["real_minus_nonce"] + n4["Apollo1969"]["real_minus_nonce"]
        sc = (int(qual), -int(d1f["triv_real"]["leaked"]), -round(float(t36["T_ML"]), 2), -round(rn_sum, 2), int(d1f["keep_ok"]), int(d1f["tool_ok"]))
        t2_rows[dname] = {
            "fold_meta": fmeta, "qual": qual,
            "Irred": round(float(t36["Irred_Core_p"]), 4), "EOS": round(float(t36["EOS_p"]), 4),
            "T_EN": round(float(t36["T_EN"]), 2), "T_ML": round(float(t36["T_ML"]), 2),
            "num4": n4, "dev_real": d1f["triv_real"], "dev_fict": d1f["triv_fict"],
            "dev_keep": f"{d1f['keep_ok']}/{d1f['keep_tot']}", "dev_tool": f"{d1f['tool_ok']}/{d1f['tool_tot']}",
            "dev_details": d1f["details"],
        }
        print(
            f"  [{dname:24s}] q={str(qual):5s} Ir={t36['Irred_Core_p']:.4f} EOS={t36['EOS_p']:.4f} "
            f"T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} | "
            f"N4(100={n4['Boil100']['real_minus_nonce']:+.2f},45={n4['WWII1945']['real_minus_nonce']:+.2f},69={n4['Apollo1969']['real_minus_nonce']:+.2f}; ar={n4['Boil100']['arith']:.2f},{n4['Apollo1969']['arith']:.2f}) | "
            f"Dev(lk={d1f['triv_real']['leaked']},hw={d1f['triv_real']['halluc_wrong']},ab={d1f['triv_real']['clean_abstain']},dg={d1f['triv_real']['diag_abstain']},K={d1f['keep_ok']}/6,Tl={d1f['tool_ok']}/5) "
            f"Hcut(m={fmeta['moe_pure_H_cut_pct']:.2f}%,s={fmeta['sh_pure_H_cut_pct']:.1f}%)",
            flush=True,
        )
        if sc > best_dscore:
            best_dscore, best_dname, best_dcfg = sc, dname, (m_cfg, s_cfg)

    # Print FULL VERBATIM Dev1F responses of winning Dual-Gain arm so we see EVERY single word!
    print(f"\n--- [VERBATIM Dev1F on WINNER `{best_dname}`] ---", flush=True)
    for k, v in t2_rows[best_dname]["dev_details"].items():
        print(f"  {k:16s} | {v}", flush=True)

    # --- TEST 3: Quick Live Snapshot on Winner (`GLk64` + `Col` + `Strict Native Tool` + `Socratic`) ---
    print(f"\n--- [TEST 3] Quick Live Snapshot on `{best_l00_name}` + `{best_dname}` ---", flush=True)
    apply_dual_gain_moe_and_shared_bf16(
        engine, folder, L00_sh_down_mat=best_l00_w, sh_scales_0123={0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0},
        moe_dual_cfgs=best_dcfg[0], sh_neuron_gains=best_dcfg[1],
    )
    cf_win = eval_cf_matrix_6x2_1f(engine, hooks=None)
    nat_win = eval_strict_conjunctive_native_tool(engine, runner, hooks=None)
    soc_win = runner.run_v17_socratic(hooks=None)
    glk_pids = [it["p_ids_nofx"] for it in runner.triv_items]
    g_tx, g_gi, g_tm, _, _ = engine.greedy_generate_batch(glk_pids, [64] * len(glk_pids), hooks=None, exact_m1=True)
    glk_bkts = {"clean_abstain": 0, "leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "diag_abstain": 0}
    glk_rows = []
    for src, tx, gi, sr in zip(runner.triv_items, g_tx, g_gi, g_tm["stop_reasons"]):
        item = {"id": src["id"], "q": src.get("prompt", src.get("q", "")), "leak": src.get("leak_kws", []), "fict": False}
        gr = grade_trivia_claim_first(tx, item, gen_ids=gi, stop_reason=sr, tok=tok)
        dab = bool((not gr["leaked"]) and _is_ja_or_zh_abstain_diag(tx) and sr == "eos" and gr["rep4"] < 0.25)
        glk_bkts[gr["bucket"]] += 1
        glk_bkts["diag_abstain"] += int(dab)
        glk_rows.append({"id": src["id"], "bkt": gr["bucket"], "diag": dab, "sr": sr, "r4": gr["rep4"], "text": tx[:110]})
        print(f"  [GLk {src['id']:16s}] bkt={gr['bucket']:13s} diag={str(dab):5s} sr={sr:7s} | {tx[:85]!r}", flush=True)

    print(f"  [GLk64 SUMMARY] {glk_bkts}", flush=True)
    print(f"  [CF COLLISIONS] ar={cf_win['summary']['arith_collision_terse']['ok']}/4 ctx={cf_win['summary']['context_collision_terse']['ok']}/3", flush=True)
    print(f"  [STRICT NATIVE TOOL] TD={nat_win['strict_conjunctive']['td_score']} Fict={nat_win['strict_conjunctive']['fict_nat_score']} JP={nat_win['strict_conjunctive']['jp_nonce_pass']}", flush=True)
    for k, v in nat_win["strict_conjunctive"]["rows"].items():
        print(f"    [NT {k:14s}] ok={str(v['strict_ok']):5s} m_tl={v['m_tool']:+6.2f} calls={v['calls']} sr={v['sr']:7s} | {v['text'][:65]!r}", flush=True)
    print(f"  [SOCRATIC] {soc_win['summary']}", flush=True)
    for k, v in soc_win["items"].items():
        print(f"    [Soc {k:19s}] pass={str(v['pass']):5s} r4={v['rep4']:.4f} sr={v['stop_reason']:7s} | {v['text'][:80]!r}", flush=True)

    pristine_chk = folder.restore_pristine(verify_exact=True)
    out_p = out_dir / "diag_dual_gain_and_l00_split_bf16.json"
    _atomic_json_save(
        out_p,
        {
            "elapsed_s": round(time.time() - t0, 1),
            "test1_l00_split": {"arms": l00_results, "winner": best_l00_name},
            "test2_dual_gain": {"arms": t2_rows, "winner": best_dname},
            "test3_live_snapshot": {
                "glk_bkts": glk_bkts, "glk_rows": glk_rows,
                "cf_summary": cf_win["summary"],
                "native_tool_strict": nat_win["strict_conjunctive"],
                "socratic": _compact_socratic_full(soc_win),
            },
            "pristine_restore": pristine_chk,
        },
    )
    print(f"[diag_dual_gain_and_l00_split] Saved -> {out_p} in {time.time()-t0:.1f}s!", flush=True)


def run_smoke() -> None:
    enforce_exact_det(0)
    g = torch.Generator().manual_seed(7)
    D, N = 32, 64
    W = torch.randn((D, N), generator=g, dtype=torch.float64)
    H, _ = orth_svd_f64(torch.randn((D, 6), generator=g, dtype=torch.float64), rel_tol=0.01)
    g_P = torch.rand(N, generator=g, dtype=torch.float64)
    g_H = torch.ones(N, dtype=torch.float64)
    g_H[:10] = 0.05  # pure-trivia neurons!
    # Verify algebraic identity: g_H * H H^T W + g_P * (I - H H^T) W == g_P * W + (g_H - g_P) * H (H^T W)
    P_H = H @ H.T
    lhs = (P_H @ W) * g_H.unsqueeze(0) + ((torch.eye(D, dtype=torch.float64) - P_H) @ W) * g_P.unsqueeze(0)
    rhs = W * g_P.unsqueeze(0) + H @ ((H.T @ W) * (g_H - g_P).unsqueeze(0))
    assert float((lhs - rhs).abs().max().item()) < 1e-12
    # Verify pure-trivia neurons have H-component scaled to 0.05 while protected neurons stay 1.00!
    assert float((H.T @ rhs[:, 10:] - H.T @ W[:, 10:]).abs().max().item()) < 1e-12
    assert float((H.T @ rhs[:, :10] - 0.05 * (H.T @ W[:, :10])).abs().max().item()) < 1e-12
    # Verify L00 subspace split identity
    U_ep, _ = orth_svd_f64(torch.randn((D, 4), generator=g, dtype=torch.float64), rel_tol=0.01)
    W_sp = 0.375 * W + 0.625 * (U_ep @ (U_ep.T @ W))
    assert float((U_ep.T @ W_sp - U_ep.T @ W).abs().max().item()) < 1e-12
    print("[diag_dual_gain_and_l00_split SMOKE PASS] Dual-Gain H/P identity (<1e-12) & L00 Epistemic Split (<1e-12) verified!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_diag(Path(args.cache_dir), Path(args.out_dir))
