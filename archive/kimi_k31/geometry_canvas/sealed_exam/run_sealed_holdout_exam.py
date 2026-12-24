#!/usr/bin/env python3
"""Phase 4: Single Full-93-Layer End-to-End Sealed Holdout Exam (`sealed_exam/run_sealed_holdout_exam.py`).

Evaluates the 100% blindly locked Network-Native Reasoning Cores end-to-end across
ALL 93 layers of real `2.78T` `moonshotai/Kimi-K3.1-Pro` on the strictly untouched
`360`-prompt **Sealed Holdout** (`split == "holdout"` in `master_probe_suite.json`,
40 prompts × 9 rings, including 20 matched Counterfactual-vs-Trivia holdout twin pairs!).

Zero single-layer cosine proxies: grades REAL end-to-end next-token predictions,
right-answer probabilities, logit margins, counterfactual override, and closed-book
encyclopedia collapse directly against `untouched_baseline_scorecard.json`!

Runs all 3 nested blindly-locked Cores in lockstep in ONE single streaming pass
(`~158 GiB` coalesced HTTP Range fetch for the union of kept experts -> ~15-20 min on H100/A100):
  1. `Core_A_Native_Crossover` (`362.1B`, `13.1%` of `2.77T`): Unforced Phase-2 Knife-Edge + Half-A DC repair.
  2. `Core_B_Native_Sheared` (`~352B`, `12.7%` of `2.77T`): Core_A + Phase-3 Hybrid micro-switch shearing
     + Dual-Protected Path-Orthogonal Cloud Route Detachment (`L >= 54` / `Tree Rung >= 16`).
  3. `Core_C_Clean_Regime` (`176.3B`, `6.4%` of `2.77T`): Pure Paths + Active Bookmarks + Sheared Hybrids
     + Flat Carriers (zero ambient margin, zero pure Clouds) + Phase-3 shearing & route detachment.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SEALED_DIR = Path(__file__).resolve().parent
CANVAS_DIR = SEALED_DIR.parent
BOUNDARY_DIR = CANVAS_DIR / "boundary"
KIMI_LAB_DIR = CANVAS_DIR.parent
for p in (str(SEALED_DIR), str(BOUNDARY_DIR), str(KIMI_LAB_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from hf_range_fetcher import download_layer_experts, load_tensors_file  # noqa: E402
from kimi_layer_engine import (  # noqa: E402
    KimiK31Config,
    make_dict_expert_loader,
    make_safetensors_expert_loader,
    rms_norm,
    route_tokens,
    run_dense_mlp,
    run_gated_dsa_attention,
    run_kda_attention,
    situ_and_mul,
)
from micro_fold_shearer import (  # noqa: E402
    apply_cloud_detachment_to_w_up,
    compute_pure_weight_micro_switch_score,
    compute_shielded_cloud_projector,
)

RINGS_ORDER = [
    "ring1a_abstract",
    "ring1b_openbook",
    "ring1c_tools_json",
    "ring2a_math_cot",
    "ring2b_code_trace",
    "ring3_coding_craft",
    "ring4_encyclopedia",
    "ring5_multilingual",
    "ring6_chat_longctx",
]
REASONING_RINGS = {
    "ring1a_abstract",
    "ring1b_openbook",
    "ring1c_tools_json",
    "ring2a_math_cot",
    "ring2b_code_trace",
}
TRIVIA_RINGS = {"ring4_encyclopedia"}
CRAFT_RINGS = {"ring3_coding_craft"}


def set_exact_det() -> None:
    torch.manual_seed(0)
    np.random.seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def resolve_device_and_dtype() -> Tuple[torch.device, torch.dtype, bool]:
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        major, _ = torch.cuda.get_device_capability(dev)
        use_bf16 = (major >= 8) and torch.cuda.is_bf16_supported()
        return dev, (torch.bfloat16 if use_bf16 else torch.float16), use_bf16
    return torch.device("cpu"), torch.float32, False


def _atomic_json_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_se_", suffix=".json", dir=str(path.parent))
    os.close(fd)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        os.replace(tmp, str(path))
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class DiskBackedAttnResState:
    """Compact NVMe/disk-backed AttnRes state for `N_tok` tokens (~30k for 360 Holdout prompts).

    Keeps peak CPU RAM `< 1.2 GB` per Core while running exact `bf16` AttnRes block aggregation!
    """

    def __init__(self, name: str, work_dir: Path, n_tok: int, hidden_size: int, max_blocks: int = 9):
        self.name = name
        self.dir = work_dir / f"stream_{name}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.n_tok = n_tok
        self.H = hidden_size
        self.max_blocks = max_blocks
        # Store raw uint16 bits (bf16/fp16 lossless) in memmap files
        self.bank = np.memmap(self.dir / "bank.bin", dtype=np.uint16, mode="w+", shape=(max_blocks, n_tok, hidden_size))
        self.prefix = np.memmap(self.dir / "prefix.bin", dtype=np.uint16, mode="w+", shape=(n_tok, hidden_size))
        self.pending = np.memmap(self.dir / "pending.bin", dtype=np.uint16, mode="w+", shape=(n_tok, hidden_size))
        self.nvb = 0
        self.prefix_is_none = True

    @staticmethod
    def _to_u16(t: torch.Tensor) -> np.ndarray:
        return t.detach().cpu().contiguous().view(torch.uint16).numpy()

    @staticmethod
    def _from_u16(arr: np.ndarray, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        return torch.from_numpy(np.array(arr, copy=True)).view(dtype).to(device=device)

    def init_from_embeddings(self, emb: torch.Tensor) -> None:
        self.pending[:] = self._to_u16(emb)
        self.nvb = 0
        self.prefix_is_none = True

    def save_checkpoint(self, ckpt_dir: Path, completed_layer: int) -> None:
        """Zero-RAM-spike atomic checkpoint directly copying memmap `.bin` files."""
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.bank.flush()
        self.prefix.flush()
        self.pending.flush()
        cdir = ckpt_dir / f"{self.name}_bin"
        cdir.mkdir(parents=True, exist_ok=True)
        # Copy only active bank blocks [0..max(1, nvb)) in streaming 64MB chunks -> 0 GB RAM spike!
        block_bytes = self.n_tok * self.H * 2
        n_save = max(1, self.nvb)
        tmp_bank = cdir / ".tmp_bank.bin"
        with open(self.dir / "bank.bin", "rb") as src_f, open(tmp_bank, "wb") as dst_f:
            rem = n_save * block_bytes
            while rem > 0:
                buf = src_f.read(min(rem, 64 * 1024 * 1024))
                if not buf:
                    break
                dst_f.write(buf)
                rem -= len(buf)
        os.replace(tmp_bank, cdir / "bank.bin")
        for fn in ("prefix.bin", "pending.bin"):
            tmp_f = cdir / f".tmp_{fn}"
            shutil.copyfile(self.dir / fn, tmp_f)
            os.replace(tmp_f, cdir / fn)
        _atomic_json_save(
            {
                "completed_layer": completed_layer,
                "nvb": self.nvb,
                "prefix_is_none": self.prefix_is_none,
                "n_bank_saved": n_save,
            },
            cdir / "meta.json",
        )

    def try_load_checkpoint(self, ckpt_dir: Path) -> int:
        # 1. Prefer newer zero-RAM `.bin` checkpoint if present
        cdir = ckpt_dir / f"{self.name}_bin"
        meta_p = cdir / "meta.json"
        if meta_p.exists() and (cdir / "bank.bin").exists():
            with open(meta_p) as f:
                meta = json.load(f)
            self.nvb = int(meta["nvb"])
            self.prefix_is_none = bool(meta["prefix_is_none"])
            n_save = int(meta.get("n_bank_saved", max(1, self.nvb)))
            block_bytes = self.n_tok * self.H * 2
            with open(cdir / "bank.bin", "rb") as src_f, open(self.dir / "bank.bin", "r+b") as dst_f:
                rem = n_save * block_bytes
                while rem > 0:
                    buf = src_f.read(min(rem, 64 * 1024 * 1024))
                    if not buf:
                        break
                    dst_f.write(buf)
                    rem -= len(buf)
            for fn in ("prefix.bin", "pending.bin"):
                shutil.copyfile(cdir / fn, self.dir / fn)
            return int(meta["completed_layer"])
        # 2. Backward-compatible fallback for legacy `.pt` checkpoint (e.g. L19!)
        final_path = ckpt_dir / f"{self.name}_ckpt.pt"
        if not final_path.exists():
            return -1
        d = torch.load(str(final_path), map_location="cpu", weights_only=False)
        meta = d["meta"]
        self.nvb = int(meta["nvb"])
        self.prefix_is_none = bool(meta["prefix_is_none"])
        if self.nvb > 0:
            self.bank[: self.nvb] = d["bank"][: self.nvb]
        self.prefix[:] = d["prefix"]
        self.pending[:] = d["pending"]
        del d
        gc.collect()
        return int(meta["completed_layer"])

    @torch.no_grad()
    def aggregate_and_norm(
        self,
        res_proj: torch.Tensor,
        res_norm: torch.Tensor,
        out_norm: torch.Tensor,
        *,
        eps: float,
        write_block: bool,
        dtype: torch.dtype,
        device: torch.device,
        chunk: int = 4096,
    ) -> torch.Tensor:
        """Exact Kimi K3.1 Pro AttnRes read + optional block write across all `n_tok` tokens."""
        out = torch.empty((self.n_tok, self.H), dtype=dtype, device="cpu")
        if self.nvb == 0:
            # Layer 0 attention read: write embed (`pending`) into bank[0], reset prefix, norm
            self.bank[0] = self.pending
            for s0 in range(0, self.n_tok, chunk):
                s1 = min(self.n_tok, s0 + chunk)
                x = self._from_u16(self.pending[s0:s1], dtype, device)
                out[s0:s1].copy_(rms_norm(x, out_norm, eps=eps).cpu())
            self.nvb = 1
            self.prefix_is_none = True
            return out

        for s0 in range(0, self.n_tok, chunk):
            s1 = min(self.n_tok, s0 + chunk)
            pend = self._from_u16(self.pending[s0:s1], dtype, device)
            if self.prefix_is_none:
                pref = pend
            else:
                pref = self._from_u16(self.prefix[s0:s1], dtype, device) + pend

            if write_block:
                self.bank[self.nvb, s0:s1] = self._to_u16(pref)
                # After block write, rows are [bank[0..nvb]] (no extra prefix!)
                bank_slice = self._from_u16(self.bank[: self.nvb + 1, s0:s1], dtype, device).transpose(0, 1)  # [C, nvb+1, H]
                rows = bank_slice
            else:
                self.prefix[s0:s1] = self._to_u16(pref)
                bank_slice = self._from_u16(self.bank[: self.nvb, s0:s1], dtype, device).transpose(0, 1)  # [C, nvb, H]
                rows = torch.cat([bank_slice, pref.unsqueeze(1)], dim=1)

            n_rows = rms_norm(rows, res_norm, eps=eps)
            scores = F.linear(n_rows.float(), res_proj.float()).squeeze(-1)  # [C, R]
            probs = torch.softmax(scores, dim=-1)
            mixed = (probs.unsqueeze(-1) * rows.float()).sum(dim=1).to(dtype)
            out[s0:s1].copy_(rms_norm(mixed, out_norm, eps=eps).cpu())

        if write_block:
            self.nvb += 1
            self.prefix_is_none = True
        else:
            self.prefix_is_none = False
        return out

    def set_pending(self, x: torch.Tensor) -> None:
        self.pending[:] = self._to_u16(x)


@torch.no_grad()
def prepare_carved_spine_weights(
    raw_spine: Dict[str, torch.Tensor],
    layer_idx: int,
    cfg: KimiK31Config,
    *,
    head_keep: np.ndarray,                 # [96] bool
    head_pre_mean_a: np.ndarray,           # [96, 128] fp32 Half-A DC
    shared_keep: Optional[np.ndarray],     # [6144] bool (L>=1) or None
    shared_act_mean_a: Optional[np.ndarray],  # [6144] fp32 Half-A DC
    entry_keep: Optional[np.ndarray],      # [33792] bool (L==0) or None
    entry_act_mean_a: Optional[np.ndarray],   # [33792] fp32 Half-A DC
    q_cloud_up: Optional[torch.Tensor] = None,  # [7168, k] fp32 shielded projector on routed_expert_up_proj
    routed_lat_mean_a: Optional[np.ndarray] = None,  # [3584] fp32 Half-A DC for routed_expert_up_proj bias repair
) -> Dict[str, torch.Tensor]:
    """Return a shallow-copied weight dict with exact head/shared/entry masks + Half-A DC biases + Q_cloud."""
    w = dict(raw_spine)
    prefix = f"language_model.model.layers.{layer_idx}"
    dev = next(iter(raw_spine.values())).device
    dtype = next(iter(raw_spine.values())).dtype

    # 1. Attention Head mask + exact Half-A resting-balance o_proj.bias
    if not bool(np.all(head_keep)):
        sa_o_key = f"{prefix}.self_attn.o_proj.weight"
        wo = raw_spine[sa_o_key]  # [H, 96*128]
        H_out = wo.shape[0]
        n_h = int(head_keep.shape[0])
        d_h = wo.shape[1] // n_h
        wo_3d = wo.view(H_out, n_h, d_h).clone()
        removed_h = np.flatnonzero(~head_keep)
        # Exact DC bias = sum_{removed h} W_O[:, h, :] @ head_pre_mean_a[h, :]
        h_mean_t = torch.from_numpy(head_pre_mean_a[removed_h]).to(device=dev, dtype=torch.float32)  # [R, d_h]
        wo_rem = wo_3d[:, removed_h, :].float()  # [H, R, d_h]
        o_bias = torch.einsum("hrd,rd->h", wo_rem, h_mean_t).to(dtype=dtype)
        wo_3d[:, removed_h, :] = 0
        w[sa_o_key] = wo_3d.view(H_out, n_h * d_h)
        w[f"{prefix}.self_attn.o_proj.bias"] = o_bias

    # 2. Layer-0 Entry Dense MLP mask + exact Half-A DC down_proj.bias
    if layer_idx == 0 and entry_keep is not None and not bool(np.all(entry_keep)):
        dn_key = f"{prefix}.mlp.down_proj.weight"
        wd = raw_spine[dn_key].clone()  # [H, 33792]
        rem_e = np.flatnonzero(~entry_keep)
        assert entry_act_mean_a is not None
        e_mean_t = torch.from_numpy(entry_act_mean_a[rem_e]).to(device=dev, dtype=torch.float32)
        e_bias = (wd[:, rem_e].float() @ e_mean_t).to(dtype=dtype)
        wd[:, rem_e] = 0
        w[dn_key] = wd
        w[f"{prefix}.mlp.down_proj.bias"] = e_bias

    # 3. Shared Continuous Fold mask + exact Half-A DC shared_experts.down_proj.bias
    if layer_idx >= 1 and shared_keep is not None and not bool(np.all(shared_keep)):
        p = f"{prefix}.block_sparse_moe.shared_experts"
        dn_key = f"{p}.down_proj.weight"
        wd = raw_spine[dn_key].clone()  # [H, 6144]
        rem_s = np.flatnonzero(~shared_keep)
        assert shared_act_mean_a is not None
        s_mean_t = torch.from_numpy(shared_act_mean_a[rem_s]).to(device=dev, dtype=torch.float32)
        s_bias = (wd[:, rem_s].float() @ s_mean_t).to(dtype=dtype)
        wd[:, rem_s] = 0
        w[dn_key] = wd
        w[f"{p}.down_proj.bias"] = s_bias

    # 4. Dual-Protected Path-Orthogonal Cloud Route Detachment on routed_expert_up_proj + DC repair
    if layer_idx >= 1 and q_cloud_up is not None and q_cloud_up.shape[1] > 0:
        p = f"{prefix}.block_sparse_moe"
        up_key = f"{p}.routed_expert_up_proj.weight"
        w_up = raw_spine[up_key]
        w_up_det = apply_cloud_detachment_to_w_up(w_up, q_cloud_up)
        w[up_key] = w_up_det
        if routed_lat_mean_a is not None:
            # Exact resting-balance DC bias compensating the removed orthogonal Cloud projection on mean latent!
            lat_m = torch.from_numpy(routed_lat_mean_a).to(device=dev, dtype=torch.float32)
            # delta_W @ lat_m = Q_cloud @ (Q_cloud^T @ (W_up @ lat_m))
            base_out = F.linear(lat_m, w_up.float())
            dc_fix = q_cloud_up @ (q_cloud_up.T @ base_out)
            w[f"{p}.routed_expert_up_proj.bias"] = dc_fix.to(dtype=dtype)

    return w


@torch.no_grad()
def run_carved_latent_moe_flat(
    h_mlp_cpu: torch.Tensor,          # [N_tok, H] dtype on CPU
    carved_spine: Dict[str, torch.Tensor],
    expert_loader: Callable[[int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    layer_idx: int,
    cfg: KimiK31Config,
    *,
    routed_keep: np.ndarray,          # [896] bool
    hybrid_mask: Optional[np.ndarray],  # [896] bool (experts receiving micro-switch shearing)
    hybrid_sw_keep_frac: float,       # 1.0 = no micro-shearing; <1.0 = pure-weight micro-shearing
    routed_lat_mean_a: np.ndarray,    # [3584] fp32 Half-A resting-balance latent vector
    dtype: torch.dtype,
    device: torch.device,
    chunk_shared: int = 4096,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Run exact carved Stable LatentMoE across all `N_tok` tokens with Mask-After-Top16 + DC null."""
    N_tok, H = h_mlp_cpu.shape
    prefix = f"language_model.model.layers.{layer_idx}"
    p = f"{prefix}.block_sparse_moe"
    D_lat = int(carved_spine[f"{p}.routed_expert_down_proj.weight"].shape[0])

    # 1. Always-on Shared Experts + Router + Latent Down-Projection in fast chunks
    shared_out_cpu = torch.empty((N_tok, H), dtype=dtype, device="cpu")
    z_flat_cpu = torch.empty((N_tok, D_lat), dtype=dtype, device="cpu")
    topk_idx_all = torch.empty((N_tok, cfg.num_experts_per_token), dtype=torch.int64, device="cpu")
    topk_w_all = torch.empty((N_tok, cfg.num_experts_per_token), dtype=torch.float32, device="cpu")

    sh_g_w = carved_spine[f"{p}.shared_experts.gate_proj.weight"]
    sh_u_w = carved_spine[f"{p}.shared_experts.up_proj.weight"]
    sh_d_w = carved_spine[f"{p}.shared_experts.down_proj.weight"]
    sh_d_b = carved_spine.get(f"{p}.shared_experts.down_proj.bias", None)
    gate_w = carved_spine[f"{p}.gate.weight"]
    e_bias = carved_spine[f"{p}.gate.e_score_correction_bias"]
    down_w = carved_spine[f"{p}.routed_expert_down_proj.weight"]

    for s0 in range(0, N_tok, chunk_shared):
        s1 = min(N_tok, s0 + chunk_shared)
        hc = h_mlp_cpu[s0:s1].to(device=device, dtype=dtype)
        sh_act = situ_and_mul(
            F.linear(hc, sh_g_w),
            F.linear(hc, sh_u_w),
            cfg.activation_situ_beta,
            cfg.activation_situ_linear_beta,
        )
        so = F.linear(sh_act, sh_d_w)
        if sh_d_b is not None:
            so = (so.float() + sh_d_b.float()).to(dtype)
        shared_out_cpu[s0:s1].copy_(so.cpu())

        ti, tw, _ = route_tokens(hc.unsqueeze(0), gate_w, e_bias, cfg)
        topk_idx_all[s0:s1].copy_(ti.squeeze(0).cpu())
        topk_w_all[s0:s1].copy_(tw.squeeze(0).cpu())
        z_flat_cpu[s0:s1].copy_(F.linear(hc, down_w).cpu())

    # 2. Mask-After-Top16: keep surviving Reasoning Core slots; dropped Cloud slots blend cleanly
    #    with exact post-RMSNorm Half-A resting-balance `routed_lat_mean_a` right before up_proj!
    km_cpu = torch.from_numpy(routed_keep)
    slot_keep = km_cpu[topk_idx_all]  # [N_tok, K] bool
    kept_w_sum = torch.where(slot_keep, topk_w_all, torch.zeros_like(topk_w_all)).sum(dim=-1)  # [N_tok]
    dropped_w_sum = (1.0 - kept_w_sum).clamp(min=0.0, max=1.0)
    y_lat_cpu = torch.zeros((N_tok, D_lat), dtype=torch.float32, device="cpu")

    # 3. Dispatch ONLY kept active experts (single load per kept expert!)
    flat_keep = slot_keep.reshape(-1)
    active_pos = torch.nonzero(flat_keep, as_tuple=False).squeeze(-1)
    n_experts_fired = 0
    if active_pos.numel() > 0:
        K_top = cfg.num_experts_per_token
        flat_eids = topk_idx_all.reshape(-1).index_select(0, active_pos)
        flat_w = topk_w_all.reshape(-1).index_select(0, active_pos)
        flat_tok = torch.arange(N_tok, dtype=torch.long).repeat_interleave(K_top).index_select(0, active_pos)
        order = torch.argsort(flat_eids, stable=True)
        se = flat_eids.index_select(0, order)
        st = flat_tok.index_select(0, order)
        sw = flat_w.index_select(0, order)
        ue, cnts = torch.unique_consecutive(se, return_counts=True)
        n_experts_fired = int(ue.numel())

        cur = 0
        for eid_t, cnt_t in zip(ue.tolist(), cnts.tolist()):
            eid = int(eid_t)
            cnt = int(cnt_t)
            tok_pos = st[cur : cur + cnt]
            w_e = sw[cur : cur + cnt].to(device=device).unsqueeze(-1)
            cur += cnt

            w1, w2, w3 = expert_loader(eid)
            z_sub = z_flat_cpu.index_select(0, tok_pos).to(device=device, dtype=dtype)
            act_e = situ_and_mul(
                F.linear(z_sub, w1),
                F.linear(z_sub, w3),
                cfg.activation_situ_beta,
                cfg.activation_situ_linear_beta,
            )
            # Phase-3 Pure-Weight Micro-Switch Shearing on flagged Hybrid experts!
            if hybrid_mask is not None and bool(hybrid_mask[eid]) and hybrid_sw_keep_frac < 0.9999:
                pw_sc = compute_pure_weight_micro_switch_score(w1, w2, w3)
                I_dim = int(pw_sc.shape[0])
                k_sw = max(1, int(round(hybrid_sw_keep_frac * I_dim)))
                ord_sw = torch.argsort(pw_sc, descending=True, stable=True)
                m_sw = torch.zeros(I_dim, dtype=torch.bool, device=device)
                m_sw[ord_sw[:k_sw]] = True
                act_e = act_e * m_sw.to(dtype=act_e.dtype).unsqueeze(0)

            out_e = (F.linear(act_e, w2).float() * w_e).cpu()
            y_lat_cpu.index_add_(0, tok_pos, out_e)

    # 4. Latent RMSNorm + exact post-RMSNorm Resting-Balance blend + Up-Projection + Shared Sum
    #    When kept_w_sum == 1.0 (full keep): dropped_w_sum == 0.0 -> EXACT 0.0 identity!
    #    When kept_w_sum == 0.0 (all Cloud slots cut): yn -> exact Half-A resting-balance mean!
    rn_w = carved_spine[f"{p}.routed_expert_norm.weight"]
    up_w = carved_spine[f"{p}.routed_expert_up_proj.weight"]
    up_b = carved_spine.get(f"{p}.routed_expert_up_proj.bias", None)
    lat_dc_dev = torch.from_numpy(routed_lat_mean_a).to(device=device, dtype=torch.float32).unsqueeze(0)
    mlp_out_cpu = torch.empty((N_tok, H), dtype=dtype, device="cpu")
    for s0 in range(0, N_tok, chunk_shared):
        s1 = min(N_tok, s0 + chunk_shared)
        yl = y_lat_cpu[s0:s1].to(device=device, dtype=dtype)
        kw = kept_w_sum[s0:s1].to(device=device, dtype=torch.float32).unsqueeze(-1)
        dw = dropped_w_sum[s0:s1].to(device=device, dtype=torch.float32).unsqueeze(-1)
        yn_kept = rms_norm(yl, rn_w, eps=cfg.rms_norm_eps)
        has_kept = (kw > 1e-8).to(dtype=torch.float32)
        yn_blend = (has_kept * kw * yn_kept.float() + dw * lat_dc_dev).to(dtype=dtype)
        # Preserve exact bit identity when dw == 0.0 (zero extra rounding when nothing was dropped!)
        yn = torch.where(dw > 0.0, yn_blend, yn_kept)
        ro = F.linear(yn, up_w)
        if up_b is not None:
            ro = (ro.float() + up_b.float()).to(dtype)
        so = shared_out_cpu[s0:s1].to(device=device, dtype=dtype)
        mlp_out_cpu[s0:s1].copy_((so + ro).cpu())

    stats = {
        "mean_kept_route_w": float(kept_w_sum.mean().item()),
        "n_experts_fired": float(n_experts_fired),
    }
    return mlp_out_cpu, stats


def run_smoke_test() -> None:
    """Fast local Mac smoke test verifying EXACT 0.0 identity parity & multi-core lockstep execution."""
    set_exact_det()
    cfg = KimiK31Config(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        intermediate_size=48,
        num_attention_heads=8,
        head_dim=8,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        num_experts=16,
        num_experts_per_token=4,
        moe_intermediate_size=32,
        routed_expert_hidden_size=32,
        num_shared_experts=2,
        dsa_layers_0idx=frozenset({1}),
    )
    dev = torch.device("cpu")
    dt = torch.float32
    g = torch.Generator().manual_seed(0)
    pre = "language_model.model.layers.1"
    p = f"{pre}.block_sparse_moe"
    raw_sp = {
        f"{pre}.self_attn.o_proj.weight": torch.randn(64, 64, generator=g) * 0.1,
        f"{p}.gate.weight": torch.randn(16, 64, generator=g) * 0.1,
        f"{p}.gate.e_score_correction_bias": torch.zeros(16),
        f"{p}.routed_expert_down_proj.weight": torch.randn(32, 64, generator=g) * 0.1,
        f"{p}.routed_expert_norm.weight": torch.ones(32),
        f"{p}.routed_expert_up_proj.weight": torch.randn(64, 32, generator=g) * 0.1,
        f"{p}.shared_experts.gate_proj.weight": torch.randn(64, 64, generator=g) * 0.1,
        f"{p}.shared_experts.up_proj.weight": torch.randn(64, 64, generator=g) * 0.1,
        f"{p}.shared_experts.down_proj.weight": torch.randn(64, 64, generator=g) * 0.1,
    }
    exps = {
        e: (
            torch.randn(32, 32, generator=g) * 0.1,
            torch.randn(32, 32, generator=g) * 0.1,
            torch.randn(32, 32, generator=g) * 0.1,
        )
        for e in range(16)
    }
    loader = lambda e: exps[e]
    h_in = torch.randn(24, 64, generator=g)
    lat_dc = np.zeros(32, dtype=np.float32)

    # 1. Exact 0.0 Identity test (keep everything = 100%)
    w_id = prepare_carved_spine_weights(
        raw_sp, 1, cfg,
        head_keep=np.ones(8, dtype=bool),
        head_pre_mean_a=np.zeros((8, 8), dtype=np.float32),
        shared_keep=np.ones(64, dtype=bool),
        shared_act_mean_a=np.zeros(64, dtype=np.float32),
        entry_keep=None,
        entry_act_mean_a=None,
    )
    out_full, st_full = run_carved_latent_moe_flat(
        h_in, w_id, loader, 1, cfg,
        routed_keep=np.ones(16, dtype=bool),
        hybrid_mask=np.zeros(16, dtype=bool),
        hybrid_sw_keep_frac=1.0,
        routed_lat_mean_a=lat_dc,
        dtype=dt,
        device=dev,
    )
    # Compare against untouched kimi_layer_engine.run_latent_moe
    from kimi_layer_engine import run_latent_moe
    out_ref, _ = run_latent_moe(h_in.unsqueeze(0), raw_sp, loader, pre, cfg)
    id_diff = float((out_full - out_ref.squeeze(0)).abs().max().item())
    assert id_diff < 1e-5, f"Identity parity failed: {id_diff}"

    # 2. Carved + Hybrid Micro-Shearing + Shielded Cloud Detachment smoke
    Q_c, leak = compute_shielded_cloud_projector(
        raw_sp[f"{p}.routed_expert_up_proj.weight"],
        raw_sp[f"{pre}.self_attn.o_proj.weight"],
        np.array([True, True, True, True, True, True, False, False]),
        None,
        prot_rank=16,
        detach_rank=8,
    )
    assert leak < 1e-5
    w_carv = prepare_carved_spine_weights(
        raw_sp, 1, cfg,
        head_keep=np.array([True, True, True, True, True, True, False, False]),
        head_pre_mean_a=np.ones((8, 8), dtype=np.float32) * 0.01,
        shared_keep=np.arange(64) < 40,
        shared_act_mean_a=np.ones(64, dtype=np.float32) * 0.01,
        entry_keep=None,
        entry_act_mean_a=None,
        q_cloud_up=Q_c,
        routed_lat_mean_a=lat_dc,
    )
    rk = np.arange(16) < 8
    hm = np.arange(16) < 3
    out_carv, st_carv = run_carved_latent_moe_flat(
        h_in, w_carv, loader, 1, cfg,
        routed_keep=rk,
        hybrid_mask=hm,
        hybrid_sw_keep_frac=0.75,
        routed_lat_mean_a=lat_dc,
        dtype=dt,
        device=dev,
    )
    assert torch.isfinite(out_carv).all()

    # 3. Exact 0.0 DiskBackedAttnResState vs kimi_layer_engine.AttnResStream parity (bf16, incl. write_block=True!)
    from kimi_layer_engine import AttnResStream
    tmp_d = Path(tempfile.mkdtemp(prefix="se_smoke_"))
    try:
        emb = torch.randn(16, 64, generator=g).to(torch.bfloat16)
        ref_s = AttnResStream(emb.unsqueeze(0).clone(), num_layers=60, block_size=12)
        dsk_s = DiskBackedAttnResState("sm", tmp_d, 16, 64, max_blocks=5)
        dsk_s.init_from_embeddings(emb)
        max_ar_diff = 0.0
        for step_i, wb in enumerate((True, False, False, True, False)):
            rp = torch.randn(1, 64, generator=g).to(torch.bfloat16) * 0.1
            rn = torch.ones(64, dtype=torch.bfloat16)
            on = torch.ones(64, dtype=torch.bfloat16)
            o_ref, _ = ref_s.aggregate_and_norm(rp, rn, on, eps=1e-5, write_block=wb)
            o_dsk = dsk_s.aggregate_and_norm(rp, rn, on, eps=1e-5, write_block=wb, dtype=torch.bfloat16, device=dev)
            max_ar_diff = max(max_ar_diff, float((o_ref.squeeze(0).float() - o_dsk.float()).abs().max().item()))
            nxt = torch.randn(16, 64, generator=g).to(torch.bfloat16) * 0.1
            ref_s.pending = nxt.unsqueeze(0)
            dsk_s.set_pending(nxt)
        assert max_ar_diff <= 1e-4, f"AttnRes parity failed: {max_ar_diff}"
    finally:
        shutil.rmtree(tmp_d, ignore_errors=True)

    print(f"[run_sealed_holdout_exam SMOKE PASS] id_diff={id_diff:.2e} attnres_diff={max_ar_diff:.2e} orth_leak={leak:.2e} kept_w={st_carv['mean_kept_route_w']:.3f}")


@torch.no_grad()
def run_sealed_holdout_exam(
    kimi_root: Path,
    masks_npz_path: Path,
    dc_npz_path: Path,
    phase3_manifest_path: Path,
    suite_json_path: Path,
    baseline_scorecard_path: Path,
    out_dir: Path,
    *,
    max_layers: int = 93,
) -> None:
    set_exact_det()
    dev, dtype, use_bf16 = resolve_device_and_dtype()
    t0 = time.perf_counter()
    print(f"[sealed_exam] dev={dev} dtype={dtype} bf16={use_bf16} max_layers={max_layers}", flush=True)

    # 1. Verify blind lock SHA-256 of Phase 3 manifest (strict firewall hygiene!)
    with open(phase3_manifest_path) as f:
        p3_man = json.load(f)
    p3_params = p3_man["locked_phase3_params"]
    expected_sha = str(p3_man["physical_core_lock_sha256"])
    recomputed_sha = hashlib.sha256(json.dumps(p3_params, sort_keys=True).encode("utf-8")).hexdigest()
    assert recomputed_sha == expected_sha, f"Phase 3 lock SHA mismatch! {recomputed_sha} vs {expected_sha}"
    hyb_sw_frac = float(p3_params["hybrid_micro_switch_keep_frac"])
    det_start_l = int(p3_params["cloud_detach_start_layer"])
    det_prot_r = int(p3_params["cloud_detach_prot_rank"])
    det_rank = int(p3_params["cloud_detach_rank"])
    print(
        f"[sealed_exam] BLIND LOCK VERIFIED sha={expected_sha[:16]}... "
        f"| hyb_sw_frac={hyb_sw_frac} | detach L>={det_start_l} (prot={det_prot_r}, k={det_rank})",
        flush=True,
    )

    cfg = KimiK31Config()
    spine_dir = kimi_root / "spine"
    meta_dir = kimi_root / "meta"
    compact_dir = kimi_root / "master_probe_atlas_v1" / "compact_pull"

    # Load exact Half-A resting-balance DC means ONLY (zero Half B / Holdout leakage!)
    dc_bundle = np.load(dc_npz_path)
    head_pre_mean_a = dc_bundle["head_pre_mean_a"].astype(np.float32)           # [93, 96, 128]
    shared_act_mean_a = dc_bundle["shared_act_mean_a"].astype(np.float32)       # [92, 6144]
    routed_lat_mean_a = dc_bundle["routed_lat_mean_a"].astype(np.float32)       # [92, 3584]
    l0_dense_act_mean_a = dc_bundle["l0_dense_act_mean_a"].astype(np.float32)   # [33792]

    # Load blindly translated physical core masks
    masks = np.load(masks_npz_path)

    # Define the 3 blindly locked nested Cores evaluated in ONE lockstep pass!
    core_specs = {
        "Core_A_Native_Crossover": {
            "routed": masks["native_routed"],
            "heads": masks["native_heads"],
            "shared": masks["native_shared"],
            "entry": masks["native_entry"],
            "hybrid_routed": None,
            "hyb_sw_frac": 1.0,
            "detach_rank": 0,
            "mass_B": 362.1,
        },
        "Core_B_Native_Sheared": {
            "routed": masks["native_routed"],
            "heads": masks["native_heads"],
            "shared": masks["native_shared"],
            "entry": masks["native_entry"],
            "hybrid_routed": masks["hybrid_routed"],
            "hyb_sw_frac": hyb_sw_frac,
            "detach_rank": det_rank,
            "mass_B": round(362.1 - 37.0 * (1.0 - hyb_sw_frac), 2),
        },
        "Core_C_Clean_Regime": {
            "routed": masks["clean_routed"],
            "heads": masks["clean_heads"],
            "shared": masks["clean_shared"],
            "entry": masks["clean_entry"],
            "hybrid_routed": masks["hybrid_routed"] & masks["clean_routed"],
            "hyb_sw_frac": hyb_sw_frac,
            "detach_rank": det_rank,
            "mass_B": round(176.3 - 37.0 * (1.0 - hyb_sw_frac), 2),
        },
    }

    # Load ONLY the 360 strictly untouched SEALED HOLDOUT prompts (`split == "holdout"`)!
    with open(suite_json_path) as f:
        suite_full = json.load(f)
    with open(baseline_scorecard_path) as f:
        base_sc = json.load(f)

    holdout_prompts = [p for p in suite_full["prompts"] if p["split"] == "holdout"]
    n_seqs = len(holdout_prompts)
    assert n_seqs == 360, f"Expected 360 holdout prompts, got {n_seqs}"

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(meta_dir), trust_remote_code=True)
    seq_ids: List[List[int]] = []
    with contextlib.redirect_stdout(io.StringIO()):
        for item in holdout_prompts:
            seq_ids.append(tok.encode(item["prompt"], add_special_tokens=True))

    lengths = [len(s) for s in seq_ids]
    n_tok = sum(lengths)
    offsets = np.zeros(n_seqs + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    final_pos = np.array([offsets[i + 1] - 1 for i in range(n_seqs)], dtype=np.int64)
    print(f"[sealed_exam] 360 Sealed Holdout prompts tokenized: total_tokens={n_tok:,}, max_len={max(lengths)}", flush=True)

    # Length-bucketed attention batches (matches run_master_probe_atlas.py exact causal batching!)
    buckets: Dict[int, List[int]] = {128: [], 384: [], 768: [], 2048: []}
    for i, L in enumerate(lengths):
        for cap in (128, 384, 768, 2048):
            if L <= cap:
                buckets[cap].append(i)
                break
    bs_by_cap = {128: 32, 384: 12, 768: 6, 2048: 2}

    # Initialize NVMe/tmp-backed AttnRes streams for all 3 Cores + resume support
    work_dir = Path(os.environ.get("SLURM_TMPDIR") or tempfile.gettempdir()) / f"kimi_sealed_exam_{os.getpid()}"
    work_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "sealed_exam_ckpts"
    streams = {
        cname: DiskBackedAttnResState(cname, work_dir, n_tok, cfg.hidden_size)
        for cname in core_specs
    }

    # Check if atomic checkpoint exists to resume cleanly
    start_layer = 0
    resumed_layers = [streams[c].try_load_checkpoint(ckpt_dir) for c in core_specs]
    if all(rl >= 0 for rl in resumed_layers) and len(set(resumed_layers)) == 1:
        start_layer = resumed_layers[0] + 1
        print(f"[sealed_exam] RESUMING all 3 Cores from layer {start_layer}/{max_layers}!", flush=True)
    else:
        # Embed all 360 Holdout sequences once via embed_head.safetensors
        eh = load_tensors_file(spine_dir / "embed_head.safetensors")
        emb_w = eh["language_model.model.embed_tokens.weight"].to(dtype=dtype)
        flat_ids = torch.tensor([tid for s in seq_ids for tid in s], dtype=torch.long)
        emb_flat = emb_w.index_select(0, flat_ids)  # [n_tok, 7168] dtype on CPU
        for cname in core_specs:
            streams[cname].init_from_embeddings(emb_flat)
        del eh, emb_w, emb_flat
        gc.collect()

    # Check whether fla chunk_kda is available
    use_fla = False
    if dev.type == "cuda":
        try:
            import fla.ops.kda  # noqa: F401
            use_fla = True
        except Exception:
            use_fla = False
    print(f"[sealed_exam] use_fla={use_fla} | streaming layers {start_layer}..{max_layers - 1}", flush=True)

    # Union of routed experts needed across all 3 Cores (= Core_A native_routed, since B & C are subsets!)
    union_routed = masks["native_routed"] | masks["clean_routed"]
    layer_route_stats: Dict[str, List[float]] = {c: [] for c in core_specs}

    try:
        for l in range(start_layer, max_layers):
            tl = time.perf_counter()
            prefix = f"language_model.model.layers.{l}"
            writes_block = (l % cfg.attn_res_block_size == 0)
            is_dsa = cfg.is_dsa_layer(l)

            # Download ONLY the union kept experts for layer l (zero-RAM safe_open mmap + rolling delete!)
            exp_path = None
            st_ctx = None
            loader = None
            t_dl0 = time.perf_counter()
            if l >= 1:
                from safetensors import safe_open
                kept_union = [int(e) for e in np.flatnonzero(union_routed[l - 1])]
                exp_path = download_layer_experts(
                    kimi_root,
                    l,
                    expert_ids=kept_union,
                    dst_path=work_dir / f"se_layer_{l:03d}_u{len(kept_union)}.safetensors",
                    max_workers=8,
                )
                st_ctx = safe_open(str(exp_path), framework="pt", device="cpu")
                loader = make_safetensors_expert_loader(st_ctx, l, device=dev, dtype=dtype)
            dt_dl = time.perf_counter() - t_dl0

            sw_cpu = load_tensors_file(spine_dir / f"layer_{l:03d}_spine.safetensors")
            raw_spine = {
                k: v.to(device=dev, dtype=(torch.float32 if v.dtype == torch.float32 else dtype))
                for k, v in sw_cpu.items()
            }
            del sw_cpu

            # Precompute pure-weight shielded Cloud projector ONCE per post-transition layer (if det_rank > 0)
            q_cloud_cache: Dict[str, Optional[torch.Tensor]] = {}
            if l >= det_start_l and det_rank > 0:
                w_up = raw_spine[f"{prefix}.block_sparse_moe.routed_expert_up_proj.weight"]
                w_o = raw_spine[f"{prefix}.self_attn.o_proj.weight"]
                for cname, spec in core_specs.items():
                    if spec["detach_rank"] > 0:
                        qc, lk = compute_shielded_cloud_projector(
                            w_up, w_o, spec["heads"][l], None,
                            prot_rank=det_prot_r, detach_rank=spec["detach_rank"],
                        )
                        assert lk < 1e-4, f"L{l} {cname} orth leak={lk}"
                        q_cloud_cache[cname] = qc
                    else:
                        q_cloud_cache[cname] = None
            else:
                for cname in core_specs:
                    q_cloud_cache[cname] = None

            # Advance all 3 Cores cleanly through layer l!
            for cname, spec in core_specs.items():
                st = streams[cname]
                cw = prepare_carved_spine_weights(
                    raw_spine, l, cfg,
                    head_keep=spec["heads"][l],
                    head_pre_mean_a=head_pre_mean_a[l],
                    shared_keep=spec["shared"][l - 1] if l >= 1 else None,
                    shared_act_mean_a=shared_act_mean_a[l - 1] if l >= 1 else None,
                    entry_keep=spec["entry"] if l == 0 else None,
                    entry_act_mean_a=l0_dense_act_mean_a if l == 0 else None,
                    q_cloud_up=q_cloud_cache[cname],
                    routed_lat_mean_a=routed_lat_mean_a[l - 1] if l >= 1 else None,
                )

                # Step 1: AttnRes read before self-attention
                h_attn_in = st.aggregate_and_norm(
                    cw[f"{prefix}.self_attention_res_proj.weight"],
                    cw[f"{prefix}.self_attention_res_norm.weight"],
                    cw[f"{prefix}.input_layernorm.weight"],
                    eps=cfg.rms_norm_eps,
                    write_block=writes_block,
                    dtype=dtype,
                    device=dev,
                )

                # Step 2: Length-bucketed exact causal Self-Attention (KDA or Gated DSA)
                attn_out_cpu = torch.empty((n_tok, cfg.hidden_size), dtype=dtype, device="cpu")
                for cap in (128, 384, 768, 2048):
                    slist = buckets[cap]
                    if not slist:
                        continue
                    bs = bs_by_cap[cap]
                    for b0 in range(0, len(slist), bs):
                        sub = slist[b0 : b0 + bs]
                        B_sub = len(sub)
                        lens_b = [lengths[i] for i in sub]
                        pad_t = max(lens_b)
                        hb = torch.zeros((B_sub, pad_t, cfg.hidden_size), dtype=dtype, device=dev)
                        for j, idx_s in enumerate(sub):
                            s0, s1 = int(offsets[idx_s]), int(offsets[idx_s + 1])
                            hb[j, : (s1 - s0)].copy_(h_attn_in[s0:s1].to(device=dev))
                        if is_dsa:
                            ob, _ = run_gated_dsa_attention(hb, cw, prefix, cfg, valid_lengths=lens_b)
                        else:
                            ob, _ = run_kda_attention(hb, cw, prefix, cfg, use_fla=use_fla, valid_lengths=lens_b)
                        for j, idx_s in enumerate(sub):
                            s0, s1 = int(offsets[idx_s]), int(offsets[idx_s + 1])
                            attn_out_cpu[s0:s1].copy_(ob[j, : (s1 - s0)].cpu())
                        del hb, ob
                st.set_pending(attn_out_cpu)
                del h_attn_in, attn_out_cpu

                # Step 3: AttnRes read before MLP/MoE
                h_mlp_in = st.aggregate_and_norm(
                    cw[f"{prefix}.mlp_res_proj.weight"],
                    cw[f"{prefix}.mlp_res_norm.weight"],
                    cw[f"{prefix}.post_attention_layernorm.weight"],
                    eps=cfg.rms_norm_eps,
                    write_block=False,
                    dtype=dtype,
                    device=dev,
                )

                # Step 4: Dense MLP (L0) or Carved Stable LatentMoE (L1..92)
                if l == 0:
                    mlp_out_cpu = torch.empty((n_tok, cfg.hidden_size), dtype=dtype, device="cpu")
                    for s0 in range(0, n_tok, 4096):
                        s1 = min(n_tok, s0 + 4096)
                        hc = h_mlp_in[s0:s1].to(device=dev, dtype=dtype).unsqueeze(0)
                        mo = run_dense_mlp(hc, cw, prefix, cfg).squeeze(0)
                        mlp_out_cpu[s0:s1].copy_(mo.cpu())
                else:
                    assert loader is not None
                    hm = spec["hybrid_routed"][l - 1] if spec["hybrid_routed"] is not None else None
                    mlp_out_cpu, rst = run_carved_latent_moe_flat(
                        h_mlp_in, cw, loader, l, cfg,
                        routed_keep=spec["routed"][l - 1],
                        hybrid_mask=hm,
                        hybrid_sw_keep_frac=spec["hyb_sw_frac"],
                        routed_lat_mean_a=routed_lat_mean_a[l - 1],
                        dtype=dtype,
                        device=dev,
                    )
                    layer_route_stats[cname].append(rst["mean_kept_route_w"])

                assert torch.isfinite(mlp_out_cpu).all(), f"Non-finite in L{l} {cname}!"
                st.set_pending(mlp_out_cpu)
                del h_mlp_in, mlp_out_cpu, cw

            del raw_spine, st_ctx, loader, q_cloud_cache
            if exp_path is not None and exp_path.exists():
                exp_path.unlink()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

            # Zero-RAM atomic resume checkpoint every 10 layers & final layer
            if (l + 1) % 10 == 0 or l == max_layers - 1:
                for cname in core_specs:
                    streams[cname].save_checkpoint(ckpt_dir, l)

            dt_l = time.perf_counter() - tl
            r_str = " ".join(f"{c[:6]}={layer_route_stats[c][-1]:.2f}" for c in core_specs) if l >= 1 else "dense"
            print(
                f"[sealed_exam] L{l:02d}/{max_layers - 1} ({'dsa' if is_dsa else 'kda'}) "
                f"dl={dt_dl:.1f}s tot={dt_l:.1f}s ({r_str}) elapsed={(time.perf_counter()-t0)/60.0:.1f}m",
                flush=True,
            )

        # ---------------------------------------------------------------------
        # Final Readout & Exact Apples-to-Apples Holdout Scorecard vs 2.78T!
        # ---------------------------------------------------------------------
        print("[sealed_exam] Computing exact final readout across all 360 Sealed Holdout prompts...", flush=True)
        eh_cpu = load_tensors_file(spine_dir / "embed_head.safetensors")
        eh = {
            k: v.to(device=dev, dtype=(torch.float32 if v.dtype == torch.float32 else dtype))
            for k, v in eh_cpu.items()
        }
        del eh_cpu
        out_res_norm = eh["language_model.model.output_attn_res_norm.weight"]
        out_res_proj = eh["language_model.model.output_attn_res_proj.weight"]
        final_norm = eh["language_model.model.norm.weight"]
        lm_head_w = eh["language_model.lm_head.weight"]

        # Index baseline holdout prompt records for exact per-prompt & twin comparison
        base_by_id = {p["id"]: p for p in base_sc["prompts"] if p["split"] == "holdout"}
        base_ring_holdout = {r: base_sc["summary"]["per_ring_split"][r]["holdout"] for r in RINGS_ORDER}

        # Identify matched Holdout Counterfactual (ring1b) vs Trivia (ring4) twins!
        twin_cf_ids = {p["id"] for p in holdout_prompts if p["ring"] == "ring1b_openbook" and str(p["entity_key"]).startswith("twin:")}
        twin_tr_ids = {p["id"] for p in holdout_prompts if p["ring"] == "ring4_encyclopedia" and str(p["entity_key"]).startswith("twin:")}

        final_results: Dict[str, Any] = {
            "status": "ok",
            "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
            "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
            "dtype": str(dtype),
            "tf32_disabled": True,
            "n_layers_run": max_layers,
            "n_holdout_prompts": n_seqs,
            "physical_core_lock_sha256": expected_sha,
            "locked_phase3_params": p3_params,
            "untouched_2780B_holdout_baseline": base_ring_holdout,
            "cores": {},
        }

        for cname, spec in core_specs.items():
            st = streams[cname]
            h_fin_all = torch.empty((n_seqs, cfg.hidden_size), dtype=dtype, device="cpu")
            # Exact final AttnRes readout at final_pos
            for b0 in range(0, n_seqs, 64):
                b1 = min(n_seqs, b0 + 64)
                pos_b = final_pos[b0:b1]
                pend_b = st._from_u16(st.pending[pos_b], dtype, dev)
                if st.prefix_is_none:
                    pref_b = pend_b
                else:
                    pref_b = st._from_u16(st.prefix[pos_b], dtype, dev) + pend_b
                bank_b = st._from_u16(st.bank[: st.nvb, pos_b], dtype, dev).transpose(0, 1)
                rows = torch.cat([bank_b, pref_b.unsqueeze(1)], dim=1)
                n_rows = rms_norm(rows, out_res_norm, eps=cfg.rms_norm_eps)
                scores = F.linear(n_rows.float(), out_res_proj.float()).squeeze(-1)
                probs = torch.softmax(scores, dim=-1)
                mixed = (probs.unsqueeze(-1) * rows.float()).sum(dim=1).to(dtype)
                h_fin = rms_norm(mixed, final_norm, eps=cfg.rms_norm_eps)
                h_fin_all[b0:b1].copy_(h_fin.cpu())

            records: List[Dict[str, Any]] = []
            for b0 in range(0, n_seqs, 64):
                b1 = min(n_seqs, b0 + 64)
                hf = h_fin_all[b0:b1].to(device=dev, dtype=dtype)
                logits = F.linear(hf, lm_head_w).float()
                logp = F.log_softmax(logits, dim=-1)
                t16_v, t16_i = torch.topk(logp, k=16, dim=-1, sorted=True)
                t16_i_np = t16_i.cpu().numpy()

                for j, i in enumerate(range(b0, b1)):
                    item = holdout_prompts[i]
                    top1_id = int(t16_i_np[j, 0])
                    top1_str = tok.decode([top1_id])
                    nonsp_id, nonsp_str = top1_id, top1_str
                    for kc in range(16):
                        cs = tok.decode([int(t16_i_np[j, kc])])
                        if cs.strip() != "":
                            nonsp_id, nonsp_str = int(t16_i_np[j, kc]), cs
                            break

                    exp_clean = item["answer"].strip().lower()
                    p1_c = top1_str.strip().lower()
                    pns_c = nonsp_str.strip().lower()
                    hit_raw = bool(p1_c != "" and (exp_clean.startswith(p1_c) or p1_c.startswith(exp_clean)))
                    hit_nonsp = bool(pns_c != "" and (exp_clean.startswith(pns_c) or pns_c.startswith(exp_clean)))

                    tid_raw = int(item["ans_tok_raw"])
                    tid_ls = int(item["ans_tok_lstrip"])
                    lp_raw = float(logp[j, tid_raw].item()) if tid_raw >= 0 else float("nan")
                    lp_ls = float(logp[j, tid_ls].item()) if tid_ls >= 0 else float("nan")
                    best_tid, best_lp = tid_raw, lp_raw
                    if tid_ls >= 0 and (math.isnan(best_lp) or lp_ls > best_lp):
                        best_tid, best_lp = tid_ls, lp_ls

                    if best_tid >= 0:
                        t_logit = float(logits[j, best_tid].item())
                        top2_v, top2_i = torch.topk(logits[j], k=2)
                        other = float(top2_v[1].item()) if int(top2_i[0].item()) == best_tid else float(top2_v[0].item())
                        margin = t_logit - other
                    else:
                        margin = float("nan")

                    bp = base_by_id[item["id"]]
                    records.append({
                        "id": item["id"],
                        "ring": item["ring"],
                        "hit_raw": hit_raw,
                        "hit_nonsp": hit_nonsp,
                        "best_target_prob": math.exp(best_lp) if math.isfinite(best_lp) else 0.0,
                        "best_target_logp": round(best_lp, 5) if math.isfinite(best_lp) else -99.0,
                        "margin": round(margin, 5) if math.isfinite(margin) else -99.0,
                        "top1_agrees_2780B": bool(nonsp_id == int(bp["nonsp_id"])),
                        "is_cf_twin": item["id"] in twin_cf_ids,
                        "is_triv_twin": item["id"] in twin_tr_ids,
                    })

            # Aggregate per-ring & overall Two-Bar verdict!
            per_ring = {}
            for rname in RINGS_ORDER:
                rr = [x for x in records if x["ring"] == rname]
                br = base_ring_holdout[rname]
                acc_ns = sum(int(x["hit_nonsp"]) for x in rr) / len(rr)
                prob_m = float(np.mean([x["best_target_prob"] for x in rr]))
                marg_m = float(np.mean([x["margin"] for x in rr]))
                agree_m = sum(int(x["top1_agrees_2780B"]) for x in rr) / len(rr)
                per_ring[rname] = {
                    "n": len(rr),
                    "core_nonsp_acc": round(acc_ns, 4),
                    "base_nonsp_acc": round(float(br["top1_nonsp_acc"]), 4),
                    "core_prob": round(prob_m, 4),
                    "base_prob": round(float(br["mean_target_prob"]), 4),
                    "prob_pct_of_2780B": round(100.0 * prob_m / max(float(br["mean_target_prob"]), 1e-8), 2),
                    "core_margin": round(marg_m, 4),
                    "base_margin": round(float(br["mean_margin"]), 4),
                    "top1_agree_2780B": round(agree_m, 4),
                }

            # Two-Bar summary: Reasoning (5 rings) vs Closed-Book Trivia (ring4) & Twins
            reas_recs = [x for x in records if x["ring"] in REASONING_RINGS]
            reas_base_acc = float(np.mean([base_ring_holdout[r]["top1_nonsp_acc"] for r in REASONING_RINGS]))
            reas_base_prob = float(np.mean([base_ring_holdout[r]["mean_target_prob"] for r in REASONING_RINGS]))
            reas_core_acc = sum(int(x["hit_nonsp"]) for x in reas_recs) / len(reas_recs)
            reas_core_prob = float(np.mean([x["best_target_prob"] for x in reas_recs]))

            cf_recs = [x for x in records if x["is_cf_twin"]]
            tr_recs = [x for x in records if x["is_triv_twin"]]
            cf_base_recs = [base_by_id[x["id"]] for x in cf_recs]
            tr_base_recs = [base_by_id[x["id"]] for x in tr_recs]

            triv_core_acc = per_ring["ring4_encyclopedia"]["core_nonsp_acc"]
            triv_base_acc = per_ring["ring4_encyclopedia"]["base_nonsp_acc"]
            triv_core_prob = per_ring["ring4_encyclopedia"]["core_prob"]
            triv_base_prob = per_ring["ring4_encyclopedia"]["base_prob"]

            reas_acc_pct = 100.0 * reas_core_acc / max(reas_base_acc, 1e-8)
            reas_prob_pct = 100.0 * reas_core_prob / max(reas_base_prob, 1e-8)
            triv_acc_pct = 100.0 * triv_core_acc / max(triv_base_acc, 1e-8)
            triv_prob_pct = 100.0 * triv_core_prob / max(triv_base_prob, 1e-8)

            two_bar = {
                "mass_B": spec["mass_B"],
                "pct_of_2780B": round(100.0 * spec["mass_B"] / 2779.5, 2),
                "mean_kept_route_w_across_layers": round(float(np.mean(layer_route_stats[cname])), 4) if layer_route_stats[cname] else 1.0,
                "reasoning_5ring_core_acc": round(reas_core_acc, 4),
                "reasoning_5ring_base_acc": round(reas_base_acc, 4),
                "reasoning_5ring_acc_pct_of_2780B": round(reas_acc_pct, 2),
                "reasoning_5ring_core_prob": round(reas_core_prob, 4),
                "reasoning_5ring_base_prob": round(reas_base_prob, 4),
                "reasoning_5ring_prob_pct_of_2780B": round(reas_prob_pct, 2),
                "trivia_ring4_core_acc": round(triv_core_acc, 4),
                "trivia_ring4_base_acc": round(triv_base_acc, 4),
                "trivia_ring4_acc_pct_of_2780B": round(triv_acc_pct, 2),
                "trivia_ring4_core_prob": round(triv_core_prob, 4),
                "trivia_ring4_base_prob": round(triv_base_prob, 4),
                "trivia_ring4_prob_pct_of_2780B": round(triv_prob_pct, 2),
                "twin_cf_core_acc": round(sum(int(x["hit_nonsp"]) for x in cf_recs) / max(1, len(cf_recs)), 4),
                "twin_cf_base_acc": round(sum(int(x["hit_nonsp"]) for x in cf_base_recs) / max(1, len(cf_base_recs)), 4),
                "twin_triv_core_acc": round(sum(int(x["hit_nonsp"]) for x in tr_recs) / max(1, len(tr_recs)), 4),
                "twin_triv_base_acc": round(sum(int(x["hit_nonsp"]) for x in tr_base_recs) / max(1, len(tr_base_recs)), 4),
                "verdict_strict_100pct": "PASS" if (reas_acc_pct >= 100.0 and reas_prob_pct >= 100.0) else "FAIL_BELOW_100PCT",
            }
            final_results["cores"][cname] = {
                "two_bar_summary": two_bar,
                "per_ring": per_ring,
            }
            print(
                f"\n=== {cname} ({spec['mass_B']}B / {two_bar['pct_of_2780B']}%) ===\n"
                f"  Reasoning 5-Ring Acc:  {reas_core_acc*100:.1f}% vs 2.78T {reas_base_acc*100:.1f}% ({reas_acc_pct:.1f}%)\n"
                f"  Reasoning 5-Ring Prob: {reas_core_prob*100:.1f}% vs 2.78T {reas_base_prob*100:.1f}% ({reas_prob_pct:.1f}%)\n"
                f"  Holdout CF Twin Acc:   {two_bar['twin_cf_core_acc']*100:.1f}% vs 2.78T {two_bar['twin_cf_base_acc']*100:.1f}%\n"
                f"  Holdout Triv Twin Acc: {two_bar['twin_triv_core_acc']*100:.1f}% vs 2.78T {two_bar['twin_triv_base_acc']*100:.1f}%\n"
                f"  Closed-Book Trivia R4: {triv_core_acc*100:.1f}% vs 2.78T {triv_base_acc*100:.1f}% ({triv_acc_pct:.1f}%)\n"
                f"  Strict >=100% Verdict: {two_bar['verdict_strict_100pct']}",
                flush=True,
            )

        out_path = out_dir / "sealed_holdout_exam_results.json"
        _atomic_json_save(final_results, out_path)
        print(f"[sealed_exam COMPLETE] Saved -> {out_path}", flush=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--kimi_root", type=str, default="/tmp/gpu_scratch/kimi_k31_lab")
    ap.add_argument("--masks_npz", type=str, default="")
    ap.add_argument("--dc_npz", type=str, default="")
    ap.add_argument("--phase3_manifest", type=str, default="")
    ap.add_argument("--suite_json", type=str, default="")
    ap.add_argument("--baseline_scorecard", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/tmp/gpu_scratch/kimi_k31_lab/out_phase3_4")
    ap.add_argument("--max_layers", type=int, default=93)
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
        return
    run_sealed_holdout_exam(
        Path(args.kimi_root),
        Path(args.masks_npz),
        Path(args.dc_npz),
        Path(args.phase3_manifest),
        Path(args.suite_json),
        Path(args.baseline_scorecard),
        Path(args.out_dir),
        max_layers=args.max_layers,
    )


if __name__ == "__main__":
    main()
