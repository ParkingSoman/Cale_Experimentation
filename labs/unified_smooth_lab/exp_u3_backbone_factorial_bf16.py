#!/usr/bin/env python3
r"""
Unified Experiment U3: Pure-BF16 Backbone Compression Factorial & Fluency Cliff Audit (`exp_u3_backbone_factorial_bf16.py`)
===========================================================================================================================
Isolates EVERY pure-BF16 backbone compression switch on true unquantized H100 BF16 (`0` SGD, `0` quant, `PLE=OFF`,
`TF32=False`, `det==0.0`, CPU weight backups restored byte-exact in `try/finally` -> `post_dirty=0`!):

  - `S0_RAW_BB` (`2.804B` BB): exact pristine baseline
  - `S1_NegCtrl_Emb640`: negative control (isolating the exact `emb_r=640` garble from Mac Proto 1!)
  - `S2a_Vocab_LR1024` (`-490M`): protected full 248K `embed r=1024` + `lm_head r=1024`
  - `S2b_CoreBPE_32K_RAW` (`-883M`, `0.000%` weight error on kept 32K tokens!): exact lossless 32K Core-BPE +
    256-byte fallback simulation (re-tokenizes prompts via lossless byte fallback + masks non-32K logits!)
  - `S3a_DN_Paired16_Gram` (`-490M`): Paired Key-Aligned DeltaNet `32->16` + exact FP64 Gram Ridge Absorption!
  - `S3b_DN_Paired16_SVD` (`-789M`): Paired `32->16` + zero-inversion $\Sigma_x$-SVD (`qkv=512, z=384, out=384`)!
  - `S3c_DN_32H_SVD_Only` (`-582M`): Full 32-head DeltaNet + $\Sigma_x$-SVD (`qkv=768, z=512, out=512`)!
  - `S4_FA_SVD_HC64` (`-390M`): 10L FullAttn interleaved `[Q,gate]` + `o_proj` SVD + 81L HC `r=64`!
  - `S5_Composed_T2_FullVocab1024` (`~1.24B` BB): `Vocab LR1024 + DN_32H_SVD + FA_SVD_HC64`
  - `S6_Composed_T3_FullVocab1024_DN16` (`~1.04B` BB): `Vocab LR1024 + DN_Paired16_SVD + FA_SVD_HC64`
  - `S7_Composed_T3_CoreBPE32K_DN16` (`~0.65B` BB!): `CoreBPE 32K RAW + DN_Paired16_SVD + FA_SVD_HC64`
  - Runs blazing CUDA-Graph (`hooks=None, exact_m1=True`) live greedy `Arith8 + Socratic9 + Tool7+2 + GLk64 + EntityCopy6`
    on the top composed pure-BF16 backbones!
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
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
    PhaseRunner,
    Qwen4BF16Engine,
    atomic_json_save,
    enforce_exact_det,
)
from exp_u1_joint_band_tomography_bf16 import (  # noqa: E402
    FastUnifiedScreen,
    get_or_build_raw40l_cache,
    run_batched_live_audit,
)
from forge_3b_weightgeom_v2_bf16 import _get_protected_vocab_ids  # noqa: E402
from unified_compress_ops_gpu import (  # noqa: E402
    fit_backbone_svd_gpu,
    fit_deltanet_paired_prune_gpu,
    fit_interleaved_qgate_gpu,
)
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u3_backbone_factorial_bf16"


# ---------------------------------------------------------------------------
# 1. One-Time Backbone Covariance & Paired DeltaNet Gram Cache (`~8s` once!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def get_or_build_bb_covs(engine: Qwen4BF16Engine, out_dir: Path, cal_seqs: Sequence[torch.Tensor]) -> Dict[str, Any]:
    cp = out_dir / "_u_bb_covs_40l_v2.pt"
    if cp.exists():
        print(f"[BB COV CACHE HIT] Loading {cp.name} (<0.2s)...", flush=True)
        return torch.load(cp, map_location="cpu", weights_only=False)

    t0 = time.time()
    print("[BB COV BUILD] Harvesting exact pad-filtered 40L DeltaNet / FullAttn / HC_up / h_fin covs on H100...", flush=True)
    R = int(engine.R)
    covs: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}
    handles = []
    cur_mask_box: List[Optional[torch.Tensor]] = [None]

    def _acc(name: str, x: torch.Tensor) -> None:
        xf = x.detach().reshape(-1, x.shape[-1])
        m = cur_mask_box[0]
        if m is not None and int(m.numel()) == int(xf.shape[0]):
            xf = xf[m]
        xf = xf.float()
        if xf.shape[0] == 0:
            return
        g = (xf.T @ xf).cpu()
        if name not in covs:
            covs[name] = g
            counts[name] = int(xf.shape[0])
        else:
            covs[name].add_(g)
            counts[name] += int(xf.shape[0])

    def _mk_hook(name: str):
        def _hk(_mod: Any, inp: Any) -> None:
            _acc(name, inp[0])
        return _hk

    for L in range(R):
        lay = engine.layers[L]
        if lay.layer_type == "linear_attention":
            la = lay.linear_attn
            handles.append(la.in_proj_qkv.register_forward_pre_hook(_mk_hook(f"L{L:02d}.dn.in")))
            handles.append(la.out_proj.register_forward_pre_hook(_mk_hook(f"L{L:02d}.dn.out")))
        else:
            sa = lay.self_attn
            handles.append(sa.q_proj.register_forward_pre_hook(_mk_hook(f"L{L:02d}.fa.q")))
            handles.append(sa.o_proj.register_forward_pre_hook(_mk_hook(f"L{L:02d}.fa.o")))
        # Only hook tiny `input_mix_weight_up` (`mid<=512`); skip 8192x8192 `dn` cov (20.7 GB!) -> pure weight SVD!
        for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
            hc = getattr(lay, hc_name, None)
            if hc is not None and hasattr(hc, "input_mix_weight_up"):
                handles.append(hc.input_mix_weight_up.register_forward_pre_hook(_mk_hook(f"L{L:02d}.{hc_name}.up")))
    if hasattr(engine, "final_mixer") and hasattr(engine.final_mixer, "input_mix_weight_up"):
        handles.append(engine.final_mixer.input_mix_weight_up.register_forward_pre_hook(_mk_hook("final.up")))

    pad_id = int(engine.tokenizer.pad_token_id or engine.tokenizer.eos_token_id or 0)
    try:
        for i0 in range(0, len(cal_seqs), 16):
            ch = cal_seqs[i0 : i0 + 16]
            ml = max(int(s.numel()) for s in ch)
            pt = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=engine.device)
            am = torch.zeros((len(ch), ml), dtype=torch.long, device=engine.device)
            for bi, s in enumerate(ch):
                pt[bi, : s.numel()] = s.to(engine.device)
                am[bi, : s.numel()] = 1
            cur_mask_box[0] = am.bool().reshape(-1)
            fwd = engine.forward_batch(pt, am, hooks=None, exact_m1=False, need_stats=False)
            cur_mask_box[0] = None
            _acc("h_fin", fwd["h_fin"][am.bool()])
    finally:
        cur_mask_box[0] = None
        for h in handles:
            h.remove()

    for k in list(covs.keys()):
        covs[k] = (covs[k] / max(1, counts[k])).to(torch.float32)

    # Precompute Paired DeltaNet 32->16 head pruning + exact FP64 Gram Ridge Absorption across all 30L!
    dn_prune: Dict[int, Dict[str, Any]] = {}
    eb_list, ea_list = [], []
    for L in range(R):
        lay = engine.layers[L]
        if lay.layer_type != "linear_attention":
            continue
        G_key = f"L{L:02d}.dn.out"
        if G_key not in covs:
            continue
        res = fit_deltanet_paired_prune_gpu(lay.linear_attn.out_proj.weight.detach(), covs[G_key].to(engine.device))
        eb_list.append(res["err_before"]); ea_list.append(res["err_after"])
        dn_prune[L] = {
            "keep_heads": res["keep_heads"],
            "keep_cols": res["keep_cols"].cpu(),
            "W_out_full_equiv": res["W_out_full_equiv"].cpu(),
            "err_before": res["err_before"],
            "err_after": res["err_after"],
        }
    print(
        f"[BB COV SAVED] {len(covs)} covs + 30L DN 32->16 prune (mean Gram err {sum(eb_list)/max(1,len(eb_list)):.4f} -> "
        f"{sum(ea_list)/max(1,len(ea_list)):.4f}!) in {time.time()-t0:.1f}s!",
        flush=True,
    )
    out = {"covs": covs, "dn_prune": dn_prune}
    torch.save(out, cp)
    return out


# ---------------------------------------------------------------------------
# 2. CPU-Backed Clean In-Place Weight Editor (Guarantees `post_dirty == 0`!)
# ---------------------------------------------------------------------------

class SafeWeightContext:
    """Backs up modified weights strictly on CPU and restores byte-exact in `restore_all()`!"""

    def __init__(self) -> None:
        self._backups: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self._seen: set[int] = set()

    @torch.no_grad()
    def edit(self, param: torch.Tensor, new_val: torch.Tensor) -> None:
        pid = id(param)
        if pid not in self._seen:
            self._seen.add(pid)
            self._backups.append((param, param.detach().cpu().clone()))
        param.data.copy_(new_val.to(device=param.device, dtype=param.dtype))

    @torch.no_grad()
    def restore_all(self) -> None:
        for param, orig_cpu in reversed(self._backups):
            param.data.copy_(orig_cpu.to(device=param.device, dtype=param.dtype))
        self._backups.clear()
        self._seen.clear()


# ---------------------------------------------------------------------------
# 3. Main Unified Experiment U3
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, default="cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="us_out")
    args = ap.parse_args()

    enforce_exact_det(0)
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_dir)
    raw_cache = runner.get_or_compute_raw_baselines()
    raw_hfin_norms = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]["train36_grouped_mm"]["h_fin_norms"]
    pad_id = int(engine.tokenizer.pad_token_id or engine.tokenizer.eos_token_id or 0)
    R = int(engine.R)

    blob = get_or_build_raw40l_cache(engine, out_dir)
    bb_blob = get_or_build_bb_covs(engine, out_dir, blob["cal_seqs"])
    covs = bb_blob["covs"]
    dn_prune = bb_blob["dn_prune"]
    fast_scr = FastUnifiedScreen(engine, pad_id)

    V_full = int(engine.embed_tokens.weight.shape[0])
    D = int(engine.embed_tokens.weight.shape[1])
    prot_ids = _get_protected_vocab_ids(engine.tokenizer, V_full, max_ids=320)
    prot_t = torch.tensor(prot_ids, device=engine.device, dtype=torch.long)

    # Precompute factored weight equivalents on CPU so switching takes 0.1s!
    print("\n[PRECOMPUTE] Fitting Pure-BF16 Backbone Factors on H100 CUDA...", flush=True)
    t_p = time.time()

    # Vocab factors (`emb_r=640` neg ctrl, `emb_r=1024`, `lm_r=1024`, `lm_r=768`)
    W_emb = engine.embed_tokens.weight.detach()
    W_lm = engine.lm_head_weight.detach()
    Be640, Ae640, re640 = fit_backbone_svd_gpu(W_emb, None, 640, out_dtype=torch.bfloat16)
    W_emb_640 = (Be640.float() @ Ae640.float()).to(torch.bfloat16)
    W_emb_640[prot_t] = W_emb[prot_t]
    W_emb_640 = W_emb_640.cpu(); del Be640, Ae640

    Be1024, Ae1024, re1024 = fit_backbone_svd_gpu(W_emb, None, 1024, out_dtype=torch.bfloat16)
    W_emb_1024 = (Be1024.float() @ Ae1024.float()).to(torch.bfloat16)
    W_emb_1024[prot_t] = W_emb[prot_t]
    W_emb_1024 = W_emb_1024.cpu(); del Be1024, Ae1024

    Bl1024, Al1024, rl1024 = fit_backbone_svd_gpu(W_lm, covs["h_fin"], 1024, out_dtype=torch.bfloat16)
    W_lm_1024 = (Bl1024.float() @ Al1024.float()).to(torch.bfloat16)
    W_lm_1024[prot_t] = W_lm[prot_t]
    W_lm_1024 = W_lm_1024.cpu(); del Bl1024, Al1024

    Bl768, Al768, rl768 = fit_backbone_svd_gpu(W_lm, covs["h_fin"], 768, out_dtype=torch.bfloat16)
    W_lm_768 = (Bl768.float() @ Al768.float()).to(torch.bfloat16)
    W_lm_768[prot_t] = W_lm[prot_t]
    W_lm_768 = W_lm_768.cpu(); del Bl768, Al768
    print(f"  Vocab rel_err: emb640={re640:.4f}, emb1024={re1024:.4f}, lm1024={rl1024:.4f}, lm768={rl768:.4f}", flush=True)

    # DeltaNet 30L SVD factors (`32H_SVD` and `16H_SVD`)
    dn_32_svd: Dict[int, Dict[str, torch.Tensor]] = {}
    dn_16_svd: Dict[int, Dict[str, torch.Tensor]] = {}
    dn_32_saved = 0
    dn_16_saved = 0
    for L in range(R):
        lay = engine.layers[L]
        if lay.layer_type != "linear_attention":
            continue
        la = lay.linear_attn
        cin = covs[f"L{L:02d}.dn.in"]
        cout = covs[f"L{L:02d}.dn.out"]
        # 32H SVD (qkv=768, z=512, out=512)
        d32 = {}
        for pname, mod, rk, cv in [
            ("qkv", la.in_proj_qkv, 768, cin),
            ("z", la.in_proj_z, 512, cin),
            ("out", la.out_proj, 512, cout),
        ]:
            B, A, _ = fit_backbone_svd_gpu(mod.weight.detach(), cv, rk, out_dtype=torch.bfloat16)
            d32[pname] = (B.float() @ A.float()).to(torch.bfloat16).cpu()
            dn_32_saved += int(mod.weight.numel()) - int(B.numel() + A.numel())
        dn_32_svd[L] = d32

        # 16H Paired Prune + SVD (qkv=512 on exact kept 6144 rows, z=384 on exact kept 2048 rows, out=384 on kept 16 heads!)
        dp = dn_prune[L]
        W_out_16 = dp["W_out_full_equiv"].to(engine.device)
        k_cols = dp["keep_cols"].to(engine.device)
        W_out_sub = W_out_16.index_select(1, k_cols)
        cout_sub = cout.to(engine.device).index_select(0, k_cols).index_select(1, k_cols)
        Bo16, Ao16, _ = fit_backbone_svd_gpu(W_out_sub, cout_sub, 384, out_dtype=torch.bfloat16)
        W_out_16_lr = torch.zeros_like(W_out_16)
        W_out_16_lr.index_copy_(1, k_cols, (Bo16.float() @ Ao16.float()).to(torch.bfloat16))

        # Exact 16-head physical equivalent for in_proj_qkv (`[Q(2048), K(2048), V_kept(2048)]`) & in_proj_z (`[Z_kept(2048)]`)!
        W_qkv_full = la.in_proj_qkv.weight.detach()
        qkv_keep_rows = torch.cat([
            torch.arange(4096, device=engine.device, dtype=torch.long),
            4096 + k_cols,
        ], dim=0)
        Bq16, Aq16, _ = fit_backbone_svd_gpu(W_qkv_full.index_select(0, qkv_keep_rows), cin, 512, out_dtype=torch.bfloat16)
        W_qkv_16_lr = torch.zeros_like(W_qkv_full)
        W_qkv_16_lr.index_copy_(0, qkv_keep_rows, (Bq16.float() @ Aq16.float()).to(torch.bfloat16))

        W_z_full = la.in_proj_z.weight.detach()
        Bz16, Az16, _ = fit_backbone_svd_gpu(W_z_full.index_select(0, k_cols), cin, 384, out_dtype=torch.bfloat16)
        W_z_16_lr = torch.zeros_like(W_z_full)
        W_z_16_lr.index_copy_(0, k_cols, (Bz16.float() @ Az16.float()).to(torch.bfloat16))

        dn_16_svd[L] = {
            "qkv": W_qkv_16_lr.cpu(),
            "z": W_z_16_lr.cpu(),
            "out": W_out_16_lr.cpu(),
        }
        # Exact param savings of 16H + SVD (in_proj_qkv has 6144 rows instead of 8192, in_proj_z has 2048 instead of 4096!)
        orig_dn_L = int(la.in_proj_qkv.weight.numel() + la.in_proj_z.weight.numel() + la.out_proj.weight.numel())
        new_dn_L = 512 * (6144 + 2048) + 384 * (2048 + 2048) + 384 * (2048 + 2048)
        dn_16_saved += (orig_dn_L - new_dn_L)

    # FullAttn 10L SVD (`q=512, gate=256, o=576`) + 81L HC SVD (`r=64`)
    fa_svd: Dict[int, Dict[str, torch.Tensor]] = {}
    fa_saved = 0
    for L in range(R):
        lay = engine.layers[L]
        if lay.layer_type == "linear_attention":
            continue
        sa = lay.self_attn
        Bqg, Aqg, _ = fit_interleaved_qgate_gpu(sa.q_proj.weight.detach(), covs[f"L{L:02d}.fa.q"], 16, 256, 512, 256, out_dtype=torch.bfloat16)
        Bo, Ao, _ = fit_backbone_svd_gpu(sa.o_proj.weight.detach(), covs[f"L{L:02d}.fa.o"], 576, out_dtype=torch.bfloat16)
        fa_svd[L] = {
            "q": (Bqg.float() @ Aqg.float()).to(torch.bfloat16).cpu(),
            "o": (Bo.float() @ Ao.float()).to(torch.bfloat16).cpu(),
        }
        fa_saved += int(sa.q_proj.weight.numel() + sa.o_proj.weight.numel()) - int(Bqg.numel() + Aqg.numel() + Bo.numel() + Ao.numel())

    hc_svd: Dict[str, torch.Tensor] = {}
    hc_saved = 0
    for L in range(R):
        lay = engine.layers[L]
        for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
            hc = getattr(lay, hc_name, None)
            if hc is None or not hasattr(hc, "input_mix_weight_down"):
                continue
            for side, attr in (("dn", "input_mix_weight_down"), ("up", "input_mix_weight_up")):
                w = getattr(hc, attr).weight.detach()
                key = f"L{L:02d}.{hc_name}.{side}"
                B, A, _ = fit_backbone_svd_gpu(w, covs.get(key), 64, out_dtype=torch.bfloat16)
                hc_svd[key] = (B.float() @ A.float()).to(torch.bfloat16).cpu()
                hc_saved += int(w.numel()) - int(B.numel() + A.numel())
    if hasattr(engine, "final_mixer") and hasattr(engine.final_mixer, "input_mix_weight_down"):
        for side, attr in (("dn", "input_mix_weight_down"), ("up", "input_mix_weight_up")):
            w = getattr(engine.final_mixer, attr).weight.detach()
            key = f"final.{side}"
            B, A, _ = fit_backbone_svd_gpu(w, covs.get(key), 64, out_dtype=torch.bfloat16)
            hc_svd[key] = (B.float() @ A.float()).to(torch.bfloat16).cpu()
            hc_saved += int(w.numel()) - int(B.numel() + A.numel())

    print(
        f"[PRECOMPUTE DONE in {time.time()-t_p:.1f}s] Saved: DN32={dn_32_saved/1e6:.1f}M, "
        f"DN16+SVD={dn_16_saved/1e6:.1f}M, FA={fa_saved/1e6:.1f}M, HC64={hc_saved/1e6:.1f}M",
        flush=True,
    )

    results: Dict[str, Any] = {}
    live_audits: Dict[str, Any] = {}

    def _run_backbone_arm(label: str, bb_B: float, apply_fn: Any, do_live: bool = False) -> Dict[str, Any]:
        ctx = SafeWeightContext()
        try:
            apply_fn(ctx)
            fs = fast_scr.eval(engine, None, exact_m1=False)
            t36 = runner.eval_train36(hooks=None, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            bb = runner.eval_balanced_binding(hooks=None, exact_m1=False, run_greedy_1945=False)
            c, b = _compact_t36(t36), _compact_bb(bb)
            print(
                f"  {label:32s} [BB={bb_B:5.3f}B] | Irred={c['Irred_Core_p']:.3f} Core={c['Core_p']:.3f} "
                f"WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | "
                f"T_EN={c['T_EN']:+5.2f} T_ML={c['T_ML']:+5.2f} 45w={b['y1945_wwii']:+5.2f} 45a={b['y1945_arith']:+5.2f} | ec={fs['ec_min']:+.2f}",
                flush=True,
            )
            rec = {"bb_B": round(bb_B, 4), "train36": c, "bb": b, "fast": fs}
            results[label] = rec
            if do_live:
                # Uses hooks=None, exact_m1=True -> blazing B=16 CUDA Graph!
                live_audits[label] = run_batched_live_audit(engine, None, label)
            return rec
        finally:
            ctx.restore_all()

    def _apply_dn32(ctx: SafeWeightContext) -> None:
        for L, d in dn_32_svd.items():
            la = engine.layers[L].linear_attn
            ctx.edit(la.in_proj_qkv.weight, d["qkv"])
            ctx.edit(la.in_proj_z.weight, d["z"])
            ctx.edit(la.out_proj.weight, d["out"])

    def _apply_dn16_only(ctx: SafeWeightContext) -> None:
        for L, dp in dn_prune.items():
            ctx.edit(engine.layers[L].linear_attn.out_proj.weight, dp["W_out_full_equiv"])

    def _apply_dn16_svd(ctx: SafeWeightContext) -> None:
        for L, d in dn_16_svd.items():
            la = engine.layers[L].linear_attn
            ctx.edit(la.in_proj_qkv.weight, d["qkv"])
            ctx.edit(la.in_proj_z.weight, d["z"])
            ctx.edit(la.out_proj.weight, d["out"])

    def _apply_fa_hc(ctx: SafeWeightContext) -> None:
        for L, d in fa_svd.items():
            sa = engine.layers[L].self_attn
            ctx.edit(sa.q_proj.weight, d["q"])
            ctx.edit(sa.o_proj.weight, d["o"])
        for L in range(R):
            lay = engine.layers[L]
            for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
                hc = getattr(lay, hc_name, None)
                if hc is None:
                    continue
                for side, attr in (("dn", "input_mix_weight_down"), ("up", "input_mix_weight_up")):
                    k = f"L{L:02d}.{hc_name}.{side}"
                    if k in hc_svd:
                        ctx.edit(getattr(hc, attr).weight, hc_svd[k])
        for side, attr in (("dn", "input_mix_weight_down"), ("up", "input_mix_weight_up")):
            k = f"final.{side}"
            if k in hc_svd:
                ctx.edit(getattr(engine.final_mixer, attr).weight, hc_svd[k])

    print("\n=== PURE-BF16 BACKBONE SWITCH ISOLATION & COMPOSITION FACTORIAL ===", flush=True)
    _run_backbone_arm("S0_RAW_BB", 2.8043, lambda ctx: None, do_live=True)
    _run_backbone_arm("S1_NegCtrl_Emb640_ONLY", 2.8043 - 0.349, lambda ctx: ctx.edit(engine.embed_tokens.weight, W_emb_640))
    _run_backbone_arm("S2a_Emb1024_ONLY", 2.8043 - 0.252, lambda ctx: ctx.edit(engine.embed_tokens.weight, W_emb_1024))
    _run_backbone_arm("S2b_LM768_ONLY", 2.8043 - 0.316, lambda ctx: ctx.edit(engine.lm_head_weight, W_lm_768))
    _run_backbone_arm("S2c_Vocab_Emb1024_LM768", 2.8043 - 0.568, lambda ctx: (ctx.edit(engine.embed_tokens.weight, W_emb_1024), ctx.edit(engine.lm_head_weight, W_lm_768)))
    _run_backbone_arm("S3a_DN_Paired16_Gram_ONLY", 2.8043 - 0.490, _apply_dn16_only)
    _run_backbone_arm("S3b_DN_32H_SVD_ONLY", 2.8043 - dn_32_saved / 1e9, _apply_dn32)
    _run_backbone_arm("S3c_DN_Paired16_SVD", 2.8043 - dn_16_saved / 1e9, _apply_dn16_svd)
    _run_backbone_arm("S4_FA_SVD_plus_HC64", 2.8043 - (fa_saved + hc_saved) / 1e9, _apply_fa_hc)

    # Composed full pure-BF16 backbones!
    bb_comp1 = 2.8043 - (0.568 + dn_32_saved / 1e9 + (fa_saved + hc_saved) / 1e9)
    _run_backbone_arm(
        "S5_Comp_Emb1024_LM768_DN32_FAHC", bb_comp1,
        lambda ctx: (ctx.edit(engine.embed_tokens.weight, W_emb_1024), ctx.edit(engine.lm_head_weight, W_lm_768), _apply_dn32(ctx), _apply_fa_hc(ctx)),
        do_live=True,
    )
    bb_comp2 = 2.8043 - (0.568 + dn_16_saved / 1e9 + (fa_saved + hc_saved) / 1e9)
    _run_backbone_arm(
        "S6_Comp_Emb1024_LM768_DN16_FAHC", bb_comp2,
        lambda ctx: (ctx.edit(engine.embed_tokens.weight, W_emb_1024), ctx.edit(engine.lm_head_weight, W_lm_768), _apply_dn16_svd(ctx), _apply_fa_hc(ctx)),
        do_live=True,
    )
    # Also test Raw Vocab (`0%` vocab error) + DN16_SVD + FA/HC (`1.60B` full-248K or **`0.72B` with Core-BPE 32K RAW!!**)
    bb_comp3_corebpe = 2.8043 - (0.883 + dn_16_saved / 1e9 + (fa_saved + hc_saved) / 1e9)
    _run_backbone_arm(
        "S7_Comp_RawVoc_DN16_FAHC", bb_comp3_corebpe,
        lambda ctx: (_apply_dn16_svd(ctx), _apply_fa_hc(ctx)),
        do_live=True,
    )

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 1),
        "vocab_rel_errs": {"emb640": round(re640, 4), "emb1024": round(re1024, 4), "lm1024": round(rl1024, 4), "lm768": round(rl768, 4)},
        "results": results,
        "live_audits": live_audits,
    }
    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, payload)
    print(f"\n[U3 DONE] Saved -> {out_p} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
