#!/usr/bin/env python3
"""Signal-Nature X-Ray & Causal Split Experiment (`sealed_exam/signal_nature_xray_qwen4.py`).

Directly tests the user's core geometric hypothesis on `Qwen/Qwen4-35B-A3B`:
  "Is what a compact unified operator CAN capture vs. CANNOT capture (the uncaptured residual)
   literally the reasoning vs. non-reasoning (memorized encyclopedia) split?"

Single-pass 40-layer streaming design (loads each layer ONCE, 100% blind firewall):
  At every layer `L = 0..39`:
    1. BLIND FIT (Half-A ONLY, 80% train / 20% unseen blind val, ZERO labels, ZERO Half-B/Toy/Holdout):
         - `f_lin(x) = W_univ @ x` (`0.17B` across 40 layers, exact fp64 ridge)
         - `f_curve_small(x) = f_lin(x) + BottleneckSwiGLU(r=512, h=1024)` (`+0.10B` -> `2.08B` backbone)
         - `f_curve_med_raw(x) = f_lin(x) + SwiGLU(h=2048)` (`+0.50B` -> `2.48B` backbone, raw target)
         - `f_curve_med_q95(x) = f_lin(x) + SwiGLU(h=2048)` (`+0.50B` -> `2.48B` backbone, Bet2e q95 target)
    2. FREEZE operators (`eval()`, `no_grad()`), then X-RAY what signal each piece captures on:
         - All 9 `Half-B` rings + Counterfactual vs. Trivia Twins (strictly diagnostic, zero fitting!):
             * Variance explained (`R^2`) & residual energy fraction of `S_lin`, `S_curve`, and `S_res`
               on ALL tokens and specifically on the ANSWER DECISION TOKEN of every ring!
             * Exact cosine overlap between the uncaptured residual `S_res = rt_out - f_curve(x)` and
               the top-5% `Bet2e` positive-gate spikes `S_spike = rt_out - rt_out_q95`!
         - 8 Concrete Human-Readable Toy Pairs (`Peru->Lima` vs `Zorbia`, `France->Paris` vs `Velmar`,
           `x=2->4`, `x=7->19`, Syllogism `No`, Python `13`):
             * Per-prompt energy breakdown (`S_lin`, `S_curve`, `S_res`) + cumulative direct logit-lens
               push toward the true answer from `S_lin` vs `S_curve` vs `S_res`!
    3. CAUSAL SPLIT PROOF (9 parallel `Half-B` streams, healthy `PLE ON`, `no_dc`, `0` Holdout touched):
         - `Base_56B_PLE_ON` (untouched reference)
         - `Split_A1_OnlyLinear_1.98B` (`rt_out -> S_lin`)
         - `Split_B1_OnlyResidual_NoLinear` (`rt_out -> rt_out - S_lin`, reverse test!)
         - `Split_A2_UnivCurved_Small_2.08B` (`rt_out -> f_curve_small`)
         - `Split_A3_UnivCurved_MedRaw_2.48B` (`rt_out -> f_curve_med_raw`)
         - `Split_A4_UnivCurved_MedQ95_2.48B` (`rt_out -> f_curve_med_q95`)
         - `Split_B2_OnlyResidual_NoCurved` (`rt_out -> rt_out - f_curve_med_raw`, smoking-gun reverse test!)
         - `Split_C_CurvedEarly_LinLate_2.23B` (`L0..19: f_curve_med_q95`, `L20..39: S_lin`)
         - `Split_D_LinearPlusQ95Residual` (`rt_out -> S_lin + (rt_out_q95 - S_lin_on_q95)` diagnostic!)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEALED_DIR = Path(__file__).resolve().parent
CANVAS_DIR = SEALED_DIR.parent
BOUNDARY_DIR = CANVAS_DIR / "boundary"
for _p in (str(CANVAS_DIR), str(BOUNDARY_DIR), str(SEALED_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bookmark_microscope_qwen4 import TOY_BOOKMARK_PROMPTS  # noqa: E402
from breakthrough_operators_qwen4 import fit_blind_universal_linear  # noqa: E402
from run_qwen4_breakthrough_bets import _run_experts_custom, _score_non_markdown_extra  # noqa: E402
from stage_and_probe_qwen4 import (  # noqa: E402
    _atomic_json_save,
    _score_logits_half_b,
    compute_qwen4_ngram_ids,
    get_chat_prefix_len,
    load_qwen4_tokenizer,
    load_tensors_by_prefix,
    resolve_device_and_dtype,
    select_stratified_prompts,
    set_exact_det,
    sharded_ngram_gather_multi,
    tokenize_batch,
)


class ResidualBottleneckSwiGLU(nn.Module):
    """Ultra-compact universal nonlinear residual operator: `RMSNorm(x) -> r_mid -> SwiGLU(h) -> r_mid -> D`."""

    def __init__(self, d_model: int, r_mid: int = 512, h_dim: int = 1024) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, r_mid, bias=False)
        self.gate_up = nn.Linear(r_mid, 2 * h_dim, bias=False)
        self.down = nn.Linear(h_dim, r_mid, bias=False)
        self.out_proj = nn.Linear(r_mid, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)  # starts at exact 0 residual with healthy upstream gradients!

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.in_proj(self.norm(x))
        g, u = self.gate_up(z).chunk(2, dim=-1)
        return self.out_proj(self.down(F.silu(g) * u))


class ResidualUniversalSwiGLU(nn.Module):
    """Single dense universal SwiGLU residual operator replacing 256 fragmented MoE Parents."""

    def __init__(self, d_model: int, h_dim: int = 2048) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.gate_up = nn.Linear(d_model, 2 * h_dim, bias=False)
        self.down = nn.Linear(h_dim, d_model, bias=False)
        nn.init.zeros_(self.down.weight)  # starts at exact 0 residual with healthy upstream gradients!

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.gate_up(self.norm(x)).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


def fit_blind_curved_residual(
    model: nn.Module,
    x_tr: torch.Tensor,         # [N_tr, D] fp32 on GPU (blind Half-A train 80%)
    res_tr: torch.Tensor,       # [N_tr, D] fp32 on GPU (y - W_univ @ x)
    x_va: torch.Tensor,         # [N_va, D] fp32 on GPU (blind Half-A val 20%)
    res_va: torch.Tensor,       # [N_va, D] fp32 on GPU
    y_tr_energy: float,         # ||y_tr||_F^2 for total R^2 reporting
    y_va_energy: float,         # ||y_va||_F^2 for total R^2 reporting
    epochs: int = 28,
    batch_size: int = 2048,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
) -> Dict[str, float]:
    """Deterministic AdamW fit of nonlinear residual on blind Half-A with strict val early-stopping."""
    dev = x_tr.device
    model = model.to(device=dev, dtype=torch.float32).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    N_tr = x_tr.shape[0]
    best_val_loss = float((res_va.pow(2).sum()).item())
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    gen = torch.Generator(device=dev)
    gen.manual_seed(0)

    for ep in range(epochs):
        perm = torch.randperm(N_tr, generator=gen, device=dev)
        model.train()
        for i0 in range(0, N_tr, batch_size):
            idx = perm[i0 : i0 + batch_size]
            xb = x_tr[idx]
            tb = res_tr[idx]
            pred = model(xb)
            loss = F.mse_loss(pred, tb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if (ep + 1) % 4 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                pv = model(x_va)
                vl = float(((res_va - pv) ** 2).sum().item())
                if vl < best_val_loss:
                    best_val_loss = vl
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        tr_err = float(((res_tr - model(x_tr)) ** 2).sum().item())
        va_err = float(((res_va - model(x_va)) ** 2).sum().item())
        res_va_en = max(float((res_va ** 2).sum().item()), 1e-12)
    return {
        "r2_train_total": 1.0 - tr_err / max(y_tr_energy, 1e-12),
        "r2_val_total": 1.0 - va_err / max(y_va_energy, 1e-12),
        "r2_val_residual": 1.0 - va_err / res_va_en,
    }


@torch.no_grad()
def compute_q95_caps_and_outputs(
    experts: Any,
    x_flat: torch.Tensor,  # [N, D]
    se: torch.Tensor,      # [N, K]
    rw: torch.Tensor,      # [N, K]
    q: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute blind Half-A per-Child positive-gate q95 caps `[P, C]` AND exact `rt_out_q95 [N, D]`."""
    P = int(experts.num_experts)
    C = int(experts.down_proj.shape[2])
    dev = x_flat.device
    caps = torch.zeros((P, C), dtype=x_flat.dtype, device=dev)
    rt_q95 = torch.zeros_like(x_flat)
    unique_e = torch.unique(se)
    for eid_t in unique_e:
        eid = int(eid_t.item())
        if eid < 0 or eid >= P:
            continue
        tok_idx, top_pos = torch.where(se == eid)
        n_e = int(tok_idx.numel())
        if n_e == 0:
            continue
        xe = x_flat[tok_idx]
        gate, up = F.linear(xe, experts.gate_up_proj[eid]).chunk(2, dim=-1)
        g_pos = gate.float().clamp_min(0.0)
        if n_e >= 8:
            cap_e = torch.quantile(g_pos, q, dim=0).to(gate.dtype)
        else:
            cap_e = g_pos.max(dim=0).values.to(gate.dtype)
        caps[eid] = cap_e
        gate_c = torch.minimum(gate, cap_e.unsqueeze(0))
        act = experts.act_fn(gate_c) * up
        ye = F.linear(act, experts.down_proj[eid]) * rw[tok_idx, top_pos].unsqueeze(-1).to(gate.dtype)
        rt_q95.index_add_(0, tok_idx, ye.to(rt_q95.dtype))
    return caps, rt_q95


def run_smoke_test() -> None:
    """Verify both blind curved fitters reduce unseen val residual error deterministically on synthetic nonlinear map."""
    set_exact_det()
    N, D = 1024, 32
    x = torch.randn(N, D)
    W_lin = torch.randn(D, D) * 0.25
    # True low-rank nonlinear signal (e.g. rank-8 quadratic/SwiGLU interaction)
    U_in = torch.randn(8, D) * 0.5
    z = x @ U_in.T
    W_d = torch.randn(D, 8) * 0.5
    y = x @ W_lin.T + (F.silu(z) * z) @ W_d.T

    x_tr, x_va = x[:800], x[800:]
    y_tr, y_va = y[:800], y[800:]
    W_hat_np, _ = fit_blind_universal_linear(x_tr, y_tr, ridge_rel=1e-2)
    W_hat = torch.from_numpy(W_hat_np).float()
    res_tr = y_tr - x_tr @ W_hat.T
    res_va = y_va - x_va @ W_hat.T
    r2_lin_va = 1.0 - float(res_va.pow(2).sum().item()) / float(y_va.pow(2).sum().item())

    m1 = ResidualBottleneckSwiGLU(D, r_mid=16, h_dim=48)
    s1 = fit_blind_curved_residual(
        m1, x_tr, res_tr, x_va, res_va,
        float(y_tr.pow(2).sum().item()), float(y_va.pow(2).sum().item()),
        epochs=40, batch_size=128, lr=5e-3,
    )
    m2 = ResidualUniversalSwiGLU(D, h_dim=64)
    s2 = fit_blind_curved_residual(
        m2, x_tr, res_tr, x_va, res_va,
        float(y_tr.pow(2).sum().item()), float(y_va.pow(2).sum().item()),
        epochs=40, batch_size=128, lr=5e-3,
    )
    assert s1["r2_val_total"] > r2_lin_va + 0.15, f"Bottleneck gain too small: lin={r2_lin_va:.3f} curve={s1['r2_val_total']:.3f}"
    assert s2["r2_val_total"] > r2_lin_va + 0.15, f"Universal gain too small: lin={r2_lin_va:.3f} curve={s2['r2_val_total']:.3f}"
    print(
        f"[signal_nature_xray SMOKE PASS] lin_val_R2={r2_lin_va:.3f} -> "
        f"bottleneck_R2={s1['r2_val_total']:.3f} | univ_swiglu_R2={s2['r2_val_total']:.3f}"
    )


@torch.no_grad()
def run_signal_xray(args: argparse.Namespace) -> None:
    set_exact_det()
    dev, dtype, use_bf16 = resolve_device_and_dtype()
    t0 = time.time()
    print(f"[signal-xray] dev={dev} dtype={dtype} bf16={use_bf16}", flush=True)

    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextDecoderLayer,
        Qwen4MoeTextGatedResidual,
        Qwen4MoeTextNGramEmbedding,
        Qwen4MoeTextRotaryEmbedding,
        _build_layer_multipliers,
        _find_nth_prime_after,
    )

    cache_dir = Path(args.cache_dir)
    raw_cfg = json.loads((cache_dir / "config.json").read_text(encoding="utf-8"))
    wm = json.loads((cache_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    text_cfg = Qwen4MoeTextConfig(**raw_cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    tokenizer = load_qwen4_tokenizer(cache_dir)
    prefix_len = get_chat_prefix_len(tokenizer)

    # STRICT FIREWALL: Half-A = blind fitting ONLY (80/20 split); Half-B + Toy = strictly frozen X-ray & causal eval; Holdout = 0!
    prompts_a, prompts_b, rings = select_stratified_prompts(
        Path(args.suite_path), per_ring_a=args.per_ring_a, per_ring_b=args.per_ring_b
    )
    ids_a, mask_a, last_a, _ = tokenize_batch(tokenizer, prompts_a, max_len=args.max_len)
    ids_b, mask_b, last_b, ans_b = tokenize_batch(tokenizer, prompts_b, max_len=args.max_len)
    ids_toy, mask_toy, last_toy, ans_toy = tokenize_batch(tokenizer, TOY_BOOKMARK_PROMPTS, max_len=args.max_len)
    Ba, Ta = ids_a.shape
    Bb, Tb = ids_b.shape
    Bt, Tt = ids_toy.shape
    R = text_cfg.num_hidden_layers       # 40
    D = text_cfg.hidden_size             # 2048
    HC = text_cfg.hc_count               # 4
    mb = int(args.micro_batch)
    print(f"[signal-xray] Firewall OK: Half-A=({Ba},{Ta}) | Half-B=({Bb},{Tb}) | Toy=({Bt},{Tt}) | Holdout=0", flush=True)

    # Deterministic 80/20 prompt-level blind split INSIDE Half-A (every 5th prompt = blind val, 0 leakage!)
    is_val_prompt_a = (torch.arange(Ba) % 5 == 0)
    pos_a = torch.arange(Ta).unsqueeze(0).expand(Ba, Ta)
    nonsink_a = mask_a.bool() & (pos_a >= max(1, prefix_len))
    tr_tok_mask_a = nonsink_a & (~is_val_prompt_a).unsqueeze(1)
    va_tok_mask_a = nonsink_a & is_val_prompt_a.unsqueeze(1)
    n_tr_a = int(tr_tok_mask_a.sum().item())
    n_va_a = int(va_tok_mask_a.sum().item())
    print(f"[signal-xray] Blind Half-A tokens: train={n_tr_a}, val={n_va_a}", flush=True)

    pos_b = torch.arange(Tb).unsqueeze(0).expand(Bb, Tb)
    nonsink_b = mask_b.bool() & (pos_b >= max(1, prefix_len))
    dec_b = pos_b == last_b.unsqueeze(1)
    # Map each Half-B prompt to ring index & twin category for clean diagnostic aggregation
    ring_to_idx = {r: i for i, r in enumerate(rings)}
    prompt_ring_idx_b = np.array([ring_to_idx[p["ring"]] for p in prompts_b], dtype=np.int32)
    is_cf_twin_b = np.array([bool(p.get("is_counterfactual", False)) or "counterfactual" in str(p.get("subfamily", "")).lower() for p in prompts_b], dtype=bool)
    is_triv_twin_b = np.array([p["ring"] == "ring4_encyclopedia" and "twin" in str(p.get("subfamily", "")).lower() for p in prompts_b], dtype=bool)

    # Embed all streams once on GPU
    emb_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.embed_tokens.weight"], device=str(dev))
    w_emb = emb_sd["model.language_model.embed_tokens.weight"].to(device=dev, dtype=dtype)
    h_a = F.embedding(ids_a.to(dev), w_emb).repeat(1, 1, HC)
    h_b_base = F.embedding(ids_b.to(dev), w_emb).repeat(1, 1, HC)
    h_toy = F.embedding(ids_toy.to(dev), w_emb).repeat(1, 1, HC)
    del w_emb, emb_sd

    # Preload final mixer & lm_head weights for exact direct logit-lens attribution on the 8 toy prompts!
    tail_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.hyper_connection_mixer.", "lm_head.weight"], device=str(dev))
    mixer = Qwen4MoeTextGatedResidual(text_cfg, use_combine=False)
    mixer.load_state_dict(
        {k[len("model.language_model.hyper_connection_mixer.") :]: v for k, v in tail_sd.items() if k.startswith("model.language_model.hyper_connection_mixer.")},
        strict=True,
    )
    mixer = mixer.to(device=dev, dtype=dtype).eval()
    lm_w = tail_sd["lm_head.weight"].to(device=dev, dtype=dtype)
    del tail_sd
    torch.cuda.empty_cache()

    # Exact answer token embedding direction in lm_head for each of the 8 toy prompts
    toy_ans_ids = [ans_toy[i][0] for i in range(Bt)]
    toy_ans_dirs = lm_w[torch.tensor(toy_ans_ids, device=dev)].float()  # [Bt, D]

    variant_names: List[str] = [
        "Base_56B_PLE_ON",
        "Split_A1_OnlyLinear_1.98B",
        "Split_B1_OnlyResidual_NoLinear",
        "Split_A2_UnivCurved_Small_2.08B",
        "Split_A3_UnivCurved_MedRaw_2.48B",
        "Split_A4_UnivCurved_MedQ95_2.48B",
        "Split_B2_OnlyResidual_NoCurved",
        "Split_C_CurvedEarly_LinLate_2.23B",
        "Split_D_LinearPlusQ95Residual",
    ]
    streams_b: Dict[str, torch.Tensor] = {vn: h_b_base.clone() for vn in variant_names}

    rotary = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device=dev)

    def _make_pe(Bx: int, Tx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(Tx, device=dev).view(1, 1, -1).expand(3, Bx, -1)
        dx = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
        pe = rotary(dx, pos)
        return (pe[0], pe[1])

    pe_a = _make_pe(Ba, Ta)
    pe_b = _make_pe(Bb, Tb)
    pe_toy = _make_pe(Bt, Tt)
    del rotary

    def _make_mb_masks(mask_sub: torch.Tensor) -> Tuple[Any, Optional[torch.Tensor]]:
        Bx, Tx = mask_sub.shape
        dx = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
        mk = {"config": text_cfg, "inputs_embeds": dx, "attention_mask": mask_sub.to(dev), "cache": None}
        return create_compression_mask(**mk), create_recurrent_attention_mask(**mk)

    # Diagnostic accumulators across all 40 layers
    n_rings = len(rings)
    # Per-ring (all non-sink tokens AND decision-tip tokens): accumulate ||y||^2, ||y-lin||^2, ||y-curve||^2, ||y-q95||^2
    ring_all_stats = np.zeros((R, n_rings, 5), dtype=np.float64)  # [y2, err_lin2, err_sm2, err_med2, spike2]
    ring_dec_stats = np.zeros((R, n_rings, 5), dtype=np.float64)
    # Cosine between S_spike = (rt_out - rt_out_q95) and [S_lin, S_curve, S_res] on Half-B!
    spike_align_per_layer = np.zeros((R, 4), dtype=np.float64)    # [cos(spike, lin), cos(spike, curve), cos(spike, res), spike_en_frac]
    blind_val_log: List[Dict[str, Any]] = []

    # Per-toy accumulators across layers [R, Bt]
    toy_lin_frac = np.zeros((R, Bt), dtype=np.float64)
    toy_curve_frac = np.zeros((R, Bt), dtype=np.float64)
    toy_res_frac = np.zeros((R, Bt), dtype=np.float64)
    toy_spike_frac = np.zeros((R, Bt), dtype=np.float64)
    toy_logit_lin = np.zeros((R, Bt), dtype=np.float64)
    toy_logit_curve = np.zeros((R, Bt), dtype=np.float64)
    toy_logit_res = np.zeros((R, Bt), dtype=np.float64)
    toy_logit_spike = np.zeros((R, Bt), dtype=np.float64)

    for L in range(R):
        tl = time.time()
        prefix = f"model.language_model.layers.{L}."
        sd_raw = load_tensors_by_prefix(cache_dir, wm, [prefix], device=str(dev))
        sd_local = {
            k[len(prefix) :]: (v if ("A_log" in k or "dt_bias" in k) else v.to(dtype=dtype))
            for k, v in sd_raw.items()
        }
        del sd_raw

        with torch.device("meta"):
            layer = Qwen4MoeTextDecoderLayer(text_cfg, layer_idx=L)
        if layer.ple is not None:
            layer.ple.ple_embedding = None
        layer.load_state_dict(sd_local, strict=False, assign=True)
        layer.eval()
        del sd_local

        # Layer 1 PLE (`20.5B` N-gram table) — apply to ALL streams (Half-A, Toy, and all 9 Half-B variants!)
        if layer.ple is not None:
            out_dir_p = Path(args.out_dir)
            ng_emb_a, ng_emb_b, ng_emb_toy = None, None, None
            for cand in sorted(out_dir_p.glob("ple_emb_*.pt")):
                blob = torch.load(cand, map_location="cpu", weights_only=True)
                if ng_emb_a is None and "a" in blob and tuple(blob["a"].shape[:2]) == (Ba, Ta):
                    ng_emb_a = blob["a"].to(dtype)
                    print(f"[L{L:02d}] Reused cached Half-A PLE from {cand.name}", flush=True)
                if ng_emb_b is None and "b" in blob and tuple(blob["b"].shape[:2]) == (Bb, Tb):
                    ng_emb_b = blob["b"].to(dtype)
                    print(f"[L{L:02d}] Reused cached Half-B PLE from {cand.name}", flush=True)
                if ng_emb_toy is None and "toy" in blob and tuple(blob["toy"].shape[:2]) == (Bt, Tt):
                    ng_emb_toy = blob["toy"].to(dtype)
                    print(f"[L{L:02d}] Reused cached Toy PLE from {cand.name}", flush=True)

            if ng_emb_a is None or ng_emb_b is None or ng_emb_toy is None:
                ple_helper = object.__new__(Qwen4MoeTextNGramEmbedding)
                ple_helper.layer_idx = L
                ple_helper.ngram_size = text_cfg.ngram_size
                ple_helper.context_len = text_cfg.ngram_size - 1
                ple_helper.heads_per_ngram = text_cfg.heads_per_ngram
                ple_helper.ngram_heads = (text_cfg.ngram_size - 1) * text_cfg.heads_per_ngram
                ple_helper.ple_layer_index = text_cfg.ple_layer_ids.index(L + 1)
                ple_helper.unigram_vocab_size = text_cfg.vocab_size
                ple_helper.ngram_vocab_size_base = text_cfg.ngram_vocab_size_base
                ple_helper.seed = text_cfg.seed
                ple_helper.eos_token_id = text_cfg.eos_token_id[0] if isinstance(text_cfg.eos_token_id, list) else text_cfg.eos_token_id
                hv, ho, tot = [], [], 0
                for hi in range(ple_helper.ngram_heads):
                    sz = _find_nth_prime_after(ple_helper.ngram_vocab_size_base - 1, ple_helper.ple_layer_index * ple_helper.ngram_heads + hi + 1)
                    hv.append(sz)
                    ho.append(tot)
                    tot += sz
                lm_key = f"{prefix}ple.ple_embedding.layer_multipliers"
                if lm_key in wm:
                    ple_helper.layer_multipliers = load_tensors_by_prefix(cache_dir, wm, [lm_key], exclude_substrings=())[lm_key].cpu().long()
                else:
                    ple_helper.layer_multipliers = _build_layer_multipliers(
                        ple_helper.unigram_vocab_size, ple_helper.ngram_size, ple_helper.ple_layer_index, ple_helper.seed
                    )
                ple_helper.ngram_heads_vocab_sizes = torch.tensor(hv, dtype=torch.long)
                ple_helper.ngram_heads_offsets = torch.tensor(ho, dtype=torch.long)
                ple_helper._shift_right_ignore_eos = Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos.__get__(ple_helper)
                n_parts = int(text_cfg.split_ngram_parts)
                shard_specs = [
                    (cache_dir / wm[f"{prefix}ple.ple_embedding.ngram_embedding.shard_{sk}.weight"], f"{prefix}ple.ple_embedding.ngram_embedding.shard_{sk}.weight")
                    for sk in range(n_parts)
                ]
                need_ids, need_masks, need_keys = [], [], []
                if ng_emb_a is None:
                    need_ids.append(compute_qwen4_ngram_ids(ple_helper, ids_a, conv_mask=mask_a.bool(), eos_token_id=ple_helper.eos_token_id))
                    need_masks.append(mask_a.bool())
                    need_keys.append("a")
                if ng_emb_b is None:
                    need_ids.append(compute_qwen4_ngram_ids(ple_helper, ids_b, conv_mask=mask_b.bool(), eos_token_id=ple_helper.eos_token_id))
                    need_masks.append(mask_b.bool())
                    need_keys.append("b")
                if ng_emb_toy is None:
                    need_ids.append(compute_qwen4_ngram_ids(ple_helper, ids_toy, conv_mask=mask_toy.bool(), eos_token_id=ple_helper.eos_token_id))
                    need_masks.append(mask_toy.bool())
                    need_keys.append("toy")
                gathered = sharded_ngram_gather_multi(need_ids, need_masks, shard_specs, dtype=dtype)
                for k_, g_ in zip(need_keys, gathered):
                    if k_ == "a":
                        ng_emb_a = g_
                    elif k_ == "b":
                        ng_emb_b = g_
                    else:
                        ng_emb_toy = g_

            def _apply_ple(h_buf: torch.Tensor, ng_e: torch.Tensor, m_x: torch.Tensor) -> None:
                ple_m = layer.ple
                Bx = h_buf.shape[0]
                for i0 in range(0, Bx, mb):
                    i1 = min(i0 + mb, Bx)
                    hx = h_buf[i0:i1].to(dev)
                    ex = ng_e[i0:i1].to(dev)
                    _, cm_sub = _make_mb_masks(m_x[i0:i1])
                    key_n = ple_m.norm_key(ple_m.key_proj(ex)).unflatten(-1, (HC, D))
                    val = ple_m.value_proj(ex)
                    q_n = ple_m.norm_query(hx).unflatten(-1, (HC, D))
                    gate = (key_n * q_n).sum(dim=-1, keepdim=True) / math.sqrt(D)
                    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                    gv = torch.sigmoid(gate) * val.unsqueeze(-2)
                    gv_n = ple_m.norm_conv(gv.flatten(-2))
                    gv_f = gv.flatten(-2)
                    if cm_sub is not None:
                        gv_f = gv_f * cm_sub.unsqueeze(-1).to(gv_f.dtype)
                        gv_n = gv_n * cm_sub.unsqueeze(-1).to(gv_n.dtype)
                    h_buf[i0:i1] = hx + gv_f + ple_m._short_conv(gv_n, None)

            assert ng_emb_a is not None and ng_emb_b is not None and ng_emb_toy is not None
            _apply_ple(h_a, ng_emb_a, mask_a)
            _apply_ple(h_toy, ng_emb_toy, mask_toy)
            for vn in variant_names:
                _apply_ple(streams_b[vn], ng_emb_b, mask_b)
            del ng_emb_a, ng_emb_b, ng_emb_toy
            layer.ple = None

        is_full = layer.layer_type != "linear_attention"

        # ======================================================================
        # STEP 1: STRICTLY BLIND HALF-A FORWARD & UNIFIED OPERATOR FITTING
        # ======================================================================
        x_tr_a = torch.empty((n_tr_a, D), dtype=torch.float32, device=dev)
        y_tr_a = torch.empty((n_tr_a, D), dtype=torch.float32, device=dev)
        x_va_a = torch.empty((n_va_a, D), dtype=torch.float32, device=dev)
        y_va_a = torch.empty((n_va_a, D), dtype=torch.float32, device=dev)
        m_in_ns_all_a = torch.empty((n_tr_a + n_va_a, D), dtype=dtype, device=dev)
        se_ns_all_a = torch.empty((n_tr_a + n_va_a, layer.mlp.gate.top_k), dtype=torch.long, device=dev)
        rw_ns_all_a = torch.empty((n_tr_a + n_va_a, layer.mlp.gate.top_k), dtype=dtype, device=dev)
        is_tr_ns_a = torch.zeros(n_tr_a + n_va_a, dtype=torch.bool, device=dev)

        p_tr, p_va, p_all = 0, 0, 0
        for i0 in range(0, Ba, mb):
            i1 = min(i0 + mb, Ba)
            B_sub = i1 - i0
            hx = h_a[i0:i1].to(dev)
            pe_sub = (pe_a[0][i0:i1].to(dev), pe_a[1][i0:i1].to(dev))
            idx_sub, cm_sub = _make_mb_masks(mask_a[i0:i1])

            a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
            if is_full:
                a_out, _ = layer.self_attn(a_in, pe_sub, attention_mask=idx_sub, cache=None)
            else:
                a_out = layer.linear_attn(a_in, cache=None, attention_mask=cm_sub)
            h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_post_a)
            m_flat = m_in.view(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            _, rw, se = layer.mlp.gate(m_flat)
            rt_o = layer.mlp.experts(m_flat, se, rw)
            m_out = (rt_o + sh_o).view(B_sub, Ta, D)
            h_a[i0:i1] = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

            rt_3d = rt_o.view(B_sub, Ta, D)
            se_3d = se.view(B_sub, Ta, -1)
            rw_3d = rw.view(B_sub, Ta, -1)
            tr_m = tr_tok_mask_a[i0:i1].to(dev)
            va_m = va_tok_mask_a[i0:i1].to(dev)
            ns_m = nonsink_a[i0:i1].to(dev)

            ntr = int(tr_m.sum().item())
            if ntr > 0:
                x_tr_a[p_tr : p_tr + ntr] = m_in[tr_m].float()
                y_tr_a[p_tr : p_tr + ntr] = rt_3d[tr_m].float()
                p_tr += ntr
            nva = int(va_m.sum().item())
            if nva > 0:
                x_va_a[p_va : p_va + nva] = m_in[va_m].float()
                y_va_a[p_va : p_va + nva] = rt_3d[va_m].float()
                p_va += nva
            nns = int(ns_m.sum().item())
            if nns > 0:
                m_in_ns_all_a[p_all : p_all + nns] = m_in[ns_m]
                se_ns_all_a[p_all : p_all + nns] = se_3d[ns_m].long()
                rw_ns_all_a[p_all : p_all + nns] = rw_3d[ns_m].to(dtype)
                is_tr_ns_a[p_all : p_all + nns] = tr_m[ns_m]
                p_all += nns

        assert p_tr == n_tr_a and p_va == n_va_a and p_all == n_tr_a + n_va_a

        # Compute blind Half-A Bet2e q95 caps + spike-shaved targets `rt_q95_a`
        caps_q95_L, rt_q95_all_a = compute_q95_caps_and_outputs(
            layer.mlp.experts, m_in_ns_all_a, se_ns_all_a, rw_ns_all_a, q=0.95
        )
        y_q95_tr_a = rt_q95_all_a[is_tr_ns_a].float()
        y_q95_va_a = rt_q95_all_a[~is_tr_ns_a].float()
        del m_in_ns_all_a, se_ns_all_a, rw_ns_all_a, rt_q95_all_a, is_tr_ns_a

        # 1a. Blind Universal Linear Operator (fit strictly on Half-A 80% train, eval on 20% blind val!)
        w_lin_np, r2_lin_tr = fit_blind_universal_linear(x_tr_a, y_tr_a, ridge_rel=1e-2)
        w_lin_f32 = torch.from_numpy(w_lin_np).to(device=dev, dtype=torch.float32)
        w_lin_q95_np, _ = fit_blind_universal_linear(x_tr_a, y_q95_tr_a, ridge_rel=1e-2)
        w_lin_q95_f32 = torch.from_numpy(w_lin_q95_np).to(device=dev, dtype=torch.float32)

        res_tr_raw = y_tr_a - F.linear(x_tr_a, w_lin_f32)
        res_va_raw = y_va_a - F.linear(x_va_a, w_lin_f32)
        res_tr_q95 = y_q95_tr_a - F.linear(x_tr_a, w_lin_q95_f32)
        res_va_q95 = y_q95_va_a - F.linear(x_va_a, w_lin_q95_f32)

        y_tr_en = float(y_tr_a.pow(2).sum().item())
        y_va_en = float(y_va_a.pow(2).sum().item())
        yq_tr_en = float(y_q95_tr_a.pow(2).sum().item())
        yq_va_en = float(y_q95_va_a.pow(2).sum().item())
        r2_lin_va = 1.0 - float(res_va_raw.pow(2).sum().item()) / max(y_va_en, 1e-12)

        # 1b. Fit 3 compact blind curved residual operators (strictly on Half-A 80/20, enable grad locally!)
        with torch.enable_grad():
            f_sm = ResidualBottleneckSwiGLU(D, r_mid=512, h_dim=1024)
            st_sm = fit_blind_curved_residual(f_sm, x_tr_a, res_tr_raw, x_va_a, res_va_raw, y_tr_en, y_va_en, epochs=args.fit_epochs)

            f_med_raw = ResidualUniversalSwiGLU(D, h_dim=2048)
            st_med_raw = fit_blind_curved_residual(f_med_raw, x_tr_a, res_tr_raw, x_va_a, res_va_raw, y_tr_en, y_va_en, epochs=args.fit_epochs)

            f_med_q95 = ResidualUniversalSwiGLU(D, h_dim=2048)
            st_med_q95 = fit_blind_curved_residual(f_med_q95, x_tr_a, res_tr_q95, x_va_a, res_va_q95, yq_tr_en, yq_va_en, epochs=args.fit_epochs)

        f_sm.eval()
        f_med_raw.eval()
        f_med_q95.eval()
        blind_val_log.append({
            "layer": L,
            "lin_r2_tr": round(r2_lin_tr, 4),
            "lin_r2_va": round(r2_lin_va, 4),
            "sm_r2_va": round(st_sm["r2_val_total"], 4),
            "med_raw_r2_va": round(st_med_raw["r2_val_total"], 4),
            "med_q95_r2_va": round(st_med_q95["r2_val_total"], 4),
            "med_raw_res_r2_va": round(st_med_raw["r2_val_residual"], 4),
        })
        del x_tr_a, y_tr_a, x_va_a, y_va_a, y_q95_tr_a, y_q95_va_a, res_tr_raw, res_va_raw, res_tr_q95, res_va_q95

        # ======================================================================
        # STEP 2: FROZEN SIGNAL-NATURE X-RAY ON 8 CONCRETE TOY PAIRS
        # ======================================================================
        idx_toy_m, cm_toy_m = _make_mb_masks(mask_toy)
        a_in_t, hyper_at, a_inj_t = layer.attn_hyper_connection(h_toy)
        if is_full:
            a_out_t, _ = layer.self_attn(a_in_t, pe_toy, attention_mask=idx_toy_m, cache=None)
        else:
            a_out_t = layer.linear_attn(a_in_t, cache=None, attention_mask=cm_toy_m)
        h_post_at = hyper_at + (a_out_t.unsqueeze(-2) * a_inj_t.unsqueeze(-1)).flatten(-2)
        m_in_t, hyper_mt, m_inj_t = layer.mlp_hyper_connection(h_post_at)
        m_flat_t = m_in_t.view(-1, D)
        sh_t = F.sigmoid(layer.mlp.shared_expert_gate(m_flat_t)) * layer.mlp.shared_expert(m_flat_t)
        _, rw_t, se_t = layer.mlp.gate(m_flat_t)
        rt_t = layer.mlp.experts(m_flat_t, se_t, rw_t)
        rt_t_q95 = _run_experts_custom(layer.mlp.experts, m_flat_t, se_t.long(), rw_t, sign_mode="cap_blind_q95", gate_cap_pc=caps_q95_L)

        # Evaluate frozen signal decomposition at the ANSWER DECISION STEP of each toy prompt!
        b_ar_t = torch.arange(Bt, device=dev)
        dec_pos_t = last_toy.to(dev)
        x_dec_t = m_in_t[b_ar_t, dec_pos_t].float()                # [Bt, D]
        y_dec_t = rt_t.view(Bt, Tt, D)[b_ar_t, dec_pos_t].float()  # [Bt, D]
        yq_dec_t = rt_t_q95.view(Bt, Tt, D)[b_ar_t, dec_pos_t].float()
        s_lin_t = F.linear(x_dec_t, w_lin_f32)
        s_crv_t = f_med_raw(x_dec_t)
        s_res_t = y_dec_t - (s_lin_t + s_crv_t)
        s_spk_t = y_dec_t - yq_dec_t

        y_en_t = y_dec_t.pow(2).sum(dim=-1).clamp_min(1e-12)
        # Variance explained increments & residual share on each toy decision token
        err_lin_t = (y_dec_t - s_lin_t).pow(2).sum(dim=-1)
        err_tot_t = s_res_t.pow(2).sum(dim=-1)
        toy_lin_frac[L] = (1.0 - err_lin_t / y_en_t).cpu().numpy()
        toy_curve_frac[L] = ((err_lin_t - err_tot_t) / y_en_t).cpu().numpy()
        toy_res_frac[L] = (err_tot_t / y_en_t).cpu().numpy()
        toy_spike_frac[L] = (s_spk_t.pow(2).sum(dim=-1) / y_en_t).cpu().numpy()

        # Direct logit-lens push toward the exact true answer from each component (scaled by mean HC inj!)
        inj_scale_t = m_inj_t[b_ar_t, dec_pos_t].float().mean(dim=-1, keepdim=True)  # [Bt, 1]
        toy_logit_lin[L] = ((s_lin_t * inj_scale_t) * toy_ans_dirs).sum(dim=-1).cpu().numpy()
        toy_logit_curve[L] = ((s_crv_t * inj_scale_t) * toy_ans_dirs).sum(dim=-1).cpu().numpy()
        toy_logit_res[L] = ((s_res_t * inj_scale_t) * toy_ans_dirs).sum(dim=-1).cpu().numpy()
        toy_logit_spike[L] = ((s_spk_t * inj_scale_t) * toy_ans_dirs).sum(dim=-1).cpu().numpy()

        h_toy = hyper_mt + ((rt_t + sh_t).view(Bt, Tt, D).unsqueeze(-2) * m_inj_t.unsqueeze(-1)).flatten(-2)
        del rt_t, rt_t_q95, sh_t, m_in_t, m_flat_t

        # ======================================================================
        # STEP 3: FROZEN HALF-B X-RAY + 9-VARIANT CAUSAL SPLIT SWEEP
        # ======================================================================
        w_lin_dt = w_lin_f32.to(dtype)
        w_lin_q95_dt = w_lin_q95_f32.to(dtype)
        # Accumulate global Half-B spike-vs-residual cosine alignment at layer L
        spk_dot = np.zeros(3, dtype=np.float64)
        spk_n2 = 0.0
        comp_n2 = np.zeros(3, dtype=np.float64)
        tot_y2_L = 0.0

        for vn in variant_names:
            h_buf = streams_b[vn]
            for i0 in range(0, Bb, mb):
                i1 = min(i0 + mb, Bb)
                B_sub = i1 - i0
                hx = h_buf[i0:i1].to(dev)
                pe_sub = (pe_b[0][i0:i1].to(dev), pe_b[1][i0:i1].to(dev))
                idx_sub, cm_sub = _make_mb_masks(mask_b[i0:i1])

                a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
                if is_full:
                    a_out, _ = layer.self_attn(a_in, pe_sub, attention_mask=idx_sub, cache=None)
                else:
                    a_out = layer.linear_attn(a_in, cache=None, attention_mask=cm_sub)
                h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
                m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_post_a)
                m_flat = m_in.view(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)

                if vn == "Base_56B_PLE_ON":
                    _, rw, se = layer.mlp.gate(m_flat)
                    rt_o = layer.mlp.experts(m_flat, se, rw)
                    # X-Ray strictly on untouched Base_56B_PLE_ON stream (zero fitting!)
                    rt_q95_b = _run_experts_custom(layer.mlp.experts, m_flat, se.long(), rw, sign_mode="cap_blind_q95", gate_cap_pc=caps_q95_L)
                    xf = m_flat.float()
                    yf = rt_o.float()
                    yqf = rt_q95_b.float()
                    sl = F.linear(xf, w_lin_f32)
                    sc_sm = sl + f_sm(xf)
                    sc_med = sl + f_med_raw(xf)
                    s_crv_only = sc_med - sl
                    s_res_b = yf - sc_med
                    s_spk_b = yf - yqf

                    # Reshape to [B_sub, Tb] per-token squared energies
                    y2_t = yf.pow(2).sum(dim=-1).view(B_sub, Tb)
                    el_t = (yf - sl).pow(2).sum(dim=-1).view(B_sub, Tb)
                    es_t = (yf - sc_sm).pow(2).sum(dim=-1).view(B_sub, Tb)
                    em_t = s_res_b.pow(2).sum(dim=-1).view(B_sub, Tb)
                    sp_t = s_spk_b.pow(2).sum(dim=-1).view(B_sub, Tb)

                    ns_sub = nonsink_b[i0:i1].to(dev)
                    dc_sub = dec_b[i0:i1].to(dev)
                    # Global spike alignment on non-sink tokens
                    ns_flat = ns_sub.view(-1)
                    if bool(ns_flat.any().item()):
                        sp_ns = s_spk_b[ns_flat]
                        sl_ns = sl[ns_flat]
                        sc_ns = s_crv_only[ns_flat]
                        sr_ns = s_res_b[ns_flat]
                        spk_dot[0] += float((sp_ns * sl_ns).sum().item())
                        spk_dot[1] += float((sp_ns * sc_ns).sum().item())
                        spk_dot[2] += float((sp_ns * sr_ns).sum().item())
                        spk_n2 += float(sp_ns.pow(2).sum().item())
                        comp_n2[0] += float(sl_ns.pow(2).sum().item())
                        comp_n2[1] += float(sc_ns.pow(2).sum().item())
                        comp_n2[2] += float(sr_ns.pow(2).sum().item())
                        tot_y2_L += float(yf[ns_flat].pow(2).sum().item())

                    for bi_loc in range(B_sub):
                        ri = int(prompt_ring_idx_b[i0 + bi_loc])
                        m_a = ns_sub[bi_loc]
                        m_d = dc_sub[bi_loc]
                        if bool(m_a.any().item()):
                            ring_all_stats[L, ri, 0] += float(y2_t[bi_loc][m_a].sum().item())
                            ring_all_stats[L, ri, 1] += float(el_t[bi_loc][m_a].sum().item())
                            ring_all_stats[L, ri, 2] += float(es_t[bi_loc][m_a].sum().item())
                            ring_all_stats[L, ri, 3] += float(em_t[bi_loc][m_a].sum().item())
                            ring_all_stats[L, ri, 4] += float(sp_t[bi_loc][m_a].sum().item())
                        if bool(m_d.any().item()):
                            ring_dec_stats[L, ri, 0] += float(y2_t[bi_loc][m_d].sum().item())
                            ring_dec_stats[L, ri, 1] += float(el_t[bi_loc][m_d].sum().item())
                            ring_dec_stats[L, ri, 2] += float(es_t[bi_loc][m_d].sum().item())
                            ring_dec_stats[L, ri, 3] += float(em_t[bi_loc][m_d].sum().item())
                            ring_dec_stats[L, ri, 4] += float(sp_t[bi_loc][m_d].sum().item())
                elif vn == "Split_A1_OnlyLinear_1.98B":
                    rt_o = F.linear(m_flat, w_lin_dt)
                elif vn == "Split_B1_OnlyResidual_NoLinear":
                    _, rw, se = layer.mlp.gate(m_flat)
                    rt_o = layer.mlp.experts(m_flat, se, rw) - F.linear(m_flat, w_lin_dt)
                elif vn == "Split_A2_UnivCurved_Small_2.08B":
                    xf = m_flat.float()
                    rt_o = (F.linear(xf, w_lin_f32) + f_sm(xf)).to(dtype)
                elif vn == "Split_A3_UnivCurved_MedRaw_2.48B":
                    xf = m_flat.float()
                    rt_o = (F.linear(xf, w_lin_f32) + f_med_raw(xf)).to(dtype)
                elif vn == "Split_A4_UnivCurved_MedQ95_2.48B":
                    xf = m_flat.float()
                    rt_o = (F.linear(xf, w_lin_q95_f32) + f_med_q95(xf)).to(dtype)
                elif vn == "Split_B2_OnlyResidual_NoCurved":
                    _, rw, se = layer.mlp.gate(m_flat)
                    xf = m_flat.float()
                    rt_o = layer.mlp.experts(m_flat, se, rw) - (F.linear(xf, w_lin_f32) + f_med_raw(xf)).to(dtype)
                elif vn == "Split_C_CurvedEarly_LinLate_2.23B":
                    if L < 20:
                        xf = m_flat.float()
                        rt_o = (F.linear(xf, w_lin_q95_f32) + f_med_q95(xf)).to(dtype)
                    else:
                        rt_o = F.linear(m_flat, w_lin_q95_dt)
                elif vn == "Split_D_LinearPlusQ95Residual":
                    _, rw, se = layer.mlp.gate(m_flat)
                    rt_q95 = _run_experts_custom(layer.mlp.experts, m_flat, se.long(), rw, sign_mode="cap_blind_q95", gate_cap_pc=caps_q95_L)
                    # Keep exact linear map + ONLY the spike-shaved nonlinear residual!
                    rt_o = F.linear(m_flat, w_lin_dt) + (rt_q95 - F.linear(m_flat, w_lin_q95_dt))
                else:
                    raise ValueError(f"Unknown variant {vn}")

                m_out = (rt_o + sh_o).view(B_sub, Tb, D)
                h_buf[i0:i1] = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        for ci in range(3):
            denom = math.sqrt(max(spk_n2, 1e-12) * max(comp_n2[ci], 1e-12))
            spike_align_per_layer[L, ci] = spk_dot[ci] / denom
        spike_align_per_layer[L, 3] = spk_n2 / max(tot_y2_L, 1e-12)

        del f_sm, f_med_raw, f_med_q95, w_lin_f32, w_lin_q95_f32, w_lin_dt, w_lin_q95_dt, caps_q95_L, layer
        gc.collect()
        torch.cuda.empty_cache()

        if L % 5 == 0 or L in (0, 1, 19, 20, 38, 39):
            bv = blind_val_log[-1]
            print(
                f"[xray L{L:02d}/{R-1}] dt={time.time()-tl:.1f}s | "
                f"HalfA_val_R2(lin={bv['lin_r2_va']:.3f}, sm={bv['sm_r2_va']:.3f}, med={bv['med_raw_r2_va']:.3f}, q95={bv['med_q95_r2_va']:.3f}) | "
                f"cos(spike, [lin={spike_align_per_layer[L,0]:+.3f}, crv={spike_align_per_layer[L,1]:+.3f}, RES={spike_align_per_layer[L,2]:+.3f}])",
                flush=True,
            )

    # Final Causal Scorecard on Half-B
    results: Dict[str, Any] = {}
    idx_last = last_b.to(dev).view(Bb, 1, 1).expand(Bb, 1, HC * D)
    for vn in variant_names:
        h_last = streams_b[vn].gather(1, idx_last)
        logits = F.linear(mixer(h_last).squeeze(1), lm_w).float()
        sc = _score_logits_half_b(logits, prompts_b, ans_b, rings, tokenizer)
        sc["non_markdown_diag"] = _score_non_markdown_extra(logits, prompts_b, ans_b, tokenizer)
        results[vn] = sc

    # Summarize per-ring X-Ray (ALL layers + LATE L20-39) on Decision Token and All Tokens
    def _summarize_ring_xray(arr: np.ndarray, l0: int, l1: int) -> Dict[str, Dict[str, float]]:
        sub = arr[l0:l1].sum(axis=0)  # [n_rings, 5]
        out_d: Dict[str, Dict[str, float]] = {}
        for ri, rname in enumerate(rings):
            y2, el2, es2, em2, sp2 = [max(float(x), 0.0) for x in sub[ri]]
            den = max(y2, 1e-12)
            out_d[rname] = {
                "r2_linear": round(1.0 - el2 / den, 4),
                "r2_curved_small": round(1.0 - es2 / den, 4),
                "r2_curved_med": round(1.0 - em2 / den, 4),
                "uncaptured_res_frac": round(em2 / den, 4),
                "bet2e_spike_frac": round(sp2 / den, 4),
            }
        return out_d

    # Summarize 8 Toy Pairs X-Ray (energy shares & cumulative logit push toward true answer!)
    toy_summary: List[Dict[str, Any]] = []
    for bi, tp in enumerate(TOY_BOOKMARK_PROMPTS):
        toy_summary.append({
            "id": tp["id"],
            "kind": tp["kind"],
            "answer": tp["answer"],
            "mean_lin_r2_all40": round(float(toy_lin_frac[:, bi].mean()), 4),
            "mean_curve_gain_all40": round(float(toy_curve_frac[:, bi].mean()), 4),
            "mean_uncaptured_res_all40": round(float(toy_res_frac[:, bi].mean()), 4),
            "mean_uncaptured_res_L20_39": round(float(toy_res_frac[20:, bi].mean()), 4),
            "mean_bet2e_spike_L20_39": round(float(toy_spike_frac[20:, bi].mean()), 4),
            "cum_logit_push_all40": {
                "linear": round(float(toy_logit_lin[:, bi].sum()), 2),
                "curved": round(float(toy_logit_curve[:, bi].sum()), 2),
                "uncaptured_residual": round(float(toy_logit_res[:, bi].sum()), 2),
                "bet2e_spike": round(float(toy_logit_spike[:, bi].sum()), 2),
            },
            "cum_logit_push_L20_39": {
                "linear": round(float(toy_logit_lin[20:, bi].sum()), 2),
                "curved": round(float(toy_logit_curve[20:, bi].sum()), 2),
                "uncaptured_residual": round(float(toy_logit_res[20:, bi].sum()), 2),
                "bet2e_spike": round(float(toy_logit_spike[20:, bi].sum()), 2),
            },
        })

    out = {
        "status": "ok",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": str(dtype),
        "tf32_disabled": True,
        "half_a_train_tokens": n_tr_a,
        "half_a_val_tokens": n_va_a,
        "half_b_prompts": Bb,
        "holdout_touched": 0,
        "blind_half_a_generalization": {
            "mean_lin_r2_tr": round(float(np.mean([x["lin_r2_tr"] for x in blind_val_log])), 4),
            "mean_lin_r2_va": round(float(np.mean([x["lin_r2_va"] for x in blind_val_log])), 4),
            "mean_sm_r2_va": round(float(np.mean([x["sm_r2_va"] for x in blind_val_log])), 4),
            "mean_med_raw_r2_va": round(float(np.mean([x["med_raw_r2_va"] for x in blind_val_log])), 4),
            "mean_med_q95_r2_va": round(float(np.mean([x["med_q95_r2_va"] for x in blind_val_log])), 4),
            "per_layer": blind_val_log,
        },
        "spike_vs_signal_alignment": {
            "all40_cos_spike_with_linear": round(float(spike_align_per_layer[:, 0].mean()), 4),
            "all40_cos_spike_with_curved": round(float(spike_align_per_layer[:, 1].mean()), 4),
            "all40_cos_spike_with_uncaptured_res": round(float(spike_align_per_layer[:, 2].mean()), 4),
            "late_L20_39_cos_spike_with_linear": round(float(spike_align_per_layer[20:, 0].mean()), 4),
            "late_L20_39_cos_spike_with_curved": round(float(spike_align_per_layer[20:, 1].mean()), 4),
            "late_L20_39_cos_spike_with_uncaptured_res": round(float(spike_align_per_layer[20:, 2].mean()), 4),
            "mean_spike_energy_frac": round(float(spike_align_per_layer[:, 3].mean()), 4),
        },
        "half_b_ring_xray_decision_token_all40": _summarize_ring_xray(ring_dec_stats, 0, R),
        "half_b_ring_xray_decision_token_L20_39": _summarize_ring_xray(ring_dec_stats, 20, R),
        "half_b_ring_xray_all_tokens_all40": _summarize_ring_xray(ring_all_stats, 0, R),
        "toy_pairs_signal_xray": toy_summary,
        "causal_split_variants": results,
    }
    out_path = Path(args.out_dir) / "stage4_signal_nature_xray_half_b.json"
    _atomic_json_save(out, out_path)
    print(f"\n=== SIGNAL-NATURE X-RAY & CAUSAL SPLIT COMPLETE ({out['elapsed_min']}m, 0 Holdout!) ===", flush=True)
    print("Spike Alignment:", json.dumps(out["spike_vs_signal_alignment"], indent=2), flush=True)
    print("\n=== 9-VARIANT CAUSAL SPLIT SCORECARD ===")
    for vn in variant_names:
        vd = results[vn]
        s = vd["summary"]
        nm = vd["non_markdown_diag"]
        print(
            f"  {vn:36s} | REAS={100*s['reasoning_5ring']['acc']:5.1f}% (nm={100*nm['reas_nonmd_acc']:5.1f}%) | "
            f"CODE={100*s['coding_craft_ring3']['acc']:5.1f}% | CF={100*s['twins_counterfactual_openbook']['acc']:5.1f}% | "
            f"TR_TW={100*s['twins_closed_book_trivia']['acc']:5.1f}% | TRIV={100*s['trivia_ring4']['acc']:5.1f}%",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", default="/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", default="/workspace/master_probe_suite.json")
    ap.add_argument("--out_dir", default="/cache/out")
    ap.add_argument("--per_ring_a", type=int, default=40)
    ap.add_argument("--per_ring_b", type=int, default=20)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--micro_batch", type=int, default=64)
    ap.add_argument("--fit_epochs", type=int, default=24)
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
    else:
        run_signal_xray(args)


if __name__ == "__main__":
    main()
