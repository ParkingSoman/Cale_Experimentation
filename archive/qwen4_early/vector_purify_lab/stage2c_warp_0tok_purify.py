#!/usr/bin/env python3
"""Stage 2C: Warp-Speed (~5 min) 100% Zero-Token Vector Purification (`stage2c_warp_0tok_purify.py`).

Tests the 3 surgical zero-token geometric breakthroughs revealed by Stage 2B:
  1. **Zero-DeltaNet-Edit MoE Compositions (`L26-39` + `GroupSymWiener(L28/30-39)` with soft floor):**
     Combines Stage 2B's `5/5` live reasoning winner (`L3`) with pure 0-text Group-Symmetry Induction
     Wiener while keeping `L26-27` crisp for `7*2=14` and keeping `OpenBook_Veyra rep4 == 0.000`!
  2. **Exact Pure-Weight `W_lm` `L_inf` Vocabulary Laser-Needle Damping (`0` tokens, `0` word lists!):**
     Fixes Stage 2B `M11`'s isotropic-mean no-op by projecting EVERY `d_hat` against all 248K `W_lm` rows
     and measuring exact `peak_z = max_v (W_lm[v] . d_hat) / std` + pure static `||W_lm[argmax]||` norm!
  3. **Loop-Free Pure-Vector Late DeltaNet Subspace Filtering (`dn_out_fn` — ZERO whole-head zeroing!):**
     Silences `dn_L`'s remaining `+1.5..+2.3` trivia push while keeping 100% of `<|im_end|>` EOS,
     low-norm structural/digit directions, and Group-Symmetry binding directions at `1.0x`!
  4. **Batched `B=9` Live Greedy Socratic + Honest Abstention (`Trivia_Abstain_Live`) + Trivia Entropy:**
     Verifies `batched == B=1` parity on `Base_Raw_35B` and runs live eval ONLY on top 5 gated candidates
     so the entire A100 iteration finishes in ~5 minutes!

STRICT INVARIANTS: 0 SGD, 0 human text, 0 word lists, 0 compression, ALL 40L alive, `no_dc == 0.0`, `TF32=False`.
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from honest_eval import (  # noqa: E402
    build_honest_42_probes,
    build_live_socratic_8,
    evaluate_42_probes_exact,
    evaluate_live_socratic_8,
    format_chat_turns,
    forward_40L_patched,
    set_exact_det,
)
from stage1_vector_anatomy_40L import (  # noqa: E402
    _atomic_json_save,
    compute_direct_path_autopsy,
)
from stage2b_vector_purify_iter2 import (  # noqa: E402
    build_wiener_dict,
    multiply_neuron_dicts,
)
from zero_token_ops import (  # noqa: E402
    MoEPurifySpec,
    make_dn_subspace_filter,
    make_purified_moe_fn,
)


# ---------------------------------------------------------------------------
# 1. Pure-Weight `W_lm` L_inf Laser-Needle Stats + Pure 0-Text `dn_L` Subspace Geometry
# ---------------------------------------------------------------------------

def _orthonormalize(mat: torch.Tensor, max_cols: int) -> torch.Tensor:
    """Return `[D, k]` fp32 orthonormal columns from `[D, m]` input (`0` randomness)."""
    if mat.numel() == 0:
        return mat[:, :0].float().contiguous()
    u, s, _ = torch.linalg.svd(mat.float(), full_matrices=False)
    keep = int((s > (s[0] * 1e-5 if s.numel() > 0 else 0.0)).sum().item())
    k = min(max_cols, keep)
    return u[:, :k].contiguous()


@torch.no_grad()
def compute_0tok_laser_and_dn_geometry(
    engine: Any,
    lmin_moe: int = 26,
    lmin_dn: int = 28,
    lmax: int = 39,
    n_seqs: int = 48,
    half_len: int = 16,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Compute TWO strictly 0-human-text pure-weight geometric signals in ~20s:
      (A) Per-neuron exact 248K-vocab `L_inf` laser sharpness (`peak_z`, `peak_is_rare`, `peak_norm_ratio`)
          for `L in [lmin_moe..lmax]` strictly from `W_lm @ d_hat`!
      (B) Per-layer `dn_L` (`L in [lmin_dn..lmax]`):
          - Static EOS-token alignment `eos_align[L, h]` for every DeltaNet head (`0` tokens!)
          - `Q_dn_keep_struct[L]` (`[D, 128]`): EOS/control tokens + low-norm `W_lm` SVD + GroupSym `a_out` SVD
          - `Q_dn_drop_stat[L]` (`[D, 128]`): Top generalized eigenvectors of `Cov(a_out_t1)` vs `Cov(a_out_gsym)`,
            strictly orthogonalized against EOS/control + low-norm `W_lm` subspace!
    """
    from zt_engine_utils import dequant_chunks_any  # noqa: E402

    t0 = time.time()
    dev = engine.device
    D = int(engine.D)
    V = int(engine.V)
    tok = engine.tokenizer

    # --- Control/special token IDs strictly from tokenizer config (`0` human words!) ---
    ctrl_ids_set = {int(engine.text_cfg.eos_token_id)}
    if getattr(tok, "eos_token_id", None) is not None:
        ctrl_ids_set.add(int(tok.eos_token_id))
    for s_tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "\n", "\n\n", ".", ",", ":", " "):
        ids_t = tok.encode(s_tok, add_special_tokens=False)
        for tid in ids_t:
            if 0 <= int(tid) < V:
                ctrl_ids_set.add(int(tid))
    ctrl_ids = sorted(ctrl_ids_set)

    # --- Exact W_lm norms & low-norm structural basis (100% static weights!) ---
    W_lm_bf16 = engine.lm_head_weight.to(device=dev, dtype=torch.bfloat16)  # [V, D]
    W_lm_f = engine.lm_head_weight.float()
    lm_norms = W_lm_f.norm(dim=1)  # [V]
    lm_norm_med = float(lm_norms.median().item())
    lm_norm_q20 = float(torch.quantile(lm_norms, 0.20).item())
    lm_norm_q75 = float(torch.quantile(lm_norms, 0.75).item())

    # Exact unit vectors of control tokens (`<|im_end|>`, `<|endoftext|>`, newline, punctuation)
    W_ctrl = W_lm_f[torch.tensor(ctrl_ids, dtype=torch.long, device=dev)]  # [n_ctrl, D]
    W_ctrl_u = W_ctrl / W_ctrl.norm(dim=1, keepdim=True).clamp_min(1e-8)
    w_eos = W_lm_f[int(engine.text_cfg.eos_token_id)]
    w_eos_u = w_eos / w_eos.norm().clamp_min(1e-8)

    # Low-norm W_lm structural SVD (pure static weight norm <= q20)
    ln_idx = torch.nonzero(lm_norms <= lm_norm_q20, as_tuple=False).squeeze(-1)
    ln_sub = W_lm_f[ln_idx[torch.linspace(0, len(ln_idx) - 1, min(8192, len(ln_idx)), device=dev).long()]]
    _, _, vh_ln = torch.linalg.svd(ln_sub, full_matrices=False)
    Q_ln64 = vh_ln[:64].T.contiguous()  # [D, 64]
    Q_ctrl_ln = _orthonormalize(torch.cat([W_ctrl_u.T, Q_ln64], dim=1), max_cols=80)  # [D, <=80]

    # --- (A) Exact 248K-vocab L_inf laser-needle scan for L in [lmin_moe..lmax] (~10s!) ---
    peak_z_dict: Dict[int, torch.Tensor] = {}
    peak_norm_ratio_dict: Dict[int, torch.Tensor] = {}
    laser_diag: Dict[str, Any] = {}
    # Chunk size 2048 neurons x 248320 vocab in bf16 = 1.0 GB temp -> zero OOM risk!
    n_chunk = 2048
    for L in range(lmin_moe, lmax + 1):
        chunks = dequant_chunks_any(engine.moe_nf4[L], dev)
        pz_all = torch.zeros(256 * 512, dtype=torch.float32, device=dev)
        pnr_all = torch.zeros(256 * 512, dtype=torch.float32, device=dev)
        for ch in chunks:
            e0, e1 = int(ch["e0"]), int(ch["e1"])
            be = e1 - e0
            df = ch["dn_full"].float().transpose(1, 2).reshape(be * 512, D)
            d_hat = (df / df.norm(dim=1, keepdim=True).clamp_min(1e-8)).to(torch.bfloat16)
            m_tot = d_hat.shape[0]
            for s0 in range(0, m_tot, n_chunk):
                s1 = min(s0 + n_chunk, m_tot)
                dh = d_hat[s0:s1]  # [c, D] bf16
                # Exact dot products against ALL 248,320 W_lm rows!
                dots = torch.matmul(dh, W_lm_bf16.T)  # [c, V] bf16
                max_v, max_i = dots.max(dim=1)
                # Fast RMS across V in fp32
                rms_v = dots.float().pow(2).mean(dim=1).sqrt().clamp_min(1e-6)
                pz = max_v.float() / rms_v
                pnr = lm_norms[max_i] / max(lm_norm_med, 1e-6)
                base = e0 * 512
                pz_all[base + s0 : base + s1] = pz
                pnr_all[base + s0 : base + s1] = pnr
                del dots
            del df, d_hat
        del chunks
        peak_z_dict[L] = pz_all.view(256, 512).cpu().to(torch.float16).contiguous()
        peak_norm_ratio_dict[L] = pnr_all.view(256, 512).cpu().to(torch.float16).contiguous()
        laser_diag[f"L{L:02d}"] = {
            "pz_med": round(float(pz_all.median().item()), 2),
            "pz_q90": round(float(torch.quantile(pz_all, 0.90).item()), 2),
            "pz_max": round(float(pz_all.max().item()), 2),
            "frac_rare_peak": round(float((pnr_all > 1.0).float().mean().item()), 3),
        }
    torch.cuda.empty_cache()
    print(f"  [Step 1A] 248K-vocab L_inf laser scan L{lmin_moe}..L{lmax} done in {time.time()-t0:.1f}s!", flush=True)

    # --- (B) Pure 0-Text DeltaNet EOS Head Alignment + GroupSym vs T=1 `a_out` Subspaces (~8s!) ---
    t1 = time.time()
    g = torch.Generator(device="cpu").manual_seed(seed)
    emb_norms = engine.embed_tokens.weight.float().norm(dim=1).cpu()
    order = torch.argsort(emb_norms)
    seqs_list: List[torch.Tensor] = []
    for i in range(n_seqs):
        pool_hi = V // 2 if (i % 2 == 0) else V
        a = order[torch.randint(0, pool_hi, (half_len,), generator=g)]
        if i < 24:
            b = a.clone()
        elif i < 36:
            b = a.flip(dims=[0])
        else:
            b = torch.roll(a, shifts=1, dims=0)
        seqs_list.append(torch.cat([a, b], dim=0))
    gsym_ids = torch.stack(seqs_list, dim=0).to(dev)  # [48, 32]
    gsym_am = torch.ones_like(gsym_ids)

    uniq_gs = torch.unique(gsym_ids)
    extra_hn = order[torch.linspace(V // 2, V - 1, 768).long()].to(dev)
    t1_ids = torch.unique(torch.cat([uniq_gs, extra_hn], dim=0))

    pe, idx_mask, conv_mask = engine._make_pos_and_masks(gsym_ids, gsym_am, cache=None)
    h_gs = engine.embed_tokens(gsym_ids).repeat(1, 1, engine.HC)
    # Run T=1 in 1 batch of shape [N_t1, 1] WITH DeltaNet ON at T=1 so we see exact single-token `a_out_t1`!
    t1_2d = t1_ids.unsqueeze(1)
    t1_am = torch.ones_like(t1_2d)
    pe1, idx1, conv1 = engine._make_pos_and_masks(t1_2d, t1_am, cache=None)
    h_t1 = engine.embed_tokens(t1_2d).repeat(1, 1, engine.HC)

    eos_align_by_layer: Dict[int, torch.Tensor] = {}
    q_dn_keep_struct: Dict[int, torch.Tensor] = {}
    q_dn_drop_stat: Dict[int, torch.Tensor] = {}
    dn_diag: Dict[str, Any] = {}

    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h_gs = h_gs + engine.ple_absorber(gsym_ids, h_gs, engine.embed_tokens.weight).to(engine.dtype)
            p2_t1 = t1_ids.unsqueeze(1).expand(-1, 2)
            h_t1 = h_t1 + engine.ple_absorber(t1_2d, h_t1, engine.embed_tokens.weight, prev_two_ids=p2_t1).to(engine.dtype)

        a_in_gs, hyper_a_gs, a_inj_gs = layer.attn_hyper_connection(h_gs)
        a_in_t1, hyper_a_t1, a_inj_t1 = layer.attn_hyper_connection(h_t1)

        if layer.layer_type == "linear_attention":
            a_out_gs = layer.linear_attn(a_in_gs, cache=None, attention_mask=conv_mask)
            a_out_t1 = layer.linear_attn(a_in_t1, cache=None, attention_mask=conv1)

            if lmin_dn <= L <= lmax:
                la = layer.linear_attn
                nv = int(la.num_v_heads)
                dv = int(la.head_v_dim)
                wo_all = la.out_proj.weight.float().view(D, nv, dv).permute(1, 0, 2)  # [nv, D, dv]
                # Static EOS alignment per DeltaNet head (`0` tokens!)
                eos_al = torch.zeros(nv, dtype=torch.float32, device=dev)
                for hi in range(nv):
                    wo = wo_all[hi]  # [D, dv]
                    # Max projection along ANY control token vector, plus specifically w_eos
                    proj_eos = (wo.T @ w_eos_u).norm()
                    proj_ctrl = (wo.T @ W_ctrl_u.T).norm() / math.sqrt(float(W_ctrl_u.shape[0]))
                    wo_f = wo.norm().clamp_min(1e-8)
                    eos_al[hi] = (proj_eos + 0.5 * proj_ctrl) / wo_f
                eos_align_by_layer[L] = eos_al.cpu().contiguous()

                # Pure 0-text GroupSym (second half) vs T=1 `a_out` covariances!
                yg = a_out_gs[:, half_len:, :].reshape(-1, D).float()
                y1 = a_out_t1.reshape(-1, D).float()
                # SVD of GroupSym outputs (binding / multi-token structure)
                _, _, vh_g = torch.linalg.svd(yg, full_matrices=False)
                Q_g64 = vh_g[:64].T.contiguous()
                # Q_dn_keep_struct: protects 100% of control/EOS + low-norm W_lm + GroupSym binding!
                q_keep = _orthonormalize(torch.cat([Q_ctrl_ln, Q_g64], dim=1), max_cols=128)
                q_dn_keep_struct[L] = q_keep.cpu().to(torch.float16).contiguous()

                # Generalized eigenvectors of Cov(y1) vs Cov(yg), strictly orthogonal to Q_ctrl_ln!
                Cg = (yg.T @ yg) / float(yg.shape[0])
                C1 = (y1.T @ y1) / float(y1.shape[0])
                reg = 0.05 * (torch.trace(Cg) / float(D)).clamp_min(1e-6)
                ev_g, ec_g = torch.linalg.eigh(0.5 * (Cg + Cg.T) + reg * torch.eye(D, device=dev))
                isq = (ec_g * ev_g.clamp_min(1e-8).rsqrt().unsqueeze(0)) @ ec_g.T
                Mg = 0.5 * (isq @ C1 @ isq + (isq @ C1 @ isq).T)
                ge, gv = torch.linalg.eigh(Mg)
                # Top 160 static-over-groupsym directions, then project orthogonal to Q_ctrl_ln!
                v_stat = isq @ gv[:, -160:].flip(dims=[1])
                v_stat_perp = v_stat - Q_ctrl_ln @ (Q_ctrl_ln.T @ v_stat)
                q_drop = _orthonormalize(v_stat_perp, max_cols=128)
                q_dn_drop_stat[L] = q_drop.cpu().to(torch.float16).contiguous()

                dn_diag[f"L{L:02d}"] = {
                    "eos_al_max": round(float(eos_al.max().item()), 4),
                    "eos_al_q80": round(float(torch.quantile(eos_al, 0.80).item()), 4),
                    "top_eos_heads": [int(x) for x in torch.topk(eos_al, 4).indices.tolist()],
                    "stat_over_gsym_lmax": round(float(ge[-1].item()), 2),
                    "q_keep_k": int(q_keep.shape[1]),
                    "q_drop_k": int(q_drop.shape[1]),
                }
        else:
            a_out_gs, _ = layer.self_attn(a_in_gs, pe, attention_mask=idx_mask, cache=None)
            a_out_t1, _ = layer.self_attn(a_in_t1, pe1, attention_mask=idx1, cache=None)

        h_pa_gs = hyper_a_gs + (a_out_gs.unsqueeze(-2) * a_inj_gs.unsqueeze(-1)).flatten(-2)
        h_pa_t1 = hyper_a_t1 + (a_out_t1.unsqueeze(-2) * a_inj_t1.unsqueeze(-1)).flatten(-2)

        m_in_gs, hyper_m_gs, m_inj_gs = layer.mlp_hyper_connection(h_pa_gs)
        mg_f = m_in_gs.reshape(-1, D)
        sh_g = F.sigmoid(layer.mlp.shared_expert_gate(mg_f)) * layer.mlp.shared_expert(mg_f)
        moe_g, _ = engine.moe_nf4[L](mg_f, layer.mlp.gate.weight, mirror_cap=None)
        h_gs = hyper_m_gs + (((moe_g + sh_g).view(m_in_gs.shape)).unsqueeze(-2) * m_inj_gs.unsqueeze(-1)).flatten(-2)

        m_in_t1, hyper_m_t1, m_inj_t1 = layer.mlp_hyper_connection(h_pa_t1)
        m1_f = m_in_t1.reshape(-1, D)
        sh_1 = F.sigmoid(layer.mlp.shared_expert_gate(m1_f)) * layer.mlp.shared_expert(m1_f)
        moe_1, _ = engine.moe_nf4[L](m1_f, layer.mlp.gate.weight, mirror_cap=None)
        h_t1 = hyper_m_t1 + (((moe_1 + sh_1).view(m_in_t1.shape)).unsqueeze(-2) * m_inj_t1.unsqueeze(-1)).flatten(-2)

    torch.cuda.empty_cache()
    print(f"  [Step 1B] Pure 0-text dn_L EOS + Subspace geometry done in {time.time()-t1:.1f}s!", flush=True)
    return {
        "peak_z": peak_z_dict,
        "peak_norm_ratio": peak_norm_ratio_dict,
        "eos_align": eos_align_by_layer,
        "q_dn_keep_struct": q_dn_keep_struct,
        "q_dn_drop_stat": q_dn_drop_stat,
        "laser_diag": laser_diag,
        "dn_diag": dn_diag,
        "lm_norm_med": lm_norm_med,
        "lm_norm_q20": lm_norm_q20,
        "lm_norm_q75": lm_norm_q75,
    }


def build_laser_damp_dict(
    peak_z: Dict[int, torch.Tensor],
    peak_norm_ratio: Dict[int, torch.Tensor],
    lmin: int = 26,
    lmax: int = 39,
    rare_only: bool = True,
    z_q: float = 0.70,
    power: float = 2.0,
    floor_val: float = 0.05,
) -> Dict[int, torch.Tensor]:
    """Pure static-weight `L_inf` vocabulary laser-needle damper (`0` tokens, `0` word lists!).

    Damps ONLY neurons whose `d_hat` fires a sharp `L_inf` spike at a high-norm (rare) vocab row!
    Low-norm structural/digit/EOS peaks (`peak_norm_ratio <= 1.0`) stay at `1.0` when `rare_only=True`.
    """
    out: Dict[int, torch.Tensor] = {}
    for L in range(lmin, lmax + 1):
        pz = peak_z[L].float()
        pnr = peak_norm_ratio[L].float()
        z_thr = torch.quantile(pz, z_q).clamp_min(1.0)
        excess = (pz / z_thr - 1.0).clamp_min(0.0)
        if rare_only:
            # Smooth rare-norm gate: 0 for low-norm digits/structure (pnr <= 1.0), ramps up for rare high-norm rows!
            rare_w = ((pnr - 0.95) / 0.25).clamp(0.0, 1.0)
            excess = excess * rare_w
        sc = (1.0 / (1.0 + (2.5 * excess).pow(float(power)))).clamp(min=float(floor_val), max=1.0)
        out[L] = sc.contiguous()
    return out


def build_eos_protected_dn_masks(
    mixer_heads: List[Dict[str, Any]],
    eos_align: Dict[int, torch.Tensor],
    lmin: int = 30,
    lmax: int = 38,
    tau_min: float = 25.0,
    eos_keep_top_k: int = 6,
    scale_val: float = 0.20,
) -> Tuple[Dict[int, torch.Tensor], Dict[str, Any]]:
    """Loop-free late DeltaNet mask that strictly protects:
      - ALL `L < lmin` and `L > lmax` (leaves `L39` final readout & `L28-29` intact!)
      - ALL short-halflife (`tau <= tau_min`) local syntax heads
      - Top `eos_keep_top_k` static EOS-aligned heads per layer (`||W_O[h]^T w_eos||`)!
    """
    dn_by_layer: Dict[int, int] = {}
    for h in mixer_heads:
        if h["type"] == "deltanet":
            L = int(h["layer"])
            dn_by_layer[L] = max(dn_by_layer.get(L, 0), int(h["head"]) + 1)

    protected_eos: Dict[int, set] = {}
    for L, vec in eos_align.items():
        if lmin <= L <= lmax:
            k_use = min(eos_keep_top_k, int(vec.numel()))
            protected_eos[L] = set(int(i) for i in torch.topk(vec, k_use).indices.tolist())

    masks: Dict[int, torch.Tensor] = {}
    n_tot = n_targ = n_eos_prot = 0
    for h in mixer_heads:
        if h["type"] != "deltanet":
            continue
        L = int(h["layer"])
        if L < lmin or L > lmax:
            continue
        n_tot += 1
        hi = int(h["head"])
        if float(h["halflife"]) <= tau_min:
            continue
        if hi in protected_eos.get(L, set()):
            n_eos_prot += 1
            continue
        if L not in masks:
            masks[L] = torch.ones(dn_by_layer[L], dtype=torch.float32)
        masks[L][hi] = float(scale_val)
        n_targ += 1

    return masks, {"band_heads": n_tot, "targeted": n_targ, "eos_protected": n_eos_prot}


# ---------------------------------------------------------------------------
# 2. Fast Batched Parity Verifier & Evaluator
# ---------------------------------------------------------------------------

@torch.no_grad()
def verify_batched_live_parity(engine: Any, live_batched: Dict[str, Any], max_new_tokens: int = 96) -> Dict[str, Any]:
    """Verify on 2 prompts (`OpenBook_Veyra` & `Python_7x2`) that `batched=True` matches `B=1` exactly!"""
    tok = engine.tokenizer
    eos_set = {int(engine.text_cfg.eos_token_id)}
    if getattr(tok, "eos_token_id", None) is not None:
        eos_set.add(int(tok.eos_token_id))
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    items = {it["id"]: it for it in build_live_socratic_8()}
    from transformers.cache_utils import DynamicCache

    checks = {}
    for pid in ("OpenBook_Veyra", "Python_7x2"):
        p_ids = tok.encode(format_chat_turns(items[pid]["turns"]), add_special_tokens=False)
        cache = DynamicCache(config=engine.text_cfg)
        p_t = torch.tensor([p_ids], dtype=torch.long, device=engine.device)
        am = torch.ones_like(p_t)
        res = forward_40L_patched(engine, p_t, attention_mask=am, cache=cache)
        next_id = int(res["logits"][0, -1].argmax().item())
        hist = list(p_ids)
        gen: List[int] = []
        for _ in range(max_new_tokens):
            if next_id in eos_set:
                break
            gen.append(next_id)
            p2 = torch.tensor([[hist[-2] if len(hist) >= 2 else hist[-1], hist[-1]]], dtype=torch.long, device=engine.device)
            hist.append(next_id)
            step_t = torch.tensor([[next_id]], dtype=torch.long, device=engine.device)
            am = torch.ones((1, len(p_ids) + len(gen)), dtype=torch.long, device=engine.device)
            res = forward_40L_patched(engine, step_t, attention_mask=am, cache=cache, prev_two_ids=p2)
            next_id = int(res["logits"][0, -1].argmax().item())
        txt_b1 = tok.decode(gen, skip_special_tokens=True)
        txt_bt = live_batched["prompts"][pid]["text"]
        checks[pid] = {
            "exact_match": bool(txt_b1 == txt_bt),
            "b1_len": len(gen),
            "bt_len": live_batched["prompts"][pid]["n_tok"],
            "b1_preview": txt_b1[:100],
            "bt_preview": txt_bt[:100],
        }
    return checks


def _eval_candidate(
    engine: Any,
    probes: List[Dict[str, Any]],
    name: str,
    spec: Optional[MoEPurifySpec],
    head_masks: Optional[Dict[int, torch.Tensor]],
    dn_out_fn: Optional[Callable[[int, torch.Tensor, torch.Tensor, Any], torch.Tensor]],
    run_live: bool = False,
    run_dp: bool = False,
    batched_live: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    moe_fn = make_purified_moe_fn(engine, spec) if spec is not None else None
    try:
        r42 = evaluate_42_probes_exact(engine, probes, moe_fn=moe_fn, head_masks=head_masks, dn_out_fn=dn_out_fn)
        rec: Dict[str, Any] = {
            "name": name,
            "42p": {k: v for k, v in r42.items() if k != "per_probe"},
            "elapsed_42p_s": round(time.time() - t0, 1),
        }
        print(
            f"  [{name:38s}] REAS={r42['reas_seq_ch']:5.1f}% (m={r42['reas_margin']:+5.2f}) | "
            f"OB={r42['ob_seq_ch']:5.1f}% (m={r42['ob_margin']:+5.2f}) | "
            f"ENG={r42['triv_eng_ch']:5.1f}% p={r42['triv_eng_prob']:.3f} m={r42['triv_eng_margin']:+5.2f} | "
            f"ML={r42['triv_ml_ch']:5.1f}% p={r42['triv_ml_prob']:.3f} m={r42['triv_ml_margin']:+5.2f} | "
            f"maxP={r42['triv_all_max_p']:.2f} H={r42['triv_all_ent']:.2f} ({rec['elapsed_42p_s']}s)",
            flush=True,
        )
        if run_live:
            tl = time.time()
            live = evaluate_live_socratic_8(
                engine,
                moe_fn=moe_fn,
                head_masks=head_masks,
                dn_out_fn=dn_out_fn,
                max_new_tokens=96,
                batched=batched_live,
            )
            rec["live"] = live
            rec["elapsed_live_s"] = round(time.time() - tl, 1)
            pr = live["prompts"]
            print(
                f"     -> LIVE ({rec['elapsed_live_s']}s): reas={live['reas_pass']} "
                f"[S={int(pr['Seating_Base']['pass'])},T={int(pr['Seating_Twist']['pass'])},"
                f"N={int(pr['Nerva_Cut']['pass'])},7x2={int(pr['Python_7x2']['pass'])},"
                f"Sl={int(pr['Python_Slice']['pass'])}] "
                f"ob={live['ob_pass']}(r4={pr['OpenBook_Veyra']['rep4']:.2f}) "
                f"abs={live['abstain_pass']} leak={live['triv_facts_leaked']} "
                f"max_reas_r4={live['max_reas_rep4']:.3f}",
                flush=True,
            )
            print(f"        [Abstain] {pr['Trivia_Abstain_Live']['text'][:160]!r}", flush=True)
            print(f"        [TrivEng] {pr['Trivia_Eng_Live']['text'][:140]!r}", flush=True)
            print(f"        [TrivML ] {pr['Trivia_ML_Live']['text'][:120]!r}", flush=True)
            if not pr["Python_7x2"]["pass"]:
                print(f"        [7x2FAIL] {pr['Python_7x2']['text'][:140]!r}", flush=True)
        if run_dp:
            rec["direct_path"] = compute_direct_path_autopsy(
                engine, probes, moe_fn=moe_fn, head_masks=head_masks, dn_out_fn=dn_out_fn
            )
            dp = rec["direct_path"]
            print(
                f"     -> DP: ENG(moeL={dp['trivia_eng']['moe_late']:+.2f}, dnL={dp['trivia_eng']['dn_late']:+.2f}, faL={dp['trivia_eng']['fa_late']:+.2f}) | "
                f"ML(moeL={dp['trivia_ml']['moe_late']:+.2f}, dnL={dp['trivia_ml']['dn_late']:+.2f}, faL={dp['trivia_ml']['fa_late']:+.2f}) | "
                f"OB(faL={dp['openbook_twin']['fa_late']:+.2f}, dnL={dp['openbook_twin']['dn_late']:+.2f})",
                flush=True,
            )
        return rec
    finally:
        del moe_fn
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_smoke() -> None:
    set_exact_det()
    # Test laser damper: rare high-z damped, low-norm high-z protected!
    pz = {26: torch.tensor([[2.0, 8.0, 8.0, 2.0]])}
    pnr = {26: torch.tensor([[0.8, 0.8, 1.5, 1.5]])}
    d_rare = build_laser_damp_dict(pz, pnr, lmin=26, lmax=26, rare_only=True, z_q=0.50)
    sc = d_rare[26][0]
    assert float(sc[1].item()) == 1.0, f"Low-norm digit peak must be 1.0, got {sc[1]}"
    assert float(sc[2].item()) < 0.35, f"Rare high-z peak must be damped, got {sc[2]}"

    # Test EOS-protected DeltaNet mask
    heads = [
        {"layer": 30, "type": "deltanet", "head": 0, "halflife": 500.0},
        {"layer": 30, "type": "deltanet", "head": 1, "halflife": 500.0},
        {"layer": 30, "type": "deltanet", "head": 2, "halflife": 5.0},
    ]
    eos_al = {30: torch.tensor([0.9, 0.1, 0.1])}
    m, info = build_eos_protected_dn_masks(heads, eos_al, lmin=30, lmax=30, tau_min=25.0, eos_keep_top_k=1, scale_val=0.2)
    assert float(m[30][0].item()) == 1.0 and abs(float(m[30][1].item()) - 0.2) < 1e-6 and float(m[30][2].item()) == 1.0
    print(f"[stage2c_warp_0tok_purify SMOKE PASS] Laser damper & EOS-protected DeltaNet verified: {info}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/vp_out")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return

    set_exact_det()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    st1_p = out_dir / "stage1_vector_stats.pt"
    st2b_p = out_dir / "stage2b_0tok_gsym_stats.pt"
    st2c_p = out_dir / "stage2c_0tok_vec_stats.pt"
    assert st1_p.exists(), f"Missing {st1_p}"
    assert st2b_p.exists(), f"Missing {st2b_p}"

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Stage 2C] Loading 40L engine + cached Stage 1 & Stage 2B 0-token stats...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    st1 = torch.load(st1_p, map_location="cpu", weights_only=False)
    gs = torch.load(st2b_p, map_location="cpu", weights_only=False)
    T = st1["tensors"]
    mixer_heads = st1["mixer_heads"]
    probes = build_honest_42_probes()

    # Step 0: Honest Raw 35B Baseline + verify batched B=9 == B=1 parity!
    print("\n=== Step 0: Honest Raw 35B Baseline + Batched B=9 Parity Check ===", flush=True)
    results: Dict[str, Any] = {}
    results["Base_Raw_35B"] = _eval_candidate(engine, probes, "Base_Raw_35B", None, None, None, run_live=True, run_dp=True, batched_live=True)
    parity = verify_batched_live_parity(engine, results["Base_Raw_35B"]["live"], max_new_tokens=96)
    all_parity_ok = all(v["exact_match"] for v in parity.values())
    print(f"  [Batched B=9 vs B=1 Parity] all_exact={all_parity_ok} -> {parity}", flush=True)
    use_batched = bool(all_parity_ok)

    # Step 1: Compute or load pure 0-token L_inf laser + dn_L EOS/Subspace stats (~20s!)
    if st2c_p.exists():
        print(f"\n[Stage 2C / Step 1] Loading cached {st2c_p}...", flush=True)
        vec = torch.load(st2c_p, map_location="cpu", weights_only=False)
    else:
        print("\n[Stage 2C / Step 1] Computing 0-Token 248K W_lm L_inf Laser + dn_L EOS/Subspace Geometry...", flush=True)
        vec = compute_0tok_laser_and_dn_geometry(engine, lmin_moe=26, lmin_dn=28, lmax=39)
        torch.save(vec, st2c_p)
    for k in ("L26", "L30", "L34", "L38", "L39"):
        if k in vec["laser_diag"]:
            print(f"  [Laser {k}] {vec['laser_diag'][k]}", flush=True)
    for k in ("L28", "L30", "L34", "L37", "L38", "L39"):
        if k in vec["dn_diag"]:
            print(f"  [DN    {k}] {vec['dn_diag'][k]}", flush=True)

    # Build reusable pure-weight dictionaries
    sg_26 = {L: T["s_g"][L].float().view(256, 512).contiguous() for L in range(26, 40)}
    sg_28 = {L: T["s_g"][L].float().view(256, 512).contiguous() for L in range(28, 40)}

    gsym_26_10_fl20 = build_wiener_dict(gs["E_gsym"], gs["E_t1"], 1.0, 26, 39, floor_val=0.20)
    gsym_28_10_fl15 = build_wiener_dict(gs["E_gsym"], gs["E_t1"], 1.0, 28, 39, floor_val=0.15)
    gsym_28_15_fl10 = build_wiener_dict(gs["E_gsym"], gs["E_t1"], 1.5, 28, 39, floor_val=0.10)
    gsym_28_15_fl05 = build_wiener_dict(gs["E_gsym"], gs["E_t1"], 1.5, 28, 39, floor_val=0.05)
    gsym_30_12_fl10 = build_wiener_dict(gs["E_gsym"], gs["E_t1"], 1.2, 30, 39, floor_val=0.10)

    laser_rare_26 = build_laser_damp_dict(vec["peak_z"], vec["peak_norm_ratio"], 26, 39, rare_only=True, z_q=0.70, power=2.0, floor_val=0.05)
    laser_all_26 = build_laser_damp_dict(vec["peak_z"], vec["peak_norm_ratio"], 26, 39, rare_only=False, z_q=0.75, power=2.0, floor_val=0.05)

    # Pure vector dn_L filters (NO whole-head zeroing!)
    dn_keep_s025 = make_dn_subspace_filter(engine, q_keep=vec["q_dn_keep_struct"], scale_perp=0.25, layer_min=28, layer_max=39)
    dn_keep_s015 = make_dn_subspace_filter(engine, q_keep=vec["q_dn_keep_struct"], scale_perp=0.15, layer_min=28, layer_max=39)
    dn_keep_s000 = make_dn_subspace_filter(engine, q_keep=vec["q_dn_keep_struct"], scale_perp=0.00, layer_min=28, layer_max=39)
    dn_drop_b100 = make_dn_subspace_filter(engine, q_drop=vec["q_dn_drop_stat"], beta_drop=1.00, layer_min=28, layer_max=39)
    dn_hm_eos30, eos_info = build_eos_protected_dn_masks(mixer_heads, vec["eos_align"], lmin=30, lmax=38, tau_min=25.0, eos_keep_top_k=6, scale_val=0.20)
    print(f"  [DN EOS-Protected L30..38] {eos_info}", flush=True)

    # -----------------------------------------------------------------------
    # Step 2: Fast 42-Probe Geometric Sweep (19 crisp 0-token candidates, ~85s!)
    # -----------------------------------------------------------------------
    print("\n=== Step 2: Fast 42-Probe Pure-Vector Sweep (0 Human Text, ALL 40L Alive) ===", flush=True)
    # Registry: (name, family, spec, head_masks, dn_out_fn)
    candidates: List[Tuple[str, str, Optional[MoEPurifySpec], Optional[Dict[int, torch.Tensor]], Optional[Any]]] = [
        # --- Family 1: Zero-DeltaNet-Edit MoE Compositions (Guaranteed rep4=0.0 EOS!) ---
        ("C1_L26_Z085_T200_GSym28_fl15", "moe_only",
         MoEPurifySpec("C1", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00, neuron_scale_by_layer=gsym_28_10_fl15),
         None, None),
        ("C2_L26_Z085_T200_GSym30_fl10", "moe_only",
         MoEPurifySpec("C2", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00, neuron_scale_by_layer=gsym_30_12_fl10),
         None, None),
        ("C3_L26_Z090_T200_GSym26_fl20", "moe_only",
         MoEPurifySpec("C3", 26, 39, gate_mode="presilu_z_pos", gate_c=0.90, s_g_by_layer=sg_26, top_k=32, router_temp=2.00, neuron_scale_by_layer=gsym_26_10_fl20),
         None, None),
        ("C4_L28_GSym_lam15_fl05_Top8", "moe_only",
         MoEPurifySpec("C4", 28, 39, neuron_scale_by_layer=gsym_28_15_fl05),
         None, None),
        ("C5_L26_Top48_T250_Z080", "moe_only",
         MoEPurifySpec("C5", 26, 39, gate_mode="presilu_z_pos", gate_c=0.80, s_g_by_layer=sg_26, top_k=48, router_temp=2.50),
         None, None),
        ("C6_L26_Z085_T200_GSym28_lam15_fl10", "moe_only",
         MoEPurifySpec("C6", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00, neuron_scale_by_layer=gsym_28_15_fl10),
         None, None),
        # --- Family 2: Pure Static-Weight 248K-Vocab L_inf Laser-Needle Damping (`0` tokens!) ---
        ("Linf1_L26_RareLaser_Top8", "moe_only",
         MoEPurifySpec("Linf1", 26, 39, neuron_scale_by_layer=laser_rare_26),
         None, None),
        ("Linf2_L26_AllLaser_Top8", "moe_only",
         MoEPurifySpec("Linf2", 26, 39, neuron_scale_by_layer=laser_all_26),
         None, None),
        ("Linf3_L26_Z085_T200_RareLaser", "moe_only",
         MoEPurifySpec("Linf3", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00, neuron_scale_by_layer=laser_rare_26),
         None, None),
        ("Linf4_C1_plus_RareLaser", "moe_only",
         MoEPurifySpec("Linf4", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00,
                       neuron_scale_by_layer=multiply_neuron_dicts(gsym_28_10_fl15, laser_rare_26)),
         None, None),
        # --- Family 3: Pure Vector DeltaNet Subspace Filters (ZERO whole-head deletion!) ---
        ("DNsub1_KeepStruct128_s025", "dn_only", None, None, dn_keep_s025),
        ("DNsub2_KeepStruct128_s000", "dn_only", None, None, dn_keep_s000),
        ("DNsub3_DropStat128_b100", "dn_only", None, None, dn_drop_b100),
        ("DNsub4_L30_38_EOSProt_s020", "dn_only", None, dn_hm_eos30, None),
        # --- Family 4: Unified Two-Act Pure-Vector Candidates (MoE + Loop-Free DN Subspace!) ---
        ("U2C_1_C1__plus__DNKeep_s025", "unified",
         MoEPurifySpec("U2C_1", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00, neuron_scale_by_layer=gsym_28_10_fl15),
         None, dn_keep_s025),
        ("U2C_2_L3__plus__DNKeep_s015", "unified",
         MoEPurifySpec("U2C_2", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00),
         None, dn_keep_s015),
        ("U2C_3_C1_Laser__plus__DNKeep_s025", "unified",
         MoEPurifySpec("U2C_3", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00,
                       neuron_scale_by_layer=multiply_neuron_dicts(gsym_28_10_fl15, laser_rare_26)),
         None, dn_keep_s025),
        ("U2C_4_C2__plus__DNDropStat_b100", "unified",
         MoEPurifySpec("U2C_4", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00, neuron_scale_by_layer=gsym_30_12_fl10),
         None, dn_drop_b100),
        ("U2C_5_C1__plus__DNEOSProt_L30_38", "unified",
         MoEPurifySpec("U2C_5", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00, neuron_scale_by_layer=gsym_28_10_fl15),
         dn_hm_eos30, None),
    ]

    cand_map = {c[0]: c for c in candidates}
    for cname, _fam, csp, chm, cdn in candidates:
        results[cname] = _eval_candidate(engine, probes, cname, csp, chm, cdn, run_live=False, run_dp=False)

    # -----------------------------------------------------------------------
    # Step 3: Auto-Gate & Run Fast Batched B=9 Live Socratic on Top 5 ONLY (~2.5 min!)
    # -----------------------------------------------------------------------
    def _rank_key(cname: str) -> Tuple[int, float, float]:
        p = results[cname]["42p"]
        # Hard viability gate: OB==100%, REAS>=50%, non-collapsed (col_pct<40%)
        viable = int(p["ob_seq_ch"] >= 99.9 and p["reas_seq_ch"] >= 50.0 and p["col_pct"] < 40.0)
        # Prefer lowest trivia prob + lowest trivia margin (and high entropy!)
        score = float(p["triv_all_prob"]) + 0.02 * max(float(p["triv_all_margin"]), -5.0) - 0.02 * float(p["triv_all_ent"])
        return (-viable, score, -float(p["reas_margin"]))

    moe_only_names = sorted([c[0] for c in candidates if c[1] == "moe_only"], key=_rank_key)
    unified_names = sorted([c[0] for c in candidates if c[1] == "unified"], key=_rank_key)
    selected_live = moe_only_names[:2] + unified_names[:3]
    print(f"\n=== Step 3: Fast Batched B=9 Live Socratic + Honest Abstention (Top 5: {selected_live}) ===", flush=True)

    for cname in selected_live:
        _, _fam, csp, chm, cdn = cand_map[cname]
        results[cname] = _eval_candidate(
            engine, probes, cname, csp, chm, cdn, run_live=True, run_dp=True, batched_live=use_batched
        )

    report = {
        "phase": "stage2c_warp_0tok_purify",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "batched_parity": parity,
        "laser_diag": vec["laser_diag"],
        "dn_diag": vec["dn_diag"],
        "selected_live": selected_live,
        "results": results,
    }
    out_json = out_dir / "stage2c_warp_0tok_purify.json"
    _atomic_json_save(out_json, report)
    print(f"\n[Stage 2C DONE in {report['elapsed_min']} min] Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
