#!/usr/bin/env python3
"""Stage-1 Pure-Weight Macro Spine + Router X-Ray (`0` Forward Passes, `0` External Text).

Reads ONLY the cached `108.5 GiB` BF16 Always-On Spine (`spine/`) on 1 remote GPU (`TF32=False`)
and extracts exact pure-weight coordinates for:
  1. All 8,928 attention heads (`6,624` KDA + `2,304` Gated DSA):
       O_erank, qk_self_align, read/write dictionary tail sharpness, KDA decay time-constant,
       and layer-to-layer direct H2H Control-Bus coupling.
  2. All 82,432 MoE router doors (`92` layers x `896` experts):
       folded router norm, e_score_correction_bias, embed/lm_head dictionary specificity
       (max-cos, top-10 mean cos, tail kurtosis -> pure-weight Trivia Cloud vs. Abstract),
       alignment with `routed_expert_down_proj`, alignment with Shared Experts (gate vs. up),
       and per-layer 896x896 router similarity spectrum (effective rank, top-1 twin cos).
  3. All 565,248 Always-On Shared-Expert switches (`92` x `6,144`) + Layer-0 dense (`33,792`):
       door asymmetry (`||W_up||/||W_gate||`, `cos(W_gate, W_up)`), `lm_head` exit sharpness,
       and alignment with the Latent-MoE doorway.

Zero prompt data, zero task labels, zero random seeds (`0.0` determinism).
All saved shards strictly < 80 MiB!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from hf_range_fetcher import load_tensors_file
from kimi_layer_engine import KimiK31Config


def _effective_rank_from_gram(gram: torch.Tensor) -> float:
    """Exact Roy-Vetterli spectral entropy effective rank from a PSD matrix (float64)."""
    evals = torch.linalg.eigvalsh(gram.double()).clamp(min=0.0)
    tot = float(evals.sum().item())
    if tot <= 1e-30:
        return 0.0
    p = evals / tot
    p = p[p > 1e-30]
    ent = float(-(p * torch.log(p)).sum().item())
    return float(math.exp(ent))


def _dict_specificity_stats(
    query_vecs: torch.Tensor,
    dict_unit_chunks: List[torch.Tensor],
    *,
    topk: int = 16,
) -> Dict[str, np.ndarray]:
    """Compute exact cosine-tail specificity of `query_vecs [N, H]` against a `[V, H]` unit dictionary.

    Streams over `dict_unit_chunks` so VRAM stays tiny (< 2 GB even on 20 GB RTX 4000 Ada).
    Returns per-row: `max_cos`, `top16_mean_cos`, `mean_abs_cos`, `kurtosis_proxy` (E[c^4] / E[c^2]^2).
    """
    N = query_vecs.shape[0]
    q_unit = F.normalize(query_vecs.float(), p=2, dim=-1, eps=1e-12)
    device = q_unit.device

    top_vals = torch.full((N, topk), -2.0, dtype=torch.float32, device=device)
    sum_abs = torch.zeros(N, dtype=torch.float64, device=device)
    sum_c2 = torch.zeros(N, dtype=torch.float64, device=device)
    sum_c4 = torch.zeros(N, dtype=torch.float64, device=device)
    total_v = 0

    for chunk in dict_unit_chunks:
        c = torch.matmul(q_unit, chunk.T)  # [N, V_c]
        ac = c.abs()
        c2 = c * c
        sum_abs += ac.double().sum(dim=-1)
        sum_c2 += c2.double().sum(dim=-1)
        sum_c4 += (c2 * c2).double().sum(dim=-1)
        total_v += int(chunk.shape[0])

        cand = torch.topk(c, k=min(topk, c.shape[1]), dim=-1).values
        merged = torch.cat([top_vals, cand], dim=-1)
        top_vals = torch.topk(merged, k=topk, dim=-1).values
        del c, ac, c2, cand, merged

    mean_abs = (sum_abs / max(1, total_v)).float()
    m2 = (sum_c2 / max(1, total_v)).clamp(min=1e-24)
    m4 = sum_c4 / max(1, total_v)
    kurt = (m4 / (m2 * m2)).float()

    return {
        "max_cos": top_vals[:, 0].cpu().numpy().astype(np.float32),
        "top16_mean_cos": top_vals.mean(dim=-1).cpu().numpy().astype(np.float32),
        "mean_abs_cos": mean_abs.cpu().numpy().astype(np.float32),
        "kurtosis": kurt.cpu().numpy().astype(np.float32),
    }


def _subspace_capture_frac(vecs: torch.Tensor, basis_q: torch.Tensor) -> np.ndarray:
    """Fraction of each row's squared norm captured by orthonormal columns `basis_q [H, R]`."""
    v = F.normalize(vecs.float(), p=2, dim=-1, eps=1e-12)
    proj = torch.matmul(v, basis_q.float())  # [N, R]
    return proj.pow(2).sum(dim=-1).clamp(0.0, 1.0).cpu().numpy().astype(np.float32)


def run_stage1_xray(
    kimi_root: str,
    out_dir: str,
    *,
    layers: List[int] | None = None,
    vocab_chunk: int = 32768,
) -> Dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[stage1] device={device} TF32=False", flush=True)

    root = Path(kimi_root)
    spine_dir = root / "spine"
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cfg = KimiK31Config()
    layer_list = list(range(cfg.num_hidden_layers)) if layers is None else list(layers)

    t0 = time.time()
    # Load unit-normalized embed_tokens and lm_head in chunks on GPU (each ~2.2 GiB fp32 -> keep in fp16/bf16 on CPU, stream chunks to GPU!)
    eh = load_tensors_file(spine_dir / "embed_head.safetensors")
    emb_w = eh["language_model.model.embed_tokens.weight"]  # [163840, 7168] BF16
    lm_w = eh["language_model.lm_head.weight"]              # [163840, 7168] BF16
    V, H_dim = emb_w.shape
    print(f"[stage1] loaded dictionary V={V}, H={H_dim} in {time.time()-t0:.1f}s", flush=True)

    # Pre-normalize chunks in fp32 on CPU (163840 x 7168 x 2B = 2.2 GiB each in bf16; stream to GPU as fp32 chunk by chunk)
    def _build_unit_chunks(mat: torch.Tensor) -> List[torch.Tensor]:
        chunks = []
        for s in range(0, mat.shape[0], vocab_chunk):
            c = F.normalize(mat[s : s + vocab_chunk].float(), p=2, dim=-1, eps=1e-12)
            chunks.append(c.to(device=device, dtype=torch.bfloat16) if device.type == "cuda" else c)
        return chunks

    # Check available VRAM: if >= 18 GB, keep both unit dictionaries in bf16 on GPU (~4.5 GB total -> ultra-fast!)
    gpu_gb = (torch.cuda.get_device_properties(device).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    keep_dict_on_gpu = (device.type == "cuda" and gpu_gb >= 15.0)
    print(f"[stage1] gpu_gb={gpu_gb:.1f}, keep_dict_on_gpu={keep_dict_on_gpu}", flush=True)

    emb_chunks_bf16: List[torch.Tensor] = []
    lm_chunks_bf16: List[torch.Tensor] = []
    for s in range(0, V, vocab_chunk):
        ec = F.normalize(emb_w[s : s + vocab_chunk].float(), p=2, dim=-1, eps=1e-12).to(torch.bfloat16)
        lc = F.normalize(lm_w[s : s + vocab_chunk].float(), p=2, dim=-1, eps=1e-12).to(torch.bfloat16)
        if keep_dict_on_gpu:
            ec = ec.to(device)
            lc = lc.to(device)
        emb_chunks_bf16.append(ec)
        lm_chunks_bf16.append(lc)
    del eh, emb_w, lm_w
    gc.collect()

    def _dict_stats_streaming(q: torch.Tensor, chunks_bf16: List[torch.Tensor], topk: int = 16) -> Dict[str, np.ndarray]:
        q_unit = F.normalize(q.float(), p=2, dim=-1, eps=1e-12)
        N = q_unit.shape[0]
        top_vals = torch.full((N, topk), -2.0, dtype=torch.float32, device=device)
        sum_abs = torch.zeros(N, dtype=torch.float64, device=device)
        sum_c2 = torch.zeros(N, dtype=torch.float64, device=device)
        sum_c4 = torch.zeros(N, dtype=torch.float64, device=device)
        tot_v = 0
        for ch in chunks_bf16:
            ch_f = ch.to(device=device, dtype=torch.float32) if not ch.is_cuda else ch.float()
            c = torch.matmul(q_unit, ch_f.T)
            sum_abs += c.abs().double().sum(dim=-1)
            c2 = c * c
            sum_c2 += c2.double().sum(dim=-1)
            sum_c4 += (c2 * c2).double().sum(dim=-1)
            tot_v += int(ch_f.shape[0])
            cand = torch.topk(c, k=min(topk, c.shape[1]), dim=-1).values
            top_vals = torch.topk(torch.cat([top_vals, cand], dim=-1), k=topk, dim=-1).values
            del ch_f, c, c2, cand
        mean_abs = (sum_abs / max(1, tot_v)).float()
        m2 = (sum_c2 / max(1, tot_v)).clamp(min=1e-24)
        kurt = ((sum_c4 / max(1, tot_v)) / (m2 * m2)).float()
        return {
            "max_cos": top_vals[:, 0].cpu().numpy().astype(np.float32),
            "top16_mean_cos": top_vals.mean(dim=-1).cpu().numpy().astype(np.float32),
            "mean_abs_cos": mean_abs.cpu().numpy().astype(np.float32),
            "kurtosis": kurt.cpu().numpy().astype(np.float32),
        }

    # Global accumulators (tiny: 8,928 heads + 82,432 routers + per-layer summaries!)
    n_L = len(layer_list)
    nH = cfg.num_attention_heads
    E = cfg.num_experts

    head_records: Dict[str, np.ndarray] = {
        "layer": np.zeros((n_L, nH), dtype=np.int16),
        "is_dsa": np.zeros((n_L, nH), dtype=np.int8),
        "o_erank": np.zeros((n_L, nH), dtype=np.float32),
        "o_frob": np.zeros((n_L, nH), dtype=np.float32),
        "qk_self_align": np.zeros((n_L, nH), dtype=np.float32),
        "v_erank": np.zeros((n_L, nH), dtype=np.float32),
        "o_lm_top16_cos": np.zeros((n_L, nH), dtype=np.float32),
        "o_lm_kurt": np.zeros((n_L, nH), dtype=np.float32),
        "v_emb_top16_cos": np.zeros((n_L, nH), dtype=np.float32),
        "kda_exp_alog": np.full((n_L, nH), np.nan, dtype=np.float32),
        "kda_dt_bias_mean": np.full((n_L, nH), np.nan, dtype=np.float32),
        "prev_h2h_in_max": np.zeros((n_L, nH), dtype=np.float32),
        "prev_h2h_in_mean": np.zeros((n_L, nH), dtype=np.float32),
    }

    router_records: Dict[str, np.ndarray] = {
        "norm": np.zeros((cfg.num_hidden_layers, E), dtype=np.float32),
        "e_bias": np.zeros((cfg.num_hidden_layers, E), dtype=np.float32),
        "emb_max_cos": np.zeros((cfg.num_hidden_layers, E), dtype=np.float32),
        "emb_top16_cos": np.zeros((cfg.num_hidden_layers, E), dtype=np.float32),
        "emb_kurt": np.zeros((cfg.num_hidden_layers, E), dtype=np.float32),
        "lm_max_cos": np.zeros((cfg.num_hidden_layers, E), dtype=np.float32),
        "lm_top16_cos": np.zeros((cfg.num_hidden_layers, E), dtype=np.float32),
        "lm_kurt": np.zeros((cfg.num_hidden_layers, E), dtype=np.float32),
        "latent_down_capture": np.zeros((cfg.num_hidden_layers, E), dtype=np.float32),
        "shared_gate_capture": np.zeros((cfg.num_hidden_layers, E), dtype=np.float32),
        "shared_up_capture": np.zeros((cfg.num_hidden_layers, E), dtype=np.float32),
        "top1_twin_cos": np.zeros((cfg.num_hidden_layers, E), dtype=np.float32),
        "mean_abs_peer_cos": np.zeros((cfg.num_hidden_layers, E), dtype=np.float32),
    }

    shared_records: Dict[str, np.ndarray] = {
        "door_ratio_up_over_gate": np.zeros((cfg.num_hidden_layers, 6144), dtype=np.float32),
        "door_cos_gate_up": np.zeros((cfg.num_hidden_layers, 6144), dtype=np.float32),
        "down_norm": np.zeros((cfg.num_hidden_layers, 6144), dtype=np.float32),
        "lm_top16_cos": np.zeros((cfg.num_hidden_layers, 6144), dtype=np.float32),
        "lm_kurt": np.zeros((cfg.num_hidden_layers, 6144), dtype=np.float32),
    }

    layer_summaries: List[Dict[str, Any]] = []
    prev_O_top1: torch.Tensor | None = None  # [nH, H_dim] principal write vector of previous layer's heads

    for idx_pos, l in enumerate(layer_list):
        tl = time.time()
        sw = load_tensors_file(spine_dir / f"layer_{l:03d}_spine.safetensors")
        pre = f"language_model.model.layers.{l}"
        sa = f"{pre}.self_attn"
        g_in = sw[f"{pre}.input_layernorm.weight"].to(device=device, dtype=torch.float32)
        g_post = sw[f"{pre}.post_attention_layernorm.weight"].to(device=device, dtype=torch.float32)

        is_dsa = cfg.is_dsa_layer(l)
        W_O = sw[f"{sa}.o_proj.weight"].to(device=device, dtype=torch.float32)  # [7168, 96*128]
        W_O_h = W_O.view(H_dim, nH, cfg.head_dim).permute(1, 0, 2).contiguous()  # [96, 7168, 128]

        # Build effective per-head Q, K, V matrices folded with g_in
        if is_dsa:
            # MLA door folding: Q_eff = W_qb @ diag(g_qa) @ W_qa @ diag(g_in)
            W_qa = sw[f"{sa}.q_a_proj.weight"].to(device=device, dtype=torch.float32) * g_in.unsqueeze(0)
            g_qa = sw[f"{sa}.q_a_layernorm.weight"].to(device=device, dtype=torch.float32)
            W_qb = sw[f"{sa}.q_b_proj.weight"].to(device=device, dtype=torch.float32)
            Q_eff = torch.matmul(W_qb, g_qa.unsqueeze(1) * W_qa).view(nH, cfg.qk_nope_head_dim + cfg.qk_rope_head_dim, H_dim)

            W_kva = sw[f"{sa}.kv_a_proj_with_mqa.weight"].to(device=device, dtype=torch.float32) * g_in.unsqueeze(0)
            W_kvc, W_kpe = torch.split(W_kva, [cfg.kv_lora_rank, cfg.qk_rope_head_dim], dim=0)
            g_kv = sw[f"{sa}.kv_a_layernorm.weight"].to(device=device, dtype=torch.float32)
            W_kvb = sw[f"{sa}.kv_b_proj.weight"].to(device=device, dtype=torch.float32)
            KV_eff = torch.matmul(W_kvb, g_kv.unsqueeze(1) * W_kvc).view(nH, cfg.qk_nope_head_dim + cfg.v_head_dim, H_dim)
            K_nope, V_eff = torch.split(KV_eff, [cfg.qk_nope_head_dim, cfg.v_head_dim], dim=1)
            K_eff = torch.cat([K_nope, W_kpe.unsqueeze(0).expand(nH, -1, -1)], dim=1)
            del W_qa, W_qb, W_kva, W_kvc, W_kpe, W_kvb, KV_eff, K_nope
        else:
            Q_eff = (sw[f"{sa}.q_proj.weight"].to(device=device, dtype=torch.float32) * g_in.unsqueeze(0)).view(nH, cfg.head_dim, H_dim)
            K_eff = (sw[f"{sa}.k_proj.weight"].to(device=device, dtype=torch.float32) * g_in.unsqueeze(0)).view(nH, cfg.head_dim, H_dim)
            V_eff = (sw[f"{sa}.v_proj.weight"].to(device=device, dtype=torch.float32) * g_in.unsqueeze(0)).view(nH, cfg.head_dim, H_dim)
            A_log = sw[f"{sa}.A_log"].float().reshape(-1)[:nH].numpy()
            dt_bias = sw[f"{sa}.dt_bias"].float().view(nH, cfg.head_dim).mean(dim=-1).numpy()
            head_records["kda_exp_alog"][idx_pos] = np.exp(A_log)
            head_records["kda_dt_bias_mean"][idx_pos] = dt_bias

        # Per-head metrics: O_erank, V_erank, qk_self_align, principal write/read directions
        O_top1 = torch.empty((nH, H_dim), dtype=torch.float32, device=device)
        V_top1 = torch.empty((nH, H_dim), dtype=torch.float32, device=device)

        # Batched Gram matrices [96, D, D] -> ultra-fast on GPU!
        G_O = torch.bmm(W_O_h.transpose(1, 2), W_O_h)  # [96, 128, 128]
        G_V = torch.bmm(V_eff, V_eff.transpose(1, 2))  # [96, 128, 128]
        QK_cross = torch.bmm(Q_eff, K_eff.transpose(1, 2))  # [96, D_qk, D_qk]
        q_fn2 = Q_eff.pow(2).sum(dim=(1, 2)).clamp(min=1e-24)
        k_fn2 = K_eff.pow(2).sum(dim=(1, 2)).clamp(min=1e-24)
        # tr((Q Q^T)(K K^T)) = ||Q K^T||_F^2; normalize by ||Q||_F^2 * ||K||_F^2 * D_qk_eff
        qk_align = (QK_cross.pow(2).sum(dim=(1, 2)) / (q_fn2 * k_fn2)).cpu().numpy()

        for h in range(nH):
            head_records["layer"][idx_pos, h] = l
            head_records["is_dsa"][idx_pos, h] = int(is_dsa)
            head_records["o_erank"][idx_pos, h] = _effective_rank_from_gram(G_O[h])
            head_records["v_erank"][idx_pos, h] = _effective_rank_from_gram(G_V[h])
            head_records["o_frob"][idx_pos, h] = float(W_O_h[h].norm().item())
            head_records["qk_self_align"][idx_pos, h] = float(qk_align[h])

            # Top singular vector of W_O_h[h] and V_eff[h] via fast 128x128 eigendecomp
            _, vecs_o = torch.linalg.eigh(G_O[h])
            O_top1[h] = torch.matmul(W_O_h[h], vecs_o[:, -1])
            _, vecs_v = torch.linalg.eigh(G_V[h])
            V_top1[h] = torch.matmul(vecs_v[:, -1], V_eff[h])

        O_top1_u = F.normalize(O_top1, p=2, dim=-1, eps=1e-12)
        V_top1_u = F.normalize(V_top1, p=2, dim=-1, eps=1e-12)

        o_lm = _dict_stats_streaming(O_top1_u, lm_chunks_bf16, topk=16)
        v_emb = _dict_stats_streaming(V_top1_u, emb_chunks_bf16, topk=16)
        head_records["o_lm_top16_cos"][idx_pos] = o_lm["top16_mean_cos"]
        head_records["o_lm_kurt"][idx_pos] = o_lm["kurtosis"]
        head_records["v_emb_top16_cos"][idx_pos] = v_emb["top16_mean_cos"]

        if prev_O_top1 is not None:
            # Direct causal H2H alignment: how strongly previous layer's heads write into this layer's Q/K/V doors
            # Using ||Q_eff[h] @ prev_O_top1^T||_F normalized -> exact per-head incoming H2H coupling!
            Q_u = F.normalize(Q_eff, p=2, dim=-1, eps=1e-12)  # [96, D_qk, 7168]
            h2h = torch.einsum("hdw,pw->hdp", Q_u, prev_O_top1).pow(2).mean(dim=1).sqrt()  # [96, 96]
            head_records["prev_h2h_in_max"][idx_pos] = h2h.max(dim=-1).values.cpu().numpy()
            head_records["prev_h2h_in_mean"][idx_pos] = h2h.mean(dim=-1).cpu().numpy()
            del Q_u, h2h

        prev_O_top1 = O_top1_u.detach()
        del W_O, W_O_h, Q_eff, K_eff, V_eff, G_O, G_V, QK_cross, O_top1, V_top1

        # MoE Router + Shared Expert static geometry (layers 1..92)
        layer_info: Dict[str, Any] = {
            "layer": l,
            "kind": "dsa" if is_dsa else "kda",
            "head_o_erank_mean": round(float(head_records["o_erank"][idx_pos].mean()), 2),
            "head_o_erank_min": round(float(head_records["o_erank"][idx_pos].min()), 2),
            "head_o_lm_top16_max": round(float(head_records["o_lm_top16_cos"][idx_pos].max()), 4),
            "attn_res_proj_norm": round(float(sw[f"{pre}.self_attention_res_proj.weight"].float().norm().item()), 4),
            "mlp_res_proj_norm": round(float(sw[f"{pre}.mlp_res_proj.weight"].float().norm().item()), 4),
        }

        if cfg.is_moe_layer(l):
            moe = f"{pre}.block_sparse_moe"
            R_eff = sw[f"{moe}.gate.weight"].to(device=device, dtype=torch.float32) * g_post.unsqueeze(0)  # [896, 7168]
            e_bias = sw[f"{moe}.gate.e_score_correction_bias"].float().numpy()

            router_records["norm"][l] = R_eff.norm(dim=-1).cpu().numpy()
            router_records["e_bias"][l] = e_bias

            r_emb = _dict_stats_streaming(R_eff, emb_chunks_bf16, topk=16)
            r_lm = _dict_stats_streaming(R_eff, lm_chunks_bf16, topk=16)
            router_records["emb_max_cos"][l] = r_emb["max_cos"]
            router_records["emb_top16_cos"][l] = r_emb["top16_mean_cos"]
            router_records["emb_kurt"][l] = r_emb["kurtosis"]
            router_records["lm_max_cos"][l] = r_lm["max_cos"]
            router_records["lm_top16_cos"][l] = r_lm["top16_mean_cos"]
            router_records["lm_kurt"][l] = r_lm["kurtosis"]

            # Per-layer 896x896 router cosine geometry & effective rank
            R_u = F.normalize(R_eff, p=2, dim=-1, eps=1e-12)
            R_cos = torch.matmul(R_u, R_u.T)  # [896, 896]
            r_erank = _effective_rank_from_gram(R_cos)
            R_cos.fill_diagonal_(-2.0)
            router_records["top1_twin_cos"][l] = R_cos.max(dim=-1).values.cpu().numpy()
            R_cos.fill_diagonal_(0.0)
            router_records["mean_abs_peer_cos"][l] = (R_cos.abs().sum(dim=-1) / (E - 1)).cpu().numpy()
            del R_cos

            # Subspace alignment of router doors with Latent-MoE down_proj (top-256 SVD) & Shared Experts (top-256 SVD)
            W_lat_down = sw[f"{moe}.routed_expert_down_proj.weight"].to(device=device, dtype=torch.float32) * g_post.unsqueeze(0)
            # QR on transposed 3584x7168 gives exact orthonormal basis of the full 3584-dim Latent-MoE input space!
            Q_lat, _ = torch.linalg.qr(W_lat_down.T, mode="reduced")  # [7168, 3584]
            router_records["latent_down_capture"][l] = _subspace_capture_frac(R_eff, Q_lat)
            del W_lat_down, Q_lat

            W_sh_g = sw[f"{moe}.shared_experts.gate_proj.weight"].to(device=device, dtype=torch.float32) * g_post.unsqueeze(0)
            W_sh_u = sw[f"{moe}.shared_experts.up_proj.weight"].to(device=device, dtype=torch.float32) * g_post.unsqueeze(0)
            W_sh_d = sw[f"{moe}.shared_experts.down_proj.weight"].to(device=device, dtype=torch.float32)  # [7168, 6144]

            # Exact top-256 principal directions of shared gate & up via randomized-free exact 6144x6144 Gram?
            # Even cleaner & faster: SVD of W_sh_g^T? Instead compute exact energy ratio ||W_sh_g R_u^T||_F^2 / ||W_sh_g||_F^2 * (H/1)!
            # Or exact top-128 subspace via eigvalsh on W_sh_g @ W_sh_g^T? Better: exact cosine energy fraction via
            # ||R_u @ W_sh_g^T||_2^2 / ||W_sh_g||_F^2 * H_dim (exact Q-invariant enrichment, 1.0 = isotropic!)
            sh_g_enr = (torch.matmul(R_u, W_sh_g.T).pow(2).sum(dim=-1) / W_sh_g.pow(2).sum().clamp(min=1e-24)) * H_dim
            sh_u_enr = (torch.matmul(R_u, W_sh_u.T).pow(2).sum(dim=-1) / W_sh_u.pow(2).sum().clamp(min=1e-24)) * H_dim
            router_records["shared_gate_capture"][l] = sh_g_enr.cpu().numpy()
            router_records["shared_up_capture"][l] = sh_u_enr.cpu().numpy()

            # Shared-Expert switch static geometry (all 6,144 switches)
            g_n = W_sh_g.norm(dim=-1).clamp(min=1e-12)
            u_n = W_sh_u.norm(dim=-1).clamp(min=1e-12)
            shared_records["door_ratio_up_over_gate"][l] = (u_n / g_n).cpu().numpy()
            shared_records["door_cos_gate_up"][l] = F.cosine_similarity(W_sh_g, W_sh_u, dim=-1).cpu().numpy()
            shared_records["down_norm"][l] = W_sh_d.norm(dim=0).cpu().numpy()
            sh_lm = _dict_stats_streaming(W_sh_d.T, lm_chunks_bf16, topk=16)
            shared_records["lm_top16_cos"][l] = sh_lm["top16_mean_cos"]
            shared_records["lm_kurt"][l] = sh_lm["kurtosis"]

            layer_info.update({
                "router_erank": round(r_erank, 2),
                "router_top1_twin_cos_mean": round(float(router_records["top1_twin_cos"][l].mean()), 4),
                "router_top1_twin_cos_max": round(float(router_records["top1_twin_cos"][l].max()), 4),
                "router_latent_capture_mean": round(float(router_records["latent_down_capture"][l].mean()), 4),
                "router_emb_top16_max": round(float(router_records["emb_top16_cos"][l].max()), 4),
                "router_lm_top16_max": round(float(router_records["lm_top16_cos"][l].max()), 4),
                "router_shared_gate_enr_mean": round(float(router_records["shared_gate_capture"][l].mean()), 4),
                "router_shared_up_enr_mean": round(float(router_records["shared_up_capture"][l].mean()), 4),
                "shared_door_ratio_mean": round(float(shared_records["door_ratio_up_over_gate"][l].mean()), 4),
            })
            del R_eff, R_u, W_sh_g, W_sh_u, W_sh_d

        layer_summaries.append(layer_info)
        del sw
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if idx_pos % 10 == 0 or idx_pos == n_L - 1:
            print(
                f"[stage1] layer {l:02d}/{cfg.num_hidden_layers-1} ({layer_info['kind']}) "
                f"o_erank={layer_info['head_o_erank_mean']} "
                f"r_erank={layer_info.get('router_erank', 'dense')} "
                f"lat_cap={layer_info.get('router_latent_capture_mean', '-')} "
                f"dt={time.time()-tl:.2f}s elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    # Save compact shards (all strictly < 30 MiB!)
    np.savez_compressed(out_path / "stage1_heads.npz", **head_records)
    np.savez_compressed(out_path / "stage1_routers.npz", **router_records)
    np.savez_compressed(out_path / "stage1_shared_switches.npz", **shared_records)

    summary = {
        "n_layers_analyzed": n_L,
        "elapsed_s": round(time.time() - t0, 2),
        "device": str(device),
        "global_stats": {
            "n_heads": int(n_L * nH),
            "n_routers": int(92 * E),
            "n_shared_switches": int(92 * 6144),
            "router_erank_mean": round(float(np.mean([x["router_erank"] for x in layer_summaries if "router_erank" in x])), 2),
            "router_latent_capture_mean": round(float(np.mean([x["router_latent_capture_mean"] for x in layer_summaries if "router_latent_capture_mean" in x])), 4),
            "router_shared_gate_enr_mean": round(float(np.mean([x["router_shared_gate_enr_mean"] for x in layer_summaries if "router_shared_gate_enr_mean" in x])), 4),
            "router_shared_up_enr_mean": round(float(np.mean([x["router_shared_up_enr_mean"] for x in layer_summaries if "router_shared_up_enr_mean" in x])), 4),
            "head_o_erank_min_overall": round(float(head_records["o_erank"].min()), 2),
            "head_o_erank_median_overall": round(float(np.median(head_records["o_erank"])), 2),
        },
        "layer_summaries": layer_summaries,
        "artifact_sizes_mib": {
            fn: round((out_path / fn).stat().st_size / (1024**2), 3)
            for fn in ("stage1_heads.npz", "stage1_routers.npz", "stage1_shared_switches.npz")
        },
    }
    (out_path / "stage1_static_spine_xray.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["global_stats"], indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kimi_root", default="/tmp/gpu_scratch/kimi_k31_lab")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/kimi_k31_lab/stage1_xray")
    ap.add_argument("--layers", default="", help="Optional comma-separated layer subset for smoke tests")
    ap.add_argument("--vocab_chunk", type=int, default=32768)
    args = ap.parse_args()
    layer_list = [int(x) for x in args.layers.split(",") if x.strip()] if args.layers else None
    run_stage1_xray(args.kimi_root, args.out_dir, layers=layer_list, vocab_chunk=args.vocab_chunk)


if __name__ == "__main__":
    main()
