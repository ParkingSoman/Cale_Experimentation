"""Matched Qwen3.5-2B Layer-22 Hardware Benchmark (Apple M5 MPS vs. UVA CUDA GPUs).

Measures exact wall-clock speed on real Qwen3.5-2B Layer-22 shapes (`d=2048, M=6144, V=248320, T=128`):
  1. 6144x6144 SwiGLU Write-Only Cholesky repair (GPU/MPS-resident vs legacy CPU np.ix_ path)
  2. 262,144-probe Corridor QMC inside Layer-22 SwiGLU (exact `fast_corridor_lab` shape)
  3. 5-Suite Layer-22 + Layer-23 hidden-state screening (640 seqs x 128 tok, zero lm_head!)
  4. Exact 248,320-vocab `lm_head` + `logsumexp` on 1 full suite (16,256 tokens -> directly compares to UVA `5.61s`!)
  5. Layer-22 + Layer-23 forward+backward gradient step (exact `exp2` / Stage-3 inner loop!)
"""
import argparse
import json
import math
import platform
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def sync_dev(dev: torch.device):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def pick_device(req: str = "auto") -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class MiniSwiGLU(nn.Module):
    def __init__(self, d=2048, m=6144):
        super().__init__()
        self.gate_proj = nn.Linear(d, m, bias=False)
        self.up_proj = nn.Linear(d, m, bias=False)
        self.down_proj = nn.Linear(m, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MiniFullAttnBlock(nn.Module):
    """Exact Qwen3.5-2B Layer-23 full-attention block FLOP shape (d=2048, M=6144, 8q/2kv heads, hd=256)."""

    def __init__(self, d=2048, m=6144, nq=8, nkv=2, hd=256):
        super().__init__()
        self.nq, self.nkv, self.hd = nq, nkv, hd
        self.q_proj = nn.Linear(d, nq * hd, bias=False)
        self.k_proj = nn.Linear(d, nkv * hd, bias=False)
        self.v_proj = nn.Linear(d, nkv * hd, bias=False)
        self.o_proj = nn.Linear(nq * hd, d, bias=False)
        self.mlp = MiniSwiGLU(d, m)

    def forward(self, x):
        B, T, D = x.shape
        # RMSNorm approx
        h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        q = self.q_proj(h).view(B, T, self.nq, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.nkv, self.hd).transpose(1, 2).repeat_interleave(self.nq // self.nkv, dim=1)
        v = self.v_proj(h).view(B, T, self.nkv, self.hd).transpose(1, 2).repeat_interleave(self.nq // self.nkv, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(attn.transpose(1, 2).reshape(B, T, D))
        u = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        return x + self.mlp(u)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    dev = pick_device(args.device)
    dt_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    dtype = dt_map[args.dtype]
    if dev.type == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        dtype = torch.float16

    if dev.type == "cuda":
        hw_name = f"{torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/(1024**3):.1f} GB)"
    elif dev.type == "mps":
        hw_name = f"Apple Silicon MPS ({platform.machine()})"
    else:
        hw_name = f"CPU ({platform.processor()})"

    print(f"=== Matched Qwen3.5-2B Layer-22 Benchmark | dev={dev} | dtype={dtype} | hw={hw_name} ===", flush=True)
    torch.manual_seed(0)

    d, M, V, T = 2048, 6144, 248320, 128
    results = {"device": str(dev), "dtype": str(dtype), "hw": hw_name}

    # --- 1. 6144x6144 Write-Only Cholesky (50% cut: nK=3072, nD=3072) ---
    # Note: MPS doesn't implement cholesky natively for all sizes -> benchmark both dev and CPU-LAPACK fallback!
    G_np = np.random.default_rng(0).standard_normal((M, 512), dtype=np.float32)
    G_mat = (G_np @ G_np.T) / 512.0 + np.eye(M, dtype=np.float32) * 0.1
    K_idx = np.arange(0, M // 2, dtype=np.int64)
    D_idx = np.arange(M // 2, M, dtype=np.int64)
    Wd_D = np.random.default_rng(1).standard_normal((d, len(D_idx)), dtype=np.float32)

    # Legacy CPU np.ix_ + float64 copy path (what llm_common.py currently does!)
    G64 = G_mat.astype(np.float64)
    t0 = time.perf_counter()
    G_KK = 0.5 * (G64[np.ix_(K_idx, K_idx)] + G64[np.ix_(K_idx, K_idx)].T)
    G_KD = G64[np.ix_(K_idx, D_idx)]
    RHS = (G_KD @ Wd_D.astype(np.float64).T).astype(np.float32)
    G_reg = (G_KK + np.eye(len(K_idx)) * 1e-2).astype(np.float32)
    L = torch.linalg.cholesky(torch.from_numpy(G_reg))
    _ = torch.cholesky_solve(torch.from_numpy(RHS), L)
    sec_chol_legacy = time.perf_counter() - t0

    # Fast torch-resident slice + Cholesky (on dev if CUDA, or fast float32 torch on CPU/MPS)
    G_t = torch.from_numpy(G_mat).to(dev)
    Wd_t = torch.from_numpy(Wd_D).to(dev)
    K_t = torch.from_numpy(K_idx).to(dev)
    D_t = torch.from_numpy(D_idx).to(dev)
    sync_dev(dev)
    t0 = time.perf_counter()
    G_kk = G_t.index_select(0, K_t).index_select(1, K_t)
    G_kk.diagonal().add_(1e-2)
    RHS_t = G_t.index_select(0, K_t).index_select(1, D_t) @ Wd_t.T
    if dev.type == "mps":
        # Cholesky on CPU Accelerate/LAPACK is blazingly fast on Apple M5!
        L2 = torch.linalg.cholesky(G_kk.cpu())
        _ = torch.cholesky_solve(RHS_t.cpu(), L2).to(dev)
    else:
        L2 = torch.linalg.cholesky(G_kk)
        _ = torch.cholesky_solve(RHS_t, L2)
    sync_dev(dev)
    sec_chol_fast = time.perf_counter() - t0
    results["b1_cholesky_legacy_sec"] = round(sec_chol_legacy, 3)
    results["b1_cholesky_fast_sec"] = round(sec_chol_fast, 3)
    print(f"  [1] 6144x6144 Cholesky (c50p): legacy={sec_chol_legacy:.3f}s -> fast={sec_chol_fast:.3f}s ({sec_chol_legacy/max(sec_chol_fast,1e-6):.1f}x)", flush=True)
    del G_np, G_mat, G64, G_t, Wd_t

    # --- 2. 262,144-probe Corridor QMC inside Layer-22 SwiGLU + 6144x6144 Gram ---
    mlp22 = MiniSwiGLU(d, M).to(device=dev, dtype=dtype).eval()
    S_t = torch.randn((d, d), device=dev, dtype=dtype) * 0.02
    mu_u = torch.zeros(d, device=dev, dtype=dtype)
    G_acc = torch.zeros((M, M), device=dev, dtype=torch.float32)
    n_probes, bs_p = 262144, 4096
    # Warmup
    with torch.no_grad():
        zw = torch.randn((1024, d), device=dev, dtype=dtype)
        aw = F.silu(mlp22.gate_proj(zw)) * mlp22.up_proj(zw)
        _ = aw.T @ aw
    sync_dev(dev)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(0, n_probes, bs_p):
            z = torch.randn((bs_p, d), device=dev, dtype=dtype)
            u = mu_u + z @ S_t
            a = F.silu(mlp22.gate_proj(u)) * mlp22.up_proj(u)
            G_acc.add_(a.float().T @ a.float())
    sync_dev(dev)
    sec_corridor = time.perf_counter() - t0
    results["b2_corridor_262k_sec"] = round(sec_corridor, 3)
    print(f"  [2] 262k-probe Corridor QMC + Gram: {sec_corridor:.3f}s (UVA adriatic ref: ~9.8s)", flush=True)
    del S_t, G_acc

    # --- 3. 5-Suite Layer-22 + Layer-23 Hidden-State Screening (640 seqs x 128 tok, zero lm_head!) ---
    blk23 = MiniFullAttnBlock(d, M).to(device=dev, dtype=dtype).eval()
    bs_s = 16
    # Warmup
    with torch.no_grad():
        xw = torch.randn((bs_s, T, d), device=dev, dtype=dtype)
        _ = blk23(xw + mlp22(xw))
    sync_dev(dev)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(5):  # 5 suites
            for _ in range(128 // bs_s):  # 128 seqs per suite
                hb = torch.randn((bs_s, T, d), device=dev, dtype=dtype)
                h22 = hb + mlp22(hb)
                h23 = blk23(h22)
                _ = h23.pow(2).mean()
    sync_dev(dev)
    sec_h23_5suites = time.perf_counter() - t0
    results["b3_h23_screen_5suites_sec"] = round(sec_h23_5suites, 3)
    print(f"  [3] 5-Suite Layer-23 Fast Screen (640 seqs, 0 lm_head): {sec_h23_5suites:.3f}s ({sec_h23_5suites/5:.3f}s/suite)", flush=True)

    # --- 4. Exact 248,320-Vocab `lm_head` + `logsumexp` on 1 Full Suite (16,256 tokens) ---
    W_lm = torch.randn((V, d), device=dev, dtype=dtype) * 0.02
    h_fs = torch.randn((16256, d), device=dev, dtype=dtype)
    tok_chunk = 512
    # Warmup
    with torch.no_grad():
        _ = torch.logsumexp(F.linear(h_fs[:64], W_lm).float(), dim=-1)
    sync_dev(dev)
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, 16256, tok_chunk):
            zs = F.linear(h_fs[i:i + tok_chunk], W_lm)
            lse = torch.logsumexp(zs.float(), dim=-1)
            _ = lse.sum()
    sync_dev(dev)
    sec_lmhead_1suite = time.perf_counter() - t0
    results["b4_exact_248k_lmhead_1suite_sec"] = round(sec_lmhead_1suite, 3)
    print(f"  [4] Exact 248k-vocab lm_head (1 suite = 16,256 tok): {sec_lmhead_1suite:.3f}s (UVA adriatic03 ref: 5.61s!)", flush=True)
    del W_lm, h_fs

    # --- 5. Layer-22 + Layer-23 Forward+Backward Gradient Step (10 iters, 64 seqs x 128 tok) ---
    mlp22_tr = MiniSwiGLU(d, M).to(device=dev, dtype=dtype).train()
    for p in blk23.parameters():
        p.requires_grad_(False)
    hb_tr = torch.randn((8, T, d), device=dev, dtype=dtype)
    yt_tr = torch.randn((8, T, d), device=dev, dtype=dtype)
    # Warmup
    loss = (blk23(hb_tr + mlp22_tr(hb_tr)) - yt_tr).pow(2).mean()
    loss.backward()
    mlp22_tr.zero_grad()
    sync_dev(dev)
    t0 = time.perf_counter()
    for _ in range(10):
        mlp22_tr.zero_grad()
        loss = (blk23(hb_tr + mlp22_tr(hb_tr)) - yt_tr).pow(2).mean()
        loss.backward()
    sync_dev(dev)
    sec_10steps = time.perf_counter() - t0
    results["b5_l22_l23_10_grad_steps_bs8_sec"] = round(sec_10steps, 3)
    print(f"  [5] 10 fwd+bwd steps (Layer22->23, bs=8, T=128): {sec_10steps:.3f}s ({sec_10steps*100:.1f}ms/step)", flush=True)

    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
