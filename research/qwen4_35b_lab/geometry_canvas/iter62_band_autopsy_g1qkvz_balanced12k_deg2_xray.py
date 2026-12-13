#!/usr/bin/env python3
"""Iteration 62 (~8 min on A100):
FULL CROSS-STREAM 100,000x SUPER-SYNTHESIS:
  1. PART 1 (~40s) — Exact Band Autopsy + `0exp` Starvation Audit of `Iter 61 F4` (`2.95B`):
     Pinpoints whether `Ded = 0%` came from `L00-09` (`0exp` starved experts) vs `L10-19` vs `L20-39`!
  2. PART 2 (~70s) — Disjoint `-0.489B` Lossless Backbone Compression (`HCOnly 0.995` `-0.172B` +
     `G1_FullVocab_WGraph + River` sink-inclusive `QKVZ_995` `-0.317B`, `o_proj=UNTOUCHED`!)
     Verified immediately on BOTH Raw 35B Teacher AND Smooth Oracle (`REAS >= 77.8%, p >= 0.75`)
     + Quick `L08 / L15` Even-Parity Degree-2 Bilinear Choir (`Poly2Even`, `r_q=64 -> 2,080` monomials,
       `4.39M` params/layer, exact global `0.3s` Cholesky optimum, `f(-x)=+f(x)`, `no_dc=0.0`!) X-Ray!
  3. PART 3 (~5 min) — Full 40-Layer `< 2.95B` Forging With Unlocked `+50,000` Neurons (`190,464` Total!):
     - `M1_Balanced12k_OpenLoopDD_ShDown_2p91B`:
         `L00: 8192`, `L01-09: 12288 (DeltaNets) / 8192 (Self-Attn)` with **`min_per_expert = 16` (`0exp = 0`!)**,
         `L10-19: 6144 / 4608` (`min_per_expert = 8`), `L20-29: 1536`, `L30-39: 768` (`min_per_expert = 2`),
         `CtxSobolev` + `OpenLoopDD` + `sh_down` (`o_proj = OFF`!) + `Sigma-Delta (gamma = 0.35)` + `L20` re-anchor!
     - `M2_Balanced12k_plus_EvenDeg2Choir_2p96B`:
         Same `M1` PLUS exact **Even-Parity Degree-2 Quadratic Choir** (`r_q=64`, `4.39M`/layer on `L00-09` = `0.044B`!)
         attacking the exact even-parity residual (`f(-x) = +f(x)`) that odd-parity `W_0` mathematically cannot touch!
     Runs 26-probe microscope (`det=0.0`, `no_dc=0.0`, `mult=1.00` FIXED) + Band Check + Live 4-Room Socratic
     + automatic Strictly Sealed Blind Verification if clean!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fast_socratic_gpu_eval import run_full_4room_socratic_gpu  # noqa: E402
from frontier_smooth_oracle_xray import _dequant_chunks, eval_chunks_mode  # noqa: E402
from iter33_contextual_sobolev_and_lexical_split_xray import GroupCenterOp, eval_centered_metrics  # noqa: E402
from iter41_backbone_svd_and_m7_sobolev_xray import (  # noqa: E402
    factorize_weighted_from_input_cov,
    factorize_weighted_from_output_cov,
    sqrt_psd_fp64,
)
from iter58_loop_cure_and_exactprune_40L import fit_anchored_exact_prune_layer  # noqa: E402
from iter60_50k_zoomout_pristine_topm_w0_xray import (  # noqa: E402
    PristineTopMCoreOp,
    eval_pristine_chunked,
    score_all_neurons_4laws,
)
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from public_clean_river_and_full256_router_xray import (  # noqa: E402
    PUBLIC_RIVER_CACHE,
    build_or_load_public_clean_river,
)
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from sealed_unseen_socratic_eval import run_sealed_blind_socratic_gpu  # noqa: E402
from smooth_core_frontier_xray import capped_silu, eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from whole_system_coadapt_foundry import solve_joint_backbone_coadapt_ridge  # noqa: E402


class PristineDeg2CoreOp(nn.Module):
    """Pristine Top-M SwiGLU + W_0 + Optional Even-Parity Degree-2 Quadratic Choir (`f(-x)=+f(x)`, strict `no_dc==0.0`!)."""

    def __init__(
        self,
        w0: torch.Tensor,          # [D, D] bf16
        g_mat: torch.Tensor,       # [M, D] bf16
        u_mat: torch.Tensor,       # [M, D] bf16
        d_mat: torch.Tensor,       # [D, M] bf16
        e_idx: torch.Tensor,       # [M] long
        chart_temp: float = 0.50,
        mirror_cap: float = 0.0,
        out_scale: float = 1.0,
        v_q: Optional[torch.Tensor] = None,     # [r_q, D] bf16
        c_q: Optional[torch.Tensor] = None,     # [D, P_q] bf16
        inv_z_rms: float = 1.0,
    ) -> None:
        super().__init__()
        self.register_buffer("w0", w0.contiguous())
        self.register_buffer("g_mat", g_mat.contiguous())
        self.register_buffer("u_mat", u_mat.contiguous())
        self.register_buffer("d_mat", d_mat.contiguous())
        self.register_buffer("e_idx", e_idx.to(torch.long).contiguous())
        self.chart_temp = float(chart_temp)
        self.mirror_cap = float(mirror_cap)
        self.out_scale = float(out_scale)
        self.inv_z_rms = float(inv_z_rms)
        if v_q is not None and c_q is not None:
            r_q = int(v_q.shape[0])
            tri = torch.triu_indices(r_q, r_q, device=v_q.device)
            self.register_buffer("v_q", v_q.contiguous())
            self.register_buffer("c_q", c_q.contiguous())
            self.register_buffer("tri_i", tri[0].contiguous())
            self.register_buffer("tri_j", tri[1].contiguous())
            self.has_deg2 = True
        else:
            self.has_deg2 = False

    def param_count(self) -> int:
        tot = int(self.w0.numel() + self.g_mat.numel() + self.u_mat.numel() + self.d_mat.numel() + self.e_idx.numel())
        if self.has_deg2:
            tot += int(self.v_q.numel() + self.c_q.numel())
        return tot

    def forward(
        self,
        x: torch.Tensor,
        a_out: Optional[torch.Tensor] = None,
        router_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert router_logits is not None
        p = F.softmax(router_logits.float() / self.chart_temp, dim=-1)
        xb = x.to(self.g_mat.dtype)
        ga = F.linear(xb, self.g_mat).float()
        ua = F.linear(xb, self.u_mat).float()
        h = p[:, self.e_idx] * capped_silu(ga, self.mirror_cap) * ua
        out = F.linear(h.to(self.d_mat.dtype), self.d_mat).float() + F.linear(xb, self.w0).float()
        if self.has_deg2:
            z = F.linear(xb, self.v_q).float() * self.inv_z_rms
            q_feat = (z[:, self.tri_i] * z[:, self.tri_j]).to(self.c_q.dtype)
            out = out + F.linear(q_feat, self.c_q).float()
        if self.out_scale != 1.0:
            out = out * self.out_scale
        return out.to(x.dtype)


@torch.no_grad()
def fit_even_deg2_choir(
    x_tr: torch.Tensor, r_tr: torch.Tensor,
    x_va: torch.Tensor, r_va: torch.Tensor,
    r_q: int = 64, chunk_n: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor, float, Dict[str, Any]]:
    """Exact 0-SGD global Cholesky Even-Parity Degree-2 Quadratic Choir (`f(-x)=+f(x)`, `f(0)=0`, ~4.39M params for r_q=64!)."""
    dev = x_tr.device
    D = int(x_tr.shape[1])
    # Top-r_q principal subspace of `x_tr`
    Cx = (x_tr.double().T @ x_tr.double()) / float(max(int(x_tr.shape[0]), 1))
    _, vx = torch.linalg.eigh(0.5 * (Cx + Cx.T))
    V_q = vx[:, -r_q:].T.float().contiguous()  # [r_q, D]
    z_tr = F.linear(x_tr, V_q)
    inv_z_rms = 1.0 / max(float(z_tr.pow(2).mean().sqrt().item()), 1e-6)
    z_tr.mul_(inv_z_rms)
    z_va = F.linear(x_va, V_q) * inv_z_rms

    tri = torch.triu_indices(r_q, r_q, device=dev)
    ti, tj = tri[0], tri[1]
    P_q = int(ti.numel())

    G = torch.zeros((P_q, P_q), dtype=torch.float32, device=dev)
    QtR = torch.zeros((P_q, D), dtype=torch.float32, device=dev)
    for i0 in range(0, int(x_tr.shape[0]), chunk_n):
        i1 = min(i0 + chunk_n, int(x_tr.shape[0]))
        qb = z_tr[i0:i1, ti] * z_tr[i0:i1, tj]
        G.addmm_(qb.T, qb)
        QtR.addmm_(qb.T, r_tr[i0:i1])
        del qb
    G = 0.5 * (G + G.T)
    md = max(float(torch.diagonal(G).mean().item()), 1e-12)
    d_ar = torch.arange(P_q, device=dev)
    orig_diag = G[d_ar, d_ar].clone()

    q_va = z_va[:, ti] * z_va[:, tj]
    base_mse = float(r_va.pow(2).sum().item())
    best_mse = base_mse
    best_rel = 1e9
    best_C = torch.zeros((D, P_q), dtype=torch.float32, device=dev)
    for rel in (1e-4, 1e-3, 1e-2, 5e-2, 2e-1, 1.0, 5.0, 20.0):
        G[d_ar, d_ar] = orig_diag + float(rel) * md
        try:
            Lc = torch.linalg.cholesky(G)
            C_try = torch.cholesky_solve(QtR, Lc).T.float()  # [D, P_q]
        except RuntimeError:
            continue
        mse = float((r_va - F.linear(q_va, C_try)).pow(2).sum().item())
        if mse < best_mse:
            best_mse, best_rel, best_C = mse, rel, C_try.contiguous()
        del Lc, C_try
    del G, QtR, z_tr, z_va, q_va
    va_cut = 1.0 - best_mse / max(base_mse, 1e-12)
    return V_q, best_C, inv_z_rms, {"r_q": r_q, "P_q": P_q, "best_rel": best_rel, "va_cut": round(va_cut, 4)}


@torch.no_grad()
def eval_even_deg2_choir(x: torch.Tensor, V_q: torch.Tensor, C_q: torch.Tensor, inv_z_rms: float, chunk_n: int = 4096) -> torch.Tensor:
    N, D = int(x.shape[0]), int(C_q.shape[0])
    r_q = int(V_q.shape[0])
    tri = torch.triu_indices(r_q, r_q, device=x.device)
    ti, tj = tri[0], tri[1]
    out = torch.empty((N, D), dtype=torch.float32, device=x.device)
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        zb = F.linear(x[i0:i1].float(), V_q.float()) * float(inv_z_rms)
        out[i0:i1] = F.linear(zb[:, ti] * zb[:, tj], C_q.float())
    return out


@torch.no_grad()
def gather_balanced_pristine_neurons(
    chunks: List[Dict[str, torch.Tensor]],
    scores_floor: torch.Tensor,  # [E*C] full-vocab + river energy for per-expert floor
    scores_main: torch.Tensor,   # [E*C] CtxSobolev or RawEn for remaining slots
    M: int,
    min_per_expert: int = 16,
    scale_L: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Guaranteed `0exp = 0` balanced neuron selection: `min_per_expert` floor per expert + top remaining by `scores_main`!"""
    dev = scores_main.device
    D = int(chunks[0]["dn_full"].shape[1])
    C = int(chunks[0]["dn_full"].shape[2])
    E = int(scores_main.numel()) // C
    M_eff = min(int(M), int(scores_main.numel()))
    k_floor = min(int(min_per_expert), C, M_eff // E)

    selected = torch.zeros((E * C,), dtype=torch.bool, device=dev)
    if k_floor > 0:
        sf_2d = scores_floor.view(E, C)
        _, f_idx = torch.topk(sf_2d, k=k_floor, dim=-1)  # [E, k_floor]
        flat_f = (torch.arange(E, device=dev).unsqueeze(1) * C + f_idx).reshape(-1)
        selected[flat_f] = True

    rem = M_eff - int(selected.sum().item())
    if rem > 0:
        sm_masked = scores_main.clone()
        sm_masked[selected] = -1e30
        _, r_idx = torch.topk(sm_masked, k=rem)
        selected[r_idx] = True

    top_flat = torch.nonzero(selected, as_tuple=False).squeeze(-1)
    top_e = top_flat // C
    top_c = top_flat % C
    zero_exp = int((torch.bincount(top_e, minlength=E) == 0).sum().item())

    G = torch.empty((int(top_flat.numel()), D), dtype=torch.bfloat16, device=dev)
    U = torch.empty((int(top_flat.numel()), D), dtype=torch.bfloat16, device=dev)
    D_mat = torch.empty((D, int(top_flat.numel())), dtype=torch.bfloat16, device=dev)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        mask = (top_e >= e0) & (top_e < e1)
        if not bool(mask.any().item()):
            continue
        le, lc = top_e[mask] - e0, top_c[mask]
        G[mask] = ch["g_full"][le, lc]
        U[mask] = ch["u_full"][le, lc]
        D_mat[:, mask] = (ch["dn_full"][le, :, lc].float() * float(scale_L)).T.to(torch.bfloat16)
    return G.contiguous(), U.contiguous(), D_mat.contiguous(), top_e.contiguous(), zero_exp


@torch.no_grad()
def build_g1_fullvocab_wgraph_seqs(
    emb_w: torch.Tensor, lm_w: torch.Tensor, tok: Any, V: int,
    n_seqs: int = 192, seq_len: int = 64, seed: int = 62,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-dreaming uniform full-vocabulary weight-graph walks (`W_lm @ W_emb^T`, 16,384 clean tokens -> 0 formatting shift!)."""
    dev = emb_w.device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    vocab = tok.get_vocab()
    clean_vids = [
        tid for s, tid in sorted(vocab.items(), key=lambda kv: kv[1])
        if tid < V and 1 <= len(s) <= 20 and all(32 <= ord(c) < 127 for c in s)
    ]
    n_pool = min(16384, len(clean_vids))
    step = max(1, len(clean_vids) // n_pool)
    pool_ids = torch.tensor(clean_vids[::step][:n_pool], dtype=torch.long)

    E_p = F.normalize(emb_w[pool_ids.to(dev)].float(), dim=-1)
    L_p = F.normalize(lm_w[pool_ids.to(dev)].float(), dim=-1)
    K_nb = 16
    nb_idx = torch.empty((n_pool, K_nb), dtype=torch.long)
    for i0 in range(0, n_pool, 2048):
        i1 = min(i0 + 2048, n_pool)
        sim = L_p[i0:i1] @ E_p.T
        sim[torch.arange(i1 - i0, device=dev), torch.arange(i0, i1, device=dev)] = -1e9
        _, topk = torch.topk(sim, k=K_nb, dim=-1)
        nb_idx[i0:i1] = topk.cpu()
    del E_p, L_p

    perm = torch.randperm(n_pool, generator=gen)
    ids_out = torch.empty((n_seqs, seq_len), dtype=torch.long)
    cur = perm[:n_seqs].clone()
    for t in range(seq_len):
        ids_out[:, t] = pool_ids[cur]
        ch = torch.randint(0, K_nb, (n_seqs,), generator=gen)
        cur = nb_idx[cur, ch]
    return ids_out, torch.ones_like(ids_out)


def load_iter61_f4_ckpt(path: Path, R: int = 40) -> Tuple[List[PristineTopMCoreOp], List[Optional[torch.Tensor]], Dict[str, torch.Tensor]]:
    sd = load_safetensors(str(path))
    ops: List[PristineTopMCoreOp] = []
    sh_d: List[Optional[torch.Tensor]] = []
    bb_sd = {k: v for k, v in sd.items() if ".bb_" in k}
    for L in range(R):
        pfx = f"L{L:02d}."
        ops.append(
            PristineTopMCoreOp(
                w0=sd[pfx + "pr_w0"], g_mat=sd[pfx + "pr_g_mat"], u_mat=sd[pfx + "pr_u_mat"],
                d_mat=sd[pfx + "pr_d_mat"], e_idx=sd[pfx + "pr_e_idx"].to(torch.long),
                chart_temp=float(sd[pfx + "pr_chart_temp"].item()),
                mirror_cap=float(sd[pfx + "pr_mirror_cap"].item()),
                out_scale=float(sd[pfx + "pr_out_scale"].item()),
                use_top8=False,
            )
        )
        sh_d.append(sd.get(pfx + "pr_dW_sh_down", None))
    return ops, sh_d, bb_sd


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(62)
    N, D, r_q = 1200, 24, 12
    Vt = torch.linalg.qr(torch.randn(D, r_q))[0].T  # [r_q, D] orthonormal
    z_lat = torch.randn(N, r_q) * 2.0
    x = z_lat @ Vt + 0.02 * torch.randn(N, D)
    zt = F.linear(x, Vt)
    tri = torch.triu_indices(r_q, r_q)
    qt = zt[:, tri[0]] * zt[:, tri[1]]
    Ct = torch.randn(D, int(tri.shape[1])) * 0.1
    y = F.linear(qt, Ct)
    Vq, Cq, inv_z, st = fit_even_deg2_choir(x[:1000], y[:1000], x[1000:], y[1000:], r_q=r_q)
    pred = eval_even_deg2_choir(x[1000:], Vq, Cq, inv_z)
    r2 = eval_field_metrics(y[1000:], pred)["r2"]
    assert r2 > 0.99, f"Poly2Even smoke failed: r2={r2} st={st}"

    # Verify strict even parity `f(-x) == +f(x)` & `no_dc == 0.0`!
    op = PristineDeg2CoreOp(
        w0=torch.zeros(D, D).bfloat16(), g_mat=torch.zeros(4, D).bfloat16(), u_mat=torch.zeros(4, D).bfloat16(),
        d_mat=torch.zeros(D, 4).bfloat16(), e_idx=torch.zeros(4, dtype=torch.long),
        v_q=Vq.bfloat16(), c_q=Cq.bfloat16(), inv_z_rms=inv_z,
    )
    z0 = torch.zeros(2, D, dtype=torch.bfloat16)
    dc = float(op(z0, z0, torch.zeros(2, 8, dtype=torch.bfloat16)).abs().max().item())
    assert dc == 0.0
    xp = x[:4].bfloat16()
    rl = torch.zeros(4, 8, dtype=torch.bfloat16)
    ev_diff = float((op(xp, xp, rl) - op(-xp, -xp, rl)).abs().max().item())
    assert ev_diff < 1e-4, f"Even parity violated: {ev_diff}"
    print(f"[iter62 SMOKE PASS] Even-Deg2 Choir r2={r2:.5f} (va_cut={st['va_cut']}) even_diff={ev_diff:.6f} no_dc={dc}!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--ckpt61", type=str, default="/content/out/smooth_core/rcm_iter61_F4_Pos4_Rollout_ShDown_SD_W0_2.95B_40L.safetensors")
    ap.add_argument("--n_river", type=int, default=384)
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "iter62_band_autopsy_g1qkvz_balanced12k_deg2_xray.json"

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    V = int(engine.text_cfg.vocab_size)
    E = int(engine.moe_nf4[0].num_experts)
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    probes = build_microscope_probes()
    p_seqs = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": p["prompt"]}]), add_special_tokens=False) for p in probes]
    Bp, Tp = len(p_seqs), max(len(s) for s in p_seqs)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos: List[int] = []
    is_reas_body = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_reas_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, (s, p) in enumerate(zip(p_seqs, probes)):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
        if p["axis"] != "trivia_trap":
            if len(s) > 4:
                is_reas_body[i, 4 : len(s) - 1] = True
            is_reas_dec[i, len(s) - 1] = True
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)

    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=PUBLIC_RIVER_CACHE)
    ids_all, am_all = river["ids"], river["am"]
    B_rv, T_max = int(ids_all.shape[0]), int(ids_all.shape[1])

    # Collect clean baseline river stats & raw_sq across all 40L (first 96 seqs) + G1 Full-Vocab Weight-Graph walks!
    ids_g1, am_g1 = build_g1_fullvocab_wgraph_seqs(engine.embed_tokens.weight, engine.lm_head_weight, engine.tokenizer, V=V, n_seqs=192, seq_len=64, seed=62)
    print(f"[iter62] Built G1 Full-Vocab Weight-Graph walks: {tuple(ids_g1.shape)} (0 dreams, 0 human text!)", flush=True)

    # Save pristine original backbone weights for clean Part 1 & Part 2 verification
    orig_bb: Dict[Tuple[int, str], torch.Tensor] = {}
    for L in range(R):
        lay = engine.layers[L]
        orig_bb[(L, "sh")] = lay.mlp.shared_expert.down_proj.weight.data.detach().cpu().clone()
        orig_bb[(L, "ahc_down")] = lay.attn_hyper_connection.input_mix_weight_down.weight.data.detach().cpu().clone()
        orig_bb[(L, "ahc_up")] = lay.attn_hyper_connection.input_mix_weight_up.weight.data.detach().cpu().clone()
        orig_bb[(L, "mhc_down")] = lay.mlp_hyper_connection.input_mix_weight_down.weight.data.detach().cpu().clone()
        orig_bb[(L, "mhc_up")] = lay.mlp_hyper_connection.input_mix_weight_up.weight.data.detach().cpu().clone()
        if lay.layer_type == "linear_attention":
            orig_bb[(L, "in_proj_qkv")] = lay.linear_attn.in_proj_qkv.weight.data.detach().cpu().clone()
            orig_bb[(L, "in_proj_z")] = lay.linear_attn.in_proj_z.weight.data.detach().cpu().clone()
        else:
            orig_bb[(L, "q_proj")] = lay.self_attn.q_proj.weight.data.detach().cpu().clone()

    # Collect covariances for BOTH HCOnly (River, pos>=0) AND QKVZ (0.5*G1 + 0.5*River, pos>=0) + raw_sq40!
    cov_a_riv = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_a_g1 = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_ahc_down = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_ahc_up = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_mhc_down = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_mhc_up = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cur_m: List[Any] = [None]
    mode_cov: List[str] = ["riv"]
    hks = []

    def _mk_a_hook(li: int):
        def _h(_m, inp, _o):
            mm = cur_m[0]
            if mm is not None:
                x = inp[0].reshape(-1, D)[mm].double()
                if mode_cov[0] == "riv":
                    cov_a_riv[li].addmm_(x.T, x)
                else:
                    cov_a_g1[li].addmm_(x.T, x)
        return _h

    def _mk_ih(lst, li):
        def _h(_m, inp, _o):
            mm = cur_m[0]
            if mm is not None and mode_cov[0] == "riv":
                x = inp[0].reshape(-1, int(inp[0].shape[-1]))[mm].double()
                lst[li].addmm_(x.T, x)
        return _h

    def _mk_oh(lst, li):
        def _h(_m, _i, out):
            mm = cur_m[0]
            if mm is not None and mode_cov[0] == "riv":
                y = out.reshape(-1, int(out.shape[-1]))[mm].double()
                lst[li].addmm_(y.T, y)
        return _h

    for L in range(R):
        lay = engine.layers[L]
        hks.append((lay.linear_attn.in_proj_qkv if lay.layer_type == "linear_attention" else lay.self_attn.q_proj).register_forward_hook(_mk_a_hook(L)))
        hks.append(lay.attn_hyper_connection.input_mix_weight_down.register_forward_hook(_mk_oh(cov_ahc_down, L)))
        hks.append(lay.attn_hyper_connection.input_mix_weight_up.register_forward_hook(_mk_ih(cov_ahc_up, L)))
        hks.append(lay.mlp_hyper_connection.input_mix_weight_down.register_forward_hook(_mk_oh(cov_mhc_down, L)))
        hks.append(lay.mlp_hyper_connection.input_mix_weight_up.register_forward_hook(_mk_ih(cov_mhc_up, L)))

    raw_sq40 = [0.0] * R
    raw_cnt40 = [0] * R
    cal_x40: List[List[torch.Tensor]] = [[] for _ in range(R)]
    g1_x40: List[List[torch.Tensor]] = [[] for _ in range(R)]
    n_tok_riv, n_tok_g1 = 0, 0
    mode_cov[0] = "riv"
    for i0 in range(0, 96, 16):
        i1 = min(i0 + 16, 96)
        bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
        cur_m[0] = (ba > 0).reshape(-1)
        n_tok_riv += int(cur_m[0].sum().item())
        ro = engine.forward_with_editor(bi, attention_mask=ba, record_layers=list(range(R)))
        cur_m[0] = None
        bm = ba.clone(); bm[:, :4] = 0; bm_b = bm.bool().cpu()
        for L in range(R):
            ym = ro["moe_out"][L][bm_b].float()
            raw_sq40[L] += float(ym.pow(2).sum().item())
            raw_cnt40[L] += int(ym.numel())
            cal_x40[L].append(ro["m_in"][L][bm_b].to(torch.bfloat16).cpu())
        del ro
    mode_cov[0] = "g1"
    for i0 in range(0, int(ids_g1.shape[0]), 32):
        i1 = min(i0 + 32, int(ids_g1.shape[0]))
        bi, ba = ids_g1[i0:i1].to(dev), am_g1[i0:i1].to(dev)
        cur_m[0] = (ba > 0).reshape(-1)
        n_tok_g1 += int(cur_m[0].sum().item())
        ro = engine.forward_with_editor(bi, attention_mask=ba, record_layers=list(range(R)))
        cur_m[0] = None
        for L in range(R):
            g1_x40[L].append(ro["m_in"][L].reshape(-1, D).to(torch.bfloat16).cpu())
        del ro
    for hk in hks:
        hk.remove()
    torch.cuda.empty_cache()

    t_sched = [(0.50, 0.0) if L <= 19 else (1.25, 1.28) for L in range(R)]
    scs40 = []
    for L in range(R):
        tp_L, mc_L = t_sched[L]
        mc_opt = None if mc_L <= 0.0 else mc_L
        xc = torch.cat(cal_x40[L], dim=0)[:4096].float().to(dev)
        cal_x40[L].clear()
        r_raw = math.sqrt(max(raw_sq40[L] / max(raw_cnt40[L], 1), 1e-12))
        ch_L = _dequant_chunks(engine.moe_nf4[L], dev)
        ys = eval_chunks_mode(ch_L, xc, engine.layers[L].mlp.gate.weight, "soft", tp_L, mc_opt, 1.0)
        scs40.append(min(10.0, max(0.5, r_raw / float(ys.pow(2).mean().sqrt().clamp_min(1e-6).item()))))
        del ch_L, xc, ys
    del cal_x40

    # =========================================================================
    # PART 1: EXACT BAND AUTOPSY + `0exp` AUDIT OF `Iter 61 F4`!
    # =========================================================================
    part1_res: Dict[str, Any] = {}
    part1_zexp: List[int] = []
    if Path(args.ckpt61).exists():
        print("\n" + "=" * 104, flush=True)
        print("PART 1: EXACT BAND AUTOPSY + `0exp` STARVATION AUDIT OF `Iter 61 F4` (2.95B)!", flush=True)
        print("=" * 104, flush=True)
        tp1 = time.time()
        ops61, sh61, bb61 = load_iter61_f4_ckpt(Path(args.ckpt61), R=R)
        for L in range(R):
            z_e = int((torch.bincount(ops61[L].e_idx, minlength=E) == 0).sum().item())
            part1_zexp.append(z_e)
        print(
            f"  [Iter 61 F4 Starved Experts (`0exp` / 256)] "
            f"L00-03={part1_zexp[0:4]} | L04-09={part1_zexp[4:10]} | L10-19={part1_zexp[10:20]} | "
            f"L20-29 mean={sum(part1_zexp[20:30])/10:.1f} | L30-39 mean={sum(part1_zexp[30:40])/10:.1f}",
            flush=True,
        )
        # Apply F4's HCOnly weights cleanly during Part 1
        for k_bb, v_bb in bb61.items():
            if k_bb.endswith("_B"):
                L_i = int(k_bb[1:3])
                nm = k_bb[7:-2]
                A_t = bb61[k_bb[:-2] + "_A"].to(dev, dtype=engine.dtype)
                B_t = v_bb.to(dev, dtype=engine.dtype)
                lay = engine.layers[L_i]
                mod = {
                    "ahc_down": lay.attn_hyper_connection.input_mix_weight_down,
                    "ahc_up": lay.attn_hyper_connection.input_mix_weight_up,
                    "mhc_down": lay.mlp_hyper_connection.input_mix_weight_down,
                    "mhc_up": lay.mlp_hyper_connection.input_mix_weight_up,
                }.get(nm)
                if mod is not None:
                    mod.weight.data.copy_(B_t @ A_t)

        bands = [
            ("B0_Full40_L00_39", set(range(0, 40))),
            ("B1_Front20_L00_19", set(range(0, 20))),
            ("B2_Back20_L20_39", set(range(20, 40))),
            ("B3_L00_09_ONLY", set(range(0, 10))),
            ("B4_L10_19_ONLY", set(range(10, 20))),
            ("B5_Back30_L10_39", set(range(10, 40))),
            ("B6_Back34_L06_39", set(range(6, 40))),
        ]
        h_init = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
        h_b = {bn: h_init.clone() for bn, _ in bands}
        del h_init
        for L in range(R):
            lay = engine.layers[L]
            rw = lay.mlp.gate.weight
            tp_L, mc_L = t_sched[L]
            mc_opt = None if mc_L <= 0.0 else mc_L
            sc_L = scs40[L]
            chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
            op_g = ops61[L].to(dev)
            dsh_g = sh61[L].to(dev, dtype=engine.dtype) if sh61[L] is not None else None
            se = lay.mlp.shared_expert
            for bn, rcm_set in bands:
                h = h_b[bn]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
                a_i, ha, ai = lay.attn_hyper_connection(h)
                ao = lay.linear_attn(a_i, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe_p, attention_mask=idx_p, cache=None)[0]
                hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                m_i, hm, mi = lay.mlp_hyper_connection(hpa)
                mf = m_i.reshape(-1, D)
                g_sh = F.sigmoid(lay.mlp.shared_expert_gate(mf))
                h_sh = g_sh * (F.silu(se.gate_proj(mf)) * se.up_proj(mf))
                sh = se.down_proj(h_sh)
                if L in rcm_set:
                    co = op_g(mf, mf, F.linear(mf, rw))
                    if dsh_g is not None:
                        sh = sh + F.linear(h_sh, dsh_g)
                else:
                    co = eval_chunks_mode(chunks_L, mf, rw, "soft", tp_L, mc_opt, sc_L).to(engine.dtype)
                h_b[bn] = hm + ((sh + co).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            op_g.cpu()
            del chunks_L, dsh_g
        for bn, _ in bands:
            lp = F.linear(engine.final_mixer(h_b[bn])[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
            sc = score_variant_logits(lp, probes, engine.tokenizer)["summary"]
            ov, tr = sc["overall_reasoning"], sc["trivia_trap"]
            print(
                f"  [{bn:20s}] REAS={ov['choice_acc']*100:5.1f}% (Ded={sc['deduction']['choice_acc']*100:3.0f} CF={sc['counterfactual']['choice_acc']*100:3.0f} Code={sc['code_state']['choice_acc']*100:3.0f}) "
                f"p={ov['mean_prob']:.2f} col={ov['top1_collapse_rate']*100:4.1f}% | Triv={tr['top1_acc']*100:3.0f}% (m={tr['mean_margin']:+.2f})",
                flush=True,
            )
            part1_res[bn] = sc
        del h_b, ops61, sh61, bb61
        # Restore pristine HC weights before Part 2
        for L in range(R):
            lay = engine.layers[L]
            lay.attn_hyper_connection.input_mix_weight_down.weight.data.copy_(orig_bb[(L, "ahc_down")].to(dev, dtype=engine.dtype))
            lay.attn_hyper_connection.input_mix_weight_up.weight.data.copy_(orig_bb[(L, "ahc_up")].to(dev, dtype=engine.dtype))
            lay.mlp_hyper_connection.input_mix_weight_down.weight.data.copy_(orig_bb[(L, "mhc_down")].to(dev, dtype=engine.dtype))
            lay.mlp_hyper_connection.input_mix_weight_up.weight.data.copy_(orig_bb[(L, "mhc_up")].to(dev, dtype=engine.dtype))
        torch.cuda.empty_cache()
        print(f"  Part 1 complete in {time.time()-tp1:.1f}s!", flush=True)

    # =========================================================================
    # PART 2: DISJOINT `-0.489B` LOSSLESS BACKBONE (`HCOnly 0.995` + `G1+River QKVZ_995`) VERIFICATION!
    # =========================================================================
    print("\n" + "=" * 104, flush=True)
    print("PART 2: VERIFY DISJOINT `-0.489B` BACKBONE (`HCOnly 0.995` + `0.5*G1 + 0.5*River QKVZ_995`, o_proj=UNTOUCHED!)", flush=True)
    print("=" * 104, flush=True)
    tp2 = time.time()

    bb_export_sd: Dict[str, torch.Tensor] = {}
    hc_saved, qkvz_saved = 0, 0
    inv_nr, inv_ng = 1.0 / float(max(n_tok_riv, 1)), 1.0 / float(max(n_tok_g1, 1))
    for L in range(R):
        lay = engine.layers[L]
        # HCOnly 0.995 (River, sink-inclusive)
        for nm, mod, kind, cv in [
            ("ahc_down", lay.attn_hyper_connection.input_mix_weight_down, "out", cov_ahc_down[L] * inv_nr),
            ("ahc_up", lay.attn_hyper_connection.input_mix_weight_up, "in", sqrt_psd_fp64(cov_ahc_up[L] * inv_nr)),
            ("mhc_down", lay.mlp_hyper_connection.input_mix_weight_down, "out", cov_mhc_down[L] * inv_nr),
            ("mhc_up", lay.mlp_hyper_connection.input_mix_weight_up, "in", sqrt_psd_fp64(cov_mhc_up[L] * inv_nr)),
        ]:
            Bf, Af, st = factorize_weighted_from_input_cov(mod.weight.data, cv, 0.995) if kind == "in" else factorize_weighted_from_output_cov(mod.weight.data, cv, 0.995)
            if Bf is not None and Af is not None:
                mod.weight.data.copy_((Bf @ Af).to(dev, dtype=engine.dtype))
                bb_export_sd[f"L{L:02d}.bb_{nm}_B"] = Bf.to(torch.bfloat16).cpu().contiguous()
                bb_export_sd[f"L{L:02d}.bb_{nm}_A"] = Af.to(torch.bfloat16).cpu().contiguous()
            hc_saved += int(st["raw_p"] - st["kept_p"])

        # G1+River Balanced QKVZ_995 (`o_proj / out_proj` 100% untouched!)
        cr = cov_a_riv[L] * inv_nr
        cg = cov_a_g1[L] * inv_ng
        tr_r = float(torch.trace(cr).clamp_min(1e-12).item())
        tr_g = float(torch.trace(cg).clamp_min(1e-12).item())
        c_mix = 0.5 * (cr / tr_r) + 0.5 * (cg / tr_g)
        ca_h = sqrt_psd_fp64(c_mix)
        q_specs = (
            [("in_proj_qkv", lay.linear_attn.in_proj_qkv), ("in_proj_z", lay.linear_attn.in_proj_z)]
            if lay.layer_type == "linear_attention"
            else [("q_proj", lay.self_attn.q_proj)]
        )
        for nm, mod in q_specs:
            Bf, Af, st = factorize_weighted_from_input_cov(mod.weight.data, ca_h, 0.995)
            if Bf is not None and Af is not None:
                mod.weight.data.copy_((Bf @ Af).to(dev, dtype=engine.dtype))
                bb_export_sd[f"L{L:02d}.bb_{nm}_B"] = Bf.to(torch.bfloat16).cpu().contiguous()
                bb_export_sd[f"L{L:02d}.bb_{nm}_A"] = Af.to(torch.bfloat16).cpu().contiguous()
            qkvz_saved += int(st["raw_p"] - st["kept_p"])
        del ca_h, cr, cg, c_mix
    del cov_a_riv, cov_a_g1, cov_ahc_down, cov_ahc_up, cov_mhc_down, cov_mhc_up
    bb_saved_tot = hc_saved + qkvz_saved
    bb_B = (1_787_200_000 - bb_saved_tot) / 1e9
    print(f"  Disjoint Backbone SVD: HCOnly=-{hc_saved/1e9:.4f}B + G1+Riv_QKVZ=-{qkvz_saved/1e9:.4f}B => TOTAL=-{bb_saved_tot/1e9:.4f}B -> backbone={bb_B:.4f}B!", flush=True)

    # Verify BOTH Raw 35B Teacher AND Smooth Oracle on the compressed backbone!
    ro_t = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=())
    sc_t = score_variant_logits(ro_t["logits"][idx_ar, lp_t].float().cpu(), probes, engine.tokenizer)["summary"]
    ov_t, tr_t = sc_t["overall_reasoning"], sc_t["trivia_trap"]
    print(
        f"  [Raw35B_HC+G1QKVZ_995  ] REAS={ov_t['choice_acc']*100:5.1f}% (Ded={sc_t['deduction']['choice_acc']*100:3.0f} CF={sc_t['counterfactual']['choice_acc']*100:3.0f} Code={sc_t['code_state']['choice_acc']*100:3.0f}) "
        f"p={ov_t['mean_prob']:.2f} col={ov_t['top1_collapse_rate']*100:4.1f}% | Triv={tr_t['top1_acc']*100:3.0f}% (m={tr_t['mean_margin']:+.2f})",
        flush=True,
    )
    del ro_t

    h_op = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h_op = h_op + engine.ple_absorber(ids_p, h_op, engine.embed_tokens.weight).to(engine.dtype)
        a_i, ha, ai = lay.attn_hyper_connection(h_op)
        ao = lay.linear_attn(a_i, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe_p, attention_mask=idx_p, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_i, hm, mi = lay.mlp_hyper_connection(hpa)
        mf = m_i.reshape(-1, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        tp_L, mc_L = t_sched[L]
        ch_L = _dequant_chunks(engine.moe_nf4[L], dev)
        co = eval_chunks_mode(ch_L, mf, lay.mlp.gate.weight, "soft", tp_L, None if mc_L <= 0.0 else mc_L, scs40[L]).to(engine.dtype)
        h_op = hm + ((sh + co).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        del ch_L
    sc_ora_bb = score_variant_logits(F.linear(engine.final_mixer(h_op)[idx_ar, lp_t], engine.lm_head_weight).float().cpu(), probes, engine.tokenizer)["summary"]
    ov_o, tr_o = sc_ora_bb["overall_reasoning"], sc_ora_bb["trivia_trap"]
    print(
        f"  [Oracle_HC+G1QKVZ_995  ] REAS={ov_o['choice_acc']*100:5.1f}% (Ded={sc_ora_bb['deduction']['choice_acc']*100:3.0f} CF={sc_ora_bb['counterfactual']['choice_acc']*100:3.0f} Code={sc_ora_bb['code_state']['choice_acc']*100:3.0f}) "
        f"p={ov_o['mean_prob']:.2f} col={ov_o['top1_collapse_rate']*100:4.1f}% | Triv={tr_o['top1_acc']*100:3.0f}% (m={tr_o['mean_margin']:+.2f}) ({time.time()-tp2:.1f}s)",
        flush=True,
    )
    del h_op, orig_bb
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 3: FULL 40L `< 2.95B` FORGE — BALANCED `12k` (`min_per_expert=16`, `0exp=0`) + EVEN-PARITY DEG2 CHOIR!
    # =========================================================================
    print("\n" + "=" * 104, flush=True)
    print("PART 3: FULL 40L `< 2.95B` FORGE — `190,464` BALANCED NEURONS (`L00-09 M=12,288, 0exp=0`) + EVEN-DEG2 CHOIR!", flush=True)
    print("=" * 104, flush=True)
    tp3 = time.time()

    # Exact `< 2.95B` width schedule pouring unlocked `+50k` neurons straight into L00-09!
    m_sched = []
    min_exp_sched = []
    for L in range(R):
        is_sa = (engine.layers[L].layer_type != "linear_attention")
        if L == 0:
            m_sched.append(8192); min_exp_sched.append(16)
        elif L <= 9:
            m_sched.append(8192 if is_sa else 12288); min_exp_sched.append(16)
        elif L <= 19:
            m_sched.append(4608 if is_sa else 6144); min_exp_sched.append(8)
        elif L <= 29:
            m_sched.append(1536); min_exp_sched.append(2)
        else:
            m_sched.append(768); min_exp_sched.append(2)

    B2 = min(int(args.n_river), B_rv)
    n_tr2, n_va2 = int(0.80 * B2), int(0.10 * B2)
    mb = 32
    n_mb = (B2 + mb - 1) // mb
    tr_p4, va_p4, ood_p4, tid_v_list = [], [], [], []
    off = 0
    for k in range(n_mb):
        i0, i1 = k * mb, min((k + 1) * mb, B2)
        bi, ba = ids_all[i0:i1], am_all[i0:i1]
        v_loc = ba.reshape(-1).bool()
        nv = int(v_loc.sum().item())
        tid_v_list.append(bi.reshape(-1)[v_loc].cpu())
        doc_g = torch.arange(i0, i1).unsqueeze(1).expand(i1 - i0, T_max).reshape(-1)[v_loc]
        pos_g = torch.arange(T_max).unsqueeze(0).expand(i1 - i0, T_max).reshape(-1)[v_loc]
        tr_p4.append(off + torch.nonzero((pos_g >= 4) & (doc_g < n_tr2), as_tuple=False).squeeze(-1))
        va_p4.append(off + torch.nonzero((pos_g >= 4) & (doc_g >= n_tr2) & (doc_g < n_tr2 + n_va2), as_tuple=False).squeeze(-1))
        ood_p4.append(off + torch.nonzero((pos_g >= 4) & (doc_g >= n_tr2 + n_va2), as_tuple=False).squeeze(-1))
        off += nv
    N_tot = off
    tid_all2 = torch.cat(tid_v_list, dim=0)
    tr_v, va_v, ood_v = torch.cat(tr_p4), torch.cat(va_p4), torch.cat(ood_p4)
    print(f"  River ({B2} seqs, pos>=4 ONLY): N_tr={tr_v.numel():,} N_va={va_v.numel():,} N_ood={ood_v.numel():,} | M_sum={sum(m_sched):,}", flush=True)

    # Streams: `h_ora` (Oracle), `h_m1` (Balanced12k Rollout + ShDown + SD), `h_m2` (+ Even-Deg2 Choir on L00-09!)
    h_ora_mb, h_m1_mb, h_ora_m1_mb, h_m2_mb, h_ora_m2_mb = [], [], [], [], []
    for k in range(n_mb):
        i0, i1 = k * mb, min((k + 1) * mb, B2)
        h0 = engine.embed_tokens(ids_all[i0:i1].to(dev)).repeat(1, 1, engine.HC).to(torch.float16).cpu()
        h_ora_mb.append(h0)
        h_m1_mb.append(h0.clone())
        h_ora_m1_mb.append(h0.clone())
        h_m2_mb.append(h0.clone())
        h_ora_m2_mb.append(h0.clone())

    ops_m0_open: List[PristineDeg2CoreOp] = []
    ops_m1: List[PristineDeg2CoreOp] = []
    ops_m2: List[PristineDeg2CoreOp] = []
    dW_sh_m1: List[Optional[torch.Tensor]] = [None] * R
    dW_sh_m2: List[Optional[torch.Tensor]] = [None] * R
    layer_logs: List[Dict[str, Any]] = []

    for L in range(R):
        t_L = time.time()
        lay = engine.layers[L]
        rw_L = lay.mlp.gate.weight
        rw_f = rw_L.float()
        se = lay.mlp.shared_expert
        tp_L, mc_L = t_sched[L]
        mc_opt = None if mc_L <= 0.0 else mc_L
        sc_L = scs40[L]
        M_L, min_e_L = m_sched[L], min_exp_sched[L]
        use_deg2_L = (L <= 9)

        if L == 20:
            h_ora_m1_mb = [t.clone() for t in h_m1_mb]
            h_ora_m2_mb = [t.clone() for t in h_m2_mb]
            print("  [BRANCH-ORACLE RE-ANCHOR @ L20] Synced h_ora_m1 := h_m1 & h_ora_m2 := h_m2!", flush=True)

        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        tfn = lambda xi, _tp=tp_L, _mc=mc_opt, _sc=sc_L: eval_chunks_mode(chunks_L, xi, rw_L, "soft", _tp, _mc, _sc)
        pfn = lambda xi, _tp=tp_L: F.softmax(F.linear(xi.float(), rw_f) / float(_tp), dim=-1)

        # Roll Oracle + M1 + M2
        x_ora_v = torch.empty((N_tot, D), dtype=torch.float32)
        y_ora_v = torch.empty((N_tot, D), dtype=torch.float32)
        sh_ora_v = torch.empty((N_tot, D), dtype=torch.float32)

        y_om1_v = torch.empty((N_tot, D), dtype=torch.float32) if L >= 20 else y_ora_v
        sh_om1_v = torch.empty((N_tot, D), dtype=torch.float32) if L >= 20 else sh_ora_v
        y_om2_v = torch.empty((N_tot, D), dtype=torch.float32) if L >= 20 else y_ora_v
        sh_om2_v = torch.empty((N_tot, D), dtype=torch.float32) if L >= 20 else sh_ora_v

        x_m1_v = torch.empty((N_tot, D), dtype=torch.float32)
        sh_act1_v = torch.empty((N_tot, int(se.down_proj.in_features)), dtype=torch.float32)
        sh_m1_v = torch.empty((N_tot, D), dtype=torch.float32)
        dy1_v = torch.empty((N_tot, D), dtype=torch.float32)
        m1_hm, m1_mi, m1_min = [], [], []

        x_m2_v = torch.empty((N_tot, D), dtype=torch.float32)
        sh_act2_v = torch.empty((N_tot, int(se.down_proj.in_features)), dtype=torch.float32)
        sh_m2_v = torch.empty((N_tot, D), dtype=torch.float32)
        dy2_v = torch.empty((N_tot, D), dtype=torch.float32)
        m2_hm, m2_mi, m2_min = [], [], []

        vc = 0
        for k in range(n_mb):
            i0, i1 = k * mb, min((k + 1) * mb, B2)
            bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
            pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
            v_loc = ba.reshape(-1).bool()
            nv = int(v_loc.sum().item())

            def _step_attn(h_in: torch.Tensor):
                if L == 1 and engine.ple_absorber is not None:
                    h_in = h_in + engine.ple_absorber(bi, h_in, engine.embed_tokens.weight).to(engine.dtype)
                ai_x, ha, ai = lay.attn_hyper_connection(h_in)
                ao = lay.linear_attn(ai_x, cache=None, attention_mask=conv_b) if lay.layer_type == "linear_attention" else lay.self_attn(ai_x, pe_b, attention_mask=idx_b, cache=None)[0]
                hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                return lay.mlp_hyper_connection(hpa)

            # Pure Oracle
            mo_i, hm_o, mi_o = _step_attn(h_ora_mb[k].to(dev, dtype=engine.dtype))
            mo_f = mo_i.reshape(-1, D)
            sh_o = (F.sigmoid(lay.mlp.shared_expert_gate(mo_f)) * se(mo_f)).float()
            yo_all = tfn(mo_f)
            h_ora_mb[k] = (hm_o + ((yo_all + sh_o).to(engine.dtype).view(i1 - i0, T_max, D).unsqueeze(-2) * mi_o.unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
            x_ora_v[vc : vc + nv] = mo_f[v_loc].float().cpu()
            y_ora_v[vc : vc + nv] = yo_all[v_loc].cpu()
            sh_ora_v[vc : vc + nv] = sh_o[v_loc].cpu()

            if L < 20:
                hm_o1_4 = hm_o.reshape(-1, engine.HC, D)[v_loc]
                yo1_loc = yo_all[v_loc]
                hm_o2_4, yo2_loc = hm_o1_4, yo1_loc
            else:
                m1o, hm1o, mi1o = _step_attn(h_ora_m1_mb[k].to(dev, dtype=engine.dtype))
                m1of = m1o.reshape(-1, D)
                sh1o = (F.sigmoid(lay.mlp.shared_expert_gate(m1of)) * se(m1of)).float()
                y1o = tfn(m1of)
                h_ora_m1_mb[k] = (hm1o + ((y1o + sh1o).to(engine.dtype).view(i1 - i0, T_max, D).unsqueeze(-2) * mi1o.unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
                y_om1_v[vc : vc + nv] = y1o[v_loc].cpu(); sh_om1_v[vc : vc + nv] = sh1o[v_loc].cpu()
                hm_o1_4, yo1_loc = hm1o.reshape(-1, engine.HC, D)[v_loc], y1o[v_loc]

                m2o, hm2o, mi2o = _step_attn(h_ora_m2_mb[k].to(dev, dtype=engine.dtype))
                m2of = m2o.reshape(-1, D)
                sh2o = (F.sigmoid(lay.mlp.shared_expert_gate(m2of)) * se(m2of)).float()
                y2o = tfn(m2of)
                h_ora_m2_mb[k] = (hm2o + ((y2o + sh2o).to(engine.dtype).view(i1 - i0, T_max, D).unsqueeze(-2) * mi2o.unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
                y_om2_v[vc : vc + nv] = y2o[v_loc].cpu(); sh_om2_v[vc : vc + nv] = sh2o[v_loc].cpu()
                hm_o2_4, yo2_loc = hm2o.reshape(-1, engine.HC, D)[v_loc], y2o[v_loc]

            # M1 & M2 RCM streams
            for h_mb_l, x_v, sha_v, sh_v, dy_v, l_hm, l_mi, l_min, hm_ref, y_ref in [
                (h_m1_mb, x_m1_v, sh_act1_v, sh_m1_v, dy1_v, m1_hm, m1_mi, m1_min, hm_o1_4, yo1_loc),
                (h_m2_mb, x_m2_v, sh_act2_v, sh_m2_v, dy2_v, m2_hm, m2_mi, m2_min, hm_o2_4, yo2_loc),
            ]:
                mr_i, hm_r, mi_r = _step_attn(h_mb_l[k].to(dev, dtype=engine.dtype))
                mr_f = mr_i.reshape(-1, D)
                g_sh = F.sigmoid(lay.mlp.shared_expert_gate(mr_f))
                h_sh = g_sh * (F.silu(se.gate_proj(mr_f)) * se.up_proj(mr_f))
                sh_r = se.down_proj(h_sh).float()
                x_v[vc : vc + nv] = mr_f[v_loc].float().cpu()
                sha_v[vc : vc + nv] = h_sh[v_loc].float().cpu()
                sh_v[vc : vc + nv] = sh_r[v_loc].cpu()
                hm_r4 = hm_r.reshape(-1, engine.HC, D)[v_loc]
                mi_r4 = mi_r.reshape(-1, engine.HC)[v_loc].float()
                dy = ((hm_ref.float() - hm_r4.float()) * mi_r4.unsqueeze(-1)).sum(dim=1) / mi_r4.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-4)
                y_n = y_ref.norm(dim=-1, keepdim=True).clamp_min(1e-4)
                dy = dy * torch.clamp((1.25 * y_n) / dy.norm(dim=-1, keepdim=True).clamp_min(1e-6), max=1.0)
                dy_v[vc : vc + nv] = dy.cpu()
                l_hm.append(hm_r.to(torch.float16).cpu())
                l_mi.append(mi_r.to(torch.float16).cpu())
                l_min.append(mr_f.to(torch.float16).cpu())
            vc += nv

        in1_cos = eval_field_metrics(x_ora_v[ood_v], x_m1_v[ood_v])["cos"]
        in2_cos = eval_field_metrics(x_ora_v[ood_v], x_m2_v[ood_v])["cos"]

        xo_tr, xo_va, xo_od = x_ora_v[tr_v].to(dev), x_ora_v[va_v].to(dev), x_ora_v[ood_v].to(dev)
        yo_tr, yo_va, yo_od = y_ora_v[tr_v].to(dev), y_ora_v[va_v].to(dev), y_ora_v[ood_v].to(dev)
        po_tr, po_va, po_od = pfn(xo_tr), pfn(xo_va), pfn(xo_od)

        # Balanced `0exp = 0` neuron selection: floor uses `G1_FullVocab + River`, main uses `CtxSobolev` (L>=4) / `RawEn` (L<=3)!
        n_sub = min(8192, int(xo_tr.shape[0]))
        sel_L = "ctx" if L >= 4 else "raw"
        gop_sub = GroupCenterOp(tid_all2[tr_v[:n_sub]].to(dev)) if sel_L == "ctx" else None
        sc_riv = score_all_neurons_4laws(chunks_L, xo_tr[:n_sub], po_tr[:n_sub], gop_sub, None, mc_L)
        del gop_sub
        xg1 = torch.cat(g1_x40[L], dim=0)[:4096].float().to(dev)
        g1_x40[L].clear()
        sc_g1 = score_all_neurons_4laws(chunks_L, xg1, pfn(xg1), None, None, mc_L)["raw"]
        del xg1
        sc_floor = sc_riv["raw"] / sc_riv["raw"].mean().clamp_min(1e-12) + sc_g1 / sc_g1.mean().clamp_min(1e-12)
        G_b, U_b, D_b, e_b, z_exp = gather_balanced_pristine_neurons(chunks_L, sc_floor, sc_riv[sel_L], M_L, min_e_L, sc_L)
        del chunks_L, sc_riv, sc_g1, sc_floor

        # Clean Open-Loop Anchored Delta_D + W_0
        fit_dd = fit_anchored_exact_prune_layer(xo_tr, po_tr, yo_tr, xo_va, po_va, yo_va, G_b, U_b, D_b, e_b, mirror_cap=mc_L)
        D_dd = fit_dd["D_mat"].to(torch.bfloat16).contiguous()
        w0_ol = fit_dd["w0"]
        yp_o_tr = eval_pristine_chunked(xo_tr, po_tr, G_b, U_b, D_dd, e_b, mc_L) + F.linear(xo_tr, w0_ol)
        yp_o_va = eval_pristine_chunked(xo_va, po_va, G_b, U_b, D_dd, e_b, mc_L) + F.linear(xo_va, w0_ol)
        yp_o_od = eval_pristine_chunked(xo_od, po_od, G_b, U_b, D_dd, e_b, mc_L) + F.linear(xo_od, w0_ol)
        va_ol_m = eval_field_metrics(yo_va, yp_o_va)
        od_ol_r2 = eval_field_metrics(yo_od, yp_o_od)["r2"]
        sc_ol = min(1.12, max(1.0, (1.0 / va_ol_m["rms_ratio"]) ** 0.35)) if va_ol_m["rms_ratio"] > 0.35 else 1.0
        ops_m0_open.append(PristineDeg2CoreOp(w0_ol.bfloat16().cpu(), G_b.cpu(), U_b.cpu(), D_dd.cpu(), e_b.cpu(), tp_L, mc_L, sc_ol))

        # Optional Even-Parity Degree-2 Choir on `L00-09` (`r_q=64`, `4.39M`/layer, exact global `0.3s` Cholesky!)
        Vq_L, Cq_L, inv_z_L = None, None, 1.0
        deg2_cut, od_deg2_r2 = 0.0, od_ol_r2
        if use_deg2_L:
            Vq_L, Cq_L, inv_z_L, st_q = fit_even_deg2_choir(xo_tr, yo_tr - yp_o_tr, xo_va, yo_va - yp_o_va, r_q=64)
            deg2_cut = float(st_q["va_cut"])
            od_deg2_r2 = eval_field_metrics(yo_od, yp_o_od + eval_even_deg2_choir(xo_od, Vq_L, Cq_L, inv_z_L))["r2"]
        del fit_dd, yp_o_tr, yp_o_va, yp_o_od

        # Helper to finalize Rollout ShDown + Sigma-Delta (`o_proj = OFF`!) for M1 (no Deg2) & M2 (with Deg2 on L00-09)
        gamma_sd = 0.35 if L < 20 else 0.15

        def _finish_rollout(
            x_v, sha_v, sh_v, dy_v, y_of_v, sh_of_v, h_mb_l, l_hm, l_mi, l_min,
            vq, cq, iz, ops_list, sh_list,
        ) -> Tuple[float, float]:
            xr_tr, xr_va, xr_od = x_v[tr_v].to(dev), x_v[va_v].to(dev), x_v[ood_v].to(dev)
            pr_tr, pr_va, pr_od = pfn(xr_tr), pfn(xr_va), pfn(xr_od)
            yof_tr, yof_va, yof_od = y_of_v[tr_v].to(dev), y_of_v[va_v].to(dev), y_of_v[ood_v].to(dev)
            shof_tr, shof_va, shof_od = sh_of_v[tr_v].to(dev), sh_of_v[va_v].to(dev), sh_of_v[ood_v].to(dev)

            yr_tr = eval_pristine_chunked(xr_tr, pr_tr, G_b, U_b, D_dd, e_b, mc_L) + F.linear(xr_tr, w0_ol)
            yr_va = eval_pristine_chunked(xr_va, pr_va, G_b, U_b, D_dd, e_b, mc_L) + F.linear(xr_va, w0_ol)
            yr_od = eval_pristine_chunked(xr_od, pr_od, G_b, U_b, D_dd, e_b, mc_L) + F.linear(xr_od, w0_ol)
            if vq is not None and cq is not None:
                yr_tr = yr_tr + eval_even_deg2_choir(xr_tr, vq, cq, iz)
                yr_va = yr_va + eval_even_deg2_choir(xr_va, vq, cq, iz)
                yr_od = yr_od + eval_even_deg2_choir(xr_od, vq, cq, iz)
            yr_tr.mul_(sc_ol); yr_va.mul_(sc_ol); yr_od.mul_(sc_ol)

            e_tr = (yof_tr + shof_tr + gamma_sd * dy_v[tr_v].to(dev)) - (yr_tr + sh_v[tr_v].to(dev))
            e_va = (yof_va + shof_va + gamma_sd * dy_v[va_v].to(dev)) - (yr_va + sh_v[va_v].to(dev))
            dWx, dWs, _, _ = solve_joint_backbone_coadapt_ridge(
                xr_tr, sha_v[tr_v].to(dev), xr_tr, e_tr,
                xr_va, sha_v[va_v].to(dev), xr_va, e_va,
                include_attn=False,
            )
            dWs_bf = dWs.to(engine.dtype)
            sh_list[L] = dWs_bf.cpu().contiguous()
            w0_new = (w0_ol + dWx / sc_ol).contiguous()
            op = PristineDeg2CoreOp(
                w0_new.bfloat16(), G_b, U_b, D_dd, e_b, tp_L, mc_L, sc_ol,
                v_q=(vq.bfloat16() if vq is not None else None),
                c_q=(cq.bfloat16() if cq is not None else None),
                inv_z_rms=iz,
            ).to(dev)
            od_pre = eval_field_metrics(yof_od + shof_od, yr_od + sh_v[ood_v].to(dev))["r2"]
            od_post = eval_field_metrics(
                yof_od + shof_od,
                yr_od + F.linear(xr_od, dWx) + sh_v[ood_v].to(dev) + F.linear(sha_v[ood_v].to(dev, dtype=engine.dtype), dWs_bf).float(),
            )["r2"]
            for k in range(n_mb):
                i0, i1 = k * mb, min((k + 1) * mb, B2)
                mf = l_min[k].to(dev, dtype=engine.dtype)
                cf = op(mf, mf, F.linear(mf, rw_L)).float()
                g_sh = F.sigmoid(lay.mlp.shared_expert_gate(mf))
                h_sh = g_sh * (F.silu(se.gate_proj(mf)) * se.up_proj(mf))
                shf = (se.down_proj(h_sh) + F.linear(h_sh, dWs_bf)).float()
                mt = (cf + shf).to(engine.dtype).view(i1 - i0, T_max, D)
                h_mb_l[k] = (l_hm[k].to(dev, dtype=engine.dtype) + (mt.unsqueeze(-2) * l_mi[k].to(dev, dtype=engine.dtype).unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
            ops_list.append(op.cpu())
            return od_pre, od_post

        od1_pre, od1_post = _finish_rollout(x_m1_v, sh_act1_v, sh_m1_v, dy1_v, y_om1_v, sh_om1_v, h_m1_mb, m1_hm, m1_mi, m1_min, None, None, 1.0, ops_m1, dW_sh_m1)
        od2_pre, od2_post = _finish_rollout(x_m2_v, sh_act2_v, sh_m2_v, dy2_v, y_om2_v, sh_om2_v, h_m2_mb, m2_hm, m2_mi, m2_min, Vq_L, Cq_L, inv_z_L, ops_m2, dW_sh_m2)

        dt_L = time.time() - t_L
        rep = {
            "L": L, "M": M_L, "min_e": min_e_L, "zero_exp": z_exp,
            "od_ol": round(od_ol_r2, 4), "od_deg2": round(od_deg2_r2, 4), "deg2_cut": round(deg2_cut, 4),
            "in1_cos": round(in1_cos, 4), "od1_post": round(od1_post, 4),
            "in2_cos": round(in2_cos, 4), "od2_post": round(od2_post, 4), "s": round(dt_L, 1),
        }
        layer_logs.append(rep)
        if L in (0, 2, 5, 8, 9, 12, 15, 19, 20, 25, 30, 35, 39):
            d2_s = f" Deg2:{od_ol_r2:.4f}->{od_deg2_r2:.4f}(cut={deg2_cut*100:.1f}%)" if use_deg2_L else ""
            print(
                f"  [L{L:02d}/39 M={M_L:<5d} 0exp={z_exp} ({dt_L:4.1f}s)] OL={od_ol_r2:.4f}{d2_s} | "
                f"M1 in={in1_cos:.4f} tot={od1_post:.4f} | M2 in={in2_cos:.4f} tot={od2_post:.4f}",
                flush=True,
            )
        del G_b, U_b, D_b, e_b, D_dd, w0_ol, Vq_L, Cq_L
        del x_ora_v, y_ora_v, sh_ora_v, x_m1_v, sh_act1_v, sh_m1_v, dy1_v, m1_hm, m1_mi, m1_min
        del x_m2_v, sh_act2_v, sh_m2_v, dy2_v, m2_hm, m2_mi, m2_min
        if L >= 20:
            del y_om1_v, sh_om1_v, y_om2_v, sh_om2_v
        del xo_tr, xo_va, xo_od, yo_tr, yo_va, yo_od, po_tr, po_va, po_od
        torch.cuda.empty_cache()

    del h_ora_mb, h_m1_mb, h_ora_m1_mb, h_m2_mb, h_ora_m2_mb, g1_x40
    torch.cuda.empty_cache()

    # 3B. Evaluate ALL 3 models (`M0_OpenLoop`, `M1_Balanced12k`, `M2_Balanced12k_Deg2`) on 26-probe microscope!
    print("\n" + "=" * 104, flush=True)
    print("PART 3 RESULTS: 26-PROBE MICROSCOPE (`0` of 256 rooms, `0` SGD, `0exp=0`, `o_proj=OFF`, `mult=1.00` FIXED!)", flush=True)
    print("=" * 104, flush=True)

    def _eval_40L(ops_cpu: List[PristineDeg2CoreOp], sh_deltas: Optional[List[Optional[torch.Tensor]]]) -> Dict[str, Any]:
        orig_sh: List[torch.Tensor] = []
        if sh_deltas is not None:
            for L in range(R):
                orig_sh.append(engine.layers[L].mlp.shared_expert.down_proj.weight.data.detach().cpu().clone())
                if sh_deltas[L] is not None:
                    engine.layers[L].mlp.shared_expert.down_proj.weight.data.add_(sh_deltas[L].to(dev, dtype=engine.dtype))
        try:
            def _fwd() -> torch.Tensor:
                h = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
                for L in range(R):
                    lay = engine.layers[L]
                    if L == 1 and engine.ple_absorber is not None:
                        h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
                    a_i, ha, ai = lay.attn_hyper_connection(h)
                    ao = lay.linear_attn(a_i, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe_p, attention_mask=idx_p, cache=None)[0]
                    hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                    m_i, hm, mi = lay.mlp_hyper_connection(hpa)
                    mf = m_i.reshape(-1, D)
                    sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                    op_g = ops_cpu[L].to(dev)
                    if L == 0:
                        z0 = torch.zeros((2, D), dtype=engine.dtype, device=dev)
                        assert float(op_g(z0, z0, F.linear(z0, lay.mlp.gate.weight)).abs().max().item()) == 0.0
                    co = op_g(mf, mf, F.linear(mf, lay.mlp.gate.weight))
                    op_g.cpu()
                    h = hm + ((sh + co).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                return F.linear(engine.final_mixer(h)[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
            l1 = _fwd()
            l2 = _fwd()
            assert float((l1 - l2).abs().max().item()) == 0.0
            return score_variant_logits(l1, probes, engine.tokenizer)["summary"]
        finally:
            if sh_deltas is not None:
                for L in range(R):
                    engine.layers[L].mlp.shared_expert.down_proj.weight.data.copy_(orig_sh[L].to(dev, dtype=engine.dtype))

    candidates = [
        ("M0_Balanced12k_OpenLoop", ops_m0_open, None),
        ("M1_Balanced12k_Rollout_ShDown_SD", ops_m1, dW_sh_m1),
        ("M2_Balanced12k_EvenDeg2_ShDown_SD", ops_m2, dW_sh_m2),
    ]
    p3_summaries: Dict[str, Any] = {}
    ranked: List[Tuple[float, str, List[PristineDeg2CoreOp], Optional[List[Optional[torch.Tensor]]], float]] = []
    for cname, ops_c, sh_c in candidates:
        c_B = sum(op.param_count() for op in ops_c) / 1e9
        t_B = round(bb_B + 0.2826 + c_B, 4)
        sc = _eval_40L(ops_c, sh_c)
        ov, tr = sc["overall_reasoning"], sc["trivia_trap"]
        print(
            f"  [{cname:36s}] {t_B:5.3f}B (core={c_B:.3f}B) | REAS={ov['choice_acc']*100:5.1f}% (Ded={sc['deduction']['choice_acc']*100:3.0f} CF={sc['counterfactual']['choice_acc']*100:3.0f} Code={sc['code_state']['choice_acc']*100:3.0f}) "
            f"p={ov['mean_prob']:.2f} col={ov['top1_collapse_rate']*100:4.1f}% | Triv={tr['top1_acc']*100:3.0f}% (m={tr['mean_margin']:+.2f})",
            flush=True,
        )
        p3_summaries[cname] = {"total_B": t_B, "core_B": round(c_B, 4), "summary": sc}
        ranked.append((ov["choice_acc"] + 0.6 * ov["mean_prob"] - 0.5 * ov["top1_collapse_rate"], cname, ops_c, sh_c, t_B))

    ranked.sort(key=lambda x: x[0], reverse=True)
    # Run Live 4-Room Socratic on the top winner (+ M2 if M2 isn't #1!)
    to_iv = [ranked[0]]
    if ranked[0][1] != "M2_Balanced12k_EvenDeg2_ShDown_SD":
        for item in ranked[1:]:
            if item[1] == "M2_Balanced12k_EvenDeg2_ShDown_SD":
                to_iv.append(item)
                break
    elif len(ranked) > 1:
        to_iv.append(ranked[1])

    interviews: Dict[str, Any] = {}
    sealed_res: Optional[Dict[str, Any]] = None
    best_ckpt: Optional[str] = None
    for idx_i, (_, cname, ops_c, sh_c, t_B) in enumerate(to_iv):
        orig_sh: List[torch.Tensor] = []
        if sh_c is not None:
            for L in range(R):
                orig_sh.append(engine.layers[L].mlp.shared_expert.down_proj.weight.data.detach().cpu().clone())
                if sh_c[L] is not None:
                    engine.layers[L].mlp.shared_expert.down_proj.weight.data.add_(sh_c[L].to(dev, dtype=engine.dtype))
        try:
            ops_g = [op.to(dev) for op in ops_c]
            print(f"\n  >>> LIVE 4-ROOM SOCRATIC INTERVIEW: {cname} ({t_B:.4f}B, 0 rooms, 0 SGD, 0exp=0, o_proj=OFF) <<<", flush=True)
            iv = run_full_4room_socratic_gpu(engine, ops_g, label=f"{cname} ({t_B:.4f}B)", core_mult=1.0, max_new_tokens=96)
            interviews[cname] = iv

            if idx_i == 0:
                sd_out: Dict[str, torch.Tensor] = {"num_layers": torch.tensor(R, dtype=torch.int32)}
                sd_out.update(bb_export_sd)
                for L, op in enumerate(ops_g):
                    pfx = f"L{L:02d}."
                    sd_out[pfx + "pr_w0"] = op.w0.cpu().contiguous()
                    sd_out[pfx + "pr_g_mat"] = op.g_mat.cpu().contiguous()
                    sd_out[pfx + "pr_u_mat"] = op.u_mat.cpu().contiguous()
                    sd_out[pfx + "pr_d_mat"] = op.d_mat.cpu().contiguous()
                    sd_out[pfx + "pr_e_idx"] = op.e_idx.to(torch.uint8).cpu().contiguous()
                    sd_out[pfx + "pr_chart_temp"] = torch.tensor(float(op.chart_temp), dtype=torch.float32)
                    sd_out[pfx + "pr_mirror_cap"] = torch.tensor(float(op.mirror_cap), dtype=torch.float32)
                    sd_out[pfx + "pr_out_scale"] = torch.tensor(float(op.out_scale), dtype=torch.float32)
                    if op.has_deg2:
                        sd_out[pfx + "pr_v_q"] = op.v_q.cpu().contiguous()
                        sd_out[pfx + "pr_c_q"] = op.c_q.cpu().contiguous()
                        sd_out[pfx + "pr_inv_z_rms"] = torch.tensor(float(op.inv_z_rms), dtype=torch.float32)
                    if sh_c is not None and sh_c[L] is not None:
                        sd_out[pfx + "pr_dW_sh_down"] = sh_c[L].cpu().contiguous()
                ck_p = out_dir / f"rcm_iter62_{cname}_{t_B:.2f}B_40L.safetensors"
                save_safetensors(sd_out, str(ck_p))
                best_ckpt = str(ck_p)
                print(f"  Saved top checkpoint -> {ck_p}", flush=True)

            if sealed_res is None and iv["mean_rep4"] < 0.15 and (not iv["trivia_leaked"]):
                print(f"\n  >>> {cname} PASSED FLUENCY & 0%-TRIVIA GATE (rep4={iv['mean_rep4']:.3f}) -> STRICTLY SEALED BLIND VERIFICATION! <<<", flush=True)
                sealed_res = run_sealed_blind_socratic_gpu(engine, ops_g, label=f"{cname} ({t_B:.4f}B)", max_new_tokens=112)

            for op in ops_g:
                op.cpu()
            torch.cuda.empty_cache()
        finally:
            if sh_c is not None:
                for L in range(R):
                    engine.layers[L].mlp.shared_expert.down_proj.weight.data.copy_(orig_sh[L].to(dev, dtype=engine.dtype))

    payload = {
        "phase": "iter62_band_autopsy_g1qkvz_balanced12k_deg2_xray",
        "elapsed_min": round((time.time() - t_all) / 60.0, 2),
        "part1_f4_zero_exp": part1_zexp,
        "part1_f4_band_autopsy": part1_res,
        "part2_backbone_B": round(bb_B, 4),
        "part2_hc_saved_B": round(hc_saved / 1e9, 4),
        "part2_qkvz_saved_B": round(qkvz_saved / 1e9, 4),
        "part2_raw35b_compressed_bb": sc_t,
        "part2_oracle_compressed_bb": sc_ora_bb,
        "part3_probe_summaries": p3_summaries,
        "part3_layers": layer_logs,
        "part3_interviews_4room": interviews,
        "part3_sealed_blind": sealed_res,
        "best_ckpt_path": best_ckpt,
    }
    _atomic_json_save(payload, out_json)
    print(f"\n[iter62] COMPLETE in {(time.time() - t_all)/60.0:.2f} min! Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
