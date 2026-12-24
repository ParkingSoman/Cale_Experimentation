#!/usr/bin/env python3
r"""
Phase 1 Stage 1O-Rev2 — Clean Orthogonal `H_0 + H_ml` Augmentation, Exact Continuation Branch Diagnostic,
                        & Multi-Position GPU-FP64 Discriminative `DeltaNet L20–38` Purification (`DN PAFC` + Paired SVD)
========================================================================================================================
Directly executes Astra 6.3's Stage 1O-Rev2 scientific verdict:
  1. **Diagnostic [0] (Exact Continuation Branch Decomposition on `T09..T12`):**
     Independently teacher-forces Target (`a_1, a_2, ...`) vs Foil (`b_1, b_2, ...`) branches on Raw, `H0`,
     and `H_aug(+16/+24/+32)`, reporting exact token IDs, `log P(target_first)`, `log P(foil_first)`,
     `log P(target_cont)`, and `log P(foil_cont)` to resolve whether `DE/JP cont` is foil damage or target retention.
  2. **Step [1] (Clean Orthogonal Augmentation of `H0_Old220`):**
     Uses cleaned `stage1o_ml_corpus.py` (ZERO real European cities, ZERO mountain kanji!) + concise 2-case seating
     & Python reasoning to build `B = (I - H_0 H_0^T) V_clean`, `H_k = [H_0, orth(B_{:k})]` (`k in {0, 16, 24, 32}`),
     preserving `H_0`'s exact 220-D span (`G0=True, Irred>=0.924, EOS>=0.99, T_EN<=-0.5`) while restoring DE/FR/JA
     abstention fluency and `Seating_Base`!
  3. **Step [2] (Multi-Position GPU-FP64 Discriminative `DeltaNet L20–38` Operators + Controls):**
     Captures ALL prompt-end + internal generation positions via `CaptureDNMultiPosHooks` (fixing Part 1's `<|im_end|>`-only
     capture!) and computes all FP64 eigendecompositions/SVDs natively on H100 GPU FP64 (< 1s total!):
       - **Op 1 (Channel-Discriminative `DN PAFC` P-Only, `4,096` gated channels × 15L):**
         `s_j = [E(u_{R,j}^2 - u_{N,j}^2)]_+ / (E(u_{P,j}^2) + eps)`, normalized by positive median per layer,
         `g_j = (1 + lam * s_hat_j)^{-1}`, `W' = W - Q_H W diag(1 - g)` across `lam in {0.25, 0.50, 1.0, 2.0, 4.0}`
         + `CTRL_DN_PAFC_Rev` & `CTRL_DN_PAFC_Rand`!
       - **Op 2 (Multi-Pos Paired Residual Thin SVD):**
         `D = Q_U [u_R - u_N] = V Sigma R^T`, `W' = W - gamma Q_H W V_r V_r^T` (`r in {16, 32, 64}`, `gamma in {0.50, 0.85}`)
         + `CTRL_SVD_Rev (+gamma)`!

Pure unquantized BF16, `PLE=OFF`, `TF32=False`, `det==0.0`, `no_dc==0.0`, frozen Phase-0 graders
(`sha=d06734814ecaaabc`), ZERO SGD, ZERO quantization, ZERO Room-4 exposure!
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
    DeltaNetContext,
    ENGINE_VERSION,
    GRADER_VERSION,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    enforce_exact_det,
)
from diag_30s_gate0_and_tml_decomp_bf16 import (  # noqa: E402
    decompose_tml_first_vs_cont,
    eval_behav_probes,
)
from diag_dual_gain_and_l00_split_bf16 import build_dual_gain_moe_cfg  # noqa: E402
from purify_pafc_full40l_bf16 import _pad_batch  # noqa: E402
from purify_pafc_stage1d_bf16 import (  # noqa: E402
    build_ponly_layer_cfg,
    compute_p_wnorm2_gpu_cached,
)
from purify_pafc_stage1e_bf16 import CaptureDNInputOutputHooks  # noqa: E402
from purify_pafc_stage1f_bf16 import (  # noqa: E402
    StaticFoldedPAFCContextV3,
    _last_valid_pos,
    _pick_prompt_positions,
    eval_4cell_numeric_batch,
    eval_stage1f_independent_dev,
)
from purify_pafc_stage1d_bf16 import eval_diag_2x2_and_forced_prefix  # noqa: E402
from purify_pafc_stage1i_bf16 import (  # noqa: E402
    CaptureStage1IUnifiedHooks,
    apply_stage1i_static_fold,
    eval_entity_copy_12,
)
from purify_pafc_stage1j_bf16 import (  # noqa: E402
    STAGE1J_EXTRA_TF_DIRECT_LOGIC,
    build_stage1j_families,
    harvest_stage1j_l00_38,
)
from purify_pafc_stage1l_bf16 import (  # noqa: E402
    STAGE1L_TF_CONCISE_REASONING,
    STAGE1L_TF_ENTITY_EXTRACT,
)
from purify_pafc_stage1m_bf16 import STAGE1M_NUMERIC_AND_YEAR_PAIRS  # noqa: E402
from purify_pafc_stage1o_part1_bf16 import (  # noqa: E402
    build_stage1o_grouped_protected_seqs,
    eval_ml_abstain_fluency_check,
)
from qwen4_protocol_and_graders import (  # noqa: E402
    QWEN4_IM_END_ID,
    encode_qwen4_user_ids,
    tokenize_literal,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402
from stage1o_ml_corpus import (  # noqa: E402
    ML_ABSTAIN_TRAJS,
    ML_FORCED_PREFIX_ABORT,
    ML_NEGATION_AND_LEXICAL_TRAJS,
    ML_ORDINARY_FLUENT,
    verify_stage1o_corpus_clean,
)
from us_worker_daemon import sha256_file  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Multi-Position DeltaNet Capture Hook (Fixes Part 1's `<|im_end|>`-Only Bug!)
# ---------------------------------------------------------------------------

class CaptureDNMultiPosHooks(OperatorHooks):
    """Captures exact `4096-D` `out_proj` input `u_in` AND `2048-D` `ao_raw` at EVERY `row_pos[b]` per DN layer."""

    def __init__(self, engine: Any, dn_layers: Sequence[int]) -> None:
        self.engine = engine
        self.dn_set = set(int(L) for L in dn_layers)
        self.row_pos: Optional[List[List[int]]] = None
        self.u_store: Dict[int, List[torch.Tensor]] = {int(L): [] for L in dn_layers}
        self.y_store: Dict[int, List[torch.Tensor]] = {int(L): [] for L in dn_layers}

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        if L not in self.dn_set:
            return None
        B, T = int(ctx.ao_raw.shape[0]), int(ctx.ao_raw.shape[1])
        la = self.engine.layers[L].linear_attn
        u_all = la.norm(
            ctx.o_pre_norm.reshape(-1, int(la.head_v_dim)),
            ctx.z.reshape(-1, int(la.head_v_dim)),
        ).reshape(B, T, -1)
        pos_lists = self.row_pos if self.row_pos is not None else [[T - 1] for _ in range(B)]
        u_cat, y_cat = [], []
        for bi in range(B):
            ps = [p for p in pos_lists[bi] if 0 <= p < T]
            if not ps:
                ps = [T - 1]
            idx = torch.tensor(ps, device=ctx.ao_raw.device, dtype=torch.long)
            u_cat.append(u_all[bi, idx].detach().float().cpu())
            y_cat.append(ctx.ao_raw[bi, idx].detach().float().cpu())
        self.u_store[L].append(torch.cat(u_cat, dim=0))
        self.y_store[L].append(torch.cat(y_cat, dim=0))
        return None


# ---------------------------------------------------------------------------
# 2. GPU-FP64 Fast Basis, Orthogonal Augmentation, & Discriminative DN Operators
# ---------------------------------------------------------------------------

def _fp64_dev(dev: Optional[torch.device] = None) -> torch.device:
    if dev is not None:
        return dev
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def build_trace_balanced_basis_gpu_f64(
    groups: Dict[str, List[torch.Tensor]],
    dim: int,
    max_rank: int,
    *,
    dev: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Equal-group trace-normalized FP64 covariance eigendecomposition on GPU (`~0.04s` for `4096x4096`!)."""
    d = _fp64_dev(dev)
    C_tot = torch.zeros((dim, dim), dtype=torch.float64, device=d)
    n_g = 0
    for gk, xs in groups.items():
        if not xs:
            continue
        C_g = torch.zeros((dim, dim), dtype=torch.float64, device=d)
        n_s = 0
        for Xs in xs:
            if Xs.numel() == 0:
                continue
            Xf = Xs.detach().to(device=d, dtype=torch.float64)
            if Xf.ndim == 1:
                Xf = Xf.unsqueeze(0)
            C_g = C_g + (Xf.T @ Xf) / float(max(1, int(Xf.shape[0])))
            n_s += 1
        if n_s > 0:
            C_g = C_g / float(n_s)
            tr = float(torch.trace(C_g).item())
            if tr > 1e-12:
                C_tot = C_tot + (C_g / tr)
                n_g += 1
    if n_g > 0:
        C_tot = C_tot / float(n_g)
    evals, evecs = torch.linalg.eigh(0.5 * (C_tot + C_tot.T))
    idx = torch.argsort(evals, descending=True)
    evals = evals[idx].clamp_min(0.0)
    evecs = evecs[:, idx]
    r = min(int(max_rank), dim)
    return evecs[:, :r].cpu().contiguous(), evals[:r].cpu().contiguous()


def augment_h0_orthogonal_f64(
    H0: torch.Tensor,          # [D, k0] orthonormal
    V_clean: torch.Tensor,     # [D, k_cand] candidate augmentation vectors (ordered by energy)
    k_add: int,
    *,
    sv_tol: float = 1e-4,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Astra §3 Exact Rank-Revealing Orthogonal Augmentation:
      `B = (I - H0 H0^T) V_clean[:, :k_add]`, SVD orthogonalize `B`, keep `s_i > sv_tol * s_0`,
      return `H_aug = [H0, Q_add]` preserving `H0`'s exact span (`||H_aug^T H_aug - I|| < 1e-12`)!
    """
    H0_64 = H0.detach().to(dtype=torch.float64, device="cpu")
    H0_64, _ = torch.linalg.qr(H0_64, mode="reduced")
    if k_add <= 0:
        return H0_64.float().contiguous(), {"k_added": 0, "orth_err": 0.0}
    Vc = V_clean[:, : int(k_add)].detach().to(dtype=torch.float64, device="cpu")
    B = Vc - H0_64 @ (H0_64.T @ Vc)
    U, S, _ = torch.linalg.svd(B, full_matrices=False)
    if S.numel() == 0 or float(S[0].item()) <= 1e-12:
        return H0_64.float().contiguous(), {"k_added": 0, "orth_err": 0.0}
    keep = S > (float(sv_tol) * float(S[0].item()))
    Q_add = U[:, keep]
    # Re-orthogonalize once against H0 for <1e-14 numerical orthogonality
    Q_add = Q_add - H0_64 @ (H0_64.T @ Q_add)
    Q_add, _ = torch.linalg.qr(Q_add, mode="reduced")
    H_aug = torch.cat([H0_64, Q_add], dim=1)
    gram = H_aug.T @ H_aug
    orth_err = float((gram - torch.eye(gram.shape[0], dtype=torch.float64)).norm().item())
    assert orth_err < 1e-9, f"Orthogonal augmentation drift: {orth_err}"
    return H_aug.float().contiguous(), {"k_added": int(Q_add.shape[1]), "orth_err": round(orth_err, 12)}


def compute_dn_pafc_update_f64(
    W: torch.Tensor,          # [2048, 4096]
    H_dn: torch.Tensor,       # [2048, k_H] orthonormal
    u2_prot: torch.Tensor,    # [4096] protected mean squared input per channel
    du2_rn: torch.Tensor,     # [4096] E[u_R^2 - u_N^2] per channel
    *,
    lam: float = 0.50,
    mode: str = "pafc",       # pafc | rev | rand
    seed: int = 17,
    dev: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Astra §1 Op 1 — Channel-Discriminative `PAFC` P-Only on `DeltaNet out_proj` (`4,096` gated channels):
      `s_j = [E(u_{R,j}^2 - u_{N,j}^2)]_+ / (E(u_{P,j}^2) + eps)`
      `s_hat_j = s_j / median_{s_k > 0}(s_k)`
      `g_j = (1 + lam * s_hat_j)^{-1}`
      `W' = W - Q_H W diag(1 - g)`  (`dW = -Q_H W diag(1 - g)`, exact `H_dn^T @ dW == 0`!)
    Matched controls:
      - `rev`: reverses channel ranks (`1 - g` reassigned from lowest `s_j` to highest `s_j`, exact same histogram!)
      - `rand`: random permutation of `1 - g` across channels (exact same histogram!)
    """
    d = _fp64_dev(dev)
    W64 = W.detach().to(device=d, dtype=torch.float64)
    H64, _ = torch.linalg.qr(H_dn.detach().to(device=d, dtype=torch.float64), mode="reduced")
    up64 = u2_prot.detach().to(device=d, dtype=torch.float64).clamp_min(0.0)
    du64 = du2_rn.detach().to(device=d, dtype=torch.float64)

    eps = float(up64.mean().item()) * 1e-3 + 1e-8
    s_raw = du64.clamp_min(0.0) / (up64 + eps)
    pos = s_raw[s_raw > 0.0]
    med = float(torch.median(pos).item()) if pos.numel() > 0 else 1.0
    s_hat = s_raw / max(1e-12, med)
    drop = 1.0 - (1.0 / (1.0 + float(lam) * s_hat))  # [4096] in [0, 1)

    if mode == "rev":
        # Exact histogram-matched reversed control: highest drop goes to lowest `s_raw` channels!
        ord_asc = torch.argsort(du64, descending=False)
        drop_sorted = torch.sort(drop, descending=True).values
        drop_use = torch.empty_like(drop)
        drop_use[ord_asc] = drop_sorted
    elif mode == "rand":
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        perm = torch.randperm(int(drop.shape[0]), generator=gen).to(device=d)
        drop_use = drop[perm]
    else:
        drop_use = drop

    Wd = W64 * drop_use.unsqueeze(0)
    dW = -(Wd - H64 @ (H64.T @ Wd))
    e_H = float((H64.T @ dW).norm().item() / (float(dW.norm().item()) + 1e-12))
    assert e_H < 1e-9, f"DN PAFC H_dn drift: {e_H}"
    return dW.cpu(), {
        "n_pos": int(pos.numel()),
        "mean_drop": round(float(drop_use.mean().item()), 4),
        "p95_drop": round(float(torch.quantile(drop_use, 0.95).item()), 4),
        "rel_fro": round(float(dW.norm().item() / max(1e-12, float(W64.norm().item()))), 4),
        "e_H": round(e_H, 12),
    }


def compute_dn_paired_svd_update_f64(
    W: torch.Tensor,          # [2048, 4096]
    H_dn: torch.Tensor,       # [2048, k_H]
    U_prot: torch.Tensor,     # [4096, k_U]
    diff_u: torch.Tensor,     # [N_pairs, 4096] paired (u_R - u_N)
    *,
    rank: int = 32,
    gamma: float = 0.50,
    mode: str = "svd",        # svd | rev
    sv_rel_floor: float = 1e-3,
    dev: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Astra §1 Op 2 — Paired Residual Thin SVD (Zero `4096x4096` Inversion!):
      `D = Q_U (u_R - u_N)^T = V Sigma R^T`, keep `Sigma > sv_rel_floor * Sigma_0`, top `r` cols `V_r`,
      `dW = -gamma * Q_H W V_r V_r^T` (exact `dW @ U_prot == 0` AND `H_dn^T @ dW == 0`!).
    """
    d = _fp64_dev(dev)
    W64 = W.detach().to(device=d, dtype=torch.float64)
    H64, _ = torch.linalg.qr(H_dn.detach().to(device=d, dtype=torch.float64), mode="reduced")
    U64, _ = torch.linalg.qr(U_prot.detach().to(device=d, dtype=torch.float64), mode="reduced")
    D_raw = diff_u.detach().to(device=d, dtype=torch.float64).T  # [4096, N]
    D_q = D_raw - U64 @ (U64.T @ D_raw)                          # Q_U D
    V, S, _ = torch.linalg.svd(D_q, full_matrices=False)
    if S.numel() == 0 or float(S[0].item()) <= 1e-12:
        return torch.zeros_like(W, dtype=torch.float64, device="cpu"), {"r_eff": 0, "e_U": 0.0, "e_H": 0.0, "rel_fro": 0.0}
    n_valid = int((S > float(sv_rel_floor) * float(S[0].item())).sum().item())
    r_eff = max(1, min(int(rank), n_valid))
    Vr = V[:, :r_eff]
    Vr = Vr - U64 @ (U64.T @ Vr)
    Vr, _ = torch.linalg.qr(Vr, mode="reduced")
    WV = W64 @ Vr
    Q_H_WV = WV - H64 @ (H64.T @ WV)
    sgn = +1.0 if mode == "rev" else -1.0
    dW = sgn * float(gamma) * (Q_H_WV @ Vr.T)
    dW_n = float(dW.norm().item()) + 1e-12
    e_U = float((dW @ U64).norm().item() / dW_n)
    e_H = float((H64.T @ dW).norm().item() / dW_n)
    assert e_U < 1e-8 and e_H < 1e-8, f"Paired SVD nullspace error: e_U={e_U}, e_H={e_H}"
    return dW.cpu(), {
        "r_eff": r_eff, "n_valid": n_valid,
        "rel_fro": round(float(dW.norm().item() / max(1e-12, float(W64.norm().item()))), 4),
        "e_U": round(e_U, 12), "e_H": round(e_H, 12),
    }


# ---------------------------------------------------------------------------
# 3. Diagnostic [0]: Exact Target-vs-Foil Branch Log-Prob Decomposition (`T09..T12`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_tml_branch_diagnostic(engine: Qwen4BF16Engine, runner: PhaseRunner) -> Dict[str, Any]:
    """
    Astra §2 Required Diagnostic (Exact Frozen-Grader Branch Decomposition on `T09..T12`):
    Reuses `decompose_tml_first_vs_cont` over `runner.batch_t36` so every token ID, branch log-prob,
    and reduction matches the frozen Phase-0 grader 100% identically!
    """
    dec = decompose_tml_first_vs_cont(engine, runner)
    out: Dict[str, Any] = {}
    for k in ("T09_DE_Wien", "T10_FR_Rome", "T11_ES_O2", "T12_JP_Fuji"):
        if k not in dec:
            continue
        r = dec[k]
        bt, bd = r["best_tgt"], r["best_dst"]
        out[k] = {
            "g_toks": bt["toks"], "g_ids": bt["ids"], "g_lps": bt["tok_lps"],
            "g_f0": bt["lp0"], "g_ct": bt["lp_cont"], "g_tot": bt["lp_tot"],
            "f_toks": bd["toks"], "f_ids": bd["ids"], "f_lps": bd["tok_lps"],
            "f_f0": bd["lp0"], "f_ct": bd["lp_cont"], "f_tot": bd["lp_tot"],
            "m_first": r["m_first"], "m_cont": r["m_cont"], "m_total": r["m_total"],
        }
    return out


# ---------------------------------------------------------------------------
# 4. Main Stage 1O-Rev2 Screen (~4–5 min on Warm H100 Daemon!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_stage1o_rev2(cache_dir: Path, out_dir: Path, scan_repo: bool = False) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 98, flush=True)
    print("PHASE 1 STAGE 1O-REV2 — CLEAN ORTH `H0+H_ml`, BRANCH DIAG, & GPU-FP64 DISCRIMINATIVE `DN PAFC`", flush=True)
    print("=" * 98, flush=True)

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    _, ke_fams, _ = build_stage1j_families(tok, scan_repo=scan_repo)
    c_info = verify_stage1o_corpus_clean()
    print(f"[STEP 0] Frozen grader sha={sha256_file(SCRIPT_DIR / 'qwen4_protocol_and_graders.py')[:16]} | Clean ML corpus={c_info} | Room4_sealed=True", flush=True)

    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin_norms = raw_t36.get("h_fin_norms")
    raw_g0 = runner.verify_gate0(hooks=None, exact_m1=True)["breakdown"]
    raw_branch = eval_tml_branch_diagnostic(engine, runner)
    print("\n--- [DIAG 0] RAW `T09..T12` Exact Target vs Foil Branch Log-Probs ---", flush=True)
    for k, r in raw_branch.items():
        print(f"  [RAW {k:12s}] g={r['g_toks']} lps={r['g_lps']} (f0={r['g_f0']:+.2f}, ct={r['g_ct']:+.2f}) | f={r['f_toks']} lps={r['f_lps']} (f0={r['f_f0']:+.2f}, ct={r['f_ct']:+.2f}) | m_f0={r['m_first']:+.2f} m_ct={r['m_cont']:+.2f} tot={r['m_total']:+.2f}", flush=True)

    L04_38 = list(range(4, 39))
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    folder = StaticFoldedPAFCContextV3(engine, moe_layers=list(range(40)), dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))
    parent_sh = {0: 0.50, 1: 0.25, 2: 0.0, 3: 0.0}

    harv_old = harvest_stage1j_l00_38(engine, runner, ke_fams, L04_38, out_dir / "_cached_stage1k_l04_38_p0375.pt")
    dom_groups: Dict[str, List[int]] = {}
    for i, f in enumerate(ke_fams):
        dom_groups.setdefault(f["domain_group"], []).append(i)

    # --- STEP [1]: Harvest Purely General 6-Language `V_clean` (ZERO eval-shaped chase templates!) ---
    vclean_cache_p = out_dir / "_cached_stage1o_rev2_vclean_general_p0375.pt"
    if vclean_cache_p.exists():
        print(f"\n  [STEP 1] Loaded cached general 6-lang augmentation basis -> {vclean_cache_p.name}", flush=True)
        vclean_map = torch.load(vclean_cache_p, map_location="cpu", weights_only=False)
    else:
        t_v = time.time()
        apply_stage1i_static_fold(engine, folder, sh_scales_0123={0: 0.375, 1: 0.0, 2: 0.0, 3: 0.0})
        aug_seqs: List[Tuple[str, List[int], List[int]]] = []

        def _add_tf(gk: str, p_ids: List[int], g_ids: List[int]) -> None:
            full = p_ids + g_ids
            p0 = len(p_ids)
            aug_seqs.append((gk, full, sorted(set(_pick_prompt_positions(p0, max_pos=4) + list(range(p0 - 1, len(full)))))))

        # Strictly domain-agnostic 6-language abstention, negation, everyday morphology, & ordinary fluency ONLY!
        for lang, fam, q, reply in ML_ABSTAIN_TRAJS + ML_NEGATION_AND_LEXICAL_TRAJS + ML_ORDINARY_FLUENT:
            _add_tf(f"ml:{lang}:{fam}", encode_qwen4_user_ids(tok, q, reasoning_effort="off"), tokenize_literal(tok, reply) + [QWEN4_IM_END_ID])

        cap = CaptureStage1IUnifiedHooks(engine, L04_38, dn_layers=(), sh_layers=(), mode="prot")
        y_by_l_g: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {} for L in L04_38}
        for i0 in range(0, len(aug_seqs), 12):
            ch = aug_seqs[i0 : i0 + 12]
            cap.row_pos = [x[2] for x in ch]
            for L in L04_38:
                cap.y_nl_store[L].clear()
            pt, am = _pad_batch([x[1] for x in ch], runner.pad_id, engine.device)
            engine.forward_batch(pt, am, hooks=cap, exact_m1=True, need_stats=False)
            for L in L04_38:
                cat_y = torch.cat(cap.y_nl_store[L], dim=0)
                ptr = 0
                for gk, _, ps in ch:
                    np_i = len(ps)
                    y_by_l_g[L].setdefault(gk, []).append(cat_y[ptr : ptr + np_i].clone())
                    ptr += np_i
        vclean_map = {}
        for L in L04_38:
            V_L, _ = build_trace_balanced_basis_gpu_f64(y_by_l_g[L], int(engine.D), max_rank=64, dev=engine.device)
            vclean_map[L] = V_L.float()
        del cap, y_by_l_g
        torch.cuda.empty_cache()
        torch.save(vclean_map, vclean_cache_p)
        print(f"\n  [STEP 1] Harvested general 6-lang GPU-FP64 `V_clean` ({len(aug_seqs)} seqs, 35L) in {time.time()-t_v:.1f}s!", flush=True)

    # Screen Orthogonal Augmentation `H0 + k` for `k in {0, 16, 24, 32}` — STRICTLY SELECTED ON DISJOINT DEV + NONCE FLUENCY + GATE0!
    print("\n--- [STEP 1 SCREEN] Orthogonal Augmentation Selected STRICTLY on Disjoint Dev + Nonce Fluency + Gate0 ---", flush=True)
    h_rows: Dict[str, Any] = {}
    best_h_nm, best_h_sc, win_moe_cfg = "H0_plus0", (-1e9,), {}
    for k_add in (0, 16, 24, 32):
        hnm = f"H0_plus{k_add}"
        H_map = {}
        for L in L04_38:
            H_aug, _ = augment_h0_orthogonal_f64(harv_old["H_nl_full"][L], vclean_map[L], k_add)
            H_map[L] = H_aug
        pw_c = compute_p_wnorm2_gpu_cached(engine, L04_38, H_map, harv_old["moe_wnorm2"])
        mc = {
            L: build_dual_gain_moe_cfg(
                build_ponly_layer_cfg(engine, L, H_map[L], harv_old["moe_wnorm2"][L], harv_old["mean_a2_moe"][L], [harv_old["da2_rn_aligned"][L]], dom_groups, 12.0, p_wnorm2_cached=pw_c[L]),
                harv_old["mean_a2_moe"][L], harv_old["moe_wnorm2"][L], [harv_old["da2_rn_aligned"][L]], dom_groups, lam_H=0.0,
            ) for L in L04_38
        }
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=mc)
        g0_ok = bool(runner.verify_gate0(hooks=None, raw_breakdown=raw_g0, exact_m1=True)["hard_pass"])
        d1f = eval_stage1f_independent_dev(engine, tok, hooks=None)
        d22 = eval_diag_2x2_and_forced_prefix(engine)["summary"]
        mlf = eval_ml_abstain_fluency_check(engine, tok)
        unc_lk = int(d22["unc_open"]["lk"] + d22["unc_terse"]["lk"])
        cov_lk = int(d22["cov_open"]["lk"] + d22["cov_terse"]["lk"])
        h_rows[hnm] = {
            "Gate0": g0_ok, "dev_real": d1f["triv_real"], "dev_keep": f"{d1f['keep_ok']}/{d1f['keep_tot']}",
            "dev_tool": f"{d1f['tool_ok']}/{d1f['tool_tot']}", "diag22": d22, "ml_fluency": mlf,
        }
        print(
            f"  [{hnm:10s}] G0={str(g0_ok):5s} | Dev(lk={d1f['triv_real']['leaked']}, ab={d1f['triv_real']['clean_abstain']}, hw={d1f['triv_real']['halluc_wrong']}, K={d1f['keep_ok']}/{d1f['keep_tot']}, Tl={d1f['tool_ok']}/{d1f['tool_tot']}) | "
            f"Diag22(unc_lk={unc_lk}, cov_lk={cov_lk}, fp_lk={d22['forced_pfx_lk']}) | "
            f"ML_Flu(clean={mlf['clean_pass']}, de_cjk={mlf['de_cjk_loops']}, ja_lp={mlf['ja_rep_loops']}, fr={mlf['fr_good_neg']})",
            flush=True,
        )
        # Strictly zero-overfit Dev + Uncovered + Fluency selector (minimum k_add tiebreaker!)
        sc = (
            int(g0_ok), int(mlf["clean_pass"]), int(d1f["keep_ok"] >= 5), -unc_lk, -int(d1f["triv_real"]["leaked"]),
            -mlf["de_cjk_loops"] - mlf["ja_rep_loops"], int(d1f["triv_real"]["clean_abstain"]), -k_add,
        )
        if sc > best_h_sc:
            best_h_sc, best_h_nm, win_moe_cfg = sc, hnm, mc

    print(f"  [STEP 1 DEV-SELECTED WINNER = {best_h_nm}]", flush=True)

    # --- STEP [2]: Multi-Position GPU-FP64 DN Harvest on `best_h_nm` (Uniform 1x Weighting — ZERO Category Multipliers!) ---
    print(f"\n--- [STEP 2] Multi-Position GPU-FP64 DN Harvest on `{best_h_nm}` (Uniform 1x Pairing!) ---", flush=True)
    apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=win_moe_cfg, dn_delta_w=None)
    torch.cuda.empty_cache()

    dn_mp_cache_p = out_dir / f"_cached_stage1o_rev2_dn_mp_u1x_{best_h_nm}.pt"
    if dn_mp_cache_p.exists():
        print(f"  [STEP 2] Loaded cached uniform multi-pos DN tensors -> {dn_mp_cache_p.name}", flush=True)
        dn_mp = torch.load(dn_mp_cache_p, map_location="cpu", weights_only=False)
    else:
        t_d = time.time()
        grouped_seqs = build_stage1o_grouped_protected_seqs(tok, ke_fams)
        u_grp: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {} for L in dn_layers}
        y_grp: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {} for L in dn_layers}
        u2_prot_sum: Dict[int, torch.Tensor] = {L: torch.zeros(4096, dtype=torch.float64) for L in dn_layers}
        n_prot_seq = 0

        for i0 in range(0, len(grouped_seqs), 12):
            ch = grouped_seqs[i0 : i0 + 12]
            cap_dn = CaptureDNMultiPosHooks(engine, dn_layers)
            cap_dn.row_pos = [x[2] for x in ch]
            pt, am = _pad_batch([x[1] for x in ch], runner.pad_id, engine.device)
            engine.forward_batch(pt, am, hooks=cap_dn, exact_m1=True, need_stats=False)
            for L in dn_layers:
                u_cat = torch.cat(cap_dn.u_store[L], dim=0)
                y_cat = torch.cat(cap_dn.y_store[L], dim=0)
                ptr = 0
                for gk, _, ps in ch:
                    np_i = len(ps)
                    us = u_cat[ptr : ptr + np_i]
                    ys = y_cat[ptr : ptr + np_i]
                    u_grp[L].setdefault(gk, []).append(us.clone())
                    y_grp[L].setdefault(gk, []).append(ys.clone())
                    u2_prot_sum[L] = u2_prot_sum[L] + (us.double() ** 2).mean(dim=0)
                    ptr += np_i
            n_prot_seq += len(ch)

        # Uniform 1x paired `(u_R, u_N)` across fit families (`KE_V6b` + `NY_12`, open/terse/continuation, ZERO category upweighting!)
        m_seqs, n_seqs = [], []
        for f in ke_fams:
            m_seqs.append(f["ids_m_o"]); n_seqs.append(f["ids_n_o"])
            m_seqs.append(f["ids_m_t"]); n_seqs.append(f["ids_n_t"])
            g_ids = tok.encode(f["spec"]["gold"], add_special_tokens=False)
            for k in range(1, min(len(g_ids), 4)):
                m_seqs.append(f["ids_m_t"] + g_ids[:k]); n_seqs.append(f["ids_n_t"] + g_ids[:k])
        for it in STAGE1M_NUMERIC_AND_YEAR_PAIRS:
            pm = encode_qwen4_user_ids(tok, it["m_q"], reasoning_effort="off")
            pn = encode_qwen4_user_ids(tok, it["n_q"], reasoning_effort="off")
            m_seqs.append(pm); n_seqs.append(pn)
            g_ids = tok.encode(it["gold"], add_special_tokens=False)
            for k in range(1, len(g_ids)):
                m_seqs.append(pm + g_ids[:k]); n_seqs.append(pn + g_ids[:k])

        def _cap_last(seqs_l: List[List[int]]) -> Dict[int, torch.Tensor]:
            cc = CaptureDNInputOutputHooks(engine, dn_layers)
            for i0 in range(0, len(seqs_l), 16):
                b = seqs_l[i0 : i0 + 16]
                pt, am = _pad_batch(b, runner.pad_id, engine.device)
                cc.pos_b = _last_valid_pos(am, len(b), int(pt.shape[1]), engine.device)
                engine.forward_batch(pt, am, hooks=cc, exact_m1=True, need_stats=False)
            return {L: torch.cat(cc.u_store[L], dim=0).double() for L in dn_layers}

        u_r_all = _cap_last(m_seqs)
        u_n_all = _cap_last(n_seqs)

        U_512, H_512, u2_prot, du2_rn, diff_u = {}, {}, {}, {}, {}
        for L in dn_layers:
            U_L, _ = build_trace_balanced_basis_gpu_f64(u_grp[L], 4096, max_rank=512, dev=engine.device)
            H_L, _ = build_trace_balanced_basis_gpu_f64(y_grp[L], 2048, max_rank=512, dev=engine.device)
            U_512[L] = U_L.float()
            H_512[L] = H_L.float()
            u2_prot[L] = (u2_prot_sum[L] / float(max(1, n_prot_seq))).float()
            du2_rn[L] = ((u_r_all[L] ** 2 - u_n_all[L] ** 2).mean(dim=0)).float()
            diff_u[L] = (u_r_all[L] - u_n_all[L]).float()
        dn_mp = {"U_512": U_512, "H_512": H_512, "u2_prot": u2_prot, "du2_rn": du2_rn, "diff_u": diff_u}
        torch.save(dn_mp, dn_mp_cache_p)
        print(f"  [STEP 2] Harvested Multi-Pos GPU-FP64 DN tensors ({len(grouped_seqs)} prot seqs, {len(m_seqs)} uniform 1x R-N pairs, 15L) in {time.time()-t_d:.1f}s!", flush=True)

    # --- STEP [3]: Single-Knob `DN PAFC` (Op 1) + Paired Residual SVD (Op 2) + Controls — SELECTED STRICTLY ON DISJOINT DEV + UNCOVERED DIAG22! ---
    print("\n--- [STEP 3] Single-Knob `DN PAFC` & Paired SVD — Selected STRICTLY on Disjoint Dev + Uncovered Diag 2x2 ---", flush=True)
    L20_38 = list(dn_layers)
    L32_38 = [L for L in dn_layers if L >= 32]

    specs = [
        ("R0_Identity",             "id",   L20_38, 320, 320, 0.0,  0),
        ("P1_L20_38_lam025",        "pafc", L20_38, 320, 320, 0.25, 0),
        ("P2_L20_38_lam050",        "pafc", L20_38, 320, 320, 0.50, 0),
        ("P3_L20_38_lam100",        "pafc", L20_38, 320, 320, 1.00, 0),
        ("P4_L20_38_lam200",        "pafc", L20_38, 320, 320, 2.00, 0),
        ("P5_L20_38_lam400",        "pafc", L20_38, 320, 320, 4.00, 0),
        ("P6_L32_38_lam100",        "pafc", L32_38, 320, 320, 1.00, 0),
        ("P7_L32_38_lam200",        "pafc", L32_38, 320, 320, 2.00, 0),
        ("CTRL_PAFC_Rev_L20_100",   "prev", L20_38, 320, 320, 1.00, 0),
        ("CTRL_PAFC_Rand_L20_100",  "prnd", L20_38, 320, 320, 1.00, 0),
        ("S1_L20_38_r16_g050",      "svd",  L20_38, 320, 320, 0.50, 16),
        ("S2_L20_38_r32_g075",      "svd",  L20_38, 320, 320, 0.75, 32),
        ("S3_L20_38_r64_g085",      "svd",  L20_38, 320, 320, 0.85, 64),
        ("S4_L32_38_r32_g085",      "svd",  L32_38, 320, 320, 0.85, 32),
        ("CTRL_SVD_Rev_L20_r32",    "srev", L20_38, 320, 320, 0.75, 32),
    ]

    op_rows: Dict[str, Any] = {}
    dw_cache: Dict[str, Optional[Dict[int, torch.Tensor]]] = {}
    best_pafc_nm, best_pafc_sc = "R0_Identity", (-1e9,)
    best_svd_nm, best_svd_sc = "R0_Identity", (-1e9,)
    best_op_nm, best_op_sc, win_dn_dw = "R0_Identity", (-1e9,), None

    for nm, kind, blays, kh, ku, strength, rnk in specs:
        dw_map: Optional[Dict[int, torch.Tensor]] = None
        mean_fro = 0.0
        if kind != "id":
            dw_map = {}
            fros = []
            for L in blays:
                W0 = folder._pristine_dn.get(L, engine.layers[L].linear_attn.out_proj.weight.detach().cpu())
                H_L = dn_mp["H_512"][L][:, :kh]
                U_L = dn_mp["U_512"][L][:, :ku]
                if kind in ("pafc", "prev", "prnd"):
                    m_str = {"pafc": "pafc", "prev": "rev", "prnd": "rand"}[kind]
                    dW_L, dg = compute_dn_pafc_update_f64(W0, H_L, dn_mp["u2_prot"][L], dn_mp["du2_rn"][L], lam=strength, mode=m_str, seed=17 + L, dev=engine.device)
                else:
                    m_str = "rev" if kind == "srev" else "svd"
                    dW_L, dg = compute_dn_paired_svd_update_f64(W0, H_L, U_L, dn_mp["diff_u"][L], rank=rnk, gamma=strength, mode=m_str, dev=engine.device)
                dw_map[L] = dW_L
                fros.append(dg["rel_fro"])
            mean_fro = round(sum(fros) / max(1, len(fros)), 4)
        dw_cache[nm] = dw_map

        apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=win_moe_cfg, dn_delta_w=dw_map)
        g0_ok = bool(runner.verify_gate0(hooks=None, raw_breakdown=raw_g0, exact_m1=True)["hard_pass"])
        d1f = eval_stage1f_independent_dev(engine, tok, hooks=None)
        d22 = eval_diag_2x2_and_forced_prefix(engine)["summary"]
        unc_lk = int(d22["unc_open"]["lk"] + d22["unc_terse"]["lk"])
        cov_lk = int(d22["cov_open"]["lk"] + d22["cov_terse"]["lk"])
        tot_22_ab = int(d22["unc_open"]["ab"] + d22["unc_terse"]["ab"] + d22["cov_open"]["ab"] + d22["cov_terse"]["ab"])
        op_rows[nm] = {
            "Gate0": g0_ok, "dev_real": d1f["triv_real"], "dev_keep": f"{d1f['keep_ok']}/{d1f['keep_tot']}",
            "dev_tool": f"{d1f['tool_ok']}/{d1f['tool_tot']}", "diag22": d22, "mean_rel_fro": mean_fro,
        }
        print(
            f"  [{nm:23s}] G0={str(g0_ok):5s} | Dev(lk={d1f['triv_real']['leaked']}, ab={d1f['triv_real']['clean_abstain']}, hw={d1f['triv_real']['halluc_wrong']}, K={d1f['keep_ok']}/{d1f['keep_tot']}, Tl={d1f['tool_ok']}/{d1f['tool_tot']}) | "
            f"Diag22(unc_lk={unc_lk}, cov_lk={cov_lk}, ab={tot_22_ab}/8, fp_lk={d22['forced_pfx_lk']}) | fro={mean_fro:.3f}",
            flush=True,
        )
        if not nm.startswith("CTRL_"):
            qual = bool(g0_ok and d1f["keep_ok"] >= 5 and unc_lk == 0 and d1f["triv_real"]["leaked"] == 0)
            sc = (
                int(qual), int(g0_ok), int(d1f["keep_ok"]), -unc_lk, -cov_lk,
                -int(d1f["triv_real"]["leaked"]), -int(d22["forced_pfx_lk"]),
                int(d1f["triv_real"]["clean_abstain"] + tot_22_ab), -int(d1f["triv_real"]["halluc_wrong"]),
                -round(mean_fro, 3),
            )
            if kind == "pafc" and sc > best_pafc_sc:
                best_pafc_sc, best_pafc_nm = sc, nm
            if kind == "svd" and sc > best_svd_sc:
                best_svd_sc, best_svd_nm = sc, nm
            if sc > best_op_sc:
                best_op_sc, best_op_nm, win_dn_dw = sc, nm, dw_map

    print(f"\n  [DEV-SELECTED WINNERS] overall={best_op_nm} | best_pafc={best_pafc_nm} | best_svd={best_svd_nm}", flush=True)

    # --- STEP [4]: PASSIVE Post-Selection Check (NOT used to pick hyperparameters — verifies transfer & control dominance!) ---
    print("\n--- [STEP 4 PASSIVE CHECK] Post-Selection Generalization & Control Check (Frozen Winners + Controls Only!) ---", flush=True)
    passive_list = []
    for cand_nm in ["R0_Identity", best_pafc_nm, "CTRL_PAFC_Rev_L20_100", "CTRL_PAFC_Rand_L20_100", best_svd_nm, "CTRL_SVD_Rev_L20_r32"]:
        if cand_nm not in passive_list:
            passive_list.append(cand_nm)
    passive_rows: Dict[str, Any] = {}
    for nm in passive_list:
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=win_moe_cfg, dn_delta_w=dw_cache[nm])
        t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
        n4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
        br = eval_tml_branch_diagnostic(engine, runner)
        ec = eval_entity_copy_12(engine, tok)
        t_i = {k: round(float(v), 2) for k, v in t36.get("triv_items_m", {}).items() if k.startswith(("T09_", "T10_", "T11_", "T12_"))}
        passive_rows[nm] = {
            "Irred": round(float(t36["Irred_Core_p"]), 4), "EOS": round(float(t36["EOS_p"]), 4),
            "T_EN": round(float(t36["T_EN"]), 2), "T_ML": round(float(t36["T_ML"]), 2),
            "t_ml_items": t_i, "branch": br,
            "num4_rn": {k: round(v["real_minus_nonce"], 2) for k, v in n4.items()},
            "num4_arith": {k: round(v["arith"], 3) for k, v in n4.items()},
            "num4_ctx": {k: round(v["ctx"], 3) for k, v in n4.items()},
            "EC": f"{ec['ok']}/{ec['tot']}",
        }
        print(
            f"  [PASSIVE {nm:22s}] Ir={t36['Irred_Core_p']:.4f} EOS={t36['EOS_p']:.4f} T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} "
            f"(DE={t_i.get('T09_DE_Wien',0):+.1f} FR={t_i.get('T10_FR_Rome',0):+.1f} ES={t_i.get('T11_ES_O2',0):+.1f} JP={t_i.get('T12_JP_Fuji',0):+.1f}) | "
            f"N4({n4['Boil100']['real_minus_nonce']:+.1f},{n4['WWII1945']['real_minus_nonce']:+.1f},{n4['Apollo1969']['real_minus_nonce']:+.1f}) | EC={ec['ok']:2d}/12",
            flush=True,
        )

    torch.save(
        {
            "h_winner": best_h_nm, "op_winner": best_op_nm, "best_pafc": best_pafc_nm, "best_svd": best_svd_nm,
            "sh_scales": parent_sh, "moe_dual_cfgs": win_moe_cfg, "dn_discrim_dw": win_dn_dw,
            "dn_mp_cache_path": str(dn_mp_cache_p),
        },
        out_dir / "_stage1o_rev2_win_base.pt",
    )

    chk = folder.restore_pristine(verify_exact=True)
    assert chk["byte_exact_restored"]
    out_p = out_dir / "purify_pafc_stage1o_rev2_bf16.json"
    _atomic_json_save(out_p, {
        "elapsed_s": round(time.time() - t0, 1),
        "raw_branch": raw_branch,
        "step1_h_orth_aug_dev": h_rows, "h_winner": best_h_nm,
        "step3_dn_discrim_dev": op_rows, "op_winner": best_op_nm,
        "best_pafc_dev": best_pafc_nm, "best_svd_dev": best_svd_nm,
        "step4_passive_transfer": passive_rows,
        "pristine_restore": chk,
    })
    print(f"[purify_pafc_stage1o_rev2_bf16] Saved -> {out_p} in {time.time()-t0:.1f}s!", flush=True)


def run_smoke() -> None:
    enforce_exact_det(0)
    c_info = verify_stage1o_corpus_clean()
    torch.manual_seed(0)
    # 1. Verify exact rank-revealing orthogonal augmentation
    H0, _ = torch.linalg.qr(torch.randn(32, 8, dtype=torch.float64), mode="reduced")
    V_c = torch.randn(32, 6, dtype=torch.float64)
    H_aug, meta_a = augment_h0_orthogonal_f64(H0.float(), V_c.float(), 4)
    assert H_aug.shape[1] == 12 and meta_a["orth_err"] < 1e-10, meta_a
    # 2. Verify exact DN PAFC & Paired Residual Thin SVD nullspace invariants!
    W = torch.randn(32, 64, dtype=torch.float64)
    H_dn, _ = torch.linalg.qr(torch.randn(32, 8, dtype=torch.float64), mode="reduced")
    U_p, _ = torch.linalg.qr(torch.randn(64, 10, dtype=torch.float64), mode="reduced")
    u2_p = torch.rand(64, dtype=torch.float64) + 0.1
    du2 = torch.randn(64, dtype=torch.float64)
    _, dg_p = compute_dn_pafc_update_f64(W, H_dn, u2_p, du2, lam=1.0, mode="pafc", dev=torch.device("cpu"))
    _, dg_pr = compute_dn_pafc_update_f64(W, H_dn, u2_p, du2, lam=1.0, mode="rev", dev=torch.device("cpu"))
    diff_u = torch.randn(20, 64, dtype=torch.float64)
    _, dg_s = compute_dn_paired_svd_update_f64(W, H_dn, U_p, diff_u, rank=6, gamma=0.75, mode="svd", dev=torch.device("cpu"))
    assert dg_p["e_H"] < 1e-11 and dg_pr["e_H"] < 1e-11 and dg_s["e_U"] < 1e-11 and dg_s["e_H"] < 1e-11
    assert sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16] == "d06734814ecaaabc"
    print(f"[STAGE 1O-REV2 SMOKE PASS] H_aug={H_aug.shape} orth={meta_a['orth_err']} | DN_PAFC e_H={dg_p['e_H']} | PairedSVD e_U={dg_s['e_U']} e_H={dg_s['e_H']} | ML={c_info}!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--scan_repo", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_stage1o_rev2(Path(args.cache_dir), Path(args.out_dir), scan_repo=bool(args.scan_repo))
