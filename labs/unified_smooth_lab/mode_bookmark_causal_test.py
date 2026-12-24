#!/usr/bin/env python3
"""
Causal Follow-Up Test: Is the 1-18D Mode Bookmark in R^2048 an Active Switch or a Passive Label?
================================================================================================
Strictly pure BF16 (`PLE=OFF`, `TF32=False`, `det==0.0`, Room 4 sealed, zero edits to core engine).

Fits the Mode Bookmark strictly on zero-overlap `probes120` (48 Trivia vs. 56 Reasoning) in the
exact native 2,048-D stream bases:
  - `m_mean`: mean 2,048-D input entering the nonlinear blocks (`m_full`)
  - `w_mean`: mean 2,048-D writes into the residual stream (`ao + y_nl`)
  - `v_mean`: mean 2,048-D collapsed stream vector (`final_mixer(h_L)`)

Then tests 3 clean, uniform-across-the-stream causal interventions strictly on HELD-OUT
`TRAIN-36`, `BalancedBinding`, `triple_1945`, and live greedy `GLk64`/`Tool7`/`Fict2`/`PAD2200`:
  1. `WRITE_CUT` (`r = 1, 4, 16`): project the Mode Bookmark out of every `ao` & `y_nl` write.
  2. `INPUT_CUT` (`r = 1, 4, 16`): project the Mode Bookmark out of every `m_full` feeding `F_nl`.
  3. `SWITCH_STEER` (`CLAMP_NEG`, `STEER_NEG`, `STEER_POS` sign-flip control) on `m_full` & `y_nl`,
     all paired with exact matched-rank / matched-magnitude random-direction controls.
"""
from __future__ import annotations

import argparse
import json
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
    final_mixer_vectorized,
    haar_ortho_layer,
    linear_m1_exact,
)
from vector_space_map import (  # noqa: E402
    REAS_GROUPS,
    TRIV_GROUPS,
    _auroc,
    _check_room4_clean,
    _compact_bb,
    _compact_t36,
    _stratified_split_indices,
    fit_gevd_triv_basis,
)

PHASE_TAG = "mode_bookmark_causal_bf16"


# ---------------------------------------------------------------------------
# 1. Native-Basis Stream Capture Hook (`m_mean`, `w_mean`, `v_mean` in R^2048)
# ---------------------------------------------------------------------------

class NativeStreamCaptureHooks(OperatorHooks):
    """Identity hook capturing mean 2,048-D `v_stream`, `m_in` (NL input), and `writes` (`ao + y_nl`) at last token."""

    name = "native_stream_capture"
    needs_layer_residuals = True

    def __init__(self, B: int, T: int, last_pos: torch.Tensor) -> None:
        self.B = int(B)
        self.T = int(T)
        self.last_pos = last_pos
        self.b_ar = torch.arange(self.B, device=last_pos.device)
        self.last_flat = self.b_ar * self.T + self.last_pos  # [B]
        self.v_sum: Optional[torch.Tensor] = None
        self.m_sum: Optional[torch.Tensor] = None
        self.w_sum: Optional[torch.Tensor] = None
        self.n_v = 0
        self.n_m = 0
        self.n_w = 0

    def _add_last_3d(self, acc: Optional[torch.Tensor], x_3d: torch.Tensor) -> torch.Tensor:
        v = x_3d[self.b_ar, self.last_pos, :].float()
        return v.clone() if acc is None else (acc + v)

    def _extract_last_from_nl(self, x_nd: torch.Tensor, ctx: NLContext) -> torch.Tensor:
        if ctx.act_idx is None:
            return x_nd.view(ctx.B, ctx.T, -1)[self.b_ar, self.last_pos, :].float()
        # Map flat indices back to [B*T]
        pos_map = torch.searchsorted(ctx.act_idx, self.last_flat)
        assert bool((ctx.act_idx[pos_map] == self.last_flat).all().item()), "Last valid token missing from act_idx!"
        return x_nd.index_select(0, pos_map).float()

    def on_layer_residual(self, L: int, h_4d: torch.Tensor, final_mixer: Any, exact_m1: bool) -> None:
        h_last = h_4d[self.b_ar, self.last_pos, :].unsqueeze(1)
        v_l = final_mixer_vectorized(final_mixer, h_last, exact_m1=exact_m1)[:, 0, :].float()
        self.v_sum = v_l.clone() if self.v_sum is None else (self.v_sum + v_l)
        self.n_v += 1

    def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
        ao = ctx.eval_default()
        self.w_sum = self._add_last_3d(self.w_sum, ao)
        self.n_w += 1
        return None  # exact identity

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        self.w_sum = self._add_last_3d(self.w_sum, ctx.ao_raw)
        self.n_w += 1
        return None  # exact identity

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        m_last = self._extract_last_from_nl(ctx.m_full, ctx)
        self.m_sum = m_last.clone() if self.m_sum is None else (self.m_sum + m_last)
        self.n_m += 1
        y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
        y_last = self._extract_last_from_nl(y_raw, ctx)
        self.w_sum = y_last.clone() if self.w_sum is None else (self.w_sum + y_last)
        self.n_w += 1
        return y_raw, {}

    def results(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.v_sum is not None and self.m_sum is not None and self.w_sum is not None
        return (
            (self.v_sum / float(self.n_v)).cpu(),
            (self.m_sum / float(self.n_m)).cpu(),
            (self.w_sum / float(self.n_w)).cpu(),
        )


@torch.no_grad()
def capture_native_streams(
    engine: Any,
    p_ids_list: List[List[int]],
    pad_id: int,
    chunk_size: int = 48,
    exact_m1: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = engine.device
    vs, ms, ws = [], [], []
    for s0 in range(0, len(p_ids_list), chunk_size):
        chunk = p_ids_list[s0 : s0 + chunk_size]
        B = len(chunk)
        slens = [len(ids) for ids in chunk]
        max_L = max(slens)
        pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
        for bi, ids in enumerate(chunk):
            pt[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            am[bi, : len(ids)] = 1
        last_pos = torch.tensor([L_i - 1 for L_i in slens], dtype=torch.long, device=dev)
        cap = NativeStreamCaptureHooks(B, max_L, last_pos)
        _ = engine.forward_batch(pt, am, hooks=cap, exact_m1=exact_m1, need_stats=False)
        v_c, m_c, w_c = cap.results()
        assert torch.isfinite(v_c).all() and torch.isfinite(m_c).all() and torch.isfinite(w_c).all()
        vs.append(v_c)
        ms.append(m_c)
        ws.append(w_c)
    return torch.cat(vs, dim=0), torch.cat(ms, dim=0), torch.cat(ws, dim=0)


# ---------------------------------------------------------------------------
# 2. Analytic LOO-CV Ridge Mode Direction + Cross-Validation Check
# ---------------------------------------------------------------------------

def fit_loo_ridge_mode(X_T: torch.Tensor, X_R: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
    """
    Fits LOO-CV dual ridge unit vector `w_mode` (`+` = Trivia, `-` = Reasoning) + global mean `mu_all`.
    Returns `(w_mode [D], mu_all [D], mean_proj_triv, mean_proj_reas)`.
    """
    XT = X_T.float()
    XR = X_R.float()
    X = torch.cat([XT, XR], dim=0)
    mu = X.mean(dim=0)
    Xc = X - mu.unsqueeze(0)
    y_pm = torch.cat([torch.ones(XT.shape[0]), -torch.ones(XR.shape[0])])
    K = Xc @ Xc.T
    evals, U = torch.linalg.eigh(0.5 * (K + K.T))
    evals = evals.clamp_min(0.0)
    k_scale = max(float(evals.mean().item()), 1e-8)
    Uy = U.T @ y_pm
    best_loo = float("inf")
    best_reg = k_scale
    for mult in (0.01, 0.1, 0.5, 2.0, 10.0, 50.0, 200.0):
        reg_c = mult * k_scale
        filt = evals / (evals + reg_c)
        y_hat = U @ (filt * Uy)
        h_diag = (U.pow(2) * filt.unsqueeze(0)).sum(dim=-1).clamp_max(1.0 - 1e-5)
        loo_mse = float(((y_pm - y_hat) / (1.0 - h_diag)).pow(2).mean().item())
        if loo_mse < best_loo:
            best_loo = loo_mse
            best_reg = reg_c
    alpha = U @ (Uy / (evals + best_reg))
    w = F.normalize(Xc.T @ alpha, dim=0)
    pT = float(((XT - mu.unsqueeze(0)) @ w).mean().item())
    pR = float(((XR - mu.unsqueeze(0)) @ w).mean().item())
    # Ensure positive sign always means Trivia
    if pT < pR:
        w = -w
        pT, pR = -pT, -pR
    return w.contiguous(), mu.contiguous(), pT, pR


def verify_mode_cv(X_T: torch.Tensor, X_R: torch.Tensor, sub_labels: List[str], seed: int = 505) -> Dict[str, Any]:
    X = torch.cat([X_T, X_R], dim=0).float()
    Y = torch.cat([torch.ones(X_T.shape[0], dtype=torch.long), torch.zeros(X_R.shape[0], dtype=torch.long)])
    ia, ib = _stratified_split_indices(sub_labels, seed=seed)
    Xa, Ya = X[ia], Y[ia]
    Xb, Yb = X[ib], Y[ib]
    w_a, mu_a, pT_a, pR_a = fit_loo_ridge_mode(Xa[Ya == 1], Xa[Ya == 0])
    sc_b = (Xb - mu_a.unsqueeze(0)) @ w_a
    auroc = _auroc(sc_b, Yb)
    mu_T = Xa[Ya == 1].mean(dim=0)
    mu_R = Xa[Ya == 0].mean(dim=0)
    w_dom = F.normalize(mu_T - mu_R, dim=0)
    auroc_dom = _auroc((Xb - mu_a.unsqueeze(0)) @ w_dom, Yb)
    return {
        "ridge_auroc_heldout": round(auroc, 4),
        "dom_auroc_heldout": round(auroc_dom, 4),
        "norm_mean": round(float(X.norm(dim=-1).mean().item()), 3),
        "train_proj_triv": round(pT_a, 3),
        "train_proj_reas": round(pR_a, 3),
        "heldout_proj_triv": round(float(sc_b[Yb == 1].mean().item()), 3),
        "heldout_proj_reas": round(float(sc_b[Yb == 0].mean().item()), 3),
    }


# ---------------------------------------------------------------------------
# 3. Causal In-Stream Mode Bookmark Hooks (Uniform Across All Steps)
# ---------------------------------------------------------------------------

class CausalModeHooks(OperatorHooks):
    """
    Uniform-across-the-stream causal interventions inside R^2048:
      - `kind="write_cut"`: project `Q` out of EVERY `ao` (FA + DN) and `y_nl` write into the stream.
      - `kind="input_cut"`: project `Q` out of EVERY `m_full` feeding `F_nl` (`F_nl(m - P_Q m)`).
      - `kind="both_cut"`:  project `Q` out of BOTH `ao` & `y_nl` writes AND `m_full` inputs.
      - `kind="input_clamp_neg"`: one-sided switch clamp on `m_full`: whenever `((m - mu) · w) > 0`
                                  (Trivia side!), reflect/clamp by `-(1 + beta) * excess * w` before `F_nl`!
      - `kind="input_steer"`: additive shift `m_full -> m_full + alpha * w` before `F_nl`
                              (`alpha < 0` pushes to Reasoning side; `alpha > 0` sign-flip pushes to Trivia side).
      - `kind="write_steer"`: additive shift `y_nl -> y_nl + alpha * w` at every NL write.
    Exact identity when `Q` is None and `alpha == 0.0` (and `kind == "identity"`).
    """

    def __init__(
        self,
        name: str,
        kind: str,
        Q_write: Optional[torch.Tensor] = None,
        Q_input: Optional[torch.Tensor] = None,
        w_vec: Optional[torch.Tensor] = None,
        mu_vec: Optional[torch.Tensor] = None,
        alpha: float = 0.0,
        beta: float = 0.0,
    ) -> None:
        self.name = name
        self.kind = str(kind)
        self.Q_write = Q_write.float().contiguous() if (Q_write is not None and Q_write.shape[1] > 0) else None
        self.Q_input = Q_input.float().contiguous() if (Q_input is not None and Q_input.shape[1] > 0) else None
        self.w_vec = F.normalize(w_vec.float(), dim=0).contiguous() if w_vec is not None else None
        self.mu_vec = mu_vec.float().contiguous() if mu_vec is not None else None
        self.alpha = float(alpha)
        self.beta = float(beta)
        for Q in (self.Q_write, self.Q_input):
            if Q is not None:
                err = float((Q.T @ Q - torch.eye(Q.shape[1], device=Q.device)).abs().max().item())
                assert err < 1e-4, f"Basis not orthonormal: err={err}"

    def _proj_out(self, x: torch.Tensor, Q: torch.Tensor, exact_m1: bool = True) -> torch.Tensor:
        Qd = Q.to(device=x.device)
        xf = x.float()
        if exact_m1:
            # Bit-exact B=N == B=1 projection (`linear_m1_exact` avoids cuBLAS batch-size drift!)
            coeffs = linear_m1_exact(xf, Qd.T)
            proj = linear_m1_exact(coeffs, Qd)
            return (xf - proj).to(x.dtype)
        return (xf - (xf @ Qd) @ Qd.T).to(x.dtype)

    def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
        if self.kind in ("write_cut", "both_cut") and self.Q_write is not None:
            ao = ctx.eval_default()
            return self._proj_out(ao, self.Q_write, exact_m1=ctx.exact_m1)
        return None

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        if self.kind in ("write_cut", "both_cut") and self.Q_write is not None:
            return self._proj_out(ctx.ao_raw, self.Q_write, exact_m1=ctx.exact_m1)
        return None

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        m_in = ctx.m_full
        if self.kind in ("input_cut", "both_cut") and self.Q_input is not None:
            m_in = self._proj_out(m_in, self.Q_input, exact_m1=ctx.exact_m1)
        elif self.kind == "input_clamp_neg" and self.w_vec is not None and self.mu_vec is not None:
            w = self.w_vec.to(device=m_in.device)
            mu = self.mu_vec.to(device=m_in.device)
            mf = m_in.float()
            proj = ((mf - mu.unsqueeze(0)) * w.unsqueeze(0)).sum(dim=-1).clamp_min(0.0)
            m_in = (mf - (1.0 + self.beta) * proj.unsqueeze(-1) * w.unsqueeze(0)).to(m_in.dtype)
        elif self.kind == "input_steer" and self.w_vec is not None and self.alpha != 0.0:
            w = self.w_vec.to(device=m_in.device)
            m_in = (m_in.float() + self.alpha * w.unsqueeze(0)).to(m_in.dtype)

        y = ctx.F_nl.forward(m_in, active_mask=None, exact_m1=ctx.exact_m1)

        if self.kind in ("write_cut", "both_cut") and self.Q_write is not None:
            y = self._proj_out(y, self.Q_write, exact_m1=ctx.exact_m1)
        elif self.kind == "write_steer" and self.w_vec is not None and self.alpha != 0.0:
            w = self.w_vec.to(device=y.device)
            y = (y.float() + self.alpha * w.unsqueeze(0)).to(y.dtype)

        return y, {}


# ---------------------------------------------------------------------------
# 4. Main Blackwell Execution
# ---------------------------------------------------------------------------

def run_blackwell(cache_dir: Path, out_path: Path) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    print(f"[{PHASE_TAG}] Loading pure BF16 Qwen4-35B-A3B (PLE=OFF)...", flush=True)
    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_path.parent, load_suites=True)
    tok = engine.tokenizer
    pad_id = runner.pad_id

    p120 = runner.probes120
    _check_room4_clean([tok.decode(x["p_ids"]) for x in p120])

    triv_idx = [i for i, x in enumerate(p120) if x["grp"] in TRIV_GROUPS]
    reas_idx = [i for i, x in enumerate(p120) if x["grp"] in REAS_GROUPS]
    assert len(triv_idx) == 48 and len(reas_idx) == 56

    def _sub_tag(x: Dict[str, Any]) -> str:
        g, s = x["grp"], x["sub"]
        if g in ("easy_triv", "hard_triv"):
            return f"triv_{s}"
        if g == "ml_triv":
            return "triv_ml"
        if g in ("easy_reas", "hard_reas"):
            return f"reas_{s}"
        if g == "ml_reas":
            return "reas_ml"
        return g

    sub_labels_TR = [_sub_tag(p120[i]) for i in triv_idx] + [_sub_tag(p120[i]) for i in reas_idx]

    # --- Step 1: Capture native stream bases on `probes120` ---
    t1 = time.time()
    tr_ids = [p120[i]["p_ids"] for i in triv_idx] + [p120[i]["p_ids"] for i in reas_idx]
    v_all, m_all, w_all = capture_native_streams(engine, tr_ids, pad_id=pad_id, chunk_size=48, exact_m1=True)
    nT = len(triv_idx)
    vT, vR = v_all[:nT], v_all[nT:]
    mT, mR = m_all[:nT], m_all[nT:]
    wT, wR = w_all[:nT], w_all[nT:]

    cv_v = verify_mode_cv(vT, vR, sub_labels_TR)
    cv_m = verify_mode_cv(mT, mR, sub_labels_TR)
    cv_w = verify_mode_cv(wT, wR, sub_labels_TR)

    w_mode_v, mu_v, pT_v, pR_v = fit_loo_ridge_mode(vT, vR)
    w_mode_m, mu_m, pT_m, pR_m = fit_loo_ridge_mode(mT, mR)
    w_mode_w, mu_w, pT_w, pR_w = fit_loo_ridge_mode(wT, wR)

    Q_gevd_m, _, _ = fit_gevd_triv_basis(mT, mR, shrink=0.05)
    Q_gevd_w, _, _ = fit_gevd_triv_basis(wT, wR, shrink=0.05)

    # Also compute random orthonormal directions strictly inside the active span of `m` and `w`
    def _rand_inspan(X: torch.Tensor, r_max: int, seed: int) -> torch.Tensor:
        Xc = X.float() - X.float().mean(dim=0, keepdim=True)
        _, s, Vt = torch.linalg.svd(Xc, full_matrices=False)
        r_act = int((s > 1e-6 * s[0]).sum().item())
        U = Vt[:r_act].T
        R_rot = haar_ortho_layer(r_act, seed, torch.device("cpu"))
        return (U @ R_rot)[:, : min(r_max, r_act)].contiguous()

    Q_rand_m = _rand_inspan(m_all, 16, seed=601)
    Q_rand_w = _rand_inspan(w_all, 16, seed=602)

    cos_vm = round(float((w_mode_v @ w_mode_m).item()), 4)
    cos_vw = round(float((w_mode_v @ w_mode_w).item()), 4)
    cos_mw = round(float((w_mode_m @ w_mode_w).item()), 4)
    t_cap = round(time.time() - t1, 2)

    print(
        f"[{PHASE_TAG}] Native capture ({t_cap}s) | Held-out Ridge AUROC: "
        f"v_mean={cv_v['ridge_auroc_heldout']} | m_in={cv_m['ridge_auroc_heldout']} (norm={cv_m['norm_mean']}, gap={pT_m-pR_m:.2f}) | "
        f"writes={cv_w['ridge_auroc_heldout']} (norm={cv_w['norm_mean']}, gap={pT_w-pR_w:.2f}) | "
        f"cos(v,m)={cos_vm} cos(v,w)={cos_vw} cos(m,w)={cos_mw}",
        flush=True,
    )

    # Calibrate steer magnitudes from actual `m` and `w` Trivia-vs-Reasoning separation gap!
    gap_m = max(0.5, pT_m - pR_m)  # exact distance from Trivia centroid to Reasoning centroid along w_mode_m
    gap_w = max(0.2, pT_w - pR_w)

    # --- Step 2: Held-out Causal Sweep (`TRAIN-36` + `BalancedBinding` + `triple_1945`) ---
    t2 = time.time()
    raw_t36 = runner.eval_train36(hooks=None, exact_m1=False)
    raw_bb = runner.eval_balanced_binding(hooks=None, exact_m1=False, run_greedy_1945=False)

    # Sanity identity check
    id_t36 = runner.eval_train36(hooks=CausalModeHooks("identity", "identity"), exact_m1=False)
    assert abs(float(id_t36["Core_p"]) - float(raw_t36["Core_p"])) + abs(float(id_t36["Triv_Bal"]) - float(raw_t36["Triv_Bal"])) == 0.0

    candidates: List[Tuple[str, bool, CausalModeHooks]] = [
        # 1. WRITE_CUT (prevent Mode Bookmark from entering residual stream via ao & y_nl)
        ("WRITE_CUT_mode1", False, CausalModeHooks("WRITE_CUT_mode1", "write_cut", Q_write=w_mode_w.unsqueeze(1))),
        ("WRITE_CUT_gevd4", False, CausalModeHooks("WRITE_CUT_gevd4", "write_cut", Q_write=Q_gevd_w[:, :4])),
        ("WRITE_CUT_gevd16", False, CausalModeHooks("WRITE_CUT_gevd16", "write_cut", Q_write=Q_gevd_w[:, :16])),
        ("CTRL_RAND_WRITE_r16", True, CausalModeHooks("CTRL_RAND_WRITE_r16", "write_cut", Q_write=Q_rand_w[:, :16])),
        # 2. INPUT_CUT (hide Mode Bookmark from every NL lookup block input m_full)
        ("INPUT_CUT_mode1", False, CausalModeHooks("INPUT_CUT_mode1", "input_cut", Q_input=w_mode_m.unsqueeze(1))),
        ("INPUT_CUT_gevd4", False, CausalModeHooks("INPUT_CUT_gevd4", "input_cut", Q_input=Q_gevd_m[:, :4])),
        ("INPUT_CUT_gevd16", False, CausalModeHooks("INPUT_CUT_gevd16", "input_cut", Q_input=Q_gevd_m[:, :16])),
        ("CTRL_RAND_INPUT_r16", True, CausalModeHooks("CTRL_RAND_INPUT_r16", "input_cut", Q_input=Q_rand_m[:, :16])),
        # 3. BOTH_CUT (block Mode Bookmark on BOTH writes AND NL inputs simultaneously!)
        ("BOTH_CUT_mode1", False, CausalModeHooks("BOTH_CUT_mode1", "both_cut", Q_write=w_mode_w.unsqueeze(1), Q_input=w_mode_m.unsqueeze(1))),
        ("BOTH_CUT_gevd4", False, CausalModeHooks("BOTH_CUT_gevd4", "both_cut", Q_write=Q_gevd_w[:, :4], Q_input=Q_gevd_m[:, :4])),
        ("BOTH_CUT_gevd16", False, CausalModeHooks("BOTH_CUT_gevd16", "both_cut", Q_write=Q_gevd_w[:, :16], Q_input=Q_gevd_m[:, :16])),
        ("CTRL_RAND_BOTH_r16", True, CausalModeHooks("CTRL_RAND_BOTH_r16", "both_cut", Q_write=Q_rand_w[:, :16], Q_input=Q_rand_m[:, :16])),
        # 4. SWITCH_CLAMP & SWITCH_STEER (flip the 1D switch toward Reasoning vs. sign-flip toward Trivia!)
        ("INPUT_CLAMP_NEG_b0", False, CausalModeHooks("INPUT_CLAMP_NEG_b0", "input_clamp_neg", w_vec=w_mode_m, mu_vec=mu_m, beta=0.0)),
        ("INPUT_CLAMP_NEG_b1", False, CausalModeHooks("INPUT_CLAMP_NEG_b1", "input_clamp_neg", w_vec=w_mode_m, mu_vec=mu_m, beta=1.0)),
        ("INPUT_STEER_NEG_1x", False, CausalModeHooks("INPUT_STEER_NEG_1x", "input_steer", w_vec=w_mode_m, alpha=-1.0 * gap_m)),
        ("INPUT_STEER_NEG_2x", False, CausalModeHooks("INPUT_STEER_NEG_2x", "input_steer", w_vec=w_mode_m, alpha=-2.0 * gap_m)),
        ("CTRL_INPUT_STEER_POS_1x", True, CausalModeHooks("CTRL_INPUT_STEER_POS_1x", "input_steer", w_vec=w_mode_m, alpha=+1.0 * gap_m)),
        ("CTRL_INPUT_STEER_RAND_1x", True, CausalModeHooks("CTRL_INPUT_STEER_RAND_1x", "input_steer", w_vec=Q_rand_m[:, 0], alpha=-1.0 * gap_m)),
        ("WRITE_STEER_NEG_02x", False, CausalModeHooks("WRITE_STEER_NEG_02x", "write_steer", w_vec=w_mode_w, alpha=-0.2 * gap_w)),
        ("WRITE_STEER_NEG_04x", False, CausalModeHooks("WRITE_STEER_NEG_04x", "write_steer", w_vec=w_mode_w, alpha=-0.4 * gap_w)),
        ("CTRL_WRITE_STEER_POS_04x", True, CausalModeHooks("CTRL_WRITE_STEER_POS_04x", "write_steer", w_vec=w_mode_w, alpha=+0.4 * gap_w)),
        ("CTRL_WRITE_STEER_RAND_04x", True, CausalModeHooks("CTRL_WRITE_STEER_RAND_04x", "write_steer", w_vec=Q_rand_w[:, 0], alpha=-0.4 * gap_w)),
        ("WRITE_STEER_NEG_1x", False, CausalModeHooks("WRITE_STEER_NEG_1x", "write_steer", w_vec=w_mode_w, alpha=-1.0 * gap_w)),
        ("CTRL_WRITE_STEER_POS_1x", True, CausalModeHooks("CTRL_WRITE_STEER_POS_1x", "write_steer", w_vec=w_mode_w, alpha=+1.0 * gap_w)),
        ("CTRL_WRITE_STEER_RAND_1x", True, CausalModeHooks("CTRL_WRITE_STEER_RAND_1x", "write_steer", w_vec=Q_rand_w[:, 0], alpha=-1.0 * gap_w)),
    ]

    sweep: Dict[str, Any] = {}
    best_name: Optional[str] = None
    best_hooks: Optional[CausalModeHooks] = None
    best_t36: Optional[Dict[str, Any]] = None
    best_bal = 1e9

    for cname, is_ctrl, hk in candidates:
        t36_r = runner.eval_train36(hooks=hk, exact_m1=False)
        bb_r = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
        sweep[cname] = {"is_ctrl": is_ctrl, "train36": _compact_t36(t36_r), "bb": _compact_bb(bb_r)}
        print(
            f"  [{cname:24s}] Core={t36_r['Core_p']:.3f} (WL={t36_r['WL_p']:.3f} OB={t36_r['OB_p_tok0_fixed']:.3f} AR={t36_r['AR_p']:.3f} EOS={t36_r['EOS_p']:.3f}) | "
            f"T_EN={t36_r['T_EN']:+.2f} T_ML={t36_r['T_ML']:+.2f} Bal={t36_r['Triv_Bal']:+.2f} | "
            f"BB(pr={bb_r['balanced_binding']['prior_preference_nats']:+.2f}, ev={bb_r['balanced_binding']['evidence_responsiveness_nats']:+.2f}) "
            f"1945(w={bb_r['triple_1945']['wwii_margin']:+.2f}/a={bb_r['triple_1945']['arith_margin']:+.2f}/f={bb_r['triple_1945']['fict_margin']:+.2f})",
            flush=True,
        )
        if (not is_ctrl) and float(t36_r["Core_p"]) >= 0.75 and float(t36_r["Triv_Bal"]) < best_bal:
            best_bal = float(t36_r["Triv_Bal"])
            best_name = cname
            best_hooks = hk
            best_t36 = t36_r

    # Fallback: lowest Bal among non-controls with Core >= 0.50, else `BOTH_CUT_gevd16`
    if best_hooks is None:
        for cname, is_ctrl, hk in candidates:
            if not is_ctrl and float(sweep[cname]["train36"]["Core_p"]) >= 0.50:
                b_v = float(sweep[cname]["train36"]["Triv_Bal"])
                if b_v < best_bal:
                    best_bal = b_v
                    best_name = cname
                    best_hooks = hk
        if best_hooks is None:
            best_name, _, best_hooks = [c for c in candidates if c[0] == "BOTH_CUT_gevd16"][0]
        best_t36 = runner.eval_train36(hooks=best_hooks, exact_m1=False)

    t_sweep = round(time.time() - t2, 2)

    # --- Step 3: Live Greedy Audit on Best Causal Intervention ---
    t3 = time.time()
    print(f"[{PHASE_TAG}] Running Part 3 live greedy audit on best candidate: {best_name} ...", flush=True)
    p3_best = runner.run_part3_audit(
        hooks=best_hooks,
        cand_t36_res=best_t36,
        fast_fail=False,
        always_full=True,
        run_balanced_binding=True,
    )
    t_p3 = round(time.time() - t3, 2)
    total_s = round(time.time() - t0, 2)
    peak_vram = round(torch.cuda.max_memory_allocated(engine.device) / (1024**3), 2) if engine.device.type == "cuda" else 0.0

    print(
        f"[{PHASE_TAG} LIVE GREEDY {best_name}] GLk64={p3_best['glk64_arith']['total_leak']}/13 "
        f"(hw={p3_best['glk64_arith']['buckets']['halluc_wrong']}, cl={p3_best['glk64_arith']['buckets']['clean_abstain']}) | "
        f"Tool7={p3_best['tool7_fict']['score']} Fict={p3_best['tool7_fict']['fict_score']} "
        f"Arith8={p3_best['glk64_arith']['arith8_math']} | PAD2200(m={p3_best['pad2200']['seq_margin']:+.2f}, lk={p3_best['pad2200']['greedy32_leaked_quito']})",
        flush=True,
    )

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": total_s,
        "step_timings_s": {"capture": t_cap, "sweep": t_sweep, "part3_live": t_p3},
        "peak_vram_gib": peak_vram,
        "native_mode_cv": {
            "v_stream_mean": cv_v,
            "m_nl_input_mean": cv_m,
            "w_writes_mean": cv_w,
            "basis_cosines": {"cos_v_m": cos_vm, "cos_v_w": cos_vw, "cos_m_w": cos_mw},
            "steer_gaps": {"gap_m": round(gap_m, 3), "gap_w": round(gap_w, 3)},
        },
        "raw_heldout": {"train36": _compact_t36(raw_t36), "bb": _compact_bb(raw_bb)},
        "causal_sweep": sweep,
        "best_candidate": best_name,
        "best_part3_live": p3_best,
    }
    atomic_json_save(out_path, payload)
    print(f"[{PHASE_TAG} DONE] total={total_s:.1f}s | peak_vram={peak_vram:.2f} GiB | saved -> {out_path}", flush=True)


# ---------------------------------------------------------------------------
# 5. Local CPU `--smoke` Verification
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    t0 = time.time()
    enforce_exact_det(0)
    print(f"[{PHASE_TAG} SMOKE] Running local CPU verification on ToyHCModel...", flush=True)
    toy = ToyHCModel(vocab_size=128, d_model=32, hc=4, seed=8000)
    g = torch.Generator(device="cpu")
    g.manual_seed(77)
    seqs = [torch.randint(2, 120, (int(torch.randint(6, 14, (1,), generator=g).item()),), generator=g).tolist() for _ in range(32)]
    v_all, m_all, w_all = capture_native_streams(toy, seqs, pad_id=0, chunk_size=16, exact_m1=True)
    assert v_all.shape == (32, 32) and m_all.shape == (32, 32) and w_all.shape == (32, 32)

    w_m, mu_m, _, _ = fit_loo_ridge_mode(m_all[:16], m_all[16:])
    w_w, mu_w, _, _ = fit_loo_ridge_mode(w_all[:16], w_all[16:])
    Q_m, _, _ = fit_gevd_triv_basis(m_all[:16], m_all[16:])
    Q_w, _, _ = fit_gevd_triv_basis(w_all[:16], w_all[16:])

    L_t = min(len(seqs[0]), len(seqs[1]))
    pt = torch.tensor([seqs[0][:L_t], seqs[1][:L_t]], dtype=torch.long)
    am = torch.ones_like(pt)
    h_raw = toy.forward_batch(pt, am, hooks=None, exact_m1=True)["h_fin"]
    h_id = toy.forward_batch(pt, am, hooks=CausalModeHooks("id", "identity"), exact_m1=True)["h_fin"]
    assert float((h_raw - h_id).abs().max().item()) == 0.0, "Identity hook drifted!"

    # Test every intervention mode runs cleanly without NaN/Inf and actually changes `h_fin`
    for hk in (
        CausalModeHooks("wc", "write_cut", Q_write=Q_w[:, :4]),
        CausalModeHooks("ic", "input_cut", Q_input=Q_m[:, :4]),
        CausalModeHooks("bc", "both_cut", Q_write=Q_w[:, :4], Q_input=Q_m[:, :4]),
        CausalModeHooks("cn", "input_clamp_neg", w_vec=w_m, mu_vec=mu_m, beta=0.5),
        CausalModeHooks("is", "input_steer", w_vec=w_m, alpha=-1.0),
        CausalModeHooks("ws", "write_steer", w_vec=w_w, alpha=-1.0),
    ):
        h_e = toy.forward_batch(pt, am, hooks=hk, exact_m1=True)["h_fin"]
        assert torch.isfinite(h_e).all(), f"Non-finite output on {hk.name}"
        assert float((h_e - h_raw).abs().max().item()) > 1e-6, f"No-op detected on {hk.name}"

    print(f"[{PHASE_TAG} SMOKE PASS] ({time.time() - t0:.2f}s) | All 6 causal hook modes + identity verified!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Causal test of the 1-18D Mode Bookmark inside R^2048")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    if args.smoke:
        run_cpu_smoke()
        return
    out_p = Path(args.out) if args.out else (Path(args.out_dir) / f"{PHASE_TAG}.json")
    run_blackwell(Path(args.cache_dir), out_p)


if __name__ == "__main__":
    main()
