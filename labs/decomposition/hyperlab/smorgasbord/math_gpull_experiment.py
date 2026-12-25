"""Targeted Math-Specific Consumer Pullback (`G_pull`) Showdown + Multi-Trace `k=1` Verification.

Fixes the philosophy-corpus `G_pull` mismatch discovered during forensic audit:
  1. Measures exact 4-stream hyper-connection gains (`mean_mi`, `mean_again`, `mean_mgain`,
     `fgain_exit`) and active-expert routing weights strictly on the 16 `math` donor traces.
  2. Builds BOTH:
       - `G_pull_math`: exact 4-stream Jacobian consumer pullback (Attention + Router + Shared + Exit)
         with math-measured stream gains (apples-to-apples fix of philosophy `G_pull`).
       - `G_pull_math_active`: adds downstream active math experts' `W_gate`/`W_up` read-door Grams
         weighted by routing mass on math traces (direct neuron-to-neuron consumer pullback!).
  3. Runs a clean apples-to-apples showdown on `math_24` (strict `eos` + closed `</think>`),
     re-persists `math_6b_k1` (`3^19 mod 7`) for Hugging Face Cartridge Pack export, and tests
     3 additional diverse single traces (`k=1`, 512 tokens: combinatorics, linear algebra, calculus)
     to verify the 1-trace generalization phenomenon is not a fluke of prompt #0.
"""
from __future__ import annotations

import gc
import json
import signal
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .. import D_MODEL, N_CHANNELS, N_EXPERTS, N_LAYERS
from .._mlx_compat import HAS_MLX, mx
from . import ACCORDION_PRESETS, SMORG_OUT
from .algebra import combine_scores
from .builder import build_accordion_model, restore_parent_mlps
from .eval_suites import get_specialist_eval_suite, grade_specialist_item
from .run import _generate_rows_mlx, _load_base_vault_scores, _save_json, _select_complete_traces
from .scoring import capture_multilaw_scores


def _frob_gram_mx(W_f32: Any) -> Any:
    n2 = mx.sum(W_f32 * W_f32)
    G = (W_f32.T @ W_f32) * (float(D_MODEL) / mx.maximum(n2, 1e-24))
    return 0.5 * (G + G.T)


def _strict_grade_math(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    suite = {it["id"]: it for it in get_specialist_eval_suite("math_24")}
    raw_pass = strict_pass = loops = closed = 0
    items = []
    for r in rows:
        it = suite[r["id"]]
        g = grade_specialist_item("math_24", it, r.get("text", ""))
        cl = "</think>" in r.get("text", "")
        eos = r.get("stop_reason") == "eos"
        lp = r.get("stop_reason") == "repeat_ngram_loop"
        p_raw = bool(g["passed"])
        p_strict = bool(p_raw and eos and cl)
        raw_pass += int(p_raw)
        strict_pass += int(p_strict)
        loops += int(lp)
        closed += int(cl)
        items.append({"id": r["id"], "stop_reason": r.get("stop_reason"), "closed_think": cl, "strict_passed": p_strict, **g})
    n = len(rows)
    return dict(
        suite="math_24",
        raw_passed=raw_pass,
        raw_pct=round(100.0 * raw_pass / max(n, 1), 1),
        strict_passed=strict_pass,
        strict_pct=round(100.0 * strict_pass / max(n, 1), 1),
        closed_think=closed,
        loops=loops,
        total=n,
        items=items,
    )


def compute_math_pullback_grams(e: Any, donor_rows: Sequence[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact 40-layer `G_pull_math` and `G_pull_math_active` without mutating `e.model`."""
    assert HAS_MLX
    from nt_fast_engine import _dequant_experts, _router_topk
    from rung_capture import mix_gain
    from tree_roots import matrix
    from ..hardware_profile import maybe_clear_cache

    cache_p = SMORG_OUT / "pullback_grams_f32_math.npz"
    if cache_p.exists():
        z = np.load(cache_p)
        print(f"[CacheHit] {cache_p.name}", flush=True)
        return z["G_total_math"].astype(np.float32), z["G_total_math_active"].astype(np.float32)

    t0 = time.monotonic()
    net = e.model.model
    pad_id = int(getattr(e.tok, "pad_token_id", None) or 0)

    # Prepare response-only valid masks (up to 512 tokens per trace across all 16 math traces)
    seqs = [r["prompt_ids"] + r["gen_ids"] for r in donor_rows]
    masks = []
    for r, seq in zip(donor_rows, seqs):
        vm = np.zeros(len(seq), dtype=bool)
        p_len = len(r["prompt_ids"])
        n_use = max(1, min(512, len(r["gen_ids"])))
        vm[np.linspace(p_len, len(seq) - 1, n_use, dtype=int)] = True
        masks.append(vm)

    batches = []
    bs = 4
    for i0 in range(0, len(seqs), bs):
        sub_s = seqs[i0 : i0 + bs]
        sub_v = masks[i0 : i0 + bs]
        B_b = len(sub_s)
        T_b = max(len(s) for s in sub_s)
        ids_np = np.full((B_b, T_b), pad_id, dtype=np.int32)
        vm_flat = np.zeros((B_b, T_b), dtype=bool)
        for bi, (s, vm) in enumerate(zip(sub_s, sub_v)):
            ids_np[bi, : len(s)] = np.asarray(s, dtype=np.int32)
            vm_flat[bi, : len(vm)] = np.asarray(vm, dtype=bool)
        v_loc = np.flatnonzero(vm_flat.reshape(-1)).astype(np.int32)
        batches.append((ids_np, B_b, T_b, v_loc))

    h_T: List[np.ndarray] = []
    ids_mx: List[Any] = []
    for ids_np, _, _, _ in batches:
        z = mx.array(ids_np, dtype=mx.int32)
        he = mx.tile(net.embed_tokens(z), (1, 1, 4))
        mx.eval(he)
        ids_mx.append(z)
        h_T.append(np.asarray(he.astype(mx.float16)))
        del he
    maybe_clear_cache(force=True)

    mean_mi = np.zeros((N_LAYERS, 4), dtype=np.float64)
    mean_again = np.zeros((N_LAYERS, 4, D_MODEL), dtype=np.float64)
    mean_mgain = np.zeros((N_LAYERS, 4, D_MODEL), dtype=np.float64)
    expert_mass = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float64)
    pos_cache: Dict[Tuple[int, int], Any] = {}

    def _get_pos(B_b: int, T_b: int):
        if (B_b, T_b) not in pos_cache:
            pos_cache[(B_b, T_b)] = mx.broadcast_to(mx.arange(T_b)[None, None, :], (3, B_b, T_b))
        return pos_cache[(B_b, T_b)]

    print(f"[MathGPull] Pass 1: Measuring 4-stream HC gains & expert mass on {len(seqs)} math traces...", flush=True)
    for li in range(N_LAYERS):
        b = net.layers[li]
        att = b.linear_attn if b.is_linear else b.self_attn
        sw = b.mlp.switch_mlp
        sh = b.mlp.shared_expert

        tot_v = 0
        for bi, (_, B_b, T_b, v_loc) in enumerate(batches):
            z = ids_mx[bi]
            ht = mx.array(h_T[bi]).astype(mx.bfloat16)
            if "ple" in b:
                b.ple.ple_embedding.schedule_host_inputs(z, None)
                ht = ht + b.ple(ht, z, None, None if b.is_linear else "causal")
            a_in, ha, ia = b.attn_hyper_connection(ht)
            ag = mix_gain(b.attn_hyper_connection, ha)  # (B*T, 4, D)
            a_out = (
                att(a_in, mask=None, cache=None)
                if b.is_linear
                else att(a_in, mask="causal", cache=None, position_ids=_get_pos(B_b, T_b))
            )
            xt, hxt, mit = b.mlp_hyper_connection(ha, write=(a_out, ia))
            mg = mix_gain(b.mlp_hyper_connection, hxt)  # (B*T, 4, D)

            lg = b.mlp.gate(xt).astype(mx.float32)
            idx_o, prob_o = _router_topk(lg, b.mlp.norm_topk_prob)
            y_moe = mx.sum(sw(xt, idx_o).astype(mx.float32) * prob_o[..., None].astype(mx.float32), axis=-2)
            sc0 = mx.sigmoid(b.mlp.shared_expert_gate(xt).astype(mx.float32))
            g0 = sh.gate_proj(xt)
            act0 = g0 * mx.sigmoid(g0) * sh.up_proj(xt)
            y_sh = sh.down_proj(act0).astype(mx.float32) * sc0
            ht_next = hxt + ((y_moe + y_sh)[..., None, :] * mit[..., None]).reshape(hxt.shape)

            v_mx = mx.array(v_loc, dtype=mx.int32)
            mi_sum = mx.sum(mit.reshape(-1, 4).astype(mx.float32)[v_mx], axis=0)
            ag_sum = mx.sum(ag.astype(mx.float32)[v_mx], axis=0)
            mg_sum = mx.sum(mg.astype(mx.float32)[v_mx], axis=0)
            idx_v = idx_o.reshape(-1, 8)[v_mx]
            prob_v = prob_o.reshape(-1, 8)[v_mx]
            mx.eval(ht_next, mi_sum, ag_sum, mg_sum, idx_v, prob_v)

            mean_mi[li] += np.asarray(mi_sum, dtype=np.float64)
            mean_again[li] += np.asarray(ag_sum, dtype=np.float64)
            mean_mgain[li] += np.asarray(mg_sum, dtype=np.float64)
            np.add.at(expert_mass[li], np.asarray(idx_v).ravel(), np.asarray(prob_v, dtype=np.float64).ravel())
            tot_v += int(len(v_loc))
            h_T[bi] = np.asarray(ht_next.astype(mx.float16))
            del ht, ht_next, a_in, ha, ia, ag, a_out, xt, hxt, mit, mg, lg, idx_o, prob_o, y_moe, sc0, g0, act0, y_sh

        mean_mi[li] /= max(tot_v, 1)
        mean_again[li] /= max(tot_v, 1)
        mean_mgain[li] /= max(tot_v, 1)
        expert_mass[li] /= max(float(expert_mass[li].sum()), 1e-12)
        if li % 10 == 9:
            print(f"  [MathGPull Pass1 L{li+1:02d}/40] {time.monotonic() - t0:.1f}s", flush=True)
        maybe_clear_cache()

    # Exit fgain on math traces
    fg_sum = np.zeros((4, D_MODEL), dtype=np.float64)
    tot_v = 0
    for bi, (_, _, _, v_loc) in enumerate(batches):
        ht = mx.array(h_T[bi]).astype(mx.bfloat16)
        fg = mix_gain(net.hyper_connection_mixer, ht)[mx.array(v_loc, dtype=mx.int32)]
        fgs = mx.sum(fg.astype(mx.float32), axis=0)
        mx.eval(fgs)
        fg_sum += np.asarray(fgs, dtype=np.float64)
        tot_v += int(len(v_loc))
        del ht, fg, fgs
    fgain_exit = (fg_sum / max(tot_v, 1)).astype(np.float32)

    print("[MathGPull] Pass 2: Building per-layer consumer read-door Grams (Attention, Router, Shared, Active Math Experts)...", flush=True)
    G_mix: List[np.ndarray] = []
    G_router: List[np.ndarray] = []
    G_sh: List[np.ndarray] = []
    G_act_exp: List[np.ndarray] = []

    for r in range(N_LAYERS):
        b = net.layers[r]
        if b.is_linear:
            dn = b.linear_attn
            Wqkv = matrix(dn.in_proj_qkv)
            cw = dn.conv1d.weight.astype(mx.float32)
            cw_rms = mx.sqrt(mx.sum(cw * cw, axis=(1, 2))).reshape(-1)
            Wqkv_c = Wqkv * cw_rms[:, None]
            k_dim = dn.key_dim
            Wq = Wqkv_c[:k_dim]
            Wk = Wqkv_c[k_dim : 2 * k_dim]
            Wv = Wqkv_c[2 * k_dim :]
            Wz = matrix(dn.in_proj_z)
            Wa = matrix(dn.in_proj_a)
            Wb = matrix(dn.in_proj_b)
            Gm = (
                _frob_gram_mx(Wq)
                + _frob_gram_mx(Wk)
                + _frob_gram_mx(Wv)
                + _frob_gram_mx(Wz)
                + _frob_gram_mx(Wa)
                + _frob_gram_mx(Wb)
            ) / 6.0
        else:
            fa = b.self_attn
            hd = fa.head_dim
            hq = fa.num_attention_heads
            hkv = fa.num_key_value_heads
            Wq_all = matrix(fa.q_proj).reshape(hq, 2 * hd, D_MODEL)
            qn = (1.0 + fa.q_norm.weight.astype(mx.float32)).reshape(1, hd, 1)
            kn = (1.0 + fa.k_norm.weight.astype(mx.float32)).reshape(1, hd, 1)
            Wq_addr = (Wq_all[:, :hd, :] * qn).reshape(-1, D_MODEL)
            Wq_gate = Wq_all[:, hd:, :].reshape(-1, D_MODEL)
            Wk = (matrix(fa.k_proj).reshape(hkv, hd, D_MODEL) * kn).reshape(-1, D_MODEL)
            Wv = matrix(fa.v_proj)
            Widx = matrix(fa.indexer.index_qk_proj)
            Gm = (
                _frob_gram_mx(Wq_addr)
                + 0.5 * _frob_gram_mx(Wq_gate)
                + _frob_gram_mx(Wk)
                + _frob_gram_mx(Wv)
                + _frob_gram_mx(Widx)
            ) / 4.5

        W_gate = matrix(b.mlp.gate)
        W_rc = W_gate - mx.mean(W_gate, axis=0, keepdims=True)
        Gr = _frob_gram_mx(W_rc)

        W_sh_g = matrix(b.mlp.shared_expert.gate_proj)
        W_sh_u = matrix(b.mlp.shared_expert.up_proj)
        W_sh_gt = matrix(b.mlp.shared_expert_gate)
        Gs = (_frob_gram_mx(W_sh_g) + _frob_gram_mx(W_sh_u) + _frob_gram_mx(W_sh_gt)) / 3.0

        # Active math downstream experts' read doors (top-32 most routed math experts at layer r)
        top_e = np.argsort(-expert_mass[r])[:32]
        w_e = expert_mass[r][top_e]
        w_e = w_e / max(float(w_e.sum()), 1e-12)
        g_m, u_m, _ = _dequant_experts(b.mlp.switch_mlp, top_e.tolist())
        # g_m, u_m: (32, C, D) -> weighted Gram sum_e w_e (G_g + G_u)
        w_mx = mx.array(w_e.astype(np.float32))[:, None, None]
        G_e_raw = mx.einsum("ecd,ecf->df", g_m * w_mx, g_m) + mx.einsum("ecd,ecf->df", u_m * w_mx, u_m)
        tr_e = mx.maximum(mx.trace(G_e_raw), 1e-24)
        Ge = 0.5 * (G_e_raw + G_e_raw.T) * (float(D_MODEL) / tr_e)

        mx.eval(Gm, Gr, Gs, Ge)
        G_mix.append(np.asarray(Gm, dtype=np.float32))
        G_router.append(np.asarray(Gr, dtype=np.float32))
        G_sh.append(np.asarray(Gs, dtype=np.float32))
        G_act_exp.append(np.asarray(Ge, dtype=np.float32))
        del Gm, Gr, Gs, Ge, g_m, u_m, G_e_raw
        if r % 10 == 9:
            maybe_clear_cache()

    # Terminal exit Gram
    lm_mod = net.embed_tokens if e.model.args.tie_word_embeddings else e.model.lm_head
    V = lm_mod.weight.shape[0]
    G_ex_acc = mx.zeros((D_MODEL, D_MODEL), dtype=mx.float32)
    n2_ex = 0.0
    for st in range(0, V, 16384):
        wb = matrix(lm_mod, st, min(V, st + 16384))
        G_ex_acc = G_ex_acc + (wb.T @ wb)
        n2_ex += float(mx.sum(wb * wb).item())
        mx.eval(G_ex_acc)
    G_exit = np.asarray(0.5 * (G_ex_acc + G_ex_acc.T) * (float(D_MODEL) / max(n2_ex, 1e-24)), dtype=np.float32)
    del G_ex_acc
    maybe_clear_cache(force=True)

    G_place_pull = np.zeros((N_LAYERS, D_MODEL, D_MODEL), dtype=np.float32)
    G_router_pull = np.zeros((N_LAYERS, D_MODEL, D_MODEL), dtype=np.float32)
    G_sh_pull = np.zeros((N_LAYERS, D_MODEL, D_MODEL), dtype=np.float32)
    G_exp_pull = np.zeros((N_LAYERS, D_MODEL, D_MODEL), dtype=np.float32)
    G_exit_pull = np.zeros((N_LAYERS, D_MODEL, D_MODEL), dtype=np.float32)

    mi_f = mean_mi.astype(np.float32)
    ag_f = mean_again.astype(np.float32)
    mg_f = mean_mgain.astype(np.float32)
    for l in range(N_LAYERS):
        mi_l = mi_f[l]
        tau_ex = np.sum(mi_l[:, None] * fgain_exit, axis=0)
        G_exit_pull[l] = (tau_ex[:, None] * G_exit) * tau_ex[None, :]
        acc_p = np.zeros((D_MODEL, D_MODEL), dtype=np.float32)
        acc_r = np.zeros((D_MODEL, D_MODEL), dtype=np.float32)
        acc_s = np.zeros((D_MODEL, D_MODEL), dtype=np.float32)
        acc_e = np.zeros((D_MODEL, D_MODEL), dtype=np.float32)
        for r in range(l + 1, N_LAYERS):
            tau_a = np.sum(mi_l[:, None] * ag_f[r], axis=0)
            tau_m = np.sum(mi_l[:, None] * mg_f[r], axis=0)
            acc_p += (tau_a[:, None] * G_mix[r]) * tau_a[None, :]
            acc_r += (tau_m[:, None] * G_router[r]) * tau_m[None, :]
            acc_s += (tau_m[:, None] * G_sh[r]) * tau_m[None, :]
            acc_e += (tau_m[:, None] * G_act_exp[r]) * tau_m[None, :]
        G_place_pull[l] = acc_p
        G_router_pull[l] = acc_r
        G_sh_pull[l] = acc_s
        G_exp_pull[l] = acc_e

    tr_38 = float(np.trace(G_place_pull[38] + G_router_pull[38] + G_sh_pull[38]))
    tr_ex39 = max(float(np.trace(G_exit_pull[39])), 1e-12)
    exit_scale = float(tr_38 / tr_ex39)

    G_total_math = np.zeros((N_LAYERS, D_MODEL, D_MODEL), dtype=np.float32)
    G_total_math_active = np.zeros((N_LAYERS, D_MODEL, D_MODEL), dtype=np.float32)
    for l in range(N_LAYERS):
        g_m = G_place_pull[l] + G_router_pull[l] + G_sh_pull[l] + exit_scale * G_exit_pull[l]
        tr_m = max(float(np.trace(g_m)), 1e-12)
        G_total_math[l] = g_m * (float(D_MODEL) / tr_m)
        g_a = g_m + 1.5 * G_exp_pull[l]
        tr_a = max(float(np.trace(g_a)), 1e-12)
        G_total_math_active[l] = g_a * (float(D_MODEL) / tr_a)

    np.savez(
        cache_p,
        G_total_math=G_total_math,
        G_total_math_active=G_total_math_active,
        exit_scale=np.array(exit_scale, dtype=np.float32),
    )
    print(f"[MathGPull] Saved {cache_p.name} in {time.monotonic() - t0:.1f}s (exit_scale={exit_scale:.3f})", flush=True)
    return G_total_math, G_total_math_active


def rescore_from_loudness(e: Any, sc_loud_40: np.ndarray, G_40: np.ndarray) -> np.ndarray:
    """Exact 2-second re-scoring: `sqrt(act_sq * d^T G d)` using saved `score_loudness_40`."""
    from ..hyper_select import _compute_down_pullback_norms_mlx

    act_sq = np.asarray(sc_loud_40, dtype=np.float64) ** 2
    out = np.zeros_like(sc_loud_40, dtype=np.float32)
    net = e.model.model
    for li in range(N_LAYERS):
        dn = _compute_down_pullback_norms_mlx(net.layers[li].mlp.switch_mlp, G_40[li])
        out[li] = np.sqrt(np.maximum(act_sq[li] * dn, 0.0)).astype(np.float32)
    return out


def score_single_trace(e: Any, row: Dict[str, Any], tag: str) -> np.ndarray:
    """Capture 1-trace (512-token) pullback scores for a single donor row."""
    out_dir = SMORG_OUT / "scores" / tag
    if (out_dir / "score_pullback_40.npy").exists():
        print(f"[CacheHit] scores/{tag}", flush=True)
        return np.load(out_dir / "score_pullback_40.npy")
    seq = row["prompt_ids"] + row["gen_ids"]
    vm = np.zeros(len(seq), dtype=bool)
    p_len = len(row["prompt_ids"])
    n_use = max(1, min(512, len(row["gen_ids"])))
    vm[np.linspace(p_len, len(seq) - 1, n_use, dtype=int)] = True
    res = capture_multilaw_scores(
        e,
        [seq],
        [vm],
        out_dir,
        meta=dict(bank="math_distill_128", tag=tag, k=1, id=row["id"], prompt=row["prompt"]),
        save_layer_acts=False,
        batch_size=1,
    )
    return res["pullback"]


def main() -> None:
    from ..hardware_profile import apply_metal_profile, maybe_clear_cache
    from ..hyper_daemon import load_hyper_engine

    signal.alarm(295)
    t_all = time.monotonic()
    apply_metal_profile(verbose=True)
    e, parent, _ = load_hyper_engine(enable_mtp=True)

    # 1. Compute Math-specific G_pull (both stream-matched and active-expert-matched!)
    donor_math = _select_complete_traces(json.loads((SMORG_OUT / "donors/donor_math.json").read_text()), 16)
    G_math, G_math_act = compute_math_pullback_grams(e, donor_math)

    # 2. Re-score `math` (16 traces) and `math_distill_128_k1` (1 trace) with Math G_pull!
    sc_base = _load_base_vault_scores()
    sc_math_loud = np.load(SMORG_OUT / "scores/math/score_loudness_40.npy")
    sc_math_gpull = rescore_from_loudness(e, sc_math_loud, G_math)
    sc_math_act_gpull = rescore_from_loudness(e, sc_math_loud, G_math_act)
    np.save(SMORG_OUT / "scores/math/score_math_gpull_40.npy", sc_math_gpull)
    np.save(SMORG_OUT / "scores/math/score_math_active_gpull_40.npy", sc_math_act_gpull)

    sc_k1_loud = np.load(SMORG_OUT / "scores/math_distill_128_k1/score_loudness_40.npy")
    sc_k1_pb_philo = np.load(SMORG_OUT / "scores/math_distill_128_k1/score_pullback_40.npy")
    sc_k1_math_gpull = rescore_from_loudness(e, sc_k1_loud, G_math)
    np.save(SMORG_OUT / "scores/math_distill_128_k1/score_math_gpull_40.npy", sc_k1_math_gpull)

    # 3. Score 3 extra diverse single math traces (`k=1`, 512 tokens: combinatorics, linear algebra, calculus)
    d128_all = json.loads((SMORG_OUT / "donors/donor_math_distill_128.json").read_text())
    extra_k1 = []
    for tag, idx in [("math_k1_comb", 32), ("math_k1_linalg", 64), ("math_k1_calc", 96)]:
        row = d128_all[idx]
        sc_extra = score_single_trace(e, row, tag)
        extra_k1.append((tag, row["id"], row["prompt"], sc_extra))

    preset = ACCORDION_PRESETS["6b"]
    math_suite = get_specialist_eval_suite("math_24")

    arms: List[Tuple[str, np.ndarray, bool]] = [
        # Persist original math_6b_k1 for Hugging Face Cartridge Pack!
        ("math_6b_k1", combine_scores([(sc_base, 0.35), (sc_k1_pb_philo, 1.0)]), True),
        # Proper Math-matched G_pull Showdown (16-trace math)
        ("math_6b_math_gpull", combine_scores([(sc_base, 0.35), (sc_math_gpull, 1.0)]), True),
        ("math_6b_math_active_gpull", combine_scores([(sc_base, 0.35), (sc_math_act_gpull, 1.0)]), True),
        # 1-trace Math with Math-matched G_pull
        ("math_6b_k1_math_gpull", combine_scores([(sc_base, 0.35), (sc_k1_math_gpull, 1.0)]), False),
    ]
    for tag, _, _, sc_extra in extra_k1:
        arms.append((f"math_6b_{tag.replace('math_', '')}", combine_scores([(sc_base, 0.35), (sc_extra, 1.0)]), False))

    report: Dict[str, Any] = {"elapsed_s": 0.0, "extra_k1_prompts": {t: p for t, _, p, _ in extra_k1}, "arms": {}}
    for name, sc40, persist in arms:
        ev_p = SMORG_OUT / "evals" / f"{name}__math_24.json"
        ckpt_p = SMORG_OUT.parent / "ckpts/smorg_v1" / name / "meta.json"
        if ev_p.exists() and (not persist or ckpt_p.exists()):
            rows = json.loads(ev_p.read_text())
            gr = _strict_grade_math(rows)
            print(f"[Skip] {name}: strict={gr['strict_passed']}/24 ({gr['strict_pct']}%) raw={gr['raw_passed']}/24 loops={gr['loops']}", flush=True)
            report["arms"][name] = {k: gr[k] for k in ("strict_passed", "strict_pct", "raw_passed", "raw_pct", "closed_think", "loops", "total")}
            continue

        if time.monotonic() - t_all > 250:
            print(f"[SoftStop] Stopping before {name} to respect 295s timer (re-run to resume).", flush=True)
            break

        packed, budget = build_accordion_model(
            e,
            parent,
            name=name,
            scores_40=sc40,
            total_keep_ch=preset.total_keep_ch,
            out_dir=SMORG_OUT,
            layer_mode=preset.layer_mode,
            floor=preset.floor,
            fit_mode="base",
            down_refit_alpha=5.0,
            bits=preset.bits,
            group_size=preset.group_size,
            persist_ckpt=persist,
            install_inplace=True,
            base_fit_cache_root=SMORG_OUT.parent / "trace_study_v1" / "fit_cache",
        )
        outs = _generate_rows_mlx(e, math_suite, ev_p, batch=24, max_tokens=1024)
        gr = _strict_grade_math(outs)
        gr["build"] = budget
        _save_json(SMORG_OUT / "grades" / f"{name}__math_24.json", gr)
        report["arms"][name] = {k: gr[k] for k in ("strict_passed", "strict_pct", "raw_passed", "raw_pct", "closed_think", "loops", "total")}
        print(
            f"[RESULT {name}] STRICT={gr['strict_passed']}/24 ({gr['strict_pct']}%) | "
            f"RAW={gr['raw_passed']}/24 | closed={gr['closed_think']}/24 | loops={gr['loops']}/24 | build={budget['build_s']}s",
            flush=True,
        )
        restore_parent_mlps(e.model, parent)
        del packed
        gc.collect()
        maybe_clear_cache(force=True)

    report["elapsed_s"] = round(time.monotonic() - t_all, 1)
    _save_json(SMORG_OUT / "math_gpull_and_k1_audit.json", report)
    print("\n=== MATH G_PULL & MULTI-TRACE K=1 SUMMARY ===", flush=True)
    print(json.dumps(report["arms"], indent=2), flush=True)


if __name__ == "__main__":
    main()
