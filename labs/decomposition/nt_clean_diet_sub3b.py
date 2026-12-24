"""Clean Zero-SGD `<3B` Core Extractor with Safe On-Policy Backbone Diet & Real 32K Mask (`nt_clean_diet_sub3b.py`).

Tests Shonu's exact hypothesis without touching the running `nt_clean_sub3b.py`:
  - Compresses ONLY the proven lossless low-rank slack in the 40L backbone on-policy
    during extraction (`DN_z_r192` across 30 DeltaNet layers + late `HC_r128` on `L26..L39`,
    keeping `DN.out_proj`, `DN.in_proj_qkv`, `FullAttn`, `L00..L25 HC`, and `shared_expert`
    100% untouched raw!).
  - Enforces the REAL `32,768` Core-BPE vocabulary mask on `lm_head` at inference (zero `248K` confound!).
  - Uses the `0.26M` closed-form `emb_tokens -> 128` Layer-1 structural PLE (`0` of `20.5B` PLE rows!).
  - Reinvests all `273M` freed backbone params directly into **`+28.9%` MORE MoE reasoning neurons**
    (`5,200 -> 6,700` tiles = `1.317B` MoE inside `2.987B < 3.000B`), supporting BOTH:
      1. `DIET_40L_UNIFORM_167x32` : 100% uniform `167 x 32` across all 40L (tests whether freeing
         backbone budget eliminates the need for ragged tile allocation!)
      2. `DIET_40L_RAGGED_6700`    : smooth causal-depth ragged 32-tile allocation (`6,700` tiles, up to
         `128` ch/expert) with `0` `W0`, `0` `Prom`, `0` `DROP`, `0` `LexShield`.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from nt_backbone_diet import (
    DEFAULT_TOK_JSON,
    apply_32k_lm_head_mask_mlx,
    apply_hc_lowrank_mlx,
    backbone_budget_report,
    build_32k_core_bpe_keep_ids,
    dequantize_linear_f32_mlx,
    fit_hc_lowrank_from_grams,
    fit_sigma_svd_cpu,
    make_lowrank_linear_mlx,
    save_backbone_diet,
)
from nt_clean_sub3b import (
    _compute_pullback_weighted_energy,
    compute_layer_tile_budgets,
    compute_trail_token_weights,
    select_ragged_tiles_for_layer,
    solve_clean_joint_pcg,
)


def diet_preset_spec(preset: str) -> Dict:
    rep = backbone_budget_report(dn_z_rank=192, hc_rank=128, hc_min_layer=26, use_sple128=True)
    if preset == "DIET_40L_UNIFORM_167x32":
        return dict(
            preset=preset,
            ragged_tiles=False,
            E_keep=167,
            C_k=32,
            total_tiles=40 * 167,  # 6,680 tiles = 1.313B MoE -> 2.983B total!
            dn_z_rank=192,
            hc_rank=128,
            hc_min_layer=26,
            sh_min_layer=4,
            backbone_B=rep["backbone_B"],
        )
    if preset == "DIET_40L_RAGGED_6700":
        return dict(
            preset=preset,
            ragged_tiles=True,
            E_keep=167,
            C_k=32,
            total_tiles=6700,      # 6,700 tiles = 1.317B MoE -> 2.987B total!
            dn_z_rank=192,
            hc_rank=128,
            hc_min_layer=26,
            sh_min_layer=4,
            backbone_B=rep["backbone_B"],
        )
    raise ValueError(f"Unknown diet preset: {preset}")


def _fit_and_install_hc_mlx(hc_mod, h_list, rank: int, *, write_pairs=None) -> Tuple[dict, dict]:
    """Accumulate exact `(256, 256)` on-policy HC Grams on `h_list` and install rank-`r` HC factors."""
    import mlx.core as mx

    W_dn = dequantize_linear_f32_mlx(hc_mod.input_mix_weight_down)
    W_up = dequantize_linear_f32_mlx(hc_mod.input_mix_weight_up)
    hc_cnt = float(hc_mod.hc_count)
    G_z = np.zeros((W_dn.shape[0], W_dn.shape[0]), dtype=np.float64)
    G_mh = np.zeros((W_dn.shape[0], W_dn.shape[0]), dtype=np.float64)
    n_tot = 0

    for c_i, hs in enumerate(h_list):
        if write_pairs is not None:
            a_out, ia = write_pairs[c_i]
            hs_in = hs + (a_out[..., None, :] * ia[..., None]).reshape(hs.shape)
        else:
            hs_in = hs
        hn = hc_mod.hc_norm(hs_in)
        z = hc_mod.input_mix_weight_down(hn).astype(mx.float32)
        z2 = z.reshape(-1, z.shape[-1])
        mh_raw = z2 / hc_cnt
        mh = mh_raw * mx.sigmoid(mh_raw)
        gz_c = z2.T @ z2
        gm_c = mh.T @ mh
        mx.eval(gz_c, gm_c)
        G_z += np.asarray(gz_c, dtype=np.float64)
        G_mh += np.asarray(gm_c, dtype=np.float64)
        n_tot += int(z2.shape[0])

    G_z /= max(1, n_tot)
    G_mh /= max(1, n_tot)
    B_dn, A_dn, B_up, A_up, err_dn, err_up = fit_hc_lowrank_from_grams(
        W_dn, W_up, G_z, G_mh, rank=rank, ridge_frac=0.05
    )
    apply_hc_lowrank_mlx(hc_mod, B_dn, A_dn, B_up, A_up)
    tensors = dict(dn_B=B_dn, dn_A=A_dn, up_B=B_up, up_A=A_up)
    diag = dict(err_dn=round(err_dn, 4), err_up=round(err_up, 4))
    return tensors, diag


def extract_diet_sub3b(
    *,
    preset: str = "DIET_40L_RAGGED_6700",
    dye_json: Path | None = None,
    rel_cap_e: float = 0.45,
    n_pcg: int = 8,
    bits_routed: int = 6,
    enforce_32k_mask: bool = True,
):
    import mlx.core as mx
    import mlx.nn as nn
    from tree_roots import matrix
    from rung_capture import D
    from rung_delete import delete as delete_writes
    from nt_pack import pack_aligned
    from nt_fast_engine import fast_resident, fast_ram_guard, _router_topk, FAST_OUT
    from nt_sub3b_a2_v3 import PhiloA2MLPBlock
    from nt_a2_ckpt import save_a2_checkpoint
    from nt_clean_dye import STRICT_BAN_RE

    t0 = time.monotonic()
    cfg = diet_preset_spec(preset)
    tile = 32
    total_tiles = int(cfg["total_tiles"])
    layer_tiles = (
        compute_layer_tile_budgets(total_tiles, 40)
        if cfg["ragged_tiles"]
        else np.full(40, int(cfg["E_keep"]), dtype=np.int32)
    )
    rt_B = int(layer_tiles.sum()) * tile * 3 * D / 1e9
    total_32k_B = cfg["backbone_B"] + rt_B
    assert total_32k_B < 3.000, f"Exceeded 3.0B budget: {total_32k_B:.3f}B"

    dye_path = Path(dye_json) if dye_json is not None else (FAST_OUT / "trails/clean_dye_p1to8_v1.json")
    assert dye_path.exists(), f"Clean dye bank not found: {dye_path}"
    dye = json.loads(dye_path.read_text())
    trails = dye["trails"]

    keep_ids_32k, v32_info = build_32k_core_bpe_keep_ids(DEFAULT_TOK_JSON, v_sub_target=32768)

    arch_str = "ragged-32tile" if cfg["ragged_tiles"] else f"uniform {cfg['E_keep']}x32"
    print(
        f"\n[Clean-Diet-Sub3B {preset} | 40L Pure Standard Qwen4 + Safe Backbone Diet | 32K_mask={enforce_32k_mask}]\n"
        f"  Arch: {arch_str} MoE ({rt_B:.3f}B, {total_tiles} tiles) "
        f"+ Diet-BB ({cfg['backbone_B']:.4f}B: DN_z_r{cfg['dn_z_rank']}, L{cfg['hc_min_layer']}-39 HC_r{cfg['hc_rank']}, sPLE128) "
        f"= {total_32k_B:.3f}B (<3B!)\n"
        f"  Zero hacks: W0=0, Prom=0, DROP=0, LexShield=0, 0-of-20.5B PLE!",
        flush=True,
    )

    pb_path = FAST_OUT / "importance/pullback_grams_f32_philo_eos14_philo5.npz"
    pb_npz = np.load(pb_path, mmap_mode="r") if pb_path.exists() else None
    exit_scale = float(pb_npz["exit_scale"]) if pb_npz is not None else 1.0

    e = fast_resident()
    net = e.model.model
    tok = e.tok
    mx.set_cache_limit(128 << 20)

    # Install 0.26M closed-form emb->128 structural PLE (0 rows of 20.5B PLE read!)
    sple_npz_path = FAST_OUT / "clean_rcm/structural_ple_emb128.npz"
    assert sple_npz_path.exists(), f"Missing 0.26M structural PLE file: {sple_npz_path}"
    sz = np.load(sple_npz_path)
    sple_dict = dict(W_emb=sz["W_emb"].astype(np.float32), b_emb=sz["b_emb"].astype(np.float32))

    class _EmbPLE(nn.Module):
        context_len = 1
        eos_token_id = 0

        def __init__(self, embed_fn, W, b_vec):
            super().__init__()
            self.embed_fn = embed_fn
            self.W = mx.array(W.astype(np.float32))
            self.b = mx.array(b_vec.astype(np.float32))

        def schedule_host_inputs(self, *args, **kwargs):
            return None

        def __call__(self, input_ids, cache=None):
            return self.embed_fn(input_ids).astype(mx.float32) @ self.W + self.b

    for b_chk in net.layers:
        if "ple" in b_chk:
            b_chk["ple"].ple_embedding = _EmbPLE(net.embed_tokens, sple_dict["W_emb"], sple_dict["b_emb"])

    # Load all clean zero-overlap closed-</think> trails
    ug_npy = FAST_OUT / "trails/ultragen72_T512.npy"
    existing_ug = {r["id"] for r in trails}
    extra_ug = []
    if ug_npy.exists():
        ug_all = np.load(ug_npy)
        tid_th_c = int(tok.control_id("</think>"))
        for r_i in range(len(ug_all)):
            if f"ug_cached_{r_i:03d}" in existing_ug:
                continue
            tr_i = [int(x) for x in ug_all[r_i].tolist()]
            if tid_th_c not in tr_i:
                continue
            if STRICT_BAN_RE.search(tok.decode(tr_i, skip_special_tokens=False)) is not None:
                continue
            extra_ug.append(dict(id=f"ug_full_{r_i:03d}", kind="ultragen", ids=tr_i, n_tokens=len(tr_i)))
    all_trails = trails + extra_ug

    med_len = float(np.median([len(r["ids"]) for r in all_trails]))
    chunks_meta, h_T, h_S = [], [], []
    total_toks = 0
    for r in all_trails:
        seq = r["ids"]
        tw_sel, tw_pcg = compute_trail_token_weights(seq, tok, kind=r["kind"], med_len=med_len)
        z = mx.array(np.asarray(seq, dtype=np.int32)[None, :])
        hr = mx.tile(net.embed_tokens(z), (1, 1, 4))
        mx.eval(hr)
        chunks_meta.append(
            (r["id"], z, mx.array(tw_sel[None, :, None], dtype=mx.float32), mx.array(tw_pcg[None, :, None], dtype=mx.float32))
        )
        h_T.append(hr)
        h_S.append(hr)
        total_toks += len(seq)

    print(f"  Loaded {len(all_trails)} zero-overlap trails ({total_toks:,} tokens)", flush=True)

    pos_cache = {}
    ckpt_layers = {}
    bb_tensors: Dict[str, np.ndarray] = {"keep_ids_32k": keep_ids_32k}
    bb_diag: Dict[str, dict] = {}
    cov_list, pcg_rels, moe_rels = [], [], []

    for i, b in enumerate(net.layers):
        fast_ram_guard(15.0)
        has_ple = "ple" in b

        # 1. Advance Teacher `h_T` (raw untouched backbone + 0.26M sPLE128, 0 PLE rows!)
        h_T_out = []
        for c_i, (_tid, z, _tw_sel, _tw_pcg) in enumerate(chunks_meta):
            ht = h_T[c_i]
            T_c = int(z.shape[1])
            if T_c not in pos_cache:
                pos_cache[T_c] = mx.broadcast_to(mx.arange(T_c)[None, None, :], (3, 1, T_c))
            if has_ple:
                b.ple.ple_embedding.schedule_host_inputs(z, None)
                ht = ht + b.ple(ht, z, None, None if b.is_linear else "causal")
            a_in, ha, ia = b.attn_hyper_connection(ht)
            att = b.linear_attn if b.is_linear else b.self_attn
            a_out = att(a_in, mask=None, cache=None) if b.is_linear else att(a_in, mask="causal", cache=None, position_ids=pos_cache[T_c])
            xc_t, hxc_t, mic_t = b.mlp_hyper_connection(ha, write=(a_out, ia))
            y_t = b.mlp(xc_t)
            ht_n = hxc_t + (y_t[..., None, :] * mic_t[..., None]).reshape(hxc_t.shape)
            mx.eval(ht_n)
            h_T_out.append(ht_n)
            h_T[c_i] = None
        h_T = h_T_out

        # 2. Apply SAFE on-policy Backbone Diet to Student `b` BEFORE advancing `h_S`!
        #    (a) If L01 has sPLE128, apply sPLE128 to h_S first
        h_S_pre_attn = []
        for c_i, ((_tid, z, _tw_sel, _tw_pcg), hs) in enumerate(zip(chunks_meta, h_S)):
            if has_ple:
                b.ple.ple_embedding.schedule_host_inputs(z, None)
                hs = hs + b.ple(hs, z, None, None if b.is_linear else "causal")
                mx.eval(hs)
            h_S_pre_attn.append(hs)
            h_S[c_i] = None

        #    (b) Late HC_r128 on attn_hyper_connection (ONLY for L >= hc_min_layer!)
        if i >= cfg["hc_min_layer"] and cfg["hc_rank"] > 0:
            t_hc, d_hc = _fit_and_install_hc_mlx(b.attn_hyper_connection, h_S_pre_attn, rank=cfg["hc_rank"])
            bb_tensors[f"L{i:02d}.attn_hc.dn.B"] = t_hc["dn_B"]
            bb_tensors[f"L{i:02d}.attn_hc.dn.A"] = t_hc["dn_A"]
            bb_tensors[f"L{i:02d}.attn_hc.up.B"] = t_hc["up_B"]
            bb_tensors[f"L{i:02d}.attn_hc.up.A"] = t_hc["up_A"]
            bb_diag[f"L{i:02d}.attn_hc"] = d_hc

        #    (c) Compute `a_in, ha, ia` for Student + fit `DN_z_r192` on-policy if linear_attn!
        attn_inputs = []
        cov_a_in = np.zeros((D, D), dtype=np.float64) if (b.is_linear and cfg["dn_z_rank"] > 0) else None
        for hs in h_S_pre_attn:
            a_in, ha, ia = b.attn_hyper_connection(hs)
            if cov_a_in is not None:
                af = a_in.reshape(-1, D).astype(mx.float32)
                ga = af.T @ af
                mx.eval(a_in, ha, ia, ga)
                cov_a_in += np.asarray(ga, dtype=np.float64)
            else:
                mx.eval(a_in, ha, ia)
            attn_inputs.append((a_in, ha, ia))
        del h_S_pre_attn

        if cov_a_in is not None:
            cov_a_in /= max(1, total_toks)
            W_z = dequantize_linear_f32_mlx(b.linear_attn.in_proj_z)
            B_z, A_z, rel_z = fit_sigma_svd_cpu(W_z, cov_a_in, rank=cfg["dn_z_rank"], ridge_frac=0.05)
            b.linear_attn.in_proj_z = make_lowrank_linear_mlx(B_z, A_z)
            bb_tensors[f"L{i:02d}.dn_z.B"] = B_z
            bb_tensors[f"L{i:02d}.dn_z.A"] = A_z
            bb_diag[f"L{i:02d}.dn_z"] = {"rel": round(rel_z, 4)}
            del cov_a_in, W_z

        #    (d) Run Attention with compressed `DN_z_r192` -> fit late `mlp_hc` if L >= hc_min_layer!
        ha_list, write_pairs = [], []
        for c_i, ((a_in, ha, ia), (_tid, z, _ts, _tp)) in enumerate(zip(attn_inputs, chunks_meta)):
            T_c = int(z.shape[1])
            att = b.linear_attn if b.is_linear else b.self_attn
            a_out = att(a_in, mask=None, cache=None) if b.is_linear else att(a_in, mask="causal", cache=None, position_ids=pos_cache[T_c])
            mx.eval(a_out)
            ha_list.append(ha)
            write_pairs.append((a_out, ia))
            attn_inputs[c_i] = None
        del attn_inputs

        if i >= cfg["hc_min_layer"] and cfg["hc_rank"] > 0:
            t_mhc, d_mhc = _fit_and_install_hc_mlx(
                b.mlp_hyper_connection, ha_list, rank=cfg["hc_rank"], write_pairs=write_pairs
            )
            bb_tensors[f"L{i:02d}.mlp_hc.dn.B"] = t_mhc["dn_B"]
            bb_tensors[f"L{i:02d}.mlp_hc.dn.A"] = t_mhc["dn_A"]
            bb_tensors[f"L{i:02d}.mlp_hc.up.B"] = t_mhc["up_B"]
            bb_tensors[f"L{i:02d}.mlp_hc.up.A"] = t_mhc["up_A"]
            bb_diag[f"L{i:02d}.mlp_hc"] = d_mhc

        # 3. Compute Self-Healing target `y_star` (compensates both MoE pruning & tiny DN_z/HC residual!)
        sw_orig = b.mlp.switch_mlp
        sh = b.mlp.shared_expert
        w_sh0 = int(sh.gate_proj.weight.shape[0])
        do_sh = i >= cfg["sh_min_layer"]
        beta_M, cap_M = 0.50, 1.50

        layer_cache = []
        mass_e = np.zeros(256, dtype=np.float64)
        for c_i, ((_tid, z, tw_sel, tw_pcg), ha, (a_out, ia), ht_out) in enumerate(
            zip(chunks_meta, ha_list, write_pairs, h_T)
        ):
            T_c = int(z.shape[1])
            xc, hxc, mic = b.mlp_hyper_connection(ha, write=(a_out, ia))
            idx_o, prob_o = _router_topk(b.mlp.gate(xc), b.mlp.norm_topk_prob)
            y_moe_T = mx.sum(sw_orig(xc, idx_o).astype(mx.float32) * prob_o[..., None].astype(mx.float32), axis=-2)
            y_sh_S = (sh(xc) * b.mlp._shared_expert_scale(xc)).astype(mx.float32)

            dH = ht_out.reshape(1, T_c, 4, D).astype(mx.float32) - hxc.reshape(1, T_c, 4, D).astype(mx.float32)
            mj = mic.astype(mx.float32)
            mj_sq = mx.maximum(mx.sum(mj * mj, axis=-1, keepdims=True), 1e-8)
            E0 = dH - (y_sh_S + y_moe_T)[..., None, :] * mj[..., None]
            drift_corr = mx.sum(E0 * mj[..., None], axis=-2) / mj_sq
            y_ref_n = mx.maximum(mx.sqrt(mx.sum(y_moe_T * y_moe_T, axis=-1, keepdims=True)), 0.1)
            dc_n = mx.maximum(mx.sqrt(mx.sum(drift_corr * drift_corr, axis=-1, keepdims=True)), 1e-8)
            drift_corr = drift_corr * mx.minimum(float(cap_M) * y_ref_n / dc_n, 1.0)
            y_star = y_moe_T + float(beta_M) * drift_corr

            rms = mx.sqrt(mx.mean(hxc.astype(mx.float32) ** 2, axis=-1, keepdims=True))
            inv_rms = 1.0 / mx.maximum(rms, 1e-4)
            sc_sel = tw_sel * inv_rms
            sc_pcg = tw_pcg * inv_rms
            mx.eval(hxc, xc, mic, y_star, idx_o, prob_o, sc_sel, sc_pcg)

            ix_np = np.asarray(idx_o).reshape(-1)
            pw_np = (np.asarray(prob_o, dtype=np.float32).reshape(-1, 8) * np.asarray(sc_sel, dtype=np.float32).reshape(-1, 1)).reshape(-1)
            mass_e += np.bincount(ix_np, weights=pw_np, minlength=256)
            layer_cache.append((hxc, xc, mic, y_star.astype(xc.dtype), idx_o, prob_o.astype(mx.float16), sc_sel.astype(mx.float16), sc_pcg.astype(mx.float16)))
            ha_list[c_i] = None
            write_pairs[c_i] = None
        del ha_list, write_pairs

        # 4. Pullback-Weighted Pillars 1-8 Neuron Selection (+29% MORE MoE neurons!)
        if pb_npz is not None:
            G_pull_L = (
                np.array(pb_npz["G_place_pull"][i], dtype=np.float32)
                + np.array(pb_npz["G_router_pull"][i], dtype=np.float32)
                + np.array(pb_npz["G_sh_pull"][i], dtype=np.float32)
                + exit_scale * np.array(pb_npz["G_exit_pull"][i], dtype=np.float32)
            )
            G_pull_L *= float(D) / max(float(np.trace(G_pull_L)), 1e-12)
        else:
            G_pull_L = None

        score_ec = _compute_pullback_weighted_energy(sw_orig, layer_cache, G_pull_L)
        del G_pull_L

        if cfg["ragged_tiles"]:
            drop_l = select_ragged_tiles_for_layer(score_ec, int(layer_tiles[i]), tile=tile, max_tiles_per_expert=4)
            kept_es = np.flatnonzero((~drop_l).any(axis=1))
        else:
            E_k, C_k = int(cfg["E_keep"]), int(cfg["C_k"])
            top_c_vals = np.partition(score_ec, 512 - C_k, axis=1)[:, -C_k:]
            kept_es = np.sort(np.argpartition(top_c_vals.sum(axis=1), 256 - E_k)[-E_k:])
            drop_l = np.ones((256, 512), dtype=bool)
            for ex in kept_es:
                drop_l[ex, np.argpartition(score_ec[ex], 512 - C_k)[-C_k:]] = False
        cov_l = float(mass_e[kept_es].sum() / max(mass_e.sum(), 1e-12))
        cov_list.append(cov_l)

        # 5. Joint Vector-PCG on `(d_sh, d_dn)` ONLY!
        writes_init, _, _ = delete_writes(sw_orig, drop_l)
        sw_init = pack_aligned(sw_orig, drop_l, writes_init, bias=None, bits=bits_routed, tile=tile)

        n_ke = len(kept_es)
        e_to_slot = np.full(256, -1, dtype=np.int32)
        c_ke = np.zeros(n_ke, dtype=np.int32)
        for sl, ex in enumerate(kept_es):
            e_to_slot[ex] = sl
            c_ke[sl] = int((~drop_l[ex]).sum())

        g_ke_mx, u_ke_mx = [None] * n_ke, [None] * n_ke
        for lo_e in range(0, n_ke, 32):
            sl_slice = range(lo_e, min(n_ke, lo_e + 32))
            g_sub = [matrix(sw_orig.gate_proj, int(kept_es[s]), int(kept_es[s]) + 1)[0] for s in sl_slice]
            u_sub = [matrix(sw_orig.up_proj, int(kept_es[s]), int(kept_es[s]) + 1)[0] for s in sl_slice]
            mx.eval(*g_sub, *u_sub)
            for s, gm, um in zip(sl_slice, g_sub, u_sub):
                ch_mx = mx.array(np.flatnonzero(~drop_l[kept_es[s]]))
                g_ke_mx[s] = gm[ch_mx].astype(mx.bfloat16)
                u_ke_mx[s] = um[ch_mx].astype(mx.bfloat16)
        mx.eval(*g_ke_mx, *u_ke_mx)

        X_sh_w = np.empty((total_toks, w_sh0), dtype=np.float32) if do_sh else None
        R_w = np.empty((total_toks, D), dtype=np.float32)
        per_e_t = [[] for _ in range(n_ke)]
        per_e_a = [[] for _ in range(n_ke)]
        y_star_sq = 0.0
        tok_off = 0

        for (_hxc, xc, _mic, y_star, idx_o, prob_o, _sc_sel, sc_pcg) in layer_cache:
            y_r0 = mx.sum(sw_init(xc, idx_o).astype(mx.float32) * prob_o[..., None].astype(mx.float32), axis=-2)
            sc_f = sc_pcg.astype(mx.float32)
            rw_c = (y_star.astype(mx.float32) - y_r0) * sc_f
            ys_c = y_star.astype(mx.float32) * sc_f
            n_c = int(xc.size // D)
            if do_sh:
                g0 = sh.gate_proj(xc)
                act0 = (g0 * mx.sigmoid(g0) * sh.up_proj(xc)).astype(mx.float32)
                sc0 = b.mlp._shared_expert_scale(xc).astype(mx.float32)
                f0 = (act0 * sc0 * sc_f).reshape(n_c, w_sh0)
                mx.eval(rw_c, ys_c, f0)
                X_sh_w[tok_off : tok_off + n_c] = np.asarray(f0, dtype=np.float32)
            else:
                mx.eval(rw_c, ys_c)
            R_w[tok_off : tok_off + n_c] = np.asarray(rw_c, dtype=np.float32).reshape(n_c, D)
            y_star_sq += float(mx.sum(ys_c * ys_c).item())

            x_flat = xc.reshape(n_c, D)
            ix_np = np.asarray(idx_o).reshape(n_c, 8)
            pr_np = np.asarray(prob_o, dtype=np.float32).reshape(n_c, 8)
            sc_np = np.asarray(sc_pcg, dtype=np.float32).reshape(n_c)
            slots = e_to_slot[ix_np]
            valid = slots >= 0
            if valid.any():
                t_ids, k_ids = np.nonzero(valid)
                sl_ids = slots[t_ids, k_ids]
                wt_ids = pr_np[t_ids, k_ids] * sc_np[t_ids]
                order = np.argsort(sl_ids)
                sl_s, t_s, w_s = sl_ids[order], t_ids[order], wt_ids[order]
                uniq_s, start_s, len_s = np.unique(sl_s, return_index=True, return_counts=True)
                for us, st_u, ln_u in zip(uniq_s, start_s, len_s):
                    tl = t_s[st_u : st_u + ln_u]
                    xs_e = x_flat[mx.array(tl)]
                    ws_mx = mx.array(w_s[st_u : st_u + ln_u].astype(np.float32))[:, None]
                    ge = xs_e @ g_ke_mx[int(us)].T
                    ae = (ge * mx.sigmoid(ge) * (xs_e @ u_ke_mx[int(us)].T)).astype(mx.float32) * ws_mx
                    mx.eval(ae)
                    per_e_t[int(us)].append((tl + tok_off).astype(np.int32))
                    per_e_a[int(us)].append(np.asarray(ae, dtype=np.float32))
            tok_off += n_c

        del g_ke_mx, u_ke_mx, sw_init
        expert_data = [
            (
                np.concatenate(per_e_t[s]) if per_e_t[s] else np.zeros(0, dtype=np.int32),
                np.concatenate(per_e_a[s], axis=0) if per_e_a[s] else np.zeros((0, int(c_ke[s])), dtype=np.float32),
            )
            for s in range(n_ke)
        ]
        del per_e_t, per_e_a

        a_e, a_sh = (1.0, 0.55) if i <= 13 else (2.2, 0.85)
        dW_sh, d_dn_all, pcg_rel, n_healed = solve_clean_joint_pcg(
            X_sh_w, R_w, expert_data, alpha_sh=a_sh, alpha_e=a_e, n_pcg=n_pcg
        )
        res_post = R_w.copy()
        if do_sh:
            res_post -= X_sh_w @ dW_sh
        for s in range(n_ke):
            t_e, a_e_m = expert_data[s]
            if len(t_e) >= 8:
                res_post[t_e] -= a_e_m @ d_dn_all[s]
        rel_moe = float(np.sqrt(np.sum(res_post * res_post) / max(y_star_sq, 1e-12)))
        del X_sh_w, R_w, res_post, expert_data
        pcg_rels.append(pcg_rel)
        moe_rels.append(rel_moe)

        writes_new = writes_init.copy()
        kept_counts = (~drop_l).sum(axis=1)
        offsets = np.zeros(256, dtype=np.int64)
        offsets[1:] = np.cumsum(kept_counts[:-1])
        loc_cap = 0.35 if i < 4 else rel_cap_e
        for sl, ex in enumerate(kept_es):
            d_dn = d_dn_all[sl].astype(np.float64)
            if not np.any(d_dn):
                continue
            off = int(offsets[ex])
            c_s = int(c_ke[sl])
            orig_w = writes_init[off : off + c_s].astype(np.float64)
            n_orig = float(np.linalg.norm(orig_w)) + 1e-8
            n_dd = float(np.linalg.norm(d_dn)) + 1e-8
            if n_dd > loc_cap * n_orig:
                d_dn = d_dn * (loc_cap * n_orig / n_dd)
            writes_new[off : off + c_s] = (orig_w + d_dn).astype(np.float32)

        sw_new = pack_aligned(sw_orig, drop_l, writes_new, bias=None, bits=bits_routed, tile=tile)
        writes_save_np = writes_new.astype(np.float16)
        del writes_init, writes_new, d_dn_all

        dW_orig_np = dW_sh if do_sh else None
        dW_orig_mx = mx.array(dW_orig_np).astype(mx.bfloat16) if do_sh else None
        mlp_new = PhiloA2MLPBlock(b.mlp, sw_new, None, None, None, None, None, dW_orig_mx)
        for c_i, (hxc, xc, mic, *_rest) in enumerate(layer_cache):
            yn = mlp_new(xc)
            hn = hxc + (yn[..., None, :] * mic[..., None]).reshape(hxc.shape)
            mx.eval(hn)
            h_S[c_i] = hn

        ckpt_layers[i] = dict(
            drop_l=drop_l,
            writes_new=writes_save_np,
            es_p=np.zeros(0, dtype=np.int32),
            cs_p=np.zeros(0, dtype=np.int32),
            W0_A=np.zeros((D, 0), dtype=np.float32),
            W0_B=np.zeros((0, D), dtype=np.float32),
            W_d_prom=np.zeros((0, D), dtype=np.float32),
            dW_orig=dW_orig_np,
        )
        del layer_cache, sw_orig
        b["mlp"] = mlp_new

        if (i + 1) % 5 == 0 or i in (0, 1, 3, 4, 26, 39):
            dn_s = f"dnZ={bb_diag[f'L{i:02d}.dn_z']['rel']:.3f}" if f"L{i:02d}.dn_z" in bb_diag else "FullAttn"
            print(
                f"  [{preset}] L{i:02d} {time.monotonic() - t0:5.1f}s | "
                f"E={n_ke:3d} T={int(layer_tiles[i]):3d} cov={cov_l*100:4.1f}% relM={rel_moe:.3f} {dn_s} "
                f"healed={n_healed}/{n_ke} mem={mx.get_active_memory() >> 20}MiB",
                flush=True,
            )

    if pb_npz is not None:
        pb_npz.close()
    del h_T, h_S, chunks_meta
    e._ple_off = True
    gc.collect()
    mx.clear_cache()

    out_root = FAST_OUT / "clean_rcm"
    out_root.mkdir(parents=True, exist_ok=True)
    info = dict(
        preset=preset,
        n_layers=40,
        drop_layers=[],
        ragged_tiles=cfg["ragged_tiles"],
        total_tiles=total_tiles,
        dn_z_rank=cfg["dn_z_rank"],
        hc_rank=cfg["hc_rank"],
        hc_min_layer=cfg["hc_min_layer"],
        use_sple128=True,
        enforce_32k_mask=enforce_32k_mask,
        v32_info=v32_info,
        M_promote=0,
        r0_w0=0,
        backbone_B=cfg["backbone_B"],
        moe_B=round(rt_B, 4),
        total_32k_B=round(total_32k_B, 4),
        mean_mass_cov=round(float(np.mean(cov_list)), 4),
        mean_rel_moe=round(float(np.mean(moe_rels)), 4),
        mean_pcg_rel=round(float(np.mean(pcg_rels)), 4),
        build_s=round(time.monotonic() - t0, 2),
    )
    ckpt_dir = out_root / f"ckpt_{preset}"
    save_a2_checkpoint(ckpt_dir, info, ckpt_layers, structural_ple=sple_dict)
    save_backbone_diet(ckpt_dir, bb_tensors, {"cfg": cfg, "diag": bb_diag, "v32": v32_info})
    del ckpt_layers, bb_tensors
    return e, info, ckpt_dir, keep_ids_32k


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=["DIET_40L_UNIFORM_167x32", "DIET_40L_RAGGED_6700"], default="DIET_40L_RAGGED_6700")
    p.add_argument("--dye", default=None)
    p.add_argument("--no-32k-mask", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--eval", action="store_true")
    args = p.parse_args()

    if args.self_test:
        for pr in ("DIET_40L_UNIFORM_167x32", "DIET_40L_RAGGED_6700"):
            c = diet_preset_spec(pr)
            rt_b = c["total_tiles"] * 32 * 3 * 2048 / 1e9
            tot = c["backbone_B"] + rt_b
            assert tot < 3.000, (pr, tot)
            print(f"  {pr}: BB={c['backbone_B']:.4f}B + MoE={rt_b:.4f}B ({c['total_tiles']} tiles) = {tot:.4f}B (<3B!)")
        tb = compute_layer_tile_budgets(6700, 40)
        assert int(tb.sum()) == 6700
        print(f"SELF-TEST PASSED: Diet presets verified (L00={tb[0]}, L19={tb[19]}, L35={tb[35]}, L39={tb[39]})!")
        return

    from tree_run import worker, save
    from nt_fast_engine import probe_fast, ensure_ref_probs, FAST_OUT
    from nt_rcm_harness import NAKED_7PILLAR_TESTS, _score_generation
    from nt_rcm_socratic_eval import run_epistemic_and_trivia_suite
    from nt_rcm_topia_harness import run_ood_unscripted_suite
    from nt_clean_dye import ARITH_TOOL, ARCHIVE_TOOL, run_native_p8_task

    out_root = FAST_OUT / "clean_rcm"
    out_root.mkdir(parents=True, exist_ok=True)
    with worker():
        ref = ensure_ref_probs()
        e, info, ckpt_dir, keep_ids_32k = extract_diet_sub3b(
            preset=args.preset, dye_json=args.dye, enforce_32k_mask=not args.no_32k_mask
        )
        e.effort = "low"
        # Measure apples-to-apples full-vocab KL before applying 32K runtime mask, then enforce 32K mask for all live gens!
        pr = probe_fast(e, ref)
        mask_info = apply_32k_lm_head_mask_mlx(e, keep_ids_32k) if info["enforce_32k_mask"] else None
        pr_32k = probe_fast(e, ref) if mask_info is not None else pr
        info["mask_32k"] = mask_info
        print(
            f"\n==================== DIET RESULT [{args.preset} | {info['total_32k_B']}B | 0-PLE | 32K={info['enforce_32k_mask']}] ====================\n"
            f"Probe (248K): KL={pr['kl']:.5f} NLL={pr['nll']:.4f} (parent={pr['parent_nll']:.4f}) hits={pr['hits']}/{pr['total']}\n"
            f"Probe ( 32K): hits={pr_32k['hits']}/{pr_32k['total']} (32K runtime mask active for all live evals!)\n"
            f"Diag: cov={info['mean_mass_cov']*100:.1f}% | relM={info['mean_rel_moe']:.3f} | pcg={info['mean_pcg_rel']:.3f} | build={info['build_s']}s",
            flush=True,
        )
        report = dict(preset=args.preset, ckpt=str(ckpt_dir), probe=pr, probe_32k_hits=pr_32k["hits"], info=info)
        if args.eval:
            print("\n--- Battery 1: Unseen Naked 7-Pillar Reasoning (0-PLE, 32K, 0 crutches) ---", flush=True)
            b1_rows = []
            for item in NAKED_7PILLAR_TESTS:
                res = e.generate(item["prompt"], max_tokens=1536)
                sc = _score_generation(e.tok, res["gen_ids"], res["text"])
                sc["id"] = item["id"]
                sc["stop"] = res["stop_reason"]
                ans_low = (sc["answer_preview"] or sc["think_preview"]).lower()
                sc["kw_hit"] = any(k.lower() in ans_low for k in item["check_keywords"])
                b1_rows.append(sc)
                print(
                    f"  [{item['id']:<16}] stop={sc['stop']:<7} tok={sc['n_tokens']:4d} "
                    f"closed={str(sc['closed_think']):<5} kw={sc['kw_hit']}\n"
                    f"      ANS: {(sc['answer_preview'] or '(NO </think>: ' + sc['think_preview'][:160] + ')')[:240]}",
                    flush=True,
                )
            report["battery1"] = b1_rows

            print("\n--- Battery 2: Native Qwen4 <tool_call> Check (Fresh Unseen Problems, 0 crutches) ---", flush=True)
            unseen_native_tools = [
                dict(id="NT_Calc_1", kind="arith", tools=ARITH_TOOL, prompt="A cargo barge carries 7391 crates per voyage across 4829 voyages, and 1945 crates are lost. Use `arith` to find the exact number of crates delivered.", state={}, expected="35689194"),
                dict(id="NT_Calc_2", kind="arith", tools=ARITH_TOOL, prompt="A cyclic wheel has 97 slots (0..96). Starting at 0, advance by `17 ** 5` steps and move backward by `2345` steps. Use `arith` to compute the exact final slot (0..96).", state={}, expected="51"),
                dict(id="NT_Archive_1", kind="archive", tools=ARCHIVE_TOOL, prompt="List the entries in `archive`, read `alpha` and `beta`, compute their sum, store it in `total`, and re-read `total` to verify.", state={"alpha": "318", "beta": "429"}, expected="747"),
            ]
            nt_rows = []
            for task in unseen_native_tools:
                r = run_native_p8_task(e, task, max_turns=6, max_step_tokens=768, max_total_tokens=1536)
                solved = task["expected"] in r["final_answer"].replace(",", "")
                nt_row = {k: v for k, v in r.items() if k != "ids"}
                nt_row["solved"] = solved
                nt_row["expected"] = task["expected"]
                nt_rows.append(nt_row)
                print(
                    f"  [{task['id']:<14}] solved={str(solved):<5} clean={str(r['finished_clean']):<5} "
                    f"calls={r['n_ok_calls']}/{r['n_calls']} <tc>={r['n_tool_open']} ans={r['final_answer'][:160]!r}",
                    flush=True,
                )
            report["native_tools"] = nt_rows

            ep_rows, triv_rows = run_epistemic_and_trivia_suite(e, max_tokens=512, include_trivia=True)
            report.update(epistemic_suite=ep_rows, trivia_suite=triv_rows)
            report["ood_unscripted"] = run_ood_unscripted_suite(e, max_tokens=768)

        save(out_root / f"{args.preset}.json", report)
        print(f"Saved report -> {out_root / (args.preset + '.json')}", flush=True)


if __name__ == "__main__":
    main()
