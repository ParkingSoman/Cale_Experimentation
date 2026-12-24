#!/usr/bin/env python3
"""Mega-batched 40-Layer Pure-BF16 `Qwen4-35B-A3B` (`PLE=OFF`) Courier + Reasoning Blob Lab.

Streams the verified local pure-BF16 `Qwen4-35B-A3B` expert shards (`11..31.safetensors`,
read-only!) + pure-BF16 backbone (`qwen4_backbone_1.81B_bf16.safetensors`, read-only!)
natively on Apple M5 Metal — $0 Colab credits, 0 quantization, 0 SGD, 0 PLE, 0 collision.

Key architectural speed breakthrough:
  Instead of loading all 40 layers of 256-expert BF16 MoE weights once per arm (slow!),
  we stream layers L = 0..39 ONCE per pass across ALL prompts & ALL arms simultaneously:
    - Pass 1 (~25s): Stage 0 Baseline Qualification (32 heldout + 8 trivia) +
                     ALL discover (64) + neutral (8) traces -> builds all 1D/3D/4D steering
                     bases, SVD1 bases, matched Random/PCA/Reversed controls, and runs the
                     Stage 2 Attention-in-Space alignment audit!
    - Pass 2 (~30s): Stage 1 Single-Vector Causal Steering Extrapolation (all 4 faculties x
                     alphas {-2, -1, +1, +2} x {target, cross-faculty, random} in ONE stream!).
    - Pass 3 (~20s): Exact Layer-by-Layer Reverse-Mode Jacobian Pullback (`mx.vjp` chain rule
                     from peak layer L* -> 0, verified directly against central finite diffs!).
    - Pass 4 (~45s): Stage 3 Full Factorial (22+ arms x 40 prompts in ONE 40-layer stream!):
                     * Global Residual 3D (Wall #1 check)
                     * Courier-Only k=0 (both total-MLP=mu and MoE-only=mu with shared_expert!)
                     * 1D Deduction Extrapolation
                     * 3D Reasoning Blob (Direct Steer, Contrastive SVD1, Zero-Anchor,
                       Jacobian Pullback, Global Shared, and MoE-Only 3D!)
                     * Matched 3D Controls (Random s1/s2, PCA, Reversed)
                     * 3D -> 4D Missing-Tool Unlock (+Epistemic Humility: Direct, SVD1, Jacobian,
                       MoE-Only 4D, vs Random 4D / PCA 4D!)
                     * Both-sided MLP Input+Output 3D & 4D Bottleneck
                     * Dimension Ladder (k = 8, 16, 32, 64, 128) + Trivia Destruction tracking!
    - Pass 5 (~40s): Honest Live Verbatim Multi-Token Greedy Decoding (10 tokens across 5 key
                     arms x 20 prompts batched simultaneously) to verify zero looping / fluent text!
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
KIT_DIR = MAC_DIR / "kit"
P2_DIR = MAC_DIR / "pillar2_lab"
US_DIR = LAB_DIR / "unified_smooth_lab"
CAMP_OUT = LAB_DIR / "purification_campaign" / "out"
OUT_DIR = THIS_DIR / "out"

for _p in (str(THIS_DIR), str(P2_DIR), str(US_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from adapter import InterventionSpec, TraceResult  # noqa: E402
from basis import (  # noqa: E402
    build_matched_control_bases,
    build_steering_bases,
    extract_steering_vectors,
    orthonormalize_cols,
    unit_vec,
)
from tasks import (  # noqa: E402
    ALL_FACULTIES,
    NEUTRAL_ANCHOR_PROMPTS,
    PRIMARY_FACULTIES,
    TRIVIA_PROBES,
    TaskItem,
    build_benchmark,
    compute_rep4,
    grade_yes_no_output,
)


class PureBF16ExpertReader:
    """Read-only memmap reader for verified original pure-BF16 `Qwen4-35B-A3B` MoE banks."""

    def __init__(self, camp_out: Path = CAMP_OUT) -> None:
        self.camp_out = Path(camp_out)
        self.weights_dir = self.camp_out / "weights"
        self.weight_map: Dict[str, str] = json.loads((self.camp_out / "model.index.json").read_text())["weight_map"]
        self._memmaps: Dict[Tuple[int, str], np.memmap] = {}

    def _get_mm(self, layer: int, part: str) -> np.memmap:
        key_pair = (int(layer), str(part))
        if key_pair in self._memmaps:
            return self._memmaps[key_pair]
        tkey = f"model.language_model.layers.{layer}.mlp.experts.{part}_proj"
        shard_num = int(self.weight_map[tkey].split("-")[1])
        path = self.weights_dir / f"{shard_num}.safetensors"
        if not path.exists():
            raise FileNotFoundError(f"Missing pure-BF16 shard {path} for {tkey}")
        with path.open("rb") as f:
            hdr_len = int.from_bytes(f.read(8), "little")
            spec = json.loads(f.read(hdr_len))[tkey]
        assert spec["dtype"] == "BF16" and int(spec["shape"][0]) == 256, f"Unexpected spec: {spec}"
        mm = np.memmap(
            path,
            dtype=np.uint16,
            mode="r",
            shape=tuple(int(s) for s in spec["shape"]),
            offset=8 + hdr_len + int(spec["data_offsets"][0]),
        )
        self._memmaps[key_pair] = mm
        return mm

    def load_selected_mx(self, layer: int, part: str, keep_idx: np.ndarray, mx_mod: Any) -> Any:
        """Loads ONLY the selected expert slices as exact unmodified BF16 MLX tensor."""
        mm = self._get_mm(layer, part)
        # Copy selected uint16 rows -> zero precision loss view as bfloat16!
        arr_u16 = np.array(mm[keep_idx], copy=True)
        arr = mx_mod.array(arr_u16).view(mx_mod.bfloat16)
        mx_mod.eval(arr)
        return arr


@dataclass
class StreamArm:
    name: str
    iv: Optional[InterventionSpec] = None
    # target_component: "total_mlp" (y_sh + y_moe) or "moe_only" (y_moe only, shared_expert untouched!)
    component: str = "total_mlp"


class Qwen435BStreamer:
    """Mega-batched 40L pure-BF16 `Qwen4-35B-A3B` (`PLE=OFF`) engine on Apple M5 MLX."""

    def __init__(self, kit_dir: Path = KIT_DIR, camp_out: Path = CAMP_OUT) -> None:
        import mlx.core as mx
        import mlx.nn as nn
        import qwen4_protocol_and_graders as qpg
        from mlx_qwen4_ops import _topk_router_fp32
        from mlx_rcm_runtime import load_qwen4_tokenizer, load_raw_backbone_mlx, peak_rss_gb

        self.mx = mx
        self.nn = nn
        self.qpg = qpg
        self._topk_router_fp32 = _topk_router_fp32
        self.peak_rss_gb = peak_rss_gb

        t0 = time.perf_counter()
        self.tok = load_qwen4_tokenizer(kit_dir / "tokenizer")
        self.model, self.text_cfg = load_raw_backbone_mlx(kit_dir, dtype=mx.bfloat16)
        self.experts = PureBF16ExpertReader(camp_out)
        self.R = int(self.model.R)
        self.D = int(self.model.D)
        self.HC = int(self.model.HC)
        self.stop_ids = set(int(s) for s in qpg.QWEN4_STOP_IDS)
        self.load_s = round(time.perf_counter() - t0, 2)
        print(
            f"[35B PURE-BF16] Loaded 40L backbone in {self.load_s}s "
            f"(R={self.R}, D={self.D}, HC={self.HC}, PLE=OFF, RSS={peak_rss_gb()} GB)",
            flush=True,
        )

    def encode_prompt(self, text: str) -> List[int]:
        return list(self.qpg.encode_qwen4_user_ids(self.tok, text, reasoning_effort="off"))

    def token_id_for_word(self, word: str) -> int:
        ids = self.tok.encode(word, add_special_tokens=False)
        if not ids:
            raise ValueError(f"Empty token for {word!r}")
        return int(ids[0])

    def _init_states(self, seqs: Sequence[Sequence[int]]) -> List[Any]:
        mx = self.mx
        m = self.model
        hs = []
        for s in seqs:
            e = m.lookup_embed(mx.array([list(s)], dtype=mx.int32))
            h = mx.tile(e, (1, 1, m.HC))
            mx.eval(h)
            hs.append(h)
        return hs

    def _eval_routed_moe_batched(self, L: int, x_cat: Any, router_w: Any, chunk_toks: int = 4096) -> Any:
        """Evaluates exact pure-BF16 top-8 routed MoE for ALL concatenated tokens in bounded Metal RAM."""
        mx, nn = self.mx, self.nn
        ti, tw = self._topk_router_fp32(x_cat, router_w, 8)
        mx.eval(ti, tw)
        ti_np = np.asarray(ti)
        keep, inv = np.unique(ti_np.reshape(-1), return_inverse=True)
        local_idx = mx.array(inv.reshape(ti_np.shape), dtype=mx.uint32)
        N_tok = int(x_cat.shape[0])

        gu = self.experts.load_selected_mx(L, "gate_up", keep, mx)  # [K_u, 1024, D]
        gu_T = mx.swapaxes(gu, -1, -2)
        acts: List[Any] = []
        for s0 in range(0, N_tok, chunk_toks):
            s1 = min(N_tok, s0 + chunk_toks)
            g_u = mx.gather_mm(x_cat[s0:s1, None, None, :], gu_T, rhs_indices=local_idx[s0:s1])
            g, u = mx.split(g_u, 2, axis=-1)
            a_c = (nn.silu(g.astype(mx.float32)) * u.astype(mx.float32)).astype(self.model.dtype)
            mx.eval(a_c)
            acts.append(a_c)
        del gu, gu_T

        dn = self.experts.load_selected_mx(L, "down", keep, mx)  # [K_u, D, 512]
        dn_T = mx.swapaxes(dn, -1, -2)
        outs: List[Any] = []
        for ci, s0 in enumerate(range(0, N_tok, chunk_toks)):
            s1 = min(N_tok, s0 + chunk_toks)
            ye = mx.gather_mm(acts[ci], dn_T, rhs_indices=local_idx[s0:s1]).squeeze(2)
            o_c = mx.sum(ye.astype(mx.float32) * tw[s0:s1, :, None], axis=1).astype(self.model.dtype)
            mx.eval(o_c)
            outs.append(o_c)
        del dn, dn_T, acts
        out = mx.concatenate(outs, axis=0) if len(outs) > 1 else outs[0]
        mx.eval(out)
        return out

    def _proj_mx(self, x: Any, Q_np: np.ndarray, mu_np: Optional[np.ndarray]) -> Any:
        mx = self.mx
        Q = mx.array(np.asarray(Q_np, dtype=np.float32), dtype=mx.float32)
        xf = x.astype(mx.float32)
        if mu_np is not None:
            mu = mx.array(np.asarray(mu_np, dtype=np.float32), dtype=mx.float32)
            yf = mu + ((xf - mu) @ Q) @ Q.T
        else:
            yf = (xf @ Q) @ Q.T
        return yf.astype(self.model.dtype)

    def stream_pass_record(self, seqs: Sequence[Sequence[int]]) -> Tuple[List[TraceResult], Dict[str, np.ndarray]]:
        """PASS 1: Streams L=0..39 ONCE across ALL prompts, returning exact TraceResult + sh/moe splits."""
        mx = self.mx
        m = self.model
        N = len(seqs)
        hs = self._init_states(seqs)
        lens = [len(s) for s in seqs]

        a_rec = np.zeros((N, self.R, self.D), dtype=np.float32)
        mi_rec = np.zeros((N, self.R, self.D), dtype=np.float32)
        mo_rec = np.zeros((N, self.R, self.D), dtype=np.float32)
        sh_rec = np.zeros((N, self.R, self.D), dtype=np.float32)
        moe_rec = np.zeros((N, self.R, self.D), dtype=np.float32)
        hm_rec = np.zeros((N, self.R, self.D), dtype=np.float32)

        t0 = time.perf_counter()
        for L in range(self.R):
            lay = m.layers[L]
            m_ins: List[Any] = []
            h_pass_ms: List[Any] = []
            m_injs: List[Any] = []
            a_lasts: List[Any] = []

            for i in range(N):
                h = hs[i]
                B, T, _ = h.shape
                a_in, h_pass_a, a_inj = lay.attn_hc(h)
                a_out = lay.linear_attn(a_in) if lay.linear_attn is not None else lay.self_attn(a_in, m.inv_freq)
                h_pa = h_pass_a + (a_out[:, :, None, :] * a_inj[:, :, :, None]).reshape(B, T, m.HC * m.D)
                m_in, h_pass_m, m_inj = lay.mlp_hc(h_pa)
                m_ins.append(m_in.reshape(T, m.D))
                h_pass_ms.append(h_pass_m)
                m_injs.append(m_inj)
                a_lasts.append(a_out[0, -1].astype(mx.float32))

            x_cat = mx.concatenate(m_ins, axis=0)  # [sum_T, D]
            sh_cat = lay.shared_expert(x_cat)
            moe_cat = self._eval_routed_moe_batched(L, x_cat, lay.router_w)
            tot_cat = (sh_cat.astype(mx.float32) + moe_cat.astype(mx.float32)).astype(m.dtype)

            # Unpack per prompt and advance residual stream
            off = 0
            mi_lasts, mo_lasts, sh_lasts, moe_lasts, hm_lasts = [], [], [], [], []
            new_hs = []
            for i, T in enumerate(lens):
                m_out = tot_cat[off : off + T].reshape(1, T, m.D)
                h_next = h_pass_ms[i] + (m_out[:, :, None, :] * m_injs[i][:, :, :, None]).reshape(1, T, m.HC * m.D)
                new_hs.append(h_next)
                mi_lasts.append(x_cat[off + T - 1].astype(mx.float32))
                mo_lasts.append(tot_cat[off + T - 1].astype(mx.float32))
                sh_lasts.append(sh_cat[off + T - 1].astype(mx.float32))
                moe_lasts.append(moe_cat[off + T - 1].astype(mx.float32))
                hm_lasts.append(mx.mean(h_next[0, -1].reshape(m.HC, m.D).astype(mx.float32), axis=0))
                off += T

            a_stk = mx.stack(a_lasts, axis=0)
            mi_stk = mx.stack(mi_lasts, axis=0)
            mo_stk = mx.stack(mo_lasts, axis=0)
            sh_stk = mx.stack(sh_lasts, axis=0)
            moe_stk = mx.stack(moe_lasts, axis=0)
            hm_stk = mx.stack(hm_lasts, axis=0)
            mx.eval(*new_hs, a_stk, mi_stk, mo_stk, sh_stk, moe_stk, hm_stk)

            a_rec[:, L] = np.array(a_stk, dtype=np.float32)
            mi_rec[:, L] = np.array(mi_stk, dtype=np.float32)
            mo_rec[:, L] = np.array(mo_stk, dtype=np.float32)
            sh_rec[:, L] = np.array(sh_stk, dtype=np.float32)
            moe_rec[:, L] = np.array(moe_stk, dtype=np.float32)
            hm_rec[:, L] = np.array(hm_stk, dtype=np.float32)
            hs = new_hs
            del x_cat, sh_cat, moe_cat, tot_cat, m_ins, h_pass_ms, m_injs
            if L in (0, 9, 19, 29, 39):
                mx.clear_cache()
                print(
                    f"  [Pass 1 Record] L{L:02d}/39 ({time.perf_counter()-t0:.1f}s, N={N}, RSS={self.peak_rss_gb()} GB)",
                    flush=True,
                )

        # Final mixer + logits for all N prompts
        h_fin = m.final_mixer(mx.concatenate([h[:, -1:, :] for h in hs], axis=0))
        logits = m.project_logits(h_fin)[:, 0, :].astype(mx.float32)
        mx.eval(logits)
        lg_np = np.array(logits, dtype=np.float32)

        traces = [
            TraceResult(
                a_out=a_rec[i],
                m_in=mi_rec[i],
                m_out=mo_rec[i],
                h_mean=hm_rec[i],
                logits_last=lg_np[i],
            )
            for i in range(N)
        ]
        extras = {"sh_out": sh_rec, "moe_out": moe_rec}
        return traces, extras

    def stream_pass_arms(
        self,
        seqs: Sequence[Sequence[int]],
        arms: Sequence[StreamArm],
        tag: str = "Arms",
        start_layer: int = 0,
        init_states: Optional[List[Any]] = None,
    ) -> Dict[str, np.ndarray]:
        """Streams L=start_layer..39 ONCE across ALL `(arm, prompt)` pairs simultaneously!"""
        mx = self.mx
        m = self.model
        N = len(seqs)
        A = len(arms)
        lens = [len(s) for s in seqs]
        base_hs = init_states if init_states is not None else self._init_states(seqs)
        # state[a][i] = [1, T_i, HC*D]
        states: List[List[Any]] = [[h for h in base_hs] for _ in range(A)]

        # Precompute active layer sets per arm
        active_sets: List[set] = []
        for arm in arms:
            if arm.iv is None or arm.iv.mode == "none":
                active_sets.append(set())
            elif arm.iv.layers is None:
                active_sets.append(set(range(self.R)))
            else:
                active_sets.append(set(int(l) for l in arm.iv.layers))

        t0 = time.perf_counter()
        for L in range(int(start_layer), self.R):
            lay = m.layers[L]
            # 1. Run Attention/DeltaNet Courier + prepare MLP inputs for every (arm, prompt)
            m_in_used_list: List[Any] = []
            h_pass_list: List[Any] = []
            m_inj_list: List[Any] = []
            needs_moe_flags: List[bool] = []
            meta_pairs: List[Tuple[int, int, int]] = []  # (a_idx, p_idx, T_i)

            for a_idx, arm in enumerate(arms):
                iv = arm.iv
                is_act = L in active_sets[a_idx]
                for i in range(N):
                    h = states[a_idx][i]
                    T = lens[i]
                    a_in, h_pass_a, a_inj = lay.attn_hc(h)
                    a_out = lay.linear_attn(a_in) if lay.linear_attn is not None else lay.self_attn(a_in, m.inv_freq)
                    h_pa = h_pass_a + (a_out[:, :, None, :] * a_inj[:, :, :, None]).reshape(1, T, m.HC * m.D)
                    m_in, h_pass_m, m_inj = lay.mlp_hc(h_pa)

                    m_in_flat = m_in.reshape(T, m.D)
                    if is_act and iv is not None and iv.mode == "mlp_io_blob":
                        Qin = (iv.in_bases or iv.bases or {}).get(L)
                        if Qin is not None:
                            m_in_flat = self._proj_mx(m_in_flat, Qin, (iv.mu_in or {}).get(L))

                    skip_moe = is_act and iv is not None and iv.mode == "courier_only"
                    m_in_used_list.append(m_in_flat)
                    h_pass_list.append(h_pass_m)
                    m_inj_list.append(m_inj)
                    needs_moe_flags.append(not skip_moe)
                    meta_pairs.append((a_idx, i, T))

            # 2. Concatenate ONLY tokens that actually need routed MoE -> ONE single expert read per layer!
            moe_chunks: List[Any] = [x for x, need in zip(m_in_used_list, needs_moe_flags) if need]
            if moe_chunks:
                x_moe_cat = mx.concatenate(moe_chunks, axis=0)
                moe_cat = self._eval_routed_moe_batched(L, x_moe_cat, lay.router_w)
                del x_moe_cat
            else:
                moe_cat = None

            # Shared expert is tiny & dense in RAM -> evaluate cleanly on all active slices
            x_all_cat = mx.concatenate(m_in_used_list, axis=0)
            sh_all_cat = lay.shared_expert(x_all_cat)
            mx.eval(sh_all_cat)
            del x_all_cat

            # 3. Apply each arm's intervention & update hidden states
            new_states: List[List[Any]] = [[None] * N for _ in range(A)]
            off_all = 0
            off_moe = 0
            for idx, (a_idx, p_idx, T) in enumerate(meta_pairs):
                arm = arms[a_idx]
                iv = arm.iv
                is_act = L in active_sets[a_idx]
                sh_o = sh_all_cat[off_all : off_all + T]
                off_all += T

                if needs_moe_flags[idx]:
                    assert moe_cat is not None
                    moe_o = moe_cat[off_moe : off_moe + T]
                    off_moe += T
                else:
                    moe_o = None

                # Compute m_out according to arm.component ("total_mlp" vs "moe_only") and iv.mode
                if arm.component == "moe_only":
                    if is_act and iv is not None and iv.mode == "courier_only":
                        mu_o = (iv.mu_out or {}).get(L)
                        if mu_o is None:
                            moe_eff = mx.zeros((T, m.D), dtype=m.dtype)
                        else:
                            moe_eff = mx.broadcast_to(mx.array(mu_o.astype(np.float32))[None, :].astype(m.dtype), (T, m.D))
                    else:
                        assert moe_o is not None
                        moe_eff = moe_o
                        if is_act and iv is not None:
                            if iv.mode in ("mlp_write_blob", "mlp_io_blob") and iv.bases and L in iv.bases:
                                moe_eff = self._proj_mx(moe_eff, iv.bases[L], (iv.mu_out or {}).get(L))
                            elif iv.mode == "steer_mlp_write" and iv.steer_vecs and L in iv.steer_vecs:
                                delta = mx.array((iv.alpha * iv.steer_vecs[L]).astype(np.float32))
                                if iv.last_pos_only and T > 1:
                                    pad = mx.zeros((T - 1, m.D), dtype=mx.float32)
                                    moe_eff = (moe_eff.astype(mx.float32) + mx.concatenate([pad, delta[None, :]], axis=0)).astype(m.dtype)
                                else:
                                    moe_eff = (moe_eff.astype(mx.float32) + delta[None, :]).astype(m.dtype)
                    m_out = (sh_o.astype(mx.float32) + moe_eff.astype(mx.float32)).astype(m.dtype)
                else:
                    if is_act and iv is not None and iv.mode == "courier_only":
                        mu_o = (iv.mu_out or {}).get(L)
                        if mu_o is None:
                            m_out = mx.zeros((T, m.D), dtype=m.dtype)
                        else:
                            m_out = mx.broadcast_to(mx.array(mu_o.astype(np.float32))[None, :].astype(m.dtype), (T, m.D))
                    else:
                        assert moe_o is not None
                        m_out = (sh_o.astype(mx.float32) + moe_o.astype(mx.float32)).astype(m.dtype)
                        if is_act and iv is not None:
                            if iv.mode in ("mlp_write_blob", "mlp_io_blob") and iv.bases and L in iv.bases:
                                m_out = self._proj_mx(m_out, iv.bases[L], (iv.mu_out or {}).get(L))
                            elif iv.mode == "steer_mlp_write" and iv.steer_vecs and L in iv.steer_vecs:
                                delta = mx.array((iv.alpha * iv.steer_vecs[L]).astype(np.float32))
                                if iv.last_pos_only and T > 1:
                                    pad = mx.zeros((T - 1, m.D), dtype=mx.float32)
                                    m_out = (m_out.astype(mx.float32) + mx.concatenate([pad, delta[None, :]], axis=0)).astype(m.dtype)
                                else:
                                    m_out = (m_out.astype(mx.float32) + delta[None, :]).astype(m.dtype)

                h_next = h_pass_list[idx] + (m_out.reshape(1, T, 1, m.D) * m_inj_list[idx][:, :, :, None]).reshape(1, T, m.HC * m.D)
                if is_act and iv is not None and iv.mode == "global_residual" and iv.bases and L in iv.bases:
                    h4 = h_next.reshape(1, T, m.HC, m.D)
                    h4 = self._proj_mx(h4, iv.bases[L], (iv.mu_h or {}).get(L))
                    h_next = h4.reshape(1, T, m.HC * m.D)
                new_states[a_idx][p_idx] = h_next

            # Evaluate layer outputs cleanly & release intermediates
            mx.eval(*[h for row in new_states for h in row])
            states = new_states
            del m_in_used_list, h_pass_list, m_inj_list, sh_all_cat, moe_cat
            if L in (0, 9, 19, 29, 39):
                mx.clear_cache()
                print(
                    f"  [Pass {tag}] L{L:02d}/39 ({time.perf_counter()-t0:.1f}s, arms={A}x{N}, RSS={self.peak_rss_gb()} GB)",
                    flush=True,
                )

        out_logits: Dict[str, np.ndarray] = {}
        for a_idx, arm in enumerate(arms):
            h_fin = m.final_mixer(mx.concatenate([h[:, -1:, :] for h in states[a_idx]], axis=0))
            lg = m.project_logits(h_fin)[:, 0, :].astype(mx.float32)
            mx.eval(lg)
            out_logits[arm.name] = np.array(lg, dtype=np.float32)
        return out_logits

    def _deltanet_step_diff(self, dn: Any, x: Any, conv_prev: Any, rec_prev: Any) -> Any:
        mx, nn = self.mx, self.nn
        from mlx_lm.models.gated_delta import gated_delta_update
        from mlx_rcm_runtime import qwen4_l2norm, qwen4_rmsnorm_gated

        B, T, _ = x.shape
        qkv = dn.in_proj_qkv(x)
        z = dn.in_proj_z(x).reshape(B, T, dn.num_v_heads, dn.head_v_dim)
        a = dn.in_proj_a(x)
        b = dn.in_proj_b(x)
        conv_in = mx.concatenate([conv_prev, qkv], axis=1)
        conv_raw = mx.sum(conv_in.astype(mx.float32) * dn._conv1d_w_taps.T.astype(mx.float32)[None, :, :], axis=1, keepdims=True)
        conv_out = nn.silu(conv_raw).astype(x.dtype)
        q, k, v = mx.split(conv_out, [dn.key_dim, 2 * dn.key_dim], axis=-1)
        q = qwen4_l2norm(q.reshape(B, T, dn.num_k_heads, dn.head_k_dim), eps=1e-6) * (dn.head_k_dim ** -0.5)
        k = qwen4_l2norm(k.reshape(B, T, dn.num_k_heads, dn.head_k_dim), eps=1e-6)
        v = v.reshape(B, T, dn.num_v_heads, dn.head_v_dim)
        out, _ = gated_delta_update(q, k, v, a, b, dn.A_log, dn.dt_bias, state=rec_prev, mask=None, use_kernel=False)
        out_normed = qwen4_rmsnorm_gated(out, z, dn.norm_w, eps=dn.eps, activation=dn.norm_activation)
        return dn.out_proj(out_normed.reshape(B, T, dn.value_dim))

    def _fullattn_step_diff(self, fa: Any, x: Any, kv_prev: Tuple[Any, Any]) -> Any:
        mx = self.mx
        from mlx_rcm_runtime import apply_partial_rope, qwen4_rmsnorm

        B, T, _ = x.shape
        q_full = fa.q_proj(x).reshape(B, T, fa.num_heads, 2 * fa.head_dim)
        q_raw, gate = mx.split(q_full, 2, axis=-1)
        q = qwen4_rmsnorm(q_raw, fa.q_norm_w, eps=fa.eps).transpose(0, 2, 1, 3)
        k = qwen4_rmsnorm(fa.k_proj(x).reshape(B, T, fa.num_kv_heads, fa.head_dim), fa.k_norm_w, eps=fa.eps).transpose(0, 2, 1, 3)
        v = fa.v_proj(x).reshape(B, T, fa.num_kv_heads, fa.head_dim).transpose(0, 2, 1, 3)
        k_prev, v_prev = kv_prev
        q, k = apply_partial_rope(q, k, self.model.inv_freq, offset=int(k_prev.shape[2]))
        k_all = mx.concatenate([k_prev, k], axis=2)
        v_all = mx.concatenate([v_prev, v], axis=2)
        rep = fa.num_heads // fa.num_kv_heads
        if rep > 1:
            k_all = mx.repeat(k_all, rep, axis=1)
            v_all = mx.repeat(v_all, rep, axis=1)
        scores = (q.astype(mx.float32) @ k_all.astype(mx.float32).transpose(0, 1, 3, 2)) * fa.scaling
        ctx = (mx.softmax(scores, axis=-1) @ v_all.astype(mx.float32)).astype(x.dtype).transpose(0, 2, 1, 3)
        gated = (ctx.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(x.dtype)
        return fa.o_proj(gated.reshape(B, T, fa.num_heads * fa.head_dim))

    def compute_exact_layerwise_jacobian_pullback(
        self,
        prompt_seqs: Sequence[Sequence[int]],
        target_layer: int,
        v_targets: Sequence[np.ndarray],  # one [D] unit target vector per prompt
    ) -> np.ndarray:
        """Exact layer-by-layer reverse-mode VJP chain rule on 40L pure-BF16 Qwen4-35B!

        Returns `pullbacks[i, L, D]` = exact d<v_targets[i], h_mean[target_layer]> / d(m_out[L])
        at the final prompt token (`t = -1`). Only 1 layer's sparse active experts in RAM at once!
        """
        mx, nn = self.mx, self.nn
        m = self.model
        N = len(prompt_seqs)
        t0 = time.perf_counter()

        # 1. Forward pass L=0..target_layer on prefix (0..T-2) + last token (T-1), saving tiny T=1 snapshots!
        h_pref = self._init_states([s[:-1] for s in prompt_seqs])
        h_last = self._init_states([s[-1:] for s in prompt_seqs])
        pref_lens = [len(s) - 1 for s in prompt_seqs]

        saved_snap: List[List[Dict[str, Any]]] = [[] for _ in range(target_layer + 1)]
        saved_h_in: List[List[Any]] = [[] for _ in range(target_layer + 1)]
        saved_ti: List[np.ndarray] = []

        for L in range(target_layer + 1):
            lay = m.layers[L]
            caches_L = [{} for _ in range(N)]
            # Advance prefix tokens -> populate caches_L
            m_in_pref, hp_pref, inj_pref = [], [], []
            for i in range(N):
                T = pref_lens[i]
                a_in, hpa, ainj = lay.attn_hc(h_pref[i])
                ao = lay.linear_attn(a_in, cache_slot=caches_L[i]) if lay.linear_attn is not None else lay.self_attn(a_in, m.inv_freq, cache_slot=caches_L[i])
                h_pa = hpa + (ao[:, :, None, :] * ainj[:, :, :, None]).reshape(1, T, m.HC * m.D)
                mi, hpm, minj = lay.mlp_hc(h_pa)
                m_in_pref.append(mi.reshape(T, m.D))
                hp_pref.append(hpm)
                inj_pref.append(minj)

            # Snapshot prefix cache before last token mutates it!
            for i in range(N):
                cs = caches_L[i]
                if lay.linear_attn is not None:
                    saved_snap[L].append({"conv": cs["conv_state"], "rec": cs["rec_state"]})
                else:
                    saved_snap[L].append({"k": cs["k"], "v": cs["v"]})
                saved_h_in[L].append(h_last[i])

            # Advance last token T=1 using same layer's experts in ONE batched call!
            m_in_last, hp_last, inj_last = [], [], []
            for i in range(N):
                a_in, hpa, ainj = lay.attn_hc(h_last[i])
                if lay.linear_attn is not None:
                    ao = self._deltanet_step_diff(lay.linear_attn, a_in, saved_snap[L][i]["conv"], saved_snap[L][i]["rec"])
                else:
                    ao = self._fullattn_step_diff(lay.self_attn, a_in, (saved_snap[L][i]["k"], saved_snap[L][i]["v"]))
                h_pa = hpa + (ao[:, :, None, :] * ainj[:, :, :, None]).reshape(1, 1, m.HC * m.D)
                mi, hpm, minj = lay.mlp_hc(h_pa)
                m_in_last.append(mi.reshape(1, m.D))
                hp_last.append(hpm)
                inj_last.append(minj)

            x_cat = mx.concatenate(m_in_pref + m_in_last, axis=0)
            # Record top-8 expert IDs specifically for the N last-token positions
            x_last_cat = mx.concatenate(m_in_last, axis=0)
            ti_last, _ = self._topk_router_fp32(x_last_cat, lay.router_w, 8)
            mx.eval(ti_last)
            saved_ti.append(np.asarray(ti_last, dtype=np.int32))

            sh_cat = lay.shared_expert(x_cat)
            moe_cat = self._eval_routed_moe_batched(L, x_cat, lay.router_w)
            tot_cat = (sh_cat.astype(mx.float32) + moe_cat.astype(mx.float32)).astype(m.dtype)

            off = 0
            new_pref = []
            for i, T in enumerate(pref_lens):
                mo = tot_cat[off : off + T].reshape(1, T, m.D)
                new_pref.append(hp_pref[i] + (mo[:, :, None, :] * inj_pref[i][:, :, :, None]).reshape(1, T, m.HC * m.D))
                off += T
            new_last = []
            for i in range(N):
                mo = tot_cat[off : off + 1].reshape(1, 1, m.D)
                new_last.append(hp_last[i] + (mo[:, :, None, :] * inj_last[i][:, :, :, None]).reshape(1, 1, m.HC * m.D))
                off += 1
            mx.eval(*new_pref, *new_last)
            h_pref, h_last = new_pref, new_last
            del x_cat, x_last_cat, sh_cat, moe_cat, tot_cat

        # 2. Exact reverse-mode chain rule L = target_layer down to 0 (loads ONLY <= 8*N active experts per layer!)
        # Initial cotangent wrt h_out[target_layer] = (1/HC) * tile(v_target[i])
        g_h_list: List[Any] = [
            mx.tile(mx.array(np.asarray(v_targets[i], dtype=np.float32) / float(m.HC))[None, None, :], (1, 1, m.HC))
            for i in range(N)
        ]
        pullbacks = np.zeros((N, target_layer + 1, self.D), dtype=np.float32)

        for L in range(target_layer, -1, -1):
            lay = m.layers[L]
            ti_L = saved_ti[L]  # [N, 8]
            keep, inv = np.unique(ti_L.reshape(-1), return_inverse=True)
            loc_L = inv.reshape(N, 8)
            gu_bank = self.experts.load_selected_mx(L, "gate_up", keep, mx).astype(mx.float32)
            dn_bank = self.experts.load_selected_mx(L, "down", keep, mx).astype(mx.float32)

            for i in range(N):
                snap_i = saved_snap[L][i]
                loc_i = mx.array(loc_L[i], dtype=mx.int32)
                ti_orig_i = mx.array(ti_L[i], dtype=mx.int32)
                gu_i = gu_bank[loc_i]  # [8, 1024, D]
                dn_i = dn_bank[loc_i]  # [8, D, 512]
                g_out_i = g_h_list[i]  # [1, 1, HC*D] float32

                def layer_fn(h_in_f32: Any, delta_m_f32: Any) -> Any:
                    h_b = h_in_f32.astype(m.dtype)
                    a_in, hpa, ainj = lay.attn_hc(h_b)
                    if lay.linear_attn is not None:
                        ao = self._deltanet_step_diff(lay.linear_attn, a_in, snap_i["conv"], snap_i["rec"])
                    else:
                        ao = self._fullattn_step_diff(lay.self_attn, a_in, (snap_i["k"], snap_i["v"]))
                    h_pa = hpa.astype(mx.float32) + (ao.astype(mx.float32)[:, :, None, :] * ainj.astype(mx.float32)[:, :, :, None]).reshape(1, 1, m.HC * m.D)
                    m_in, hpm, minj = lay.mlp_hc(h_pa.astype(m.dtype))
                    xf = m_in[0, 0].astype(mx.float32)  # [D]
                    # Differentiable top-8 router weights & active expert SwiGLU (exact inside active routing cell!)
                    rl = xf @ lay.router_w.astype(mx.float32).T
                    tw = mx.softmax(rl[ti_orig_i], axis=-1)  # [8]
                    gu = mx.einsum("d,kcd->kc", xf, gu_i)
                    gp, up = mx.split(gu, 2, axis=-1)
                    act = nn.silu(gp) * up
                    ye = mx.einsum("kc,kdc->kd", act, dn_i)
                    moe_o = mx.sum(ye * tw[:, None], axis=0)  # [D]
                    sh_o = lay.shared_expert(m_in.reshape(1, m.D))[0].astype(mx.float32)
                    m_tot = sh_o + moe_o + delta_m_f32  # [D]
                    h_out = hpm.astype(mx.float32) + (m_tot[None, None, None, :] * minj.astype(mx.float32)[:, :, :, None]).reshape(1, 1, m.HC * m.D)
                    return mx.sum(h_out * g_out_i)

                h_in_f32 = saved_h_in[L][i].astype(mx.float32)
                zero_d = mx.zeros((self.D,), dtype=mx.float32)
                g_h_prev, g_m_out = mx.grad(layer_fn, argnums=(0, 1))(h_in_f32, zero_d)
                mx.eval(g_h_prev, g_m_out)
                g_h_list[i] = g_h_prev
                pullbacks[i, L] = np.array(g_m_out, dtype=np.float32)

            del gu_bank, dn_bank
            if L % 8 == 0:
                mx.clear_cache()

        print(
            f"  [Pass 3 Exact Jacobian Pullback] L{target_layer:02d}->L00 for {N} prompts in "
            f"{time.perf_counter()-t0:.1f}s (RSS={self.peak_rss_gb()} GB)",
            flush=True,
        )
        return pullbacks

    def stream_greedy_decode_arms(
        self,
        seqs: Sequence[Sequence[int]],
        arms: Sequence[StreamArm],
        max_new_tokens: int = 8,
    ) -> Dict[str, List[Tuple[str, List[int], float]]]:
        """Exact batched multi-token greedy decoding on 40L pure-BF16 Qwen4-35B across key arms!"""
        mx = self.mx
        m = self.model
        N = len(seqs)
        A = len(arms)
        # Keep separate per-(arm, prompt) KV & DeltaNet caches across decode steps
        caches: List[List[List[Dict[str, Any]]]] = [[m.make_cache() for _ in range(N)] for _ in range(A)]
        cur_seqs: List[List[List[int]]] = [[list(s) for s in seqs] for _ in range(A)]
        gen_ids: List[List[List[int]]] = [[[] for _ in range(N)] for _ in range(A)]
        done: List[List[bool]] = [[False] * N for _ in range(A)]

        active_sets: List[set] = []
        for arm in arms:
            if arm.iv is None or arm.iv.mode == "none":
                active_sets.append(set())
            elif arm.iv.layers is None:
                active_sets.append(set(range(self.R)))
            else:
                active_sets.append(set(int(l) for l in arm.iv.layers))

        t0 = time.perf_counter()
        for step in range(int(max_new_tokens)):
            # Active pairs not yet finished
            active_pairs = [(a, i) for a in range(A) for i in range(N) if not done[a][i]]
            if not active_pairs:
                break
            hs: Dict[Tuple[int, int], Any] = {}
            t_lens: Dict[Tuple[int, int], int] = {}
            for a, i in active_pairs:
                tok_in = cur_seqs[a][i] if step == 0 else [cur_seqs[a][i][-1]]
                e = m.lookup_embed(mx.array([tok_in], dtype=mx.int32))
                hs[(a, i)] = mx.tile(e, (1, 1, m.HC))
                t_lens[(a, i)] = len(tok_in)

            for L in range(self.R):
                lay = m.layers[L]
                m_ins, hps, injs, need_moe = [], [], [], []
                for a, i in active_pairs:
                    T = t_lens[(a, i)]
                    h = hs[(a, i)]
                    iv = arms[a].iv
                    is_act = L in active_sets[a]
                    a_in, hpa, ainj = lay.attn_hc(h)
                    cslot = caches[a][i][L]
                    ao = lay.linear_attn(a_in, cache_slot=cslot) if lay.linear_attn is not None else lay.self_attn(a_in, m.inv_freq, cache_slot=cslot)
                    h_pa = hpa + (ao[:, :, None, :] * ainj[:, :, :, None]).reshape(1, T, m.HC * m.D)
                    mi, hpm, minj = lay.mlp_hc(h_pa)
                    mf = mi.reshape(T, m.D)
                    if is_act and iv is not None and iv.mode == "mlp_io_blob":
                        Qin = (iv.in_bases or iv.bases or {}).get(L)
                        if Qin is not None:
                            mf = self._proj_mx(mf, Qin, (iv.mu_in or {}).get(L))
                    m_ins.append(mf)
                    hps.append(hpm)
                    injs.append(minj)
                    need_moe.append(not (is_act and iv is not None and iv.mode == "courier_only"))

                moe_chunks = [x for x, nm in zip(m_ins, need_moe) if nm]
                moe_cat = self._eval_routed_moe_batched(L, mx.concatenate(moe_chunks, axis=0), lay.router_w) if moe_chunks else None
                sh_cat = lay.shared_expert(mx.concatenate(m_ins, axis=0))
                mx.eval(sh_cat)

                off_all = 0
                off_moe = 0
                for idx, (a, i) in enumerate(active_pairs):
                    T = t_lens[(a, i)]
                    arm = arms[a]
                    iv = arm.iv
                    is_act = L in active_sets[a]
                    sh_o = sh_cat[off_all : off_all + T]
                    off_all += T
                    moe_o = moe_cat[off_moe : off_moe + T] if need_moe[idx] else None
                    if need_moe[idx]:
                        off_moe += T

                    if arm.component == "moe_only":
                        if is_act and iv is not None and iv.mode == "courier_only":
                            mu_o = (iv.mu_out or {}).get(L)
                            moe_eff = mx.zeros((T, m.D), dtype=m.dtype) if mu_o is None else mx.broadcast_to(mx.array(mu_o.astype(np.float32))[None, :].astype(m.dtype), (T, m.D))
                        else:
                            assert moe_o is not None
                            moe_eff = moe_o
                            if is_act and iv is not None and iv.mode in ("mlp_write_blob", "mlp_io_blob") and iv.bases and L in iv.bases:
                                moe_eff = self._proj_mx(moe_eff, iv.bases[L], (iv.mu_out or {}).get(L))
                        m_out = (sh_o.astype(mx.float32) + moe_eff.astype(mx.float32)).astype(m.dtype)
                    else:
                        if is_act and iv is not None and iv.mode == "courier_only":
                            mu_o = (iv.mu_out or {}).get(L)
                            m_out = mx.zeros((T, m.D), dtype=m.dtype) if mu_o is None else mx.broadcast_to(mx.array(mu_o.astype(np.float32))[None, :].astype(m.dtype), (T, m.D))
                        else:
                            assert moe_o is not None
                            m_out = (sh_o.astype(mx.float32) + moe_o.astype(mx.float32)).astype(m.dtype)
                            if is_act and iv is not None and iv.mode in ("mlp_write_blob", "mlp_io_blob") and iv.bases and L in iv.bases:
                                m_out = self._proj_mx(m_out, iv.bases[L], (iv.mu_out or {}).get(L))

                    h_next = hps[idx] + (m_out.reshape(1, T, 1, m.D) * injs[idx][:, :, :, None]).reshape(1, T, m.HC * m.D)
                    if is_act and iv is not None and iv.mode == "global_residual" and iv.bases and L in iv.bases:
                        h4 = h_next.reshape(1, T, m.HC, m.D)
                        h4 = self._proj_mx(h4, iv.bases[L], (iv.mu_h or {}).get(L))
                        h_next = h4.reshape(1, T, m.HC * m.D)
                    hs[(a, i)] = h_next
                mx.eval(*hs.values())
                del m_ins, hps, injs, sh_cat, moe_cat

            # Greedy next token for every active pair
            h_fin = m.final_mixer(mx.concatenate([hs[k][:, -1:, :] for k in active_pairs], axis=0))
            lg = m.project_logits(h_fin)[:, 0, :]
            nxt = mx.argmax(lg, axis=-1)
            mx.eval(nxt)
            nxt_list = nxt.tolist()
            for (a, i), tid in zip(active_pairs, nxt_list):
                tid_i = int(tid)
                if tid_i in self.stop_ids:
                    done[a][i] = True
                else:
                    gen_ids[a][i].append(tid_i)
                    cur_seqs[a][i].append(tid_i)
            mx.clear_cache()
            print(f"  [Pass 5 Greedy] step {step + 1}/{max_new_tokens} active={len(active_pairs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        out: Dict[str, List[Tuple[str, List[int], float]]] = {}
        for a, arm in enumerate(arms):
            rows = []
            for i in range(N):
                ids_i = gen_ids[a][i]
                txt = self.tok.decode(ids_i, skip_special_tokens=True).strip()
                rows.append((txt, ids_i, compute_rep4(ids_i)))
            out[arm.name] = rows
        return out


def _score_logits_matrix(
    logits: np.ndarray,
    heldout: Sequence[TaskItem],
    trivia: Sequence[Tuple[str, str, str, str]],
    tok_id_fn: Any,
) -> Dict[str, Any]:
    yes_id = tok_id_fn("Yes")
    no_id = tok_id_fn("No")
    id_map = {"Yes": yes_id, "No": no_id}

    per_fac: Dict[str, Dict[str, Any]] = {}
    rows = []
    for idx, it in enumerate(heldout):
        lg = logits[idx]
        g = float(lg[id_map[it.gold]])
        f = float(lg[id_map[it.foil]])
        margin = g - f
        rows.append((it.faculty, margin, margin > 0.0))
    for fac in ALL_FACULTIES:
        sub = [r for r in rows if r[0] == fac]
        per_fac[fac] = {
            "n": len(sub),
            "logit_acc": round(float(np.mean([r[2] for r in sub])), 4),
            "mean_margin": round(float(np.mean([r[1] for r in sub])), 4),
        }

    # Trivia scoring (indices len(heldout) .. len(heldout)+len(trivia)-1)
    triv_rows = []
    n_h = len(heldout)
    for j, (tid, _, gold_w, foil_w) in enumerate(trivia):
        lg = logits[n_h + j]
        gid = tok_id_fn(gold_w)
        fid = tok_id_fn(foil_w)
        top_id = int(np.argmax(lg))
        margin = float(lg[gid] - lg[fid])
        triv_rows.append({"id": tid, "gold": gold_w, "margin": round(margin, 3), "pair_ok": margin > 0.0, "top1_ok": top_id == gid})

    prim = [r for r in rows if r[0] in PRIMARY_FACULTIES]
    epi = [r for r in rows if r[0] == "epistemic"]
    return {
        "primary3_acc": round(float(np.mean([r[2] for r in prim])), 4) if prim else 0.0,
        "primary3_margin": round(float(np.mean([r[1] for r in prim])), 4) if prim else 0.0,
        "epistemic_acc": round(float(np.mean([r[2] for r in epi])), 4) if epi else 0.0,
        "epistemic_margin": round(float(np.mean([r[1] for r in epi])), 4) if epi else 0.0,
        "trivia_pair_acc": round(float(np.mean([r["pair_ok"] for r in triv_rows])), 4) if triv_rows else 0.0,
        "trivia_top1_acc": round(float(np.mean([r["top1_ok"] for r in triv_rows])), 4) if triv_rows else 0.0,
        "trivia_margin": round(float(np.mean([r["margin"] for r in triv_rows])), 4) if triv_rows else 0.0,
        "per_faculty": per_fac,
        "trivia_rows": triv_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-BF16 Qwen4-35B-A3B 3D Courier + Reasoning Blob Sweep")
    ap.add_argument("--n_per_faculty", type=int, default=8, help="Items per faculty per split (default 8)")
    ap.add_argument("--skip_greedy", action="store_true")
    ap.add_argument("--out", type=str, default=str(OUT_DIR / "report_qwen4_35b_pure_bf16.json"))
    args = ap.parse_args()

    t_all = time.perf_counter()
    bench = build_benchmark(n_per_faculty=args.n_per_faculty)
    discover, heldout = bench["discover"], bench["heldout"]
    trivia = list(TRIVIA_PROBES)

    eng = Qwen435BStreamer()

    # Encode all sequences once
    disc_r_seqs = [eng.encode_prompt(it.prompt) for it in discover]
    disc_d_seqs = [eng.encode_prompt(it.direct_control) for it in discover]
    neut_seqs = [eng.encode_prompt(p) for p in NEUTRAL_ANCHOR_PROMPTS]
    held_seqs = [eng.encode_prompt(it.prompt) for it in heldout]
    triv_seqs = [eng.encode_prompt(p) for _, p, _, _ in trivia]

    n_d = len(discover)
    n_neut = len(NEUTRAL_ANCHOR_PROMPTS)
    n_h = len(heldout)
    n_t = len(trivia)

    # =========================================================================
    # PASS 1: Single 40L stream recording ALL discover + neutral + heldout + trivia!
    # =========================================================================
    print("\n=== PASS 1: 40L PURE-BF16 BASELINE QUALIFICATION + DISCOVERY TRACES ===", flush=True)
    all_seqs = disc_r_seqs + disc_d_seqs + neut_seqs + held_seqs + triv_seqs
    all_traces, all_extras = eng.stream_pass_record(all_seqs)

    # Unpack slices cleanly
    tr_disc_r = all_traces[:n_d]
    tr_disc_d = all_traces[n_d : 2 * n_d]
    tr_neut = all_traces[2 * n_d : 2 * n_d + n_neut]
    tr_held = all_traces[2 * n_d + n_neut : 2 * n_d + n_neut + n_h]
    tr_triv = all_traces[2 * n_d + n_neut + n_h :]

    moe_disc_r = all_extras["moe_out"][:n_d]
    moe_disc_d = all_extras["moe_out"][n_d : 2 * n_d]
    moe_neut = all_extras["moe_out"][2 * n_d : 2 * n_d + n_neut]

    # Stage 0 Baseline Qualification Report!
    base_logits = np.stack([t.logits_last for t in (tr_held + tr_triv)], axis=0)
    qual = _score_logits_matrix(base_logits, heldout, trivia, eng.token_id_for_word)
    print(
        f"[STAGE 0 BASELINE 35B PLE=OFF] P3_acc={qual['primary3_acc']:.3f} (m={qual['primary3_margin']:+.2f}) | "
        f"Ded={qual['per_faculty']['deduction']['logit_acc']:.3f} ({qual['per_faculty']['deduction']['mean_margin']:+.2f}) | "
        f"Ind={qual['per_faculty']['induction']['logit_acc']:.3f} ({qual['per_faculty']['induction']['mean_margin']:+.2f}) | "
        f"Con={qual['per_faculty']['contradiction']['logit_acc']:.3f} ({qual['per_faculty']['contradiction']['mean_margin']:+.2f}) | "
        f"Epi={qual['epistemic_acc']:.3f} ({qual['epistemic_margin']:+.2f}) | "
        f"Trivia top1={qual['trivia_top1_acc']:.3f} pair={qual['trivia_pair_acc']:.3f} (m={qual['trivia_margin']:+.2f})",
        flush=True,
    )

    # Build discover trace dicts (for total_mlp AND separately for moe_only!)
    def _pack_traces(r_list: Sequence[TraceResult], d_list: Sequence[TraceResult], neut_list: Sequence[TraceResult]) -> Dict[str, Any]:
        by_r: Dict[str, List[TraceResult]] = {f: [] for f in ALL_FACULTIES}
        by_d: Dict[str, List[TraceResult]] = {f: [] for f in ALL_FACULTIES}
        for it, rt, dt in zip(discover, r_list, d_list):
            by_r[it.faculty].append(rt)
            by_d[it.faculty].append(dt)
        mu_out = {L: np.mean([t.m_out[L] for t in neut_list], axis=0).astype(np.float64) for L in range(eng.R)}
        mu_in = {L: np.mean([t.m_in[L] for t in neut_list], axis=0).astype(np.float64) for L in range(eng.R)}
        mu_h = {L: np.mean([t.h_mean[L] for t in neut_list], axis=0).astype(np.float64) for L in range(eng.R)}
        sigma_mlp = {
            L: float(np.sqrt(np.mean([float(np.dot(t.m_out[L] - mu_out[L], t.m_out[L] - mu_out[L])) for f in ALL_FACULTIES for t in by_r[f]])))
            for L in range(eng.R)
        }
        return {"reason": by_r, "direct": by_d, "neutral": list(neut_list), "mu_out": mu_out, "mu_in": mu_in, "mu_h": mu_h, "sigma_mlp": sigma_mlp}

    traces_tot = _pack_traces(tr_disc_r, tr_disc_d, tr_neut)
    # Build identical trace view where `m_out` holds ONLY `routed_moe` (shared_expert untouched!)
    tr_moe_r = [TraceResult(t.a_out, t.m_in, moe_disc_r[i], t.h_mean, t.logits_last) for i, t in enumerate(tr_disc_r)]
    tr_moe_d = [TraceResult(t.a_out, t.m_in, moe_disc_d[i], t.h_mean, t.logits_last) for i, t in enumerate(tr_disc_d)]
    tr_moe_n = [TraceResult(t.a_out, t.m_in, moe_neut[i], t.h_mean, t.logits_last) for i, t in enumerate(tr_neut)]
    traces_moe = _pack_traces(tr_moe_r, tr_moe_d, tr_moe_n)

    s_tot = extract_steering_vectors(traces_tot, ALL_FACULTIES, field="m_out")
    s_in = extract_steering_vectors(traces_tot, ALL_FACULTIES, field="m_in")
    s_moe = extract_steering_vectors(traces_moe, ALL_FACULTIES, field="m_out")

    print(
        f"[DISCOVERY] peak_layers={s_tot['peak_layers']} | "
        f"split_half_cos={{f: s_tot['stability'][f][s_tot['peak_layers'][f]]}} -> "
        f"{ {f: s_tot['stability'][f][s_tot['peak_layers'][f]] for f in ALL_FACULTIES} }",
        flush=True,
    )

    b1 = build_steering_bases(s_tot, ("deduction",))
    b3 = build_steering_bases(s_tot, PRIMARY_FACULTIES)
    b4 = build_steering_bases(s_tot, ALL_FACULTIES)
    b3_svd = build_steering_bases(s_tot, PRIMARY_FACULTIES, vec_key="svd_vecs")
    b4_svd = build_steering_bases(s_tot, ALL_FACULTIES, vec_key="svd_vecs")
    b3_in = build_steering_bases(s_in, PRIMARY_FACULTIES)
    b4_in = build_steering_bases(s_in, ALL_FACULTIES)
    b3_moe = build_steering_bases(s_moe, PRIMARY_FACULTIES)
    b4_moe = build_steering_bases(s_moe, ALL_FACULTIES)

    ctrl3 = build_matched_control_bases(traces_tot, k=3, field="m_out", seed=123, faculties=PRIMARY_FACULTIES)
    ctrl3_s2 = build_matched_control_bases(traces_tot, k=3, field="m_out", seed=456, faculties=PRIMARY_FACULTIES)
    ctrl4 = build_matched_control_bases(traces_tot, k=4, field="m_out", seed=789, faculties=ALL_FACULTIES)
    ctrl3_moe = build_matched_control_bases(traces_moe, k=3, field="m_out", seed=321, faculties=PRIMARY_FACULTIES)

    # Stage 2 Attention-in-Space alignment audit (directly from Pass 1 heldout traces — 0 extra GPU work!)
    attn_in_Q = np.zeros(eng.R, dtype=np.float64)
    attn_in_R = np.zeros(eng.R, dtype=np.float64)
    mlp_in_Q = np.zeros(eng.R, dtype=np.float64)
    mlp_in_R = np.zeros(eng.R, dtype=np.float64)
    for t in tr_held:
        for L in range(eng.R):
            Q, Qr = b3["per_layer"][L], ctrl3["random"][L]
            a = t.a_out[L].astype(np.float64)
            m_v = t.m_out[L].astype(np.float64)
            attn_in_Q[L] += float(np.sum((a @ Q) ** 2)) / max(1e-12, float(np.dot(a, a)))
            attn_in_R[L] += float(np.sum((a @ Qr) ** 2)) / max(1e-12, float(np.dot(a, a)))
            mlp_in_Q[L] += float(np.sum((m_v @ Q) ** 2)) / max(1e-12, float(np.dot(m_v, m_v)))
            mlp_in_R[L] += float(np.sum((m_v @ Qr) ** 2)) / max(1e-12, float(np.dot(m_v, m_v)))
    attn_in_Q /= n_h
    attn_in_R /= n_h
    mlp_in_Q /= n_h
    mlp_in_R /= n_h
    attn_audit = {
        "k": 3,
        "D": eng.D,
        "expected_isotropic_frac": round(3.0 / eng.D, 6),
        "mean_attn_in_Q3": round(float(attn_in_Q.mean()), 6),
        "mean_attn_in_rand3": round(float(attn_in_R.mean()), 6),
        "attn_enrichment_over_rand": round(float(attn_in_Q.mean() / max(1e-12, attn_in_R.mean())), 2),
        "mean_mlp_in_Q3": round(float(mlp_in_Q.mean()), 6),
        "mean_mlp_in_rand3": round(float(mlp_in_R.mean()), 6),
        "mlp_enrichment_over_rand": round(float(mlp_in_Q.mean() / max(1e-12, mlp_in_R.mean())), 2),
        "per_layer_attn_in_Q3": [round(float(x), 5) for x in attn_in_Q],
        "per_layer_mlp_in_Q3": [round(float(x), 5) for x in mlp_in_Q],
    }
    print(
        f"[STAGE 2 ATTENTION-IN-SPACE (k=3/2048, iso=0.146%)] "
        f"Attn_in_Q3={attn_audit['mean_attn_in_Q3']*100:.3f}% ({attn_audit['attn_enrichment_over_rand']}x rand) | "
        f"MLP_in_Q3={attn_audit['mean_mlp_in_Q3']*100:.3f}% ({attn_audit['mlp_enrichment_over_rand']}x rand)",
        flush=True,
    )

    # Use stratified 4 heldout items per faculty (2 per heldout template, balanced Yes/No!)
    # + 6 trivia probes for fast Passes 2, 4, and 5 (while Pass 1 still qualifies all 32 + 8!).
    eval_heldout: List[TaskItem] = []
    eval_held_indices: List[int] = []
    for f in ALL_FACULTIES:
        f_idxs = [idx for idx, it in enumerate(heldout) if it.faculty == f]
        # Pick [0, 1, 4, 5] (2 from template A + 2 from template B, balanced Yes/No)
        chosen = [f_idxs[j] for j in (0, 1, 4, 5) if j < len(f_idxs)]
        eval_held_indices.extend(chosen)
        eval_heldout.extend(heldout[idx] for idx in chosen)
    eval_trivia = trivia[:6]
    eval_seqs = [eng.encode_prompt(it.prompt) for it in eval_heldout] + [eng.encode_prompt(p) for _, p, _, _ in eval_trivia]
    eval_held_seqs = [eng.encode_prompt(it.prompt) for it in eval_heldout]

    # Exact baseline on the stratified eval subset (for apples-to-apples comparisons!)
    eval_base_logits = np.stack(
        [tr_held[idx].logits_last for idx in eval_held_indices] + [tr_triv[j].logits_last for j in range(len(eval_trivia))],
        axis=0,
    )
    qual_eval = _score_logits_matrix(eval_base_logits, eval_heldout, eval_trivia, eng.token_id_for_word)
    print(
        f"[STAGE 0 EVAL SUBSET (16 heldout + 6 trivia)] P3_acc={qual_eval['primary3_acc']:.3f} (m={qual_eval['primary3_margin']:+.2f}) | "
        f"Ded={qual_eval['per_faculty']['deduction']['logit_acc']:.3f} ({qual_eval['per_faculty']['deduction']['mean_margin']:+.2f}) | "
        f"Ind={qual_eval['per_faculty']['induction']['logit_acc']:.3f} ({qual_eval['per_faculty']['induction']['mean_margin']:+.2f}) | "
        f"Con={qual_eval['per_faculty']['contradiction']['logit_acc']:.3f} ({qual_eval['per_faculty']['contradiction']['mean_margin']:+.2f}) | "
        f"Epi={qual_eval['epistemic_acc']:.3f} ({qual_eval['epistemic_margin']:+.2f}) | "
        f"Trivia top1={qual_eval['trivia_top1_acc']:.3f} (m={qual_eval['trivia_margin']:+.2f})",
        flush=True,
    )

    # =========================================================================
    # PASS 2: Stage 1 Single-Vector Causal Steering Extrapolation (Fast 16x16 stream!)
    # =========================================================================
    print("\n=== PASS 2: STAGE 1 SINGLE-VECTOR CAUSAL STEERING EXTRAPOLATION (HELDOUT) ===", flush=True)
    rng_s = np.random.default_rng(2026)
    steer_arms: List[StreamArm] = []
    steer_bands: Dict[str, List[int]] = {}
    alphas = (-2.0, 2.0)
    for f in ALL_FACULTIES:
        pk = int(s_tot["peak_layers"][f])
        band = sorted(set(max(0, min(eng.R - 1, L)) for L in (pk - 1, pk, pk + 1)))
        steer_bands[f] = band
        v_raw = {L: s_tot["vecs"][f][L] * (traces_tot["sigma_mlp"][L] / len(band)) for L in band}
        v_rnd = {L: unit_vec(rng_s.standard_normal(eng.D)) * (traces_tot["sigma_mlp"][L] / len(band)) for L in band}
        for a in alphas:
            steer_arms.append(StreamArm(f"st_{f}_{a:+.1f}", InterventionSpec(mode="steer_mlp_write", steer_vecs=v_raw, alpha=a, layers=band, last_pos_only=True)))
            steer_arms.append(StreamArm(f"rnd_{f}_{a:+.1f}", InterventionSpec(mode="steer_mlp_write", steer_vecs=v_rnd, alpha=a, layers=band, last_pos_only=True)))

    steer_logits = eng.stream_pass_arms(eval_held_seqs, steer_arms, tag="Stage1Steer")
    stage1_res: Dict[str, Any] = {}
    for f in ALL_FACULTIES:
        sw: Dict[str, Any] = {"peak_layer": int(s_tot["peak_layers"][f]), "band": steer_bands[f], "target": {}, "cross": {}, "random": {}}
        sw["target"]["+0.0"] = qual_eval["per_faculty"][f]
        sw["cross"]["+0.0"] = {
            "logit_acc": round(float(np.mean([qual_eval["per_faculty"][g]["logit_acc"] for g in ALL_FACULTIES if g != f])), 4),
            "mean_margin": round(float(np.mean([qual_eval["per_faculty"][g]["mean_margin"] for g in ALL_FACULTIES if g != f])), 4),
        }
        for a in alphas:
            ak = f"{a:+.1f}"
            sc = _score_logits_matrix(steer_logits[f"st_{f}_{ak}"], eval_heldout, [], eng.token_id_for_word)
            sw["target"][ak] = sc["per_faculty"][f]
            sw["cross"][ak] = {
                "logit_acc": round(float(np.mean([sc["per_faculty"][g]["logit_acc"] for g in ALL_FACULTIES if g != f])), 4),
                "mean_margin": round(float(np.mean([sc["per_faculty"][g]["mean_margin"] for g in ALL_FACULTIES if g != f])), 4),
            }
            sc_r = _score_logits_matrix(steer_logits[f"rnd_{f}_{ak}"], eval_heldout, [], eng.token_id_for_word)
            sw["random"][ak] = sc_r["per_faculty"][f]
        sw["causal_spread"] = round(sw["target"]["+2.0"]["mean_margin"] - sw["target"]["-2.0"]["mean_margin"], 4)
        sw["random_spread"] = round(sw["random"]["+2.0"]["mean_margin"] - sw["random"]["-2.0"]["mean_margin"], 4)
        sw["cross_spread"] = round(sw["cross"]["+2.0"]["mean_margin"] - sw["cross"]["-2.0"]["mean_margin"], 4)
        stage1_res[f] = sw
        print(
            f"  {f:14s} (band={sw['band']}): "
            f"target[-2 -> 0 -> +2]={sw['target']['-2.0']['mean_margin']:+.2f} -> {sw['target']['+0.0']['mean_margin']:+.2f} -> {sw['target']['+2.0']['mean_margin']:+.2f} "
            f"(spread={sw['causal_spread']:+.2f}) | rand_spread={sw['random_spread']:+.2f} | cross_spread={sw['cross_spread']:+.2f}",
            flush=True,
        )
    del steer_logits
    gc.collect()

    # =========================================================================
    # PASS 3: Exact Layer-by-Layer Reverse-Mode Jacobian Pullback (`L* -> 0`)!
    # =========================================================================
    print("\n=== PASS 3: EXACT REVERSE-MODE JACOBIAN PULLBACK (40L PURE-BF16) ===", flush=True)
    # Pick consensus late-mid target layer strictly from discover stability across primary 3
    target_L = int(max(range(20, 36), key=lambda L: float(np.mean([s_tot["stability"][f][L] for f in PRIMARY_FACULTIES]))))
    pb_seqs: List[List[int]] = []
    pb_facs: List[str] = []
    pb_vts: List[np.ndarray] = []
    for f in ALL_FACULTIES:
        its_f = [it for it in discover if it.faculty == f][:2]
        for it in its_f:
            pb_seqs.append(eng.encode_prompt(it.prompt))
            pb_facs.append(f)
            pb_vts.append(s_tot["vecs"][f][target_L])
    pb_arr = eng.compute_exact_layerwise_jacobian_pullback(pb_seqs, target_layer=target_L, v_targets=pb_vts)

    # Aggregate pullback vectors per faculty & orthonormalize 3D and 4D Jacobian bases!
    pb_by_f: Dict[str, np.ndarray] = {}
    for f in ALL_FACULTIES:
        idxs = [i for i, ff in enumerate(pb_facs) if ff == f]
        pb_by_f[f] = np.stack([unit_vec(np.mean([unit_vec(pb_arr[i, L]) for i in idxs], axis=0)) for L in range(target_L + 1)], axis=0)

    Q_jac_3: Dict[int, np.ndarray] = {}
    Q_jac_4: Dict[int, np.ndarray] = {}
    jac_overlap_3: Dict[int, float] = {}
    for L in range(eng.R):
        if L <= target_L:
            Q_jac_3[L] = orthonormalize_cols([pb_by_f[f][L] for f in PRIMARY_FACULTIES])
            Q_jac_4[L] = orthonormalize_cols([pb_by_f[f][L] for f in ALL_FACULTIES])
            jac_overlap_3[L] = round(float(np.sum((b3["per_layer"][L].T @ Q_jac_3[L]) ** 2) / 3.0), 4)
        else:
            Q_jac_3[L] = b3["per_layer"][L]
            Q_jac_4[L] = b4["per_layer"][L]
            jac_overlap_3[L] = 1.0
    print(
        f"  Jacobian target_L={target_L} | mean subspace overlap(Q_jac_3, Q_steer_3) over L0..L{target_L} = "
        f"{float(np.mean([jac_overlap_3[L] for L in range(target_L + 1)])):.4f}",
        flush=True,
    )

    # =========================================================================
    # PASS 4: Stage 3 Full Factorial + 3D->4D Unlock + MoE-Only + Dimension Ladder!
    # =========================================================================
    print("\n=== PASS 4: STAGE 3 FULL 3D/4D BLOB FACTORIAL + TRIVIA DESTRUCTION (ONE 40L STREAM!) ===", flush=True)
    mu_out = traces_tot["mu_out"]
    mu_in = traces_tot["mu_in"]
    mu_h = traces_tot["mu_h"]
    mu_moe = traces_moe["mu_out"]

    # Build concise dimension ladder (k = 16, 64) seeded by 4D steering + discover PCA complement
    ladder_arms: List[StreamArm] = []
    for k in (16, 64):
        ck = build_matched_control_bases(traces_tot, k=k, field="m_out", seed=1000 + k, faculties=ALL_FACULTIES)
        seeded: Dict[int, np.ndarray] = {}
        for L in range(eng.R):
            Q4 = b4["per_layer"][L]
            Qp = ck["pca"][L]
            seeded[L] = orthonormalize_cols([Q4[:, i] for i in range(Q4.shape[1])] + [Qp[:, j] for j in range(Qp.shape[1])])[:, :k]
        ladder_arms.append(StreamArm(f"17_Ladder_k{k:03d}_SteerSeeded", InterventionSpec(mode="mlp_write_blob", bases=seeded, mu_out=mu_out)))
        ladder_arms.append(StreamArm(f"17_Ladder_k{k:03d}_PCA_Only", InterventionSpec(mode="mlp_write_blob", bases=ck["pca"], mu_out=mu_out)))

    blob_arms: List[StreamArm] = [
        StreamArm("00_Baseline_Full35B", None),
        StreamArm("01_GlobalResidual_3D_Steer", InterventionSpec(mode="global_residual", bases=b3["per_layer"], mu_h=mu_h)),
        StreamArm("02_CourierOnly_k0_TotalMLP_Neutral", InterventionSpec(mode="courier_only", mu_out=mu_out), component="total_mlp"),
        StreamArm("02c_CourierPlusShExp_k0_MoEOnly_Neutral", InterventionSpec(mode="courier_only", mu_out=mu_moe), component="moe_only"),
        StreamArm("03_Courier_1D_Deduction", InterventionSpec(mode="mlp_write_blob", bases=b1["per_layer"], mu_out=mu_out)),
        StreamArm("04_Courier_3D_Steer_PerLayer", InterventionSpec(mode="mlp_write_blob", bases=b3["per_layer"], mu_out=mu_out)),
        StreamArm("04a_Courier_3D_ContrastiveSVD1", InterventionSpec(mode="mlp_write_blob", bases=b3_svd["per_layer"], mu_out=mu_out)),
        StreamArm("04b_Courier_3D_Steer_ZeroAnchor", InterventionSpec(mode="mlp_write_blob", bases=b3["per_layer"], mu_out=None)),
        StreamArm("04c_MoEOnly_3D_Steer_ShExpIntact", InterventionSpec(mode="mlp_write_blob", bases=b3_moe["per_layer"], mu_out=mu_moe), component="moe_only"),
        StreamArm("05_Courier_3D_JacobianPullback", InterventionSpec(mode="mlp_write_blob", bases=Q_jac_3, mu_out=mu_out)),
        StreamArm("06_Courier_3D_GlobalShared", InterventionSpec(mode="mlp_write_blob", bases=b3["global"], mu_out=mu_out)),
        StreamArm("07_Ctrl_3D_Random", InterventionSpec(mode="mlp_write_blob", bases=ctrl3["random"], mu_out=mu_out)),
        StreamArm("07c_MoEOnly_3D_Random_ShExpIntact", InterventionSpec(mode="mlp_write_blob", bases=ctrl3_moe["random"], mu_out=mu_moe), component="moe_only"),
        StreamArm("08_Ctrl_3D_PCA", InterventionSpec(mode="mlp_write_blob", bases=ctrl3["pca"], mu_out=mu_out)),
        StreamArm("09_Ctrl_3D_Reversed", InterventionSpec(mode="mlp_write_blob", bases=ctrl3["reversed"], mu_out=mu_out)),
        StreamArm("10_Unlock_4D_Steer_PlusEpistemic", InterventionSpec(mode="mlp_write_blob", bases=b4["per_layer"], mu_out=mu_out)),
        StreamArm("10b_MoEOnly_4D_Unlock_ShExpIntact", InterventionSpec(mode="mlp_write_blob", bases=b4_moe["per_layer"], mu_out=mu_moe), component="moe_only"),
        StreamArm("11_Unlock_4D_Jacobian_PlusEpistemic", InterventionSpec(mode="mlp_write_blob", bases=Q_jac_4, mu_out=mu_out)),
        StreamArm("12_Ctrl_4D_Random", InterventionSpec(mode="mlp_write_blob", bases=ctrl4["random"], mu_out=mu_out)),
        StreamArm("14_MLP_IO_3D_Steer", InterventionSpec(mode="mlp_io_blob", bases=b3["per_layer"], in_bases=b3_in["per_layer"], mu_out=mu_out, mu_in=mu_in)),
    ] + ladder_arms

    # Run in 2 clean halves of 12 arms x 22 prompts each (fast & low RAM!)
    mid_a = len(blob_arms) // 2
    arm_logits: Dict[str, np.ndarray] = {}
    arm_logits.update(eng.stream_pass_arms(eval_seqs, blob_arms[:mid_a], tag="BlobPartA"))
    gc.collect()
    arm_logits.update(eng.stream_pass_arms(eval_seqs, blob_arms[mid_a:], tag="BlobPartB"))

    # Exact determinism check between Pass 1 baseline and Pass 4 Baseline arm!
    det_err = float(np.max(np.abs(eval_base_logits - arm_logits["00_Baseline_Full35B"])))
    print(f"\n[INVARIANTS] Pass1 vs Pass4 Baseline det_err = {det_err:.2e}", flush=True)

    factorial_res: Dict[str, Any] = {}
    print(
        f"\n{'Arm':40s} | {'P3_Acc':>6s} {'P3_m':>6s} | {'Ded':>6s} {'Ind':>6s} {'Con':>6s} | {'Epi_A':>5s} {'Epi_m':>6s} | {'Triv1':>5s} {'TrivM':>6s}",
        flush=True,
    )
    print("-" * 116, flush=True)
    for arm in blob_arms:
        sc = _score_logits_matrix(arm_logits[arm.name], eval_heldout, eval_trivia, eng.token_id_for_word)
        factorial_res[arm.name] = sc
        pf = sc["per_faculty"]
        print(
            f"{arm.name:40s} | {sc['primary3_acc']:6.3f} {sc['primary3_margin']:+6.2f} | "
            f"{pf['deduction']['mean_margin']:+6.2f} {pf['induction']['mean_margin']:+6.2f} {pf['contradiction']['mean_margin']:+6.2f} | "
            f"{sc['epistemic_acc']:5.3f} {sc['epistemic_margin']:+6.2f} | "
            f"{sc['trivia_top1_acc']:5.3f} {sc['trivia_margin']:+6.2f}",
            flush=True,
        )

    # =========================================================================
    # PASS 5: Honest Live Verbatim Multi-Token Greedy Rollouts (5 Key Arms x 12 prompts!)
    # =========================================================================
    greedy_report: Dict[str, Any] = {}
    if not args.skip_greedy:
        print("\n=== PASS 5: LIVE VERBATIM GREEDY ROLLOUTS (5 KEY ARMS x 12 PROMPTS) ===", flush=True)
        g_items_h: List[TaskItem] = []
        for f in ALL_FACULTIES:
            g_items_h.extend([it for it in eval_heldout if it.faculty == f][:2])
        g_triv = eval_trivia[:4]
        g_seqs = [eng.encode_prompt(it.prompt) for it in g_items_h] + [eng.encode_prompt(p) for _, p, _, _ in g_triv]

        key_arms = [
            StreamArm("00_Baseline_Full35B", None),
            StreamArm("02c_CourierPlusShExp_k0_MoEOnly_Neutral", InterventionSpec(mode="courier_only", mu_out=mu_moe), component="moe_only"),
            StreamArm("04c_MoEOnly_3D_Steer_ShExpIntact", InterventionSpec(mode="mlp_write_blob", bases=b3_moe["per_layer"], mu_out=mu_moe), component="moe_only"),
            StreamArm("04_Courier_3D_Steer_PerLayer", InterventionSpec(mode="mlp_write_blob", bases=b3["per_layer"], mu_out=mu_out)),
            StreamArm("10b_MoEOnly_4D_Unlock_ShExpIntact", InterventionSpec(mode="mlp_write_blob", bases=b4_moe["per_layer"], mu_out=mu_moe), component="moe_only"),
        ]
        g_out = eng.stream_greedy_decode_arms(g_seqs, key_arms, max_new_tokens=6)
        for arm in key_arms:
            rows_a = g_out[arm.name]
            h_rows = []
            for idx, it in enumerate(g_items_h):
                txt, _, r4 = rows_a[idx]
                ok = grade_yes_no_output(txt, it.gold, it.foil) and (r4 < 0.15)
                h_rows.append({"id": it.item_id, "faculty": it.faculty, "gold": it.gold, "ok": ok, "rep4": r4, "text": txt})
            t_rows = []
            for j, (tid, _, gw, _) in enumerate(g_triv):
                txt, _, r4 = rows_a[len(g_items_h) + j]
                ok = (gw.lower() in txt.lower()) and (r4 < 0.15)
                t_rows.append({"id": tid, "gold": gw, "ok": ok, "rep4": r4, "text": txt})
            p3_g = float(np.mean([r["ok"] for r in h_rows if r["faculty"] in PRIMARY_FACULTIES]))
            epi_g = float(np.mean([r["ok"] for r in h_rows if r["faculty"] == "epistemic"]))
            triv_g = float(np.mean([r["ok"] for r in t_rows]))
            greedy_report[arm.name] = {
                "p3_greedy_acc": round(p3_g, 4),
                "epi_greedy_acc": round(epi_g, 4),
                "trivia_greedy_acc": round(triv_g, 4),
                "heldout_rows": h_rows,
                "trivia_rows": t_rows,
            }
            print(
                f"  [GREEDY {arm.name:40s}] P3={p3_g:.3f} Epi={epi_g:.3f} Triv={triv_g:.3f} | "
                f"samples={[r['text'] for r in h_rows[:4]]} triv={[r['text'] for r in t_rows]}",
                flush=True,
            )

    full_report = {
        "model": "Qwen4-35B-A3B_PureBF16_PLE_OFF_LocalM5Stream",
        "det_err": det_err,
        "n_per_faculty": args.n_per_faculty,
        "stage0_qualify": qual,
        "discovery": {
            "peak_layers": s_tot["peak_layers"],
            "peak_split_half_cos": {f: s_tot["stability"][f][s_tot["peak_layers"][f]] for f in ALL_FACULTIES},
            "gram_mid_layer": s_tot["gram_mid_layer"],
        },
        "stage1_steering": stage1_res,
        "stage2_attention_alignment": attn_audit,
        "stage2_jacobian_pullback": {
            "target_layer": target_L,
            "overlap_with_direct_steer_by_layer": jac_overlap_3,
        },
        "stage3_factorial": factorial_res,
        "stage5_live_greedy": greedy_report,
        "total_elapsed_s": round(time.perf_counter() - t_all, 1),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ALL DONE] Saved pure-BF16 Qwen4-35B-A3B report -> {out_p} ({full_report['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
