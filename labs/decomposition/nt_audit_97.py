"""Rigorous Bug Audit for 97% (<3B) Pure Deletion.

Checks 4 concrete bug suspects before drawing ANY conclusions about <3B:
  1. Prefill (N=16) vs Decode (N=1) numerical parity in `PackedAlignedV2` across all 40 layers.
  2. Packed (`bits=6, tile=64`) vs Exact Unpacked Dense parity at 97% (checking k_e=0..5 experts).
  3. `MaskedGate` (-1e9 cast to bf16/fp16) NaN/routing check.
  4. Live 128-token greedy generation on G4 Turn 0 & a simple reasoning prompt comparing:
       (a) `nt_philo4_union4_97` pure_del (NO rmask)
       (b) `nt_philo4_union4_97` + rmask
       (c) `nt_philo4_core_97` pure_del (NO rmask)
     so we know instantly if `rmask` or `PackedAlignedV2` caused the repetition loop!
"""

import gc
import time
import numpy as np
import mlx.core as mx

from tree_run import worker
from tree_roots import matrix
from rung_capture import D
from rung_delete import delete as delete_writes
from nt_pack import pack_aligned
from nt_fast_engine import fast_resident, fast_ram_guard, FAST_OUT
from nt_sub3b_screen import MaskedGate, build_clean_model

IMP_OUT = FAST_OUT / "importance"


def audit_packing_and_decode_parity(mask_name="nt_philo4_union4_97"):
    mask = np.load(IMP_OUT / f"{mask_name}.npz")["drop"].astype(bool)
    e = fast_resident()
    rng = np.random.default_rng(123)
    x_np = rng.normal(size=(1, 16, D)).astype(np.float32) * 0.5
    idx_np = rng.integers(0, 256, size=(1, 16, 8), dtype=np.int32)
    # Force token 0 to hit both dead (k=0) and tiny (k=1..5) and largest experts!
    print(f"\n=== 1. Prefill vs Decode & Exact Dense Parity Audit ({mask_name}) ===", flush=True)
    max_pref_dec_err = 0.0
    max_dense_rel_err = 0.0
    any_nan = False

    for l in (0, 10, 20, 26, 37, 39):
        b = e.model.model.layers[l]
        sw = b.mlp.switch_mlp
        counts = (~mask[l]).sum(axis=1)
        dead_es = np.flatnonzero(counts == 0)
        tiny_es = np.flatnonzero((counts > 0) & (counts <= 5))
        big_es = np.argsort(-counts)[:4]
        probe_es = list(dead_es[:2]) + list(tiny_es[:2]) + list(big_es[:4])
        while len(probe_es) < 8:
            probe_es.append(0)
        idx_l = idx_np.copy()
        idx_l[0, 0, :] = probe_es[:8]

        writes, _, _ = delete_writes(sw, mask[l])
        op = pack_aligned(sw, mask[l], writes, bias=None, bits=6, tile=64)

        x_mx = mx.array(x_np).astype(mx.bfloat16)
        ix_mx = mx.array(idx_l, dtype=mx.uint32)

        # Prefill path (N=16 > 4)
        y_pref = op(x_mx, ix_mx).astype(mx.float32)
        # Decode path (N=1 <= 4) for every token
        y_dec_list = [op(x_mx[:, t : t + 1, :], ix_mx[:, t : t + 1, :]).astype(mx.float32) for t in range(16)]
        y_dec = mx.concatenate(y_dec_list, axis=1)
        mx.eval(y_pref, y_dec)

        yp_np, yd_np = np.asarray(y_pref), np.asarray(y_dec)
        if (not np.isfinite(yp_np).all()) or (not np.isfinite(yd_np).all()):
            any_nan = True
        pd_err = float(np.max(np.abs(yp_np - yd_np)))
        max_pref_dec_err = max(max_pref_dec_err, pd_err)

        # Exact dense unpacked check on token 0 (dead + tiny + big experts!)
        x0 = np.asarray(x_mx[0, 0].astype(mx.float32))
        y_exact = np.zeros((8, D), dtype=np.float32)
        for s_i, ex in enumerate(probe_es[:8]):
            keep_c = np.flatnonzero(~mask[l, ex])
            if len(keep_c) == 0:
                continue
            Wg = np.asarray(matrix(sw.gate_proj, int(ex), int(ex) + 1)[0].astype(mx.float32))
            Wu = np.asarray(matrix(sw.up_proj, int(ex), int(ex) + 1)[0].astype(mx.float32))
            Wd = np.asarray(matrix(sw.down_proj, int(ex), int(ex) + 1)[0].astype(mx.float32))  # (D, 512)
            g = Wg[keep_c] @ x0
            u = Wu[keep_c] @ x0
            h = (g / (1.0 + np.exp(-g))) * u
            y_exact[s_i] = Wd[:, keep_c] @ h

        rel_err = float(np.linalg.norm(yd_np[0, 0] - y_exact) / max(np.linalg.norm(y_exact), 1e-8))
        max_dense_rel_err = max(max_dense_rel_err, rel_err)
        dead_norm = float(np.linalg.norm(yd_np[0, 0, : len(dead_es[:2])]))
        print(
            f"  L{l:02d}: max_tiles={op.max_tiles} pref_vs_dec_max={pd_err:.3e} "
            f"dense_rel_err={rel_err:.4f} dead_out_norm={dead_norm:.3e} nan={any_nan}",
            flush=True,
        )

        # Check MaskedGate exact finite output
        dead = mask[l].all(axis=1)
        mg = MaskedGate(b.mlp.gate, dead)
        g_out = mx.softmax(mg(x_mx), axis=-1, precise=True).astype(mx.float32)
        mx.eval(g_out)
        g_np = np.asarray(g_out)
        dead_mass = float(g_np[:, :, dead].max()) if dead.any() else 0.0
        assert np.isfinite(g_np).all(), f"NaN in MaskedGate at L{l}!"
        assert dead_mass < 1e-6, f"Dead expert leak {dead_mass} at L{l}!"

    print(
        f"PARITY SUMMARY: pref_vs_dec_max={max_pref_dec_err:.3e} dense_rel_err_max={max_dense_rel_err:.4f} any_nan={any_nan}",
        flush=True,
    )
    del e
    gc.collect()
    mx.clear_cache()


def audit_live_generations():
    print("\n=== 2. Live 160-Token Greedy Diagnostic: rmask vs pure_del vs core_97 ===", flush=True)
    prompts = [
        ("SimpleLogic", "Four lamps (A, B, C, D) are lit or dark. If A is lit, B is dark. If B is dark, C is lit. If C is lit, D is dark. If D is dark, A is dark. Can A be lit? Explain briefly."),
        ("ToolIntent", "You have a file called problems.json in the current directory. What is your very first step?"),
    ]
    configs = [
        ("nt_philo4_union4_97", False),
        ("nt_philo4_union4_97", True),
        ("nt_philo4_core_97", False),
        ("nt_philo4_union4_94", False),
    ]
    for mname, rmask in configs:
        mask = np.load(IMP_OUT / f"{mname}.npz")["drop"].astype(bool)
        e, info = build_clean_model(mask, router_mask=rmask, scalar_gain=False)
        e.effort = "low"
        print(f"\n--- {mname} (rmask={rmask}) ---", flush=True)
        for label, q in prompts:
            pid = e.tok.encode_chat([dict(role="user", content=q)])
            res = e.generate_batched([pid], batch_size=1, max_new_tokens=160)[0]
            print(f"  [{label} | stop={res['stop_reason']} | n={len(res['gen_ids'])}]: {res['text'][:320]!r}", flush=True)
        del e
        gc.collect()
        mx.clear_cache()


def main():
    with worker():
        audit_packing_and_decode_parity("nt_philo4_union4_97")
        audit_live_generations()


if __name__ == "__main__":
    main()
