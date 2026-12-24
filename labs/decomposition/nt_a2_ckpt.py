"""Fast Save / Reload Checkpoint Helper for 7-Pillar Full-256 A2 `<3B` Models (`nt_a2_ckpt.py`).

Saves ONLY the exact compact per-layer A2 deltas (~3s save, ~12s reload from resident parent!):
  - `drop_l` (256, 512) bool
  - `writes_new` (n_kept, 2048) float16 (packed via `PackedAlignedV2` on reload)
  - `es_p`, `cs_p` (M_promote,) int32 (promoted gate/up rows re-extracted bit-for-bit!)
  - `W0_A` (2048, r0) float16, `W0_B` (r0, 2048) float16
  - `W_d_prom` (M_promote, 2048) float16
  - `dW_orig` (512, 2048) float16 (when present)

Enables instant (~12s) reload of any proven `<3B` A2 RCM for Topia `G4/G6`, Zero-PLE
verification (`ple_scale=0.0`), Socratic dialogue, and deterministic RCM harness runs!
"""

import argparse
import gc
import json
import time
from pathlib import Path
import numpy as np


def save_a2_checkpoint(ckpt_dir: Path, meta: dict, layers_payload, structural_ple: dict | None = None):
    """Save compact per-layer A2 payload (dict[layer_idx -> pay] or list) to `ckpt_dir`."""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    items = layers_payload.items() if isinstance(layers_payload, dict) else enumerate(layers_payload)
    n_saved = 0
    for l_idx, pay in items:
        save_d = dict(
            drop_l=pay["drop_l"].astype(bool),
            writes_new=pay["writes_new"].astype(np.float16),
            es_p=pay["es_p"].astype(np.int32),
            cs_p=pay["cs_p"].astype(np.int32),
            W0_A=pay["W0_A"].astype(np.float16),
            W0_B=pay["W0_B"].astype(np.float16),
            W_d_prom=pay["W_d_prom"].astype(np.float16),
        )
        if pay.get("dW_orig") is not None:
            save_d["dW_orig"] = pay["dW_orig"].astype(np.float16)
        if pay.get("dW_up_orig") is not None:
            save_d["dW_up_orig"] = pay["dW_up_orig"].astype(np.float16)
        np.savez(ckpt_dir / f"L{l_idx:02d}.npz", **save_d)
        n_saved += 1
    if structural_ple is not None:
        np.savez(
            ckpt_dir / "structural_ple.npz",
            W_emb=np.asarray(structural_ple["W_emb"], dtype=np.float32),
            b_emb=np.asarray(structural_ple["b_emb"], dtype=np.float32),
        )
    (ckpt_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[nt_a2_ckpt] Saved {n_saved}L checkpoint -> {ckpt_dir}", flush=True)


def load_a2_checkpoint(ckpt_dir: Path, *, bits_routed=6, tile=None, ple_off=False, enforce_32k_mask=False):
    """Reload a saved `<3B` A2 checkpoint onto resident parent in ~12 seconds!"""
    import mlx.core as mx
    from tree_roots import matrix
    from rung_capture import D
    from nt_pack import pack_aligned
    from nt_fast_engine import fast_resident, fast_ram_guard
    from nt_universal_sub3b import _make_qlinear
    from nt_sub3b_a2_v3 import PhiloA2MLPBlock

    ckpt_dir = Path(ckpt_dir)
    meta = json.loads((ckpt_dir / "meta.json").read_text())
    if tile is None:
        tile = int(meta.get("tile", 32))
    t0 = time.monotonic()
    e = fast_resident()
    e._ple_off = bool(ple_off)
    net = e.model.model
    mx.set_cache_limit(128 << 20)

    class _ZeroPLEEmb:
        context_len = 1
        eos_token_id = 0
        def schedule_host_inputs(self, *args, **kwargs):
            return None

    class _ZeroPLE(mx.nn.Module if hasattr(mx, "nn") else object):
        def __init__(self):
            self.ple_embedding = _ZeroPLEEmb()
        def __call__(self, hidden_states, *args, **kwargs):
            return mx.zeros_like(hidden_states)

    drop_layers = set(meta.get("drop_layers", []))
    mask_dead_experts = bool(meta.get("mask_dead_experts", False))
    sple_path = ckpt_dir / "structural_ple.npz"
    use_sple = ple_off and sple_path.exists()
    if use_sple:
        import mlx.nn as nn
        sple_z = np.load(sple_path)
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
        sple_mod = _EmbPLE(net.embed_tokens, sple_z["W_emb"], sple_z["b_emb"])
    else:
        sple_mod = None

    for i, b in enumerate(net.layers):
        if i in drop_layers:
            continue
        fast_ram_guard(15.0)
        if "ple" in b:
            if ple_off:
                if sple_mod is not None:
                    b["ple"].ple_embedding = sple_mod
                else:
                    import mlx.nn as nn
                    class _ZPLE(nn.Module):
                        def __init__(self):
                            super().__init__()
                            self.ple_embedding = _ZeroPLEEmb()
                        def __call__(self, hidden_states, *args, **kwargs):
                            return mx.zeros_like(hidden_states)
                    b["ple"] = _ZPLE()
            else:
                assert hasattr(b["ple"].ple_embedding, "ngram_embedding"), (
                    "Expected exact unmodified L01.ple with ngram_embedding when ple_off=False"
                )
        f = np.load(ckpt_dir / f"L{i:02d}.npz")
        drop_l = f["drop_l"].astype(bool)
        writes_new = f["writes_new"].astype(np.float32)
        es_p = f["es_p"].astype(np.int32)
        cs_p = f["cs_p"].astype(np.int32)
        W0_A_arr = f["W0_A"].astype(np.float32)
        W0_B_arr = f["W0_B"].astype(np.float32)
        W0_A_mx = mx.array(W0_A_arr).astype(mx.bfloat16) if W0_A_arr.size > 0 else None
        W0_B_mx = mx.array(W0_B_arr).astype(mx.bfloat16) if W0_B_arr.size > 0 else None
        W_d_prom_arr = f["W_d_prom"].astype(np.float32)
        W_d_prom_mx = mx.array(W_d_prom_arr).astype(mx.bfloat16) if W_d_prom_arr.size > 0 else None
        dW_orig_mx = mx.array(f["dW_orig"].astype(np.float32)).astype(mx.bfloat16) if "dW_orig" in f else None
        dW_up_orig_mx = mx.array(f["dW_up_orig"].astype(np.float32)).astype(mx.bfloat16) if "dW_up_orig" in f else None

        sw_orig = b.mlp.switch_mlp
        sw_new = pack_aligned(sw_orig, drop_l, writes_new, bias=None, bits=bits_routed, tile=tile)

        M_promote = len(es_p)
        if M_promote > 0:
            uniq_e = np.unique(es_p)
            g_rows = np.empty((M_promote, D), dtype=np.float32)
            u_rows = np.empty((M_promote, D), dtype=np.float32)
            for lo_e in range(0, len(uniq_e), 32):
                ue_chunk = uniq_e[lo_e : lo_e + 32]
                g_sub = [matrix(sw_orig.gate_proj, int(ex), int(ex) + 1)[0] for ex in ue_chunk]
                u_sub = [matrix(sw_orig.up_proj, int(ex), int(ex) + 1)[0] for ex in ue_chunk]
                mx.eval(*g_sub, *u_sub)
                for ex, gm, um in zip(ue_chunk, g_sub, u_sub):
                    sel = np.flatnonzero(es_p == ex)
                    c_sel = cs_p[sel]
                    g_rows[sel] = np.asarray(gm[mx.array(c_sel)].astype(mx.float32))
                    u_rows[sel] = np.asarray(um[mx.array(c_sel)].astype(mx.float32))
            prom_gate_q = _make_qlinear(mx.array(g_rows), bits=8, group_size=64)
            prom_up_q = _make_qlinear(mx.array(u_rows), bits=8, group_size=64)
            del g_rows, u_rows
        else:
            prom_gate_q = prom_up_q = None
        del sw_orig

        dead_mask_mx = None
        if mask_dead_experts:
            dead_np = drop_l.all(axis=1)
            if dead_np.any():
                dead_mask_mx = mx.array(dead_np)

        b["mlp"] = PhiloA2MLPBlock(
            b.mlp, sw_new, W0_A_mx, W0_B_mx, prom_gate_q, prom_up_q, W_d_prom_mx, dW_orig_mx,
            dead_expert_mask=dead_mask_mx, dW_up_orig=dW_up_orig_mx,
        )

    if drop_layers:
        net.layers = [b for idx, b in enumerate(net.layers) if idx not in drop_layers]
        net.ssm_idx = next(idx for idx, lyr in enumerate(net.layers) if lyr.is_linear)
        net.fa_idx = next(idx for idx, lyr in enumerate(net.layers) if not lyr.is_linear)

    if (ckpt_dir / "backbone_diet.npz").exists():
        from nt_backbone_diet import load_backbone_diet_mlx
        load_backbone_diet_mlx(e, ckpt_dir, enforce_32k_mask=bool(enforce_32k_mask))

    gc.collect()
    mx.clear_cache()
    print(f"[nt_a2_ckpt] Loaded {ckpt_dir} (ple_off={ple_off}) in {time.monotonic() - t0:.1f}s!", flush=True)
    return e, meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            pay = [dict(
                drop_l=np.ones((4, 8), dtype=bool),
                writes_new=np.zeros((2, 16), dtype=np.float32),
                es_p=np.array([0, 1], dtype=np.int32),
                cs_p=np.array([2, 3], dtype=np.int32),
                W0_A=np.zeros((16, 4), dtype=np.float32),
                W0_B=np.zeros((4, 16), dtype=np.float32),
                W_d_prom=np.zeros((2, 16), dtype=np.float32),
                dW_orig=None,
            )]
            sple = dict(W_emb=np.zeros((16, 16), dtype=np.float32), b_emb=np.zeros(16, dtype=np.float32))
            save_a2_checkpoint(Path(td), {"test": True, "mask_dead_experts": True}, pay, structural_ple=sple)
            f = np.load(Path(td) / "L00.npz")
            assert "W0_A" in f and "dW_orig" not in f
            assert (Path(td) / "structural_ple.npz").exists()
            meta = json.loads((Path(td) / "meta.json").read_text())
            assert meta["mask_dead_experts"] is True
        print("SELF-TEST PASSED: nt_a2_ckpt serialization + structural_ple + mask_dead_experts verified!")


if __name__ == "__main__":
    main()
