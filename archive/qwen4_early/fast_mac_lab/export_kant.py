"""Offline weight-only export. No task execution, prompt responses or Python examples."""

import argparse
import json
from pathlib import Path

import numpy as np

from kant_capture import OUT, SITES, check_identity, digest, open_teacher, save_json
from kant_metrics import GATES, read_axis
from kant_pairs import KANT_AXES


def qualified(root):
    path = root / "verified.npy"
    if not path.exists():
        raise RuntimeError(
            "No verified directions. All four concepts must qualify first."
        )
    report = json.loads((root / "results.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["checkpoint"] != digest(root.parent / "checkpoint.json"):
        raise RuntimeError("Checkpoint mismatch")
    basis = np.load(path, allow_pickle=False)
    for i, axis in enumerate(KANT_AXES):
        r = report[axis]
        if r["failed"] or not r["restored"]:
            raise RuntimeError(f"Unqualified {axis}")
        for k, limit in GATES.items():
            if not np.isfinite(r[k]) or (
                r[k] > limit if k == "unrelated_loss" else r[k] < limit
            ):
                raise RuntimeError(f"Failed gate {axis} {k}")
        with np.load(root / f"{axis}_candidate.npz") as f:
            if not np.array_equal(f["v"], basis[:, :, i]):
                raise ValueError("Direction changed after qualification")
    if basis.shape != (40, 2048, 4):
        raise ValueError("Expected exactly four named axes throughout")
    return basis


def dual(v):
    if (
        v.shape[-1] not in (2, 4)
        or not np.isfinite(v).all()
        or np.max(np.linalg.cond(v)) > 100
    ):
        raise ValueError("Invalid or ill-conditioned basis")
    inv = np.linalg.pinv(v.astype(np.float64))
    if np.max(np.abs(inv @ v - np.eye(v.shape[-1]))) > 1e-8:
        raise ValueError("Rank or inversion failure")
    return inv.astype(np.float32)


def controls(root):
    cfg = json.loads((root / "frozen.json").read_text())
    training = []
    for axis in KANT_AXES:
        _, x, _ = read_axis(
            root if (root / "train").exists() else root.parent, "train", axis
        )
        training.append(
            x[:, :, SITES.index(cfg[axis]["site"])].reshape(-1, 40, 2048).copy()
        )
        del x
    # Equal presentation of each axis, centered on training examples only.
    pca = []
    for layer in range(40):
        z = np.concatenate([x[:, layer] for x in training])
        z -= z.mean(0)
        _, u = np.linalg.eigh(z @ z.T)
        q, _ = np.linalg.qr(z.T @ u[:, -4:])
        pca.append(q)
    del training
    yield "pca", np.stack(pca)
    for key in ("random", "shuffle"):
        cols = []
        for axis in KANT_AXES:
            with np.load(root / f"{axis}_candidate.npz") as data:
                cols.append(data[key])
        yield key, np.stack(cols, -1)


def project(eng, basis):
    """Column convention. Read z via V, write via V+. The skip is exactly z."""
    import mlx.core as mx

    inv = dual(basis)

    def dense(module):
        return module.dequant_full().astype(mx.float32)

    def read(module):
        return dense(module) @ v

    def write(module):
        return d @ dense(module)

    # Whole vocabulary, no benchmark-specific embedding selection.
    rows = []
    for i in range(0, eng.text_cfg["vocab_size"], 4096):
        ids = mx.arange(i, min(i + 4096, eng.text_cfg["vocab_size"]))
        # Tiny output displacements matter here. Accumulate dictionary products
        # in float64 to avoid device-dependent reduced precision in narrow GEMMs.
        table = np.array(eng.embed.dequant_rows(ids).astype(mx.float32))
        rows.append(mx.array((table @ inv[0].astype(np.float64).T).astype(np.float32)))
    tf = mx.array([eng.token_id_for_word(k) for k in ("True", "False")])
    head = eng.lm_head.dequant_rows(tf).astype(mx.float32)
    # Store both logits for the standalone demonstration. Preserve the existing
    # single margin and numerical convention for qualified four-axis exports.
    if basis.shape[-1] == 2:
        readout = np.array(head).astype(np.float64) @ basis[-1]
    else:
        readout = np.array(head[0] - head[1]) @ basis[-1].astype(np.float64)
    model = {
        "embedding": mx.concatenate(rows),
        "answer": mx.array(readout.astype(np.float32)),
        "inv_freq": eng.inv_freq,
    }
    for i, layer in enumerate(eng.layers):
        v, d = mx.array(basis[i]), mx.array(inv[i])
        sh = layer.shared_expert
        params = dict(
            gate=read(sh.gate_proj),
            up=read(sh.up_proj),
            down=write(sh.down_proj),
            shared=read(sh.gate_w),
            route=layer.router_w.astype(mx.float32) @ v,
        )
        # All expert neurons, never a selected set based on held-out prompts.
        moe = layer.moe
        for key, w, s, b in (
            ("gu", moe.gu_w, moe.gu_s, moe.gu_b),
            ("dn", moe.dn_w, moe.dn_s, moe.dn_b),
        ):
            out = []
            for j in range(0, w.shape[0], 8):
                raw = mx.dequantize(
                    w[j : j + 8],
                    s[j : j + 8],
                    b[j : j + 8],
                    group_size=moe.group_size,
                    bits=moe.bits,
                    mode="affine",
                ).astype(mx.float32)
                out.append((raw @ v if key == "gu" else d @ raw).astype(mx.float16))
                mx.eval(out[-1])
            params[key] = mx.concatenate(out)
        if layer.self_attn is not None:
            a = layer.self_attn
            params.update(
                qg=read(a.q_proj),
                k=read(a.k_proj),
                val=read(a.v_proj),
                out=write(a.o_proj),
                qn=a.q_norm_w,
                kn=a.k_norm_w,
            )
        else:
            a = layer.linear_attn
            qkv = read(a.in_proj_qkv)
            params.update(
                qk=qkv[: 2 * a.key_dim],
                val=qkv[2 * a.key_dim :],
                conv=a._conv1d_w_mlx[: 2 * a.key_dim],
                out=write(a.out_proj),
                a=read(a.in_proj_a),
                b=read(a.in_proj_b),
                z=read(a.in_proj_z),
                norm=a.norm_w,
                decay=a.A_log,
                dt=a.dt_bias,
            )
        mx.eval(params)
        model.update({f"{i}.{k}": w for k, w in params.items()})
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempt", type=int, default=0)
    root = OUT / f"attempt_{ap.parse_args().attempt}"
    basis = qualified(root)
    # Only import the teacher after checking qualification.
    import mlx.core as mx

    eng = open_teacher()
    check_identity(eng)
    records = {}
    for name, v in (("kant", basis), *controls(root)):
        path = root / f"{name}.safetensors"
        weights = project(eng, v)
        mx.save_safetensors(str(path), weights)
        del weights
        records[name] = dict(sha256=digest(path), condition=np.linalg.cond(v).tolist())
    save_json(
        root / "export.json",
        dict(
            arms=records,
            verified=digest(root / "verified.npy"),
            source=digest(Path(__file__)),
        ),
    )
    print("Export complete. Run eval_kant.py in a separate process.")


if __name__ == "__main__":
    main()
