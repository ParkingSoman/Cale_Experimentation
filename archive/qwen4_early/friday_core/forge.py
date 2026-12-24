"""Controlled 36-layer Qwen4 extraction. No runtime changes or gradient updates."""

from pathlib import Path
import argparse
import gc
import json
import hashlib
import shutil
import time
import numpy as np
import scipy.linalg as la

import calibration as cal
from resources import guard, admit
from purify import prepare
import base as b
from mlx_rcm_runtime import qwen4_rmsnorm


mx, nn = b.mx, b.nn
BF = mx.bfloat16
D, HC = 2048, 4
KEEP = b.KEEP_36L


def shape(arm, layer_id):
    if arm == "B":
        return 256, 48
    if arm == "C":
        return 128, 96
    if arm != "A":
        raise ValueError(arm)
    # U17D uses the U16 36-layer expert schedule.
    if layer_id <= 5:
        return 160, {0: 72, 1: 32, 4: 72}.get(layer_id, 48)
    if layer_id <= 19:
        return 128, 56 if layer_id in (6, 7, 8, 9, 13, 14, 15, 18, 19) else 40
    if layer_id <= 25:
        return 96, 72 if layer_id in (23, 25) else 48
    return 64, 128 if layer_id in (28, 31, 33, 39) else (
        72 if layer_id in (26, 27, 29, 32, 36) else 48
    )


def count(arm, full_shared=False):
    core = sum(
        (3 * np.prod(shape(arm, layer_id)) + 3 * 768 + 2 * 192) * D for layer_id in KEEP
    )
    backbone = 1385225792
    if arm != "A":
        backbone += (2 * len(KEEP) + 1) * 2 * (8192 * 256 - 128 * (8192 + 256))
    return int(core + backbone + (3 * 512 + 1) * D * full_shared)


def fit(linear, x, rank):
    w = linear.weight
    if w.shape[0] < w.shape[1]:
        y = x.astype(mx.float32) @ w.astype(mx.float32).T
        g = b.mx_to_np((y.T @ y) / len(x), np.float64)
        u = la.eigh((g + g.T) / 2, subset_by_index=[len(g) - rank, len(g) - 1])[1]
        left = mx.array(u[:, ::-1].copy(), dtype=mx.float32)
        right = left.T @ w.astype(mx.float32)
    else:
        xf = x.astype(mx.float32)
        cov = b.mx_to_np((xf.T @ xf) / len(x))
        B, A, _ = b.fit_sigma_weighted_svd_np(b.mx_to_np(w), cov, rank, ridge_frac=0.05)
        left, right = mx.array(B), mx.array(A)
    mod = b.ExactLowRankLinear(left.astype(BF), right.astype(BF))
    mx.eval(mod.A, mod.B)
    return mod


def compress_hc(mod, h):
    x = qwen4_rmsnorm(h, mod.hc_norm_w, eps=mod.eps, group_size=D)
    mod.input_mix_weight_down = fit(mod.input_mix_weight_down, x, 128)
    hid = nn.silu(mod.input_mix_weight_down(x) / float(HC))
    mod.input_mix_weight_up = fit(mod.input_mix_weight_up, hid, 128)


def select(gu, dn, activity, e, c):
    norm = mx.concatenate(
        [
            mx.sum(dn[i : i + 8].astype(mx.float32) ** 2, axis=1)
            for i in range(0, 256, 8)
        ]
    )
    score = np.sqrt(np.maximum(activity, 0) * b.mx_to_np(norm))
    best = np.argsort(-score, axis=1, kind="stable")[:, :c]
    es = np.take_along_axis(score, best, axis=1).sum(1)
    keep = np.sort(np.argsort(-es, kind="stable")[:e])
    col = np.sort(best[keep], axis=1)
    score[keep[:, None], col] = -1
    fb = np.argsort(-score.ravel(), kind="stable")[:768]
    lut = np.full(256, -1, dtype=np.int32)
    lut[keep] = np.arange(e)

    def index(z):
        return mx.array(z.astype(np.int32))

    ii, jj = index(keep[:, None]), index(col)
    u = gu[ii, mx.concatenate([jj, jj + 512], axis=1), :]
    d = mx.contiguous(dn.transpose(0, 2, 1)[ii, jj, :].transpose(0, 2, 1))
    sg, su = (
        gu[index(fb // 512), index(fb % 512)],
        gu[index(fb // 512), index(fb % 512 + 512)],
    )
    mx.eval(u, d, sg, su)
    return u, d, sg, su, index(lut)


def step(layer, h, inv):
    result = [b._layer_attn_step(layer, t, inv, HC, D) for t in h]
    x = mx.concatenate([z[0].reshape(-1, D) for z in result])
    mx.eval(x)
    return result, x


def advance(info, values):
    pos = 0
    out = []
    for x, h, inj, _, _ in info:
        n = x.shape[1]
        update = values[pos : pos + n].reshape(1, n, 1, D) * inj[..., None]
        out.append(h + update.reshape(h.shape))
        pos += n
    assert pos == len(values)
    mx.eval(*out)
    return out


def shared(lay, x):
    return lay.shared_expert(x) if lay.shared_expert is not None else mx.zeros_like(x)


def extract(arm, layer_id, lay, inv, teacher, student, spec, w, val, full_shared=False):
    e, c = shape(arm, layer_id)
    gu, dn = b.weights(layer_id, spec)
    info, xt = step(lay, teacher, inv)
    yt = b._eval_dense_moe_chunked(xt, lay.router_w, gu, dn)
    teacher = advance(info, (yt + shared(lay, xt)).astype(BF))
    del info, xt, yt
    inds = mx.array(np.flatnonzero((~val) & (w > 0)).astype(np.int32))

    def train(rows):
        return mx.concatenate([x[0] for x in rows])[inds]

    if arm == "A":
        compress_hc(lay.attn_hc, train(student))
    if lay.linear_attn is not None:
        a = lay.attn_hc(train(student)[None])[0][0]
        lay.linear_attn.in_proj_z = fit(lay.linear_attn.in_proj_z, a, 192)
    if arm == "A":
        pa = [b._layer_attn_step(lay, t, inv, HC, D)[4] for t in student]
        compress_hc(lay.mlp_hc, train(pa))
        del pa
    info, x = step(lay, student, inv)
    assert len(x) == len(w)
    y, act = b._eval_moe_with_neuron_stats(
        x, lay.router_w, gu, dn, weights_t=w * (~val)
    )
    u, d, sg, su, lut = select(gu, dn, act, e, c)
    del gu, dn, act
    # Fit the residual against the student's actual routing, including dropped mass.
    t, p = b._topk_route_mx(x, lay.router_w)
    dropped = mx.sum(p * (lut[t.astype(mx.int32)] < 0), axis=1)
    loss = float(mx.mean(dropped).item())
    validation_mass = float(np.average(b.mx_to_np(dropped)[val], weights=w[val]))
    if arm == "B" and loss != 0:
        raise RuntimeError("Router lost an expert")
    blank = mx.zeros((D, 768), dtype=BF)
    partial = b.HybridDenseRoutedMoEOp(u, d, sg, su, blank, orig_to_local=lut)
    survivor = b._eval_op_chunked(partial, x, lay.router_w)
    approx = advance(info, (y + shared(lay, x)).astype(BF))
    corr = []
    for record, target, pred in zip(info, teacher, approx):
        inj = record[2].reshape(-1, HC, 1).astype(mx.float32)
        delta = (target.astype(mx.float32) - pred.astype(mx.float32)).reshape(-1, HC, D)
        corr.append((delta * inj).sum(1) / (1e-4 + (inj * inj).sum(1)))
    correction = mx.concatenate(corr)
    yf = y.astype(mx.float32)

    def length(z):
        return mx.sqrt((z * z).sum(-1, keepdims=True) + 1e-12)

    target = yf + 0.25 * correction * mx.minimum(
        1.0, 0.5 * length(yf) / length(correction)
    )
    mx.eval(target)
    del approx, corr, correction
    fallback = (
        nn.silu((x @ sg.T).astype(mx.float32)) * (x @ su.T).astype(mx.float32)
    ).astype(BF)
    nat = None
    sh = lay.shared_expert
    if not full_shared and layer_id >= 4 and sh is not None:
        nat = nn.silu(sh.gate_proj(x)) * sh.up_proj(x)
        if sh.gate_w is not None:
            nat = nat * mx.sigmoid(sh.gate_w(x))
        nat = b.mx_to_np(nat)
    active = w > 0
    a0, b0, fdown, delta, diag = b.solve_anti_overfit_w0_fsh_np(
        b.mx_to_np(x)[active],
        b.mx_to_np(target - survivor.astype(mx.float32))[active],
        w[active],
        b.mx_to_np(fallback)[active],
        None if nat is None else nat[active],
        val_mask=val[active],
        r0=192,
    )
    if delta is not None:
        sh.down_proj.weight = (
            sh.down_proj.weight.astype(mx.float32) + mx.array(delta)
        ).astype(BF)

    def bf(a):
        return mx.array(a.copy(), dtype=BF)

    op = b.HybridDenseRoutedMoEOp(
        u, d, sg, su, bf(fdown), w0_A=bf(a0), w0_B=bf(b0), orig_to_local=lut
    )
    total = b._eval_op_chunked(op, x, lay.router_w) + shared(lay, x)
    student = advance(info, total.astype(BF))
    if not np.isfinite(diag["va_rel_of_res"]) or not mx.all(mx.isfinite(total)).item():
        raise ValueError("Nonfinite layer")
    return (
        op,
        teacher,
        student,
        dict(
            layer=layer_id,
            E=e,
            C=c,
            m_drop=loss,
            m_drop_validation=validation_mass,
            **diag,
        ),
    )


def suspend(path, signature, layers, ops, diags, teacher, student, offset):
    """Save the in-flight tensors only when giving the Mac back to another job."""
    if offset == len(diags):
        return
    tensors = {}
    if offset:
        path = path.with_suffix(f".{offset:02}.safetensors")
    for i, (layer, op) in enumerate(zip(layers, ops)):
        if i < offset:
            continue
        tensors.update(layer.export_tensors(op))
        tensors.update(op.export_tensors(f"core_ops.L{i:02d}"))
    for j, group in enumerate((teacher, student)):
        tensors.update({f"hidden.{j}.{i}": v for i, v in enumerate(group)})
    tmp = path.with_suffix(".part.safetensors")
    need = sum(x.nbytes for x in tensors.values()) + 2 * (1 << 30)
    if shutil.disk_usage(path.parent).free < need:
        print("Insufficient space to extend resume data, retaining prior progress")
        return
    try:
        mx.save_safetensors(
            str(tmp),
            tensors,
            metadata=dict(signature=signature, diags=json.dumps(diags)),
        )
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(path)


def restore(path, signature, cfg, n):
    import mlx_rcm_runtime as rt

    state, diags = {}, []
    for part in path:
        new, meta = mx.load(str(part), return_metadata=True)
        if meta["signature"] != signature:
            raise ValueError("Stale resume file")
        rows = json.loads(meta["diags"])
        if rows[: len(diags)] != diags or len(rows) <= len(diags):
            raise ValueError("Resume layers out of order")
        state.update(new)
        diags = rows
    layers, ops = [], []
    for i, diag in enumerate(diags):
        assert diag["layer"] == KEEP[i]
        layers.append(rt.MlxQwen4Layer(i, state, cfg, BF))
        ops.append(
            rt._instantiate_core_op_mlx(
                "hybrid_dense_routed_moe", f"core_ops.L{i:02d}", state, 8, None, BF
            )
        )
    teacher, student = ([state[f"hidden.{j}.{i}"] for i in range(n)] for j in (0, 1))
    # Keep completed weights lazy until the final forward pass. The active
    # layer only needs the two hidden-state groups, not saved lower layers.
    mx.eval(teacher, student)
    print("Resuming at layer", len(diags), flush=True)
    return layers, ops, diags, teacher, student


def forge(arm, path, limit, full_shared=False, screen=False):
    admit()
    mx.set_cache_limit(256 << 20)
    specfile, tok, remap, data, w, val, key = prepare()
    if not specfile.is_file():
        raise FileNotFoundError(f"Run purify.py first for {key}")
    if path.exists() or path.with_suffix(".manifest.json").exists():
        raise FileExistsError(path)
    resume = path.with_suffix(".resume.safetensors")
    parts = (
        (
            [resume]
            + sorted(path.parent.glob(f"{path.stem}.resume.[0-9][0-9].safetensors"))
        )
        if resume.is_file()
        else []
    )
    saved = sum(part.stat().st_size for part in parts)
    if not limit:
        guard(max(0, 2 * count(arm, full_shared) + 2_000_000 - saved), path.parent)
    spec = mx.load(str(specfile))
    model, cfg = b.load_raw_backbone_mlx()
    if full_shared:
        for block in model.layers:
            if block.self_attn is not None:
                block.self_attn.indexer_tensors.clear()
            if block.shared_expert is None:
                raise ValueError("Expected an intact shared branch")
        del block
    else:
        b.apply_ple_off_sh_stabilization(model)
    ids = mx.array(remap.keep_orig_ids, dtype=mx.int32)
    emb, head = model.embed_mod[ids], model.lm_head_mod[ids]
    mx.eval(emb, head)
    model.embed_mod = b.CompactCoreBPERawEmbedding(
        emb, ids.astype(mx.int64), full_vocab_size=model.V
    )
    model.lm_head_mod = b.CompactCoreBPERawLMHead(
        head, ids.astype(mx.int64), full_vocab_size=model.V
    )
    model.is_core_bpe = True
    teacher = [
        mx.tile(
            model.lookup_embed(mx.array([r["sub"]]), already_sub_ids=True), (1, 1, HC)
        )
        for r in data
    ]
    mx.eval(*teacher)
    student = teacher.copy()
    ops, layers, diags = [], [], []
    config = dict(
        cfg,
        num_hidden_layers=len(KEEP),
        kept_orig_layers=KEEP,
        layer_types=[cfg["layer_types"][layer_id] for layer_id in KEEP],
    )
    signature = hashlib.sha256(
        Path(__file__).read_bytes() + specfile.name.encode() + path.stem.encode()
    ).hexdigest()
    if saved and not limit:
        layers, ops, diags, teacher, student = restore(
            parts, signature, config, len(data)
        )
        for layer_id in KEEP[: len(diags)]:
            model.layers[layer_id] = None
    offset = len(diags)
    for i in range(offset, len(KEEP)):
        layer_id = KEEP[i]
        try:
            guard()
        except RuntimeError:
            if i and not limit:
                suspend(resume, signature, layers, ops, diags, teacher, student, offset)
            raise
        start = time.perf_counter()
        layer = model.layers[layer_id]
        op, teacher, student, diag = extract(
            arm,
            layer_id,
            layer,
            model.inv_freq,
            teacher,
            student,
            spec,
            w,
            val,
            full_shared,
        )
        layer.L = i
        layers.append(layer)
        ops.append(op)
        diags.append(diag)
        b.mx_clear_cache()
        print(
            arm,
            diag,
            round(time.perf_counter() - start, 1),
            "s",
            b.peak_rss_gb(),
            "GiB",
            flush=True,
        )
        if limit and i + 1 == limit:
            return
    if arm == "A":
        ix = mx.array(np.flatnonzero((~val) & (w > 0)).astype(np.int32))
        compress_hc(model.final_mixer, mx.concatenate([x[0] for x in student])[ix])
    del teacher, student, spec
    model.layers, model.core_ops, model.R = layers, ops, len(KEEP)
    model.text_cfg = config
    model.text_cfg["ple_layer_ids"] = []
    guard(max(0, 2 * count(arm, full_shared) + 2_000_000 - saved), path.parent)
    from check import research_logits

    from precision import deployment_precision

    with deployment_precision():
        before = research_logits(model, remap, tok)
    np.save(cal.ROOT / "out" / (path.stem + ".warm.npy"), before)
    if saved:
        # All saved tensors have now been evaluated, including router maps.
        mx.eval(model.export_backbone_tensors())
        for i, core in enumerate(ops):
            mx.eval(core.export_tensors(f"core_ops.L{i:02d}"))
        for part in parts:
            part.unlink()
    extra = dict(
        tier=path.stem,
        full_shared=full_shared,
        top_k=8,
        vocab_mode="core_bpe_raw",
        v_sub=len(remap.keep_orig_ids),
        calibration_sha256=key,
        purification=specfile.name,
        layer_diags=diags,
        source_model="Qwen/Qwen4-35B-A3B",
        source_backbone="BF16",
        source_experts="NF4 group 64 reconstructed to BF16",
        training_steps=0,
        quantization="none_pure_bf16",
        end_to_end_unquantized=False,
    )
    if full_shared:
        # Check the untouched BF16 shared tensors for every retained layer.
        source = mx.load(str(cal.KIT / "qwen4_backbone_1.81B_bf16.safetensors"))
        for i, lay in enumerate(layers):
            prefix = f"model.language_model.layers.{KEEP[i]}.mlp."
            branch = lay.shared_expert.export_tensors(prefix)
            assert len(branch) == 4 and all(
                mx.array_equal(val, source[k]).item() for k, val in branch.items()
            )
        del source, branch
        print("All 144 shared tensors match the parent", flush=True)
    if screen:
        from unittest.mock import patch
        import eval_rcm_m5 as suite

        parameters = model.export_backbone_tensors()
        for i, core in enumerate(ops):
            parameters.update(core.export_tensors(f"core_ops.L{i:02d}"))
        actual = sum(
            a.size
            for a in parameters.values()
            if a.dtype in (mx.bfloat16, mx.float32, mx.float16)
        )
        assert actual == count(arm, full_shared)
        print("Screening before staging", actual, flush=True)
        gen = b.MlxQwen4RCM.generate_greedy

        def guarded(obj, *args, **kwargs):
            guard()
            return gen(obj, *args, **kwargs)

        with (
            deployment_precision(),
            patch.object(b.MlxQwen4RCM, "generate_greedy", guarded),
        ):
            scores = suite.evaluate_mlx_model(
                model,
                b.load_qwen4_tokenizer(cal.KIT / "tokenizer"),
                remapper=remap,
                run_ood=False,
                verbose=True,
            )
        scores["extraction"] = dict(
            **extra, params=actual, shared_tensors_equal=144 if full_shared else None
        )
        (cal.ROOT / "out" / (path.stem + ".screen.json")).write_text(
            json.dumps(scores, indent=2)
        )
        print(
            "In memory",
            path.stem,
            scores["arith8"],
            scores["socratic_summary"]["core6"],
            scores["native_tool"]["tool7"],
            scores["glk64"]["buckets"],
        )
        return
    tmp = path.with_suffix(".partial.safetensors")
    man = b.save_cold_standalone_mlx_rcm(tmp, model, extra)
    man["file"] = path.name
    print(
        "Actual BF16 count",
        man["total_real_bf16_params"],
        "projection",
        count(arm, full_shared),
    )
    assert man["total_real_bf16_params"] == count(arm, full_shared)
    tmp.with_suffix(".manifest.json").write_text(json.dumps(man, indent=2))
    del model, ops, layers, op, layer
    gc.collect()
    b.mx_clear_cache()
    cold, _ = b.load_cold_standalone_mlx_rcm(tmp)
    with deployment_precision():
        np.testing.assert_array_equal(before, research_logits(cold, remap, tok))
    tmp.rename(path)
    tmp.with_suffix(".manifest.json").rename(path.with_suffix(".manifest.json"))
    print("Export and cold logits match exactly", path, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=list("ABC"))
    ap.add_argument("--dir", type=Path, default=cal.ROOT / "weights")
    ap.add_argument("--limit", type=int, default=0, choices=range(37))
    ap.add_argument("--full-shared", action="store_true")
    ap.add_argument("--screen", action="store_true")
    args = ap.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    stem = args.arm + ("_full" if args.full_shared else "")
    forge(
        args.arm,
        args.dir / f"{stem}.safetensors",
        args.limit,
        args.full_shared,
        args.screen,
    )
