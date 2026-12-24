"""Low-memory CPU cross-check. BF16 clean prefix, FP32 from L12 onward.
Intervene at the final valid position. Prefixes shared by causality.
"""

import sys
import time
import hashlib
from pathlib import Path
from types import SimpleNamespace, FunctionType
from geometry import HERE, BB, D, S, weight, tensor, sig, np, json

sys.path.insert(0, str(Path.home() / "topia"))
from topia.engine.numpy_ref import NumpyReferenceEngine as Ref, NumpyLayerCache
from topia.engine.numpy_ref import _silu, _sigmoid

CACHE = HERE / "cache"
SRC = HERE.parents[1] / "purification_campaign/out"
INDEX = json.loads((SRC / "model.index.json").read_text())["weight_map"]
cfg = json.loads((BB.parent / "config.json").read_text())["text_config"]
model = SimpleNamespace(
    D=D,
    HC=S,
    eps=1e-6,
    dn_nk=16,
    dn_nv=32,
    dn_dk=128,
    dn_dv=128,
    dn_conv_k=4,
    n_q_heads=16,
    n_kv_heads=2,
    head_dim=256,
    rotary_dim=64,
    rope_theta=cfg["rope_parameters"]["rope_theta"],
    attn_scale=1 / 16,
)


def delta_activation(x):
    # Topia's reference uses the same function for its 3D convolution and
    # its 4D output gate. Only the latter uses the checkpoint's sigmoid.
    if x.ndim == 3 and x.shape[-1] == 8192:
        return _silu(x)
    if (
        x.ndim == 4
        and x.shape[-2:] == (32, 128)
        and cfg["output_gate_type"] == "sigmoid"
    ):
        return _sigmoid(x)
    raise ValueError("Unrecognized DeltaNet activation")


# Local function binding keeps the shared Topia module unchanged.
delta = FunctionType(
    Ref._run_deltanet.__code__,
    dict(Ref._run_deltanet.__globals__, _silu=delta_activation),
)


def mix(i, h, kind):
    def w(k):
        return weight(i, kind + "_hyper_connection." + k)

    return Ref._hc_step(
        model,
        h,
        w("hc_norm").reshape(S, D),
        w("input_mix_weight_down"),
        w("input_mix_weight_up"),
        w("block_inject_weight"),
    )


def attention(i, h, tail):
    # Reuse Topia attention. The last valid item is the only modified position.
    # History is evaluated once per sequence, then expanded across interventions.
    linear = cfg["layer_types"][i] == "linear_attention"
    if linear:
        ld = {
            k: weight(i, "linear_attn." + k)
            for k in ("in_proj_qkv", "in_proj_a", "in_proj_b", "in_proj_z", "out_proj")
        }
        ld.update(
            conv1d_b=None,
            conv1d_w=weight(i, "linear_attn.conv1d").reshape(-1, 4),
            dn_norm=weight(i, "linear_attn.norm"),
        )
        for k in ["A_log", "dt_bias"]:
            ld[k] = tensor(BB, f"model.language_model.layers.{i}.linear_attn." + k)
    else:
        ld = {
            k: weight(i, "self_attn." + k)
            for k in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")
        }

    def run(x, slot, pos):
        if linear:
            return delta(model, ld, x, slot)
        return Ref._run_fullattn(model, ld, x, np.arange(pos, pos + x.shape[1]), slot)

    x, g = mix(i, h, "attn")
    xt, gt = mix(i, tail, "attn")
    outs = []
    for j, n in enumerate(lengths):
        slot = NumpyLayerCache()
        past = run(x[j : j + 1, : n - 1], slot, 0)
        # Single-sequence cached state broadcasts in the reference recurrence.
        for k in ["conv_state", "k_cache", "v_cache"]:
            v = getattr(slot, k)
            if v is not None:
                setattr(slot, k, np.broadcast_to(v, (len(tail), *v.shape[1:])))
        y = run(xt[:, j : j + 1], slot, n - 1)
        if j == 0:
            # A fresh cache-free reference across the entire unmodified first example.
            whole = run(np.concatenate([x[:1, : n - 1], xt[:1, :1]], axis=1), None, 0)
            error = np.linalg.norm(whole[:, -1] - y[:1, 0]) / max(
                np.linalg.norm(whole[:, -1]), 1e-12
            )
            if error > 1e-4:
                raise ValueError(f"cache parity L{i}: {error}")
            parity[i] = float(error)
        outs.append(y[:, 0])
        h[j, : n - 1] += (past[0, :, None, :] * g[j, : n - 1, :, None]).reshape(
            n - 1, -1
        )
    yt = np.stack(outs, axis=1)
    return h, tail + (yt[:, :, None, :] * gt[:, :, :, None]).reshape(tail.shape), xt, yt


def router(i, x, lock_at=None):
    v = x @ weight(i, "mlp.gate").T
    ti = np.argpartition(-v, 7, axis=1)[:, :8]
    if isinstance(lock_at, dict):
        # Post hoc 2x2 on the key-binding example. Only replace the
        # marginal expert at L31, keeping the receiving row's logits.
        offset = lock_at["history"]
        logits = v[offset:]
        order = np.argsort(-logits, axis=1)[:, :9]
        lock_at.update(
            top9=order.tolist(), logits=np.take_along_axis(logits, order, 1).tolist()
        )
        for row, expert in zip(range(-4, 0), (22, 15, 22, 15)):
            if set(order[row, 7:9]) != {15, 22}:
                raise ValueError("L31 marginal pair changed")
            ti[row] = [*order[row, :7], expert]
        lock_at["used"] = ti[offset:].tolist()
        lock_at["margin22_minus15"] = (logits[:, 22] - logits[:, 15]).tolist()
    elif lock_at is not None:
        # Keep the unperturbed expert set for each example. Mixture weights
        # and expert computations still follow each perturbed trajectory.
        clean = ti[lock_at : lock_at + len(lengths)].copy()
        ti[lock_at:] = np.tile(clean, ((len(x) - lock_at) // len(lengths), 1))
    z = np.take_along_axis(v, ti, 1)
    p = np.exp(z - z.max(1, keepdims=True))
    return ti, p / p.sum(1, keepdims=True)


def bank(i, part):
    key = f"model.language_model.layers.{i}.mlp.experts.{part}_proj"
    path = SRC / "weights" / f"{int(INDEX[key].split('-')[1])}.safetensors"
    st = path.stat()
    receipt = CACHE / f"{path.name}.verified"
    digest = path.with_suffix(".sha256").read_text().strip()
    if receipt.read_text() != f"{st.st_ino}:{st.st_size}:{st.st_mtime_ns}:{digest}":
        raise ValueError("unverified bank")
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        spec = json.loads(f.read(size))[key]
    assert spec["dtype"] == "BF16"
    shape = spec["shape"][1:]
    stride = int(np.prod(shape))
    offset = 8 + size + spec["data_offsets"][0]

    def read(e):
        v = np.fromfile(
            path, dtype="<u2", count=stride, offset=offset + 2 * int(e) * stride
        )
        return (v.astype(np.uint32) << 16).view(np.float32).reshape(shape)

    return read


def moe(i, x, controls, lock_at=None):
    ti, tw = router(i, x, lock_at)
    gu, down = bank(i, "gate_up"), bank(i, "down")
    y = np.zeros_like(x)
    activ = np.empty((len(x), 8, 512), dtype="f")
    for e in np.unique(ti):
        r, k = np.where(ti == e)
        g, u = np.split(x[r] @ gu(e).T, 2, axis=1)
        act = g * sig(g) * u
        activ[r, k] = act
        y[r] += (act @ down(e).T) * tw[r, k, None]
    if controls:
        score = np.abs(activ * tw[:, :, None]).reshape(len(x), -1)
        thresh = np.partition(score, -320, axis=1)[:, -320]
        masked = activ * (score >= thresh[:, None]).reshape(activ.shape)
        dynamic = np.zeros_like(x)
        for e in np.unique(ti):
            r, k = np.where(ti == e)
            dynamic[r] += (masked[r, k] @ down(e).T) * tw[r, k, None]
        extra = {"dynamic": dynamic[-len(lengths) :]}
        ti, tw, activ = [a[-len(lengths) :] for a in [ti, tw, activ]]
        q = np.load(CACHE / "basis12.npz")["high"]
        for e in np.unique(ti):
            r, k = np.where(ti == e)
            a, b = np.split(gu(e), 2)
            w = down(e)
            scale = (a * a).sum(1) * (b * b).sum(1)
            mag = scale * (w * w).sum(0)
            score = scale * ((q.T @ w) ** 2).sum(0)
            pre = x[-len(lengths) :][r] @ a.T
            gate = pre * sig(pre)
            soft = np.where(gate > 0, 1.28 * np.tanh(gate / 1.28), gate) * (
                x[-len(lengths) :][r] @ b.T
            )
            act = activ[r, k]

            def add(name, value):
                extra.setdefault(name, np.zeros_like(extra["dynamic"]))[r] += (
                    value @ w.T
                ) * tw[r, k, None]

            add("soft", soft)
            add(
                "gain",
                act
                * (
                    np.linalg.norm(soft, axis=1)
                    / np.maximum(np.linalg.norm(act, axis=1), 1e-10)
                )[:, None],
            )
            for name, order in [
                ("reader", score),
                ("norm", mag),
                ("reverse", -score),
                ("random", np.random.default_rng(418 + int(e)).random(512)),
            ]:
                ranks = np.argsort(np.argsort(-order))
                for width in (256, 128, 64, 40, 24, 16):
                    add(name + str(width), act * (ranks < width))
                    if name == "reader":
                        add("soft" + str(width), soft * (ranks < width))
        return y, ti, extra
    return y, ti, None


def interventions(y):
    q = np.load(CACHE / "basis12.npz")
    c = np.load(CACHE / "coordinates12.npz")
    agg = np.load(CACHE / "aggregate12.npz")
    yield "writer", y @ c["writer"] @ c["writer"].T
    yield "translated", y @ c["encoder"] @ c["decoder"].T
    for k in ["stories_code", "chat_multi"]:
        yield k, y @ agg[k + "_E"] @ agg[k + "_D"].T
        yield k + "_pca", y @ agg[k + "_P"] @ agg[k + "_P"].T
    for k in q:
        p = y @ q[k] @ q[k].T
        yield "keep_" + k, p
        yield "drop_" + k, y - p


def relative(x):
    z = x.reshape(len(x), len(lengths), -1)
    return np.linalg.norm(z - z[:1], axis=-1) / np.maximum(
        np.linalg.norm(z[:1], axis=-1), 1e-12
    )


def head(last):
    def w(k):
        return tensor(
            BB, "model.language_model.hyper_connection_mixer." + k + ".weight"
        )

    vec = Ref._hc_step(
        model,
        last,
        w("hc_norm").reshape(S, D),
        w("input_mix_weight_down"),
        w("input_mix_weight_up"),
        None,
    )[0]
    # Keep <2k rows of the vocabulary matrix live, accumulate log-partitions.
    logz = np.full(vec.shape[:2], -np.inf)
    maximum = logz.copy()
    top = np.zeros_like(logz, dtype=int)
    dif = np.zeros_like(logz)
    for i in range(0, cfg["vocab_size"], 2048):
        proj = tensor(BB, "lm_head.weight", slice(i, i + 2048))
        logits = (
            (vec.reshape(-1, D) @ proj.T).reshape(*vec.shape[:2], -1).astype(np.float64)
        )
        ix = logits.argmax(2)
        mx = logits.max(2)
        top = np.where(mx > maximum, ix + i, top)
        maximum = np.maximum(maximum, mx)
        logz = np.logaddexp(logz, np.logaddexp.reduce(logits, axis=2))
        dif += np.sum(np.exp(logits[:1]) * (logits[:1] - logits), axis=2)
    kl = dif * np.exp(-logz[:1]) + logz - logz[:1]
    assert np.isfinite(kl).all() and abs(kl[1]).max() < 1e-5
    return dict(top=top.tolist(), kl=kl.tolist())


def replay(end=19, streams=False, lock=False, transfer=False, binding=False):
    global lengths, parity
    parity = {}
    t = time.monotonic()
    source = json.loads((HERE / "L12_pulse_to19.json").read_text())
    lengths = np.array(list(map(len, source["ids"])))
    # Only use a prefix bound to the exact tokenization of the pulse run.
    prefix = CACHE / source["prefix"]
    if hashlib.sha256(prefix.read_bytes()).hexdigest() != source["prefix_sha"]:
        raise ValueError("Wrong prefix for source IDs")
    all_h = tensor(prefix, "h")
    if transfer:
        # Interior position in four unrelated plain-text prefixes (no chat template).
        assert streams and all_h.shape[0] == len(lengths) + 4
        h = all_h[:4, :10].copy()
        lengths = np.full(4, 10)
    else:
        h = all_h[-len(lengths) :].copy()
    if binding:
        assert not (transfer or lock or streams)
        h, lengths = h[2:3], lengths[2:3]
    last = h[np.arange(len(h)), lengths - 1][None].copy()
    delta = None
    history = np.arange(h.shape[1])[None, :] < lengths[:, None] - 1
    result = dict(
        output_gate=cfg["output_gate_type"],
        precision="BF16 prefix to L11, FP32 CPU replay",
        ple=False,
        source_sha=hashlib.sha256(prefix.read_bytes()).hexdigest(),
        layers={},
    )
    for i in range(12, end + 1):
        h, a, read, attn = attention(i, h, last)
        if i > 12:
            direct = mix(i, last[:1] + delta, "attn")[0]
        xx, gg = mix(i, h, "mlp")
        z, g = mix(i, a, "mlp")
        n = history.sum()
        x = np.concatenate([xx[history], z.reshape(-1, D)])

        def w(k):
            return weight(i, "mlp.shared_expert." + k + "_proj")

        v = x @ w("gate").T
        sh = ((v * sig(v) * (x @ w("up").T)) @ w("down").T) * sig(
            x @ weight(i, "mlp.shared_expert_gate").T
        )
        policy = n if lock and i > 12 else None
        if binding and i == 31:
            policy = result["L31"] = {"history": int(n)}
        y, idx, dynamic = moe(i, x, i == 12 and not (streams or binding), policy)
        h[history] += ((sh[:n] + y[:n])[:, None, :] * gg[history][:, :, None]).reshape(
            n, -1
        )
        shared = sh[n:].reshape(z.shape)
        routed = y[n:].reshape(z.shape)
        last = a + ((shared + routed)[:, :, None, :] * g[:, :, :, None]).reshape(
            a.shape
        )
        if i == 12:
            variants = dict(base=last, identity=last.copy())
            zero = a + (shared[:, :, None, :] * g[:, :, :, None]).reshape(a.shape)
            variants["zero"] = zero
            diff = (last - zero).reshape(1, len(lengths), S, D)
            for j in range(4):
                one = (diff * (np.arange(S) == j)[None, None, :, None]).reshape(a.shape)
                variants["remove" + str(j)] = last - one
                variants["only" + str(j)] = zero + one
            if binding:
                stream3 = last - variants["remove3"]
                variants = dict(
                    base=last,
                    identity=last.copy(),
                    zero=zero,
                    remove3=variants["remove3"],
                    half=last - 0.5 * stream3,
                    three_quarters=last - 0.25 * stream3,
                    five_quarters=last + 0.25 * stream3,
                    one_and_half=last + 0.5 * stream3,
                    double=last + stream3,
                    # The final four arms force the marginal expert at L31.
                    clean22=last.copy(),
                    clean15=last.copy(),
                    removed22=variants["remove3"].copy(),
                    removed15=variants["remove3"].copy(),
                )
            elif streams:
                # Subtract exactly the same vector in each stream. This can exceed
                # a stream's own write, so also measure the opposite sign.
                matched = (
                    routed[:, :, None, :]
                    * np.linalg.norm(g, axis=2)[:, :, None, None]
                    * 0.10
                )
                for j in range(S):
                    perturb = (
                        matched * (np.arange(S) == j)[None, None, :, None]
                    ).reshape(a.shape)
                    variants["minus" + str(j)] = last - perturb
                    variants["plus" + str(j)] = last + perturb
            else:
                for k, u in [*dynamic.items(), *interventions(routed[0])]:
                    variants[k] = a + (
                        (shared + u)[:, :, None, :] * g[:, :, :, None]
                    ).reshape(a.shape)
            names = list(variants)
            last = np.concatenate(list(variants.values()))
            delta = last - last[:1]
            result["arms"] = names
            result["injection"] = (
                np.linalg.norm(delta, axis=2) / np.linalg.norm(delta[2], axis=1)
            ).tolist()
        else:
            row = {
                k: relative(v)
                for k, v in dict(
                    read=read,
                    direct=direct,
                    attention=attn,
                    residual=last,
                    mlp=z,
                    shared=shared,
                    moe=routed,
                ).items()
            }
            ids = idx[n:].reshape(len(names), len(lengths), 8)
            row["swaps"] = 8 - (ids[:, :, :, None] == ids[:1, :, None, :]).any(3).sum(2)
            for k, v in row.items():
                if not np.isfinite(v).all() or v[1].max() > 1e-4:
                    raise ValueError((i, k, v[1]))
            result["layers"][i] = {k: v.tolist() for k, v in row.items()}
        if i == 19 and not lock and not streams and not binding:
            result["elapsed"] = time.monotonic() - t
            result["parity"] = parity
            (HERE / "L12_cpu_to19.json").write_text(json.dumps(result, allow_nan=False))
        print(i, round(time.monotonic() - t, 2), flush=True)
    if end == 39:
        result["head"] = head(last)
    result["parity"] = parity
    result["elapsed"] = time.monotonic() - t
    label = "matched" if streams else "cpu"
    if binding:
        label = "factorial"
        result["dev_index"] = 2
    if transfer:
        label += "_transfer"
    if lock:
        label += "_locked"
        assert all(not np.any(v["swaps"]) for v in result["layers"].values())
    (HERE / f"L12_{label}_to{end}.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--end", type=int, choices=range(13, 40), default=19)
    parser.add_argument("--streams", action="store_true")
    parser.add_argument("--lock", action="store_true")
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--binding", action="store_true")
    replay(**vars(parser.parse_args()))
