"""Keep the original router arithmetic. Replace removed expert outputs with zero or a surviving neighbor."""

from contextlib import contextmanager
import numpy as np
from surgery import survivors
from native_routes import intervene


def routing(weight, keep, mode, compact):
    # Lookups indexed by the unmodified router. Removed bank rows are never read.
    import mlx.core as mx

    dst = np.full(256, -1, dtype=np.int32)
    dst[keep] = np.arange(len(keep)) if compact else keep
    missing = dst < 0
    if mode in ("zero", "rescale"):
        dst[missing] = dst[keep[0]]
    elif mode == "neighbor":
        # Use the nearest retained gate by cosine similarity, not any test outputs.
        w = np.asarray(weight.astype(mx.float32))
        u = w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-12)
        nearest = np.argmax(u[missing] @ u[keep].T, axis=1)
        dst[missing] = dst[np.asarray(keep)[nearest]]
    else:
        raise ValueError(mode)
    return mx.array(dst, dtype=mx.uint32), mx.array(missing)


def substitute(bank, weight, keep, mode, compact):
    import mlx.core as mx

    dst, missing = routing(weight, keep, mode, compact)

    def dispatch(x, indices):
        out = bank(x, dst[indices])
        if mode == "rescale":
            # Preserve the original top-eight slot identities. Redistribute missing
            # probability mass across surviving active experts only.
            score = mx.take_along_axis(
                (x @ weight.T).astype(mx.float32), indices, axis=-1
            )
            weights = mx.softmax(score, axis=-1)
            mask = missing[indices]
            live = mx.where(mask, 0.0, weights).sum(-1, keepdims=True)
            return mx.where(
                mask[..., None],
                mx.zeros_like(out),
                out / mx.maximum(live[..., None], 1e-5),
            ).astype(out.dtype)
        if mode == "zero":
            return mx.where(missing[indices][..., None], mx.zeros_like(out), out)
        return out

    return dispatch


@contextmanager
def trial(e, cut, mode):
    if mode == "compact":
        with intervene(e, cut):
            yield
        return
    changed = []
    try:
        for i, keep in enumerate(survivors(cut)):
            if not cut[i]:
                continue
            layer = e.model.layers[i].mlp
            changed.append((layer, layer.switch_mlp))
            layer.switch_mlp = substitute(
                layer.switch_mlp, layer.gate.weight, keep, mode, False
            )
        yield
    finally:
        for obj, value in changed:
            obj.switch_mlp = value


def restore_router(e, root, receipt):
    import mlx.core as mx

    mode = receipt.get("mode", "compact")
    if mode == "compact":
        return
    extra = mx.load(str(root / "retained-routers.safetensors"))
    cut = receipt["cut"]
    for i, keep in enumerate(survivors(cut)):
        if not cut[i]:
            continue
        layer = e.model.layers[i].mlp
        full = mx.concatenate(
            [layer.gate.weight, extra[f"language_model.retained.{i}.weight"]], axis=0
        )
        reorder = mx.array(np.argsort(keep + cut[i]).astype(np.int32))
        layer.gate.weight = full[reorder]
        layer.num_experts = 256
        mx.eval(layer.gate.weight)
        layer.switch_mlp = substitute(
            layer.switch_mlp, layer.gate.weight, keep, mode, True
        )
