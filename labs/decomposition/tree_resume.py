"""Allow the resident pack and transient pageouts to settle before starting generation."""

import gc
import sys
import time
import numpy as np
import mlx.core as mx
import admission
import tree_transport
from tree_run import worker, steady, evaluate, END


def settled(e, name, until):
    gc.collect()
    mx.clear_cache()
    start = time.time()
    if "warm" in sys.argv[2:]:
        # Pay the first 512-token prefill allocation before timing decode.
        # Discard the cache. No task inputs or generation enter this warmup.
        steady()
        ids = np.load(tree_transport.ROOT / "roots.npy").reshape(-1)
        cache = e.model.make_cache()
        for a, b in [(0, 512), (512, 808), (808, 809)]:
            y = e.model(mx.array(ids[None, a:b]), cache=cache, logits_to_keep=1).logits
            mx.eval(y)
            print("prefill warmup", b, e.stats(), flush=True)
            if admission.pressure() > 2:
                raise RuntimeError("critical pressure during prefill")
        del y, cache
        for layer in e.model.model.layers:
            layer.mlp.switch_mlp.calls = 0
            if name == "global-dual":
                layer.mlp.shared_expert.down_proj.calls = 0
        gc.collect()
        mx.clear_cache()
    for i in range(8):
        steady()
        _, sw, _ = admission.state()
        time.sleep(4)
        head, after, _ = admission.state()
        print("settle MiB", head >> 20, (after - sw) >> 20, flush=True)
        if after == sw and head >= 1280 << 20:
            break
    return evaluate(e, name, until=min(END, until + time.time() - start))


if __name__ == "__main__":
    with worker():
        tree_transport.evaluate = settled
        tree_transport.run(sys.argv[1])
