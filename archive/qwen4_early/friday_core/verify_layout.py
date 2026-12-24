"""Replay B's final seven unsaved layers in their original transposed memory layout."""

import json
from resources import admit

if __name__ == "__main__":
    admit()
    import numpy as np
    import calibration as cal
    import base as b
    from check import research_logits
    from precision import deployment_precision

    mx = b.mx
    mx.set_cache_limit(128 << 20)
    path = cal.ROOT / "weights" / "B.safetensors"
    model, manifest = b.load_cold_standalone_mlx_rcm(path)
    tok, remap, *_ = cal.build()

    def layout(transposed):
        for op in model.core_ops[29:]:
            w = op.down
            if transposed:
                op.down = mx.contiguous(w.transpose(0, 2, 1)).transpose(0, 2, 1)
            else:
                op.down = mx.contiguous(w)
            op._dn_T = mx.swapaxes(op.down, -1, -2)
            assert mx.array_equal(op.down, w).item()

    def compare(a, z):
        return dict(
            differing=int(np.sum(a != z)),
            max_abs=float(np.max(abs(a - z))),
            rel_l2_max=float(
                np.max(
                    np.linalg.norm(a - z, axis=1)
                    / np.maximum(np.linalg.norm(z, axis=1), 1e-9)
                )
            ),
            top1_matches=int((a.argmax(1) == z.argmax(1)).sum()),
        )

    ref = research_logits(model, remap, tok)
    layout(True)
    original = research_logits(model, remap, tok)
    report = {"fused_layout_replay": compare(original, ref)}
    layout(False)
    report["canonical_layout"] = compare(research_logits(model, remap, tok), ref)
    with deployment_precision():
        deployed = research_logits(model, remap, tok)
        layout(True)
        report["deployment_layout_replay"] = compare(
            research_logits(model, remap, tok), deployed
        )
        layout(False)
        report["canonical_deployment"] = compare(
            research_logits(model, remap, tok), deployed
        )
    print(report)
    (cal.ROOT / "out/B.layout.json").write_text(json.dumps(report, indent=2))
