"""Run the existing local battery with deployment rounding and host admission checks."""

import json
from pathlib import Path
import sys
from unittest.mock import patch
from resources import admit, guard

if __name__ == "__main__":
    admit()
    import base
    from precision import deployment_precision
    import eval_rcm_m5 as suite

    path = Path(sys.argv[1]).resolve()
    parity = Path(__file__).parent / "out" / (path.stem + ".parity.json")
    receipt = json.loads(parity.read_text())
    if not receipt["parity"] or Path(receipt["path"]) != path:
        raise SystemExit("Complete check.py first")
    import hashlib

    base.mx.set_cache_limit(128 << 20)
    saved = parity.with_name(path.stem + ".generations.json")
    replies = json.loads(saved.read_text()) if saved.is_file() else {}
    generate = base.MlxQwen4RCM.generate_greedy

    def guarded(model, *args, **kwargs):
        guard()
        key = hashlib.sha256(
            str(
                (
                    path.stat().st_mtime_ns,
                    list(args[0]),
                    kwargs["max_new_tokens"],
                    sorted(kwargs["stop_ids"]),
                )
            ).encode()
        ).hexdigest()
        if key not in replies:
            replies[key] = generate(model, *args, **kwargs)
            saved.write_text(json.dumps(replies))
        return replies[key]

    sys.argv = [
        suite.__file__,
        "--ckpt",
        str(path),
        "--out",
        str(parity.with_name(path.stem + ".m5.json")),
    ]
    with (
        deployment_precision(),
        patch.object(base.MlxQwen4RCM, "generate_greedy", guarded),
    ):
        suite.main()
