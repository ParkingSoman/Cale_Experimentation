"""Apply the separate Pathways development interview to a frozen local model."""

import argparse
from pathlib import Path
import sys
import calibration as cal
from resources import admit, guard
from package_model import digest


def run(path):
    admit()
    from topia.engine.mlx_engine import MLXTopiaEngine
    import mlx.core as mx

    sys.path.insert(0, str(cal.LAB / "pathways"))
    import probes

    mx.set_cache_limit(128 << 20)
    tok = cal.load_topia_tokenizer(
        path.parent / "tokenizer"
        if (path.parent / "tokenizer").is_dir()
        else cal.KIT / "tokenizer"
    )
    model = MLXTopiaEngine(path)

    def generate(chats, cap):
        guard()
        (chat,) = chats
        ids = tok.encode_chat(chat, reasoning_effort="off", add_generation_prompt=True)
        if tok.decode(model._remap_prompt_ids(ids)) != tok.decode(ids):
            raise ValueError("Lossy prompt")
        g = model.generate(
            ids, max_new_tokens=cap, temperature=0, stop_ids=tok.stop_ids
        )
        return [
            (
                tok.decode(g.token_ids, skip_special_tokens=True).strip(),
                len(g.token_ids),
                len(g.token_ids) == cap,
            )
        ]

    label = digest(path)
    rows = probes.evaluate(
        generate, cal.ROOT / "out" / f"{path.stem}.interview.json", label
    )
    print(sum(row["status"] == "pass" for row in rows), len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    run(ap.parse_args().path.resolve())
