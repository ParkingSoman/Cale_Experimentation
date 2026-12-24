#!/usr/bin/env python3
"""TopiaEngine Adapter & Full-Transcript G1-G6 Runner for Standalone `<3B` Avengers Checkpoints.

Wraps any cold-reloaded `<3B` Avengers checkpoint (`ckpt_av*` on exact `PLE=ON` M5 Fast engine)
as a standard `TopiaEngine` so `/Users/shonusengupta/topia/eval/real_world_gauntlet.py` (`G1-G6`)
runs natively in `single` mode AND dumps FULL verbatim transcripts + workspace artifacts for
honest behavioral inspection (never relying solely on fragile regex pass/fail!).

Usage:
  python3 nt_avengers_topia_adapter.py --self-test
  out/fast/env/bin/python -Bu nt_avengers_topia_adapter.py --ckpt <ckpt_dir> --label av10 --tasks G1_Creative_Animation,G2_System_From_Spec
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
TOPIA_ROOT = THIS_DIR.parents[3] / "topia"
for p in (str(THIS_DIR), str(TOPIA_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from topia.engine.contract import GenerationResult, TopiaEngine  # noqa: E402


class AvengersFastTopiaEngine(TopiaEngine):
    """Adapts an already-installed `Fast` MLX engine (with `SinkFilteredMLPBlock` `<3B` core) to `TopiaEngine`."""

    backend_name: str = "avengers_mlx_ple_on"

    def __init__(
        self,
        fast_engine: Any,
        *,
        label: str,
        ckpt_dir: Optional[Path] = None,
        repeat_loop_k: int = 8,
    ) -> None:
        self.e = fast_engine
        self.label = str(label)
        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir is not None else None
        self.repeat_loop_k = int(repeat_loop_k)

    def new_cache(self, batch_size: int = 1) -> Any:
        return self.e.model.make_cache()

    def forward_logits(self, input_ids: np.ndarray, cache: Optional[Any] = None) -> np.ndarray:
        import mlx.core as mx

        x = mx.array(np.asarray(input_ids, dtype=np.int32))
        c = cache if cache is not None else self.new_cache(batch_size=int(x.shape[0]))
        logits = self.e.model(x, cache=c).logits.astype(mx.float32)
        mx.eval(logits)
        return np.asarray(logits, dtype=np.float32)

    def generate(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 1024,
        stop_ids: Optional[Set[int]] = None,
        temperature: float = 0.0,
        stream_cb: Optional[Callable[[int], None]] = None,
    ) -> GenerationResult:
        pids = [int(x) for x in prompt_ids]
        res = self.e.generate_batched(
            [pids],
            batch_size=1,
            prefill_step_size=4096,
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            repeat_loop_k=self.repeat_loop_k,
        )[0]
        gids = [int(x) for x in res["gen_ids"]]
        if stream_cb is not None:
            for tid in gids:
                stream_cb(tid)
        return GenerationResult(
            token_ids=gids,
            prefill_s=float(res.get("prefill_s", 0.0)),
            decode_s=float(res.get("decode_s", 1e-6)),
            tok_per_s=float(res.get("batch_tok_per_s", 0.0)),
            n_prompt_tokens=len(pids),
            n_gen_tokens=len(gids),
            backend=self.backend_name,
            stopped_by_eos=(res.get("stop_reason") == "eos"),
        )

    def generate_batch(
        self,
        prompts_ids: Sequence[Sequence[int]],
        *,
        max_new_tokens: int = 1024,
        stop_ids: Optional[Set[int]] = None,
        temperature: float = 0.0,
        stream_cb: Optional[Callable[[int, int], None]] = None,
    ) -> List[GenerationResult]:
        out: List[GenerationResult] = []
        for idx, pids in enumerate(prompts_ids):
            cb = (lambda tid, i=idx: stream_cb(i, tid)) if stream_cb is not None else None
            out.append(
                self.generate(
                    pids,
                    max_new_tokens=max_new_tokens,
                    stop_ids=stop_ids,
                    temperature=temperature,
                    stream_cb=cb,
                )
            )
        return out

    def zero_input_max_abs_core_ops(self) -> float:
        return 0.0

    def info(self) -> Dict[str, Any]:
        return {
            "backend": self.backend_name,
            "label": self.label,
            "ckpt_dir": str(self.ckpt_dir) if self.ckpt_dir is not None else None,
            "repeat_loop_k": self.repeat_loop_k,
        }


def run_self_test() -> None:
    print("=== Pure-CPU Self-Test: nt_avengers_topia_adapter.py ===", flush=True)

    class _FakeFast:
        def generate_batched(self, seqs, batch_size, max_new_tokens, **kw):
            assert batch_size == 1 and len(seqs) == 1
            assert kw.get("repeat_loop_k") == 8
            return [
                dict(
                    gen_ids=[11, 22, 33],
                    text="ok",
                    n_gen=3,
                    stop_reason="eos",
                    prefill_s=0.05,
                    decode_s=0.10,
                    batch_tok_per_s=30.0,
                )
            ]

    eng = AvengersFastTopiaEngine(_FakeFast(), label="unit_test")
    streamed: List[int] = []
    r = eng.generate([1, 2, 3, 4], max_new_tokens=64, stream_cb=streamed.append)
    assert r.token_ids == [11, 22, 33] and streamed == [11, 22, 33]
    assert r.stopped_by_eos and r.n_prompt_tokens == 4 and r.n_gen_tokens == 3
    b = eng.generate_batch([[1, 2], [3, 4]], max_new_tokens=32)
    assert len(b) == 2 and b[1].token_ids == [11, 22, 33]
    assert eng.info()["label"] == "unit_test"
    print("  [PASS] AvengersFastTopiaEngine contract verified (generate, generate_batch, stream_cb, info)!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Topia G1-G6 Gauntlet on cold-reloaded <3B Avengers checkpoint")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--label", type=str, default="av_rcm")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tasks", type=str, default="")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--enforce-32k", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    import mlx.core as mx
    from eval.real_world_gauntlet import run_gauntlet
    from nt_backbone_diet import DEFAULT_TOK_JSON, apply_32k_lm_head_mask_mlx, build_32k_core_bpe_keep_ids
    from nt_fast_engine import fast_resident
    from nt_playground_microscope import install_routing_ckpt_selective
    from topia.protocol.tokenizer import load_topia_tokenizer
    from tree_run import worker

    ckpt_dir = Path(args.ckpt)
    assert ckpt_dir.exists(), f"Checkpoint not found: {ckpt_dir}"
    tok_dir = THIS_DIR.parent / "local_mac_lab/kit/tokenizer"
    tok = load_topia_tokenizer(tok_dir if tok_dir.exists() else None)
    tfilt = [x.strip() for x in args.tasks.split(",") if x.strip()] or None

    with worker():
        mx.set_cache_limit(128 << 20)
        e = fast_resident()
        e._ple_off = False
        install_routing_ckpt_selective(e, ckpt_dir, parent_layers=[])
        if args.enforce_32k:
            keep_ids, _ = build_32k_core_bpe_keep_ids(DEFAULT_TOK_JSON, v_sub_target=32768)
            apply_32k_lm_head_mask_mlx(e, keep_ids)
        eng = AvengersFastTopiaEngine(e, label=args.label, ckpt_dir=ckpt_dir, repeat_loop_k=8)
        run_gauntlet(
            eng,
            tok,
            label=args.label,
            seed=args.seed,
            modes=("single",),
            task_filter=tfilt,
            max_steps_override=args.max_steps,
        )
        del e
        gc.collect()
        mx.clear_cache()


if __name__ == "__main__":
    main()
