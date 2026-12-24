"""Topia width sweep. Measure a single resident engine and reject mixed-up lanes."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import psutil

from probes import record
from blind import SEALED, MODEL, sha

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[3] / "topia"))
from topia.engine.batch_scheduler import SwarmBatchScheduler, load_best_engine  # noqa: E402
from topia.engine.capacity import HardwareWidthController  # noqa: E402

MIB = 1024**2


def maximum(ram):
    if ram < 12:
        return 2
    if ram < 20:
        return 6
    if ram < 30:
        return 12
    return max(12, int(ram))


class Monitor:
    def __init__(self, engine):
        self.process = psutil.Process()
        self.mx = getattr(engine, "mx", None)
        self.stop = threading.Event()

    def sample(self):
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.available = min(self.available, psutil.virtual_memory().available)

    def run(self):
        while not self.stop.wait(0.005):
            self.sample()

    def __enter__(self):
        if self.mx:
            self.mx.synchronize()
            self.active = self.mx.get_active_memory()
            self.mx.reset_peak_memory()
        self.start = self.peak = self.process.memory_info().rss
        self.available = psutil.virtual_memory().available
        self.thread = threading.Thread(target=self.run)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.sample()
        self.extra = self.peak - self.start
        if self.mx:
            self.mx.synchronize()
            self.extra = max(self.extra, self.mx.get_peak_memory() - self.active)


def benchmark(path, backend, prompts, tokens, repeats, smoke):
    vm = psutil.virtual_memory()
    ram = vm.total / 2**30
    reserve = max(1024 * MIB, vm.total * 0.15)
    if not smoke and vm.available < path.stat().st_size * 1.3 + reserve:
        raise MemoryError("Insufficient headroom for this checkpoint")
    engine = load_best_engine(path, prefer=backend)
    limit = maximum(ram)
    width = HardwareWidthController(
        engine.backend_name, model_mb=path.stat().st_size / MIB, width_override=limit
    )
    runner = SwarmBatchScheduler(engine, width)
    width.set_width(1)
    jobs = [prompts[i % len(prompts)] for i in range(limit)]

    def run(jobs):
        return [
            r.token_ids
            for r in runner.run_workers(jobs, max_new_tokens=tokens, stop_ids=set())
        ]

    expected = run(jobs[: len(prompts)])
    if len(set(map(tuple, expected))) < 2:
        raise RuntimeError("No distinct lanes to check")
    rows = []
    rejected = None
    best = 0.0
    per_lane = 0
    for w in range(1, limit + 1):
        if w > 1 and psutil.virtual_memory().available < reserve + w * per_lane:
            width.narrow_on_pressure()
            break
        width.set_width(w)
        independent = True
        with Monitor(engine) as mem:
            start = time.monotonic()
            for rep in range(repeats):
                order = [(i + rep) % len(expected) for i in range(w)]
                match = [expected[i] for i in order]
                results = run([prompts[i] for i in order])
                if results != match:
                    if w == 1:
                        raise ValueError("Non-deterministic single-worker reference")
                    check = run([prompts[i] for i in reversed(order)])[::-1]
                    independent = False
                    rejected = dict(
                        width=w,
                        order=order,
                        expected=match,
                        actual=results,
                        reversed_order=check,
                        permutation_stable=check == results,
                    )
                    width.set_width(
                        max(rows, key=lambda r: r["aggregate_tps"])["width"],
                        reason="token mismatch",
                    )
                    break
            seconds = time.monotonic() - start
        if not independent:
            break
        per_lane = max(per_lane, mem.extra / w)
        tps = sum(map(len, results)) * repeats / seconds
        rows.append(
            dict(
                width=w,
                seconds=seconds,
                aggregate_tps=tps,
                rss_peak_bytes=mem.peak,
                incremental_peak_bytes=mem.extra,
                incremental_bytes_per_worker=mem.extra / w,
                min_available_bytes=mem.available,
            )
        )
        if mem.available < reserve:
            width.narrow_on_pressure()
            break
        if w > 1 and tps < best * 0.9:
            width.set_width(
                max(rows, key=lambda r: r["aggregate_tps"])["width"],
                reason="throughput",
            )
            break
        best = max(tps, best)
    return dict(
        rejected=rejected,
        synthetic=smoke,
        backend=engine.backend_name,
        ram_gib=ram,
        checkpoint_bytes=path.stat().st_size,
        sha256=sha(path),
        tokens=tokens,
        repeats=repeats,
        selected=width.effective_width(),
        measurements=rows,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--backend", choices=["mlx", "cpp"], required=True)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    if args.tokens < 1 or args.repeats < 2:
        ap.error("Use positive tokens and at least two passes")
    with tempfile.TemporaryDirectory() as tmp:
        if args.smoke:
            import runpy

            fixture = runpy.run_path(
                str(ROOT.parents[3] / "topia/tests/test_hybrid.py")
            )
            path = fixture["hybrid"](Path(tmp) / "mini.safetensors")
            prompts = [[1, 3, 7], [20, 35], [42, 22, 7, 1]]
        else:
            path = MODEL
            lock = json.loads((SEALED / "freeze.json").read_text())
            report = json.loads((SEALED / "report.json").read_text())
            from probes import digest

            if (
                not report["measured_parity"]
                or report["suite"]["freeze"] != digest(lock)
                or sha(path) != lock["hashes"][path.name]
                or sha(path.with_suffix(".manifest.json"))
                != lock["hashes"]["candidate.manifest.json"]
            ):
                raise ValueError("Require measured single-agent parity")
            from topia.protocol.tokenizer import load_topia_tokenizer

            tok = load_topia_tokenizer(ROOT.parent / "local_mac_lab/kit/tokenizer")
            from probes import DEV

            prompts = [
                tok.encode_chat([dict(role="user", content=q)]) for _, q, _ in DEV
            ]
        data = benchmark(
            path, args.backend, prompts, args.tokens, args.repeats, args.smoke
        )
        name = ("fixture_" if args.smoke else "deployment_") + args.backend
        record(ROOT / "out" / (name + ".json"), data)
        print(
            name, "width", data["selected"], "measurements", len(data["measurements"])
        )


if __name__ == "__main__":
    main()
