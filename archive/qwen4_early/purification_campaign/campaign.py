"""Phase entrypoint. Run inside the isolated Colab bundle."""

import argparse
import gc
import hashlib
import json
import os
import sys
from pathlib import Path
from contextlib import contextmanager
import torch

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "us_workspace" if (ROOT / "us_workspace").is_dir() else ROOT
os.environ["QWEN_LAB"] = str(LAB)
os.environ["PATHWAYS_ROOT"] = str(ROOT / "pathways")
for folder in [ROOT / "pathways", ROOT / "rcm_recovery", LAB / "unified_smooth_lab"]:
    sys.path.append(str(folder))
import h100
from bf16_fast_engine import Qwen4BF16Engine, OperatorHooks, enforce_exact_det
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold
from measure_live import make_screen, audit
from probes import record
import bands
import atlas
import compress
import read_edit as purify


@contextmanager
def parent(engine, spec, moe=True, dn=True):
    m = spec["moe_dual_cfgs"] if moe else {}
    d = spec["dn_delta_w"] if dn else {}
    sh = spec["sh_scales"]
    folder = StaticFoldedPAFCContextV3(
        engine, moe_layers=sorted(m), dn_layers=sorted(d), sh_layers=sorted(sh)
    )
    try:
        meta = apply_stage1i_static_fold(
            engine, folder, sh_scales_0123=sh, moe_dual_cfgs=m, dn_delta_w=d
        )
        assert meta["n_moe"] == len(m) and meta["n_dn_folded"] == len(d)
        yield
    finally:
        stats = folder.restore_pristine()
        if not stats["byte_exact_restored"]:
            raise RuntimeError("Pristine source changed")
        print("Pristine restore", stats, flush=True)


@torch.no_grad()
def main(phase, output):
    output.mkdir(parents=True, exist_ok=False)
    spec_file = next((ROOT / "us_out").glob("*oracle_spec.pt"))
    spec = torch.load(spec_file, map_location="cpu", weights_only=True)
    if (
        spec["config_name"] != "N2_DivA122_B130_C135"
        or set(spec["moe_dual_cfgs"]) != set(range(4, 39))
        or len(spec["dn_delta_w"]) != 15
    ):
        raise ValueError("Stage 1N settings mismatch")
    enforce_exact_det(0)

    def digest(p):
        with open(p, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    expected = json.loads((ROOT / "pathways/out/provenance.json").read_text())["files"][
        "/content/us_out/pafc_stage1n_pareto_oracle_spec.pt"
    ]
    record(
        output / "source.json",
        dict(
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            spec=digest(spec_file),
            historical=expected,
            byte_match=digest(spec_file) == expected,
            grader=spec["fingerprints"],
            files={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        ),
    )
    engine = Qwen4BF16Engine(cache_dir=h100.CACHE, ple_enabled=False)
    parents = {
        "stabilized": lambda: parent(engine, spec, False, False),
        "purified": lambda: parent(engine, spec),
    }
    ledger = output / "rows.jsonl"
    labels = set()

    def emit(row):
        if row["label"] in labels:
            raise ValueError(row["label"])
        labels.add(row["label"])
        with ledger.open("a") as f:
            print(json.dumps(row, allow_nan=False, ensure_ascii=False), file=f)
        if len(labels) % 10 == 1 or row.get("kind") in ("review", "live"):
            print(len(labels), row["label"], row.get("live", ""), flush=True)

    def live(hooks, label):
        return audit(engine, hooks, label, output, False)

    if phase == "restore":
        h100.OUT = output / "native_check"
        h100.OUT.mkdir()
        # Includes a cache check, repeated decode and historical native development suite.
        h100.baseline(engine)
        layer = h100.native_ple(engine)
        native = h100.Original(engine, layer)
        audit(engine, native, "parent", output, True)
        assert native.calls > 0
        del native, layer
        gc.collect()
        torch.cuda.empty_cache()
        audit(engine, OperatorHooks(), "no_ple", output, True)
        for name, create in parents.items():
            with create():
                audit(engine, OperatorHooks(), name, output, True)
    else:
        screen = make_screen(engine)
        for name, create in parents.items():
            with create():
                live(OperatorHooks(), name + "_matched")
        if phase == "bands":
            bands.run(engine, screen, emit, parents, output)
            record(
                output / "frontier.json",
                bands.frontier(
                    [json.loads(s) for s in ledger.read_text().splitlines()]
                ),
            )
        elif phase == "atlas":
            atlas.run(engine, screen, emit, parents, live)
            rows = [json.loads(s) for s in ledger.read_text().splitlines()]
            record(output / "paired.json", atlas.paired_effects(rows))
        elif phase == "purify":
            for name, moe, dn in [("moe_only", True, False), ("dn_only", False, True)]:
                with parent(engine, spec, moe, dn):
                    emit(
                        dict(
                            label=name,
                            kind="live",
                            metrics=screen(None),
                            live=live(OperatorHooks(), name),
                        )
                    )
            purify.run(engine, screen, emit, parents, live)
        elif phase == "compress":
            compress.run(engine, screen, emit, parents, live)
    record(output / "done.json", dict(phase=phase, rows=len(labels), sealed=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["restore", "bands", "atlas", "purify", "compress"])
    a = p.parse_args()
    main(a.phase, ROOT / "results" / a.phase)
