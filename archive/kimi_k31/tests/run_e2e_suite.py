#!/usr/bin/env python3
"""Standalone CLI runner for the Kimi K3.1 Pro Sprint-2 E2E Verification & Certification Suite.

Usage:
  research/clean/curves/.venv/bin/python research/kimi_k31_lab/tests/run_e2e_suite.py \
    --mode {suite,acceptance,all,self_verify} [--target-root PATH] [--out PATH] [--require-artifacts]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import pytest

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.kimi_k31_lab.tests.fixtures_and_validators import (  # noqa: E402
    apply_feature_mutation,
    build_compliant_mock_workspace,
    evict_lab_modules,
)


class ResultRecorder:
    """Lightweight pytest plugin capturing per-tier and per-feature outcomes."""

    def __init__(self) -> None:
        self.records: List[Dict[str, Any]] = []
        self._item_features: Dict[str, List[str]] = {}

    def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
        for item in items:
            fids = [
                str(m.args[0])
                for m in item.iter_markers(name="feature")
                if m.args
            ]
            if fids:
                self._item_features[item.nodeid] = fids

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when == "call" or (report.when == "setup" and report.failed):
            tier = "unknown"
            features: List[str] = list(self._item_features.get(report.nodeid, []))
            for kw in getattr(report, "keywords", {}):
                if kw in ("tier1", "tier2", "tier3", "tier4"):
                    tier = kw
            nodeid = report.nodeid
            if "test_tier1_" in nodeid:
                tier = "tier1"
            elif "test_tier2_" in nodeid:
                tier = "tier2"
            elif "test_tier3_" in nodeid:
                tier = "tier3"
            elif "test_tier4_" in nodeid:
                tier = "tier4"
            # Infer feature tag from test name if present (e.g. T1_F3_02)
            for fid in ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9"):
                if f"_{fid}_" in nodeid and fid not in features:
                    features.append(fid)
            self.records.append(
                {
                    "nodeid": nodeid,
                    "outcome": report.outcome,
                    "duration_s": round(float(report.duration), 4),
                    "tier": tier,
                    "features": features,
                }
            )


def _run_pytest_once(
    *,
    mode: str,
    target_root: Path,
    basetemp: Path,
    stop_on_first_fail: bool = False,
    quiet: bool = False,
) -> Dict[str, Any]:
    prev_mode = os.environ.get("KIMI_E2E_MODE")
    prev_root = os.environ.get("KIMI_E2E_TARGET_ROOT")
    os.environ["KIMI_E2E_MODE"] = mode
    os.environ["KIMI_E2E_TARGET_ROOT"] = str(target_root.resolve())
    evict_lab_modules()

    files = {
        "suite": [
            str(TESTS_DIR / "test_tier1_features.py"),
            str(TESTS_DIR / "test_tier2_boundaries_and_integrity.py"),
            str(TESTS_DIR / "test_tier3_integration.py"),
        ],
        "acceptance": [
            str(TESTS_DIR / "test_tier4_acceptance.py"),
        ],
        "all": [
            str(TESTS_DIR / "test_tier1_features.py"),
            str(TESTS_DIR / "test_tier2_boundaries_and_integrity.py"),
            str(TESTS_DIR / "test_tier3_integration.py"),
            str(TESTS_DIR / "test_tier4_acceptance.py"),
        ],
    }[mode]

    rec = ResultRecorder()
    args = [*files, f"--basetemp={basetemp}", "-p", "no:cacheprovider"]
    if stop_on_first_fail:
        args.append("-x")
    if quiet:
        args.append("-q")
    else:
        args.append("-v")

    try:
        rc = int(pytest.main(args, plugins=[rec]))
    finally:
        if prev_mode is None:
            os.environ.pop("KIMI_E2E_MODE", None)
        else:
            os.environ["KIMI_E2E_MODE"] = prev_mode
        if prev_root is None:
            os.environ.pop("KIMI_E2E_TARGET_ROOT", None)
        else:
            os.environ["KIMI_E2E_TARGET_ROOT"] = prev_root
        evict_lab_modules()

    totals = {"total": 0, "passed": 0, "failed": 0, "skipped": 0}
    by_tier: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0, "failed": 0, "skipped": 0})
    by_feature: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0, "failed": 0, "skipped": 0})
    failed_nodes: List[str] = []

    for r in rec.records:
        outc = r["outcome"]
        totals["total"] += 1
        totals[outc] = totals.get(outc, 0) + 1
        t = r["tier"]
        by_tier[t]["total"] += 1
        by_tier[t][outc] = by_tier[t].get(outc, 0) + 1
        for fid in r["features"]:
            by_feature[fid]["total"] += 1
            by_feature[fid][outc] = by_feature[fid].get(outc, 0) + 1
        if outc != "passed":
            failed_nodes.append(r["nodeid"])

    if totals["skipped"] > 0 or totals["failed"] > 0:
        rc = 1 if rc == 0 else rc

    return {
        "exit_code": rc,
        "totals": totals,
        "by_tier": dict(sorted(by_tier.items())),
        "by_feature": dict(sorted(by_feature.items())),
        "failed_nodes": failed_nodes,
    }


def _print_summary(mode: str, target_root: Path, res: Dict[str, Any], elapsed_s: float) -> None:
    print("\n" + "=" * 72)
    print(f"Kimi K3.1 Pro Sprint-2 E2E Suite | mode={mode} | target={target_root}")
    print("=" * 72)
    t = res["totals"]
    print(f"Totals: total={t['total']}  passed={t['passed']}  failed={t['failed']}  skipped={t['skipped']}  elapsed={elapsed_s:.2f}s")
    print("\nBy Tier:")
    for tier, counts in res["by_tier"].items():
        print(f"  {tier:8s}: total={counts['total']:3d}  passed={counts['passed']:3d}  failed={counts['failed']:3d}  skipped={counts['skipped']:3d}")
    if res["by_feature"]:
        print("\nBy Feature:")
        for fid, counts in res["by_feature"].items():
            print(f"  {fid:4s}: total={counts['total']:3d}  passed={counts['passed']:3d}  failed={counts['failed']:3d}")
    if res.get("self_verify"):
        sv = res["self_verify"]
        print(f"\nSelf-Verify: compliant_passed={sv['compliant_passed']}")
        for mid, caught in sv["mutations_caught"].items():
            print(f"  {mid:6s}: caught={caught['caught']} ({caught.get('caught_by', '')})")
    print("=" * 72)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Kimi K3.1 Pro Sprint-2 Opaque-Box E2E Test Suite")
    ap.add_argument("--mode", choices=["suite", "acceptance", "all", "self_verify"], required=True)
    ap.add_argument("--target-root", default=str(REPO_ROOT), help="Target workspace root")
    ap.add_argument("--out", default=None, help="Optional JSON summary output path")
    ap.add_argument("--require-artifacts", action="store_true", help="Assert live Stage 1-3 artifacts exist")
    args = ap.parse_args()

    t0 = time.time()
    target_root = Path(args.target_root).resolve()
    if args.require_artifacts:
        os.environ["KIMI_E2E_REQUIRE_ARTIFACTS"] = "1"

    with tempfile.TemporaryDirectory(prefix="kimi_e2e_run_") as tmp_s:
        tmp_dir = Path(tmp_s)
        mpl_dir = tmp_dir / "mpl"
        mpl_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(mpl_dir)

        if args.mode in ("suite", "acceptance", "all"):
            res = _run_pytest_once(
                mode=args.mode,
                target_root=target_root,
                basetemp=tmp_dir / "basetemp",
                stop_on_first_fail=False,
                quiet=False,
            )
            payload = {
                "mode": args.mode,
                "target_root": str(target_root),
                "exit_code": res["exit_code"],
                "totals": res["totals"],
                "by_tier": res["by_tier"],
                "by_feature": res["by_feature"],
                "failed_nodes": res["failed_nodes"],
                "elapsed_sec": round(time.time() - t0, 3),
            }
        else:
            # self_verify: compliant workspace + M_F1..M_F9 mutations
            compliant_root = tmp_dir / "compliant_ws"
            build_compliant_mock_workspace(compliant_root)
            comp_res = _run_pytest_once(
                mode="all",
                target_root=compliant_root,
                basetemp=tmp_dir / "bt_compliant",
                stop_on_first_fail=False,
                quiet=False,
            )
            compliant_ok = (
                comp_res["exit_code"] == 0
                and comp_res["totals"]["skipped"] == 0
                and comp_res["totals"]["failed"] == 0
                and comp_res["totals"]["total"] >= 107
            )

            mutations_caught: Dict[str, Any] = {}
            all_caught = True
            for mid in ("M_F1", "M_F2", "M_F3", "M_F4", "M_F5", "M_F6", "M_F7", "M_F8", "M_F9"):
                mut_root = tmp_dir / f"mut_{mid}"
                shutil.copytree(compliant_root, mut_root)
                apply_feature_mutation(mut_root, mid)
                mres = _run_pytest_once(
                    mode="all",
                    target_root=mut_root,
                    basetemp=tmp_dir / f"bt_{mid}",
                    stop_on_first_fail=True,
                    quiet=True,
                )
                caught = mres["exit_code"] != 0 and len(mres["failed_nodes"]) >= 1
                if not caught:
                    all_caught = False
                mutations_caught[mid] = {
                    "caught": caught,
                    "caught_by": mres["failed_nodes"][0] if mres["failed_nodes"] else None,
                }

            overall_rc = 0 if (compliant_ok and all_caught) else 1
            payload = {
                "mode": "self_verify",
                "target_root": str(compliant_root),
                "exit_code": overall_rc,
                "totals": comp_res["totals"],
                "by_tier": comp_res["by_tier"],
                "by_feature": comp_res["by_feature"],
                "failed_nodes": comp_res["failed_nodes"],
                "self_verify": {
                    "compliant_passed": compliant_ok,
                    "all_mutations_caught": all_caught,
                    "mutations_caught": mutations_caught,
                },
                "elapsed_sec": round(time.time() - t0, 3),
            }

        _print_summary(args.mode, Path(payload["target_root"]), payload, payload["elapsed_sec"])
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return int(payload["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
