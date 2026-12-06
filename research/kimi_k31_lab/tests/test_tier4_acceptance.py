"""Tier 4: Real-World Acceptance Gate Scenarios (5 scenarios across F1..F9)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from .fixtures_and_validators import (
    SPRINT2_ALL_AUDITED_FILES,
    resolve_sprint2_artifacts,
    validate_ast_policy_for_file,
    validate_gemini_policy,
    validate_git_hygiene,
    validate_png_file,
    validate_sprint2_report,
    validate_stage1_json,
    validate_stage2_json,
    validate_stage3_json,
)

pytestmark = [pytest.mark.tier4]


def _load_required_json(path: Path | None, label: str) -> dict:
    if path is None or not path.exists():
        pytest.fail(f"[MISSING ARTIFACT] Required live {label} JSON not found under research/kimi_k31_lab/out/")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.feature("F6")
@pytest.mark.feature("F7")
@pytest.mark.feature("F8")
def test_T4_01_unseen_reasoning_parity_and_trivia_collapse(target_root: Path):
    """Scenario 1: Live Stage-1 & Stage-3 JSONs prove 100% unseen reasoning parity & trivia collapse."""
    arts = resolve_sprint2_artifacts(target_root)
    s1 = _load_required_json(arts["stage1"], "Stage 1 Microscope")
    s3 = _load_required_json(arts["stage3"], "Stage 3 3-Arm Certification")

    e1 = validate_stage1_json(s1)
    assert not e1, f"Stage 1 gate failed:\n" + "\n".join(e1)
    e3 = validate_stage3_json(s3)
    assert not e3, f"Stage 3 unseen parity & trivia collapse gate failed:\n" + "\n".join(e3)


@pytest.mark.feature("F3")
@pytest.mark.feature("F4")
@pytest.mark.feature("F8")
def test_T4_02_same_size_matched_control_separation_failure(target_root: Path):
    """Scenario 2: Same-Size Matched Control matches exact budget & DC/TF32=False but fails separation."""
    arts = resolve_sprint2_artifacts(target_root)
    s3 = _load_required_json(arts["stage3"], "Stage 3 3-Arm Certification")
    errs = validate_stage3_json(s3)
    assert not errs, f"Stage 3 matched-control gate failed:\n" + "\n".join(errs)

    arms = s3.get("arms", s3)
    core = arms.get("pure_cut_reasoning_core") or arms.get("carved_reasoning_core")
    ctrl = arms.get("same_size_matched_control") or arms.get("matched_control")
    assert core is not None and ctrl is not None
    assert core["transcripts"] != [] and ctrl["transcripts"] != []


@pytest.mark.feature("F2")
@pytest.mark.feature("F3")
@pytest.mark.feature("F4")
@pytest.mark.feature("F7")
@pytest.mark.feature("F8")
def test_T4_03_pure_cut_bit_exact_mxfp4_shield_and_determinism_integrity(target_root: Path):
    """Scenario 3: Live Stage-2 & Stage-3 JSONs prove 93 layers finite, bit-exact MXFP4, shields, 0.0 det/reload."""
    arts = resolve_sprint2_artifacts(target_root)
    s2 = _load_required_json(arts["stage2"], "Stage 2 93-Layer Atlas & Export")
    s3 = _load_required_json(arts["stage3"], "Stage 3 3-Arm Certification")

    e2 = validate_stage2_json(s2)
    assert not e2, f"Stage 2 integrity & shield gate failed:\n" + "\n".join(e2)
    e3 = validate_stage3_json(s3)
    assert not e3, f"Stage 3 determinism/zero-HF-download gate failed:\n" + "\n".join(e3)


@pytest.mark.feature("F1")
@pytest.mark.feature("F3")
@pytest.mark.feature("F4")
@pytest.mark.feature("F6")
@pytest.mark.feature("F7")
@pytest.mark.feature("F8")
def test_T4_04_lab_wide_zero_leakage_and_ast_method_compliance(target_root: Path):
    """Scenario 4: Full lab-wide AST audit enforces zero probing, zero coarsening/merging, TF32=False, zero leakage."""
    lab = target_root / "research" / "kimi_k31_lab"
    violations = []
    for fname in SPRINT2_ALL_AUDITED_FILES:
        violations.extend(validate_ast_policy_for_file(lab / fname))
    assert not violations, f"Lab-wide AST method compliance failed:\n" + "\n".join(violations)


@pytest.mark.feature("F1")
@pytest.mark.feature("F9")
def test_T4_05_deliverables_plain_english_report_and_git_hygiene(target_root: Path):
    """Scenario 5: GEMINI.md lock, valid Sprint-2 PNGs, 3-Check Claim Gate report, and clean feat/kimi-k31-fast-lab git."""
    g_errs = validate_gemini_policy(target_root / "GEMINI.md")
    assert not g_errs, f"GEMINI.md policy errors:\n" + "\n".join(g_errs)

    arts = resolve_sprint2_artifacts(target_root)
    pngs = arts["pngs"] or []
    assert len(pngs) >= 2, f"[MISSING ARTIFACT] Expected >= 2 Sprint-2 PNG figures in out/, found {len(pngs)}"
    for p in pngs:
        p_errs = validate_png_file(p)
        assert not p_errs, f"Visual validation failed for {p}: {p_errs}"

    raw_jsons = []
    for k in ("stage1", "stage2", "stage3"):
        p = arts[k]
        if p is not None and p.exists():
            raw_jsons.append(json.loads(p.read_text(encoding="utf-8")))
    assert len(raw_jsons) == 3, "[MISSING ARTIFACT] Stage 1/2/3 JSONs must all exist for report 3-Check Claim Gate"

    rp = arts["report"]
    if rp is None or not rp.exists():
        pytest.fail("[MISSING ARTIFACT] Missing research/kimi_k31_lab/SPRINT-2-PURE-CUT-REPORT.md")
    r_errs = validate_sprint2_report(rp, raw_jsons)
    assert not r_errs, f"Report validation failed:\n" + "\n".join(r_errs)

    git_errs = validate_git_hygiene(target_root)
    assert not git_errs, f"Git hygiene validation failed:\n" + "\n".join(git_errs)
