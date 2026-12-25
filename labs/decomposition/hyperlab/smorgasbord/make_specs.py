"""Generate deterministic JSON batch specs for all 5 Accordion Smorgasbord experiment waves."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

SPECS_DIR = Path(__file__).parent / "specs"


def write_spec(name: str, rows: List[Dict[str, Any]]) -> Path:
    SPECS_DIR.mkdir(parents=True, exist_ok=True)
    p = SPECS_DIR / f"{name}.json"
    p.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return p


def build_all_specs() -> None:
    all_jev = ["jev_shell", "jev_bug", "jev_router", "jev_entail", "jev_legal", "jev_chess"]

    # -------------------------------------------------------------------------
    # Wave 1: 99.5%-Deleted Micro-Jev Factory + 0% Bare Backbone + Ablation Ladder
    # -------------------------------------------------------------------------
    w1: List[Dict[str, Any]] = [
        # 0% Bare Backbone Control (100% routed neurons deleted!)
        dict(name="bare_0pct", preset="0pct", recipe="base:1.0", fit_mode="zero", suites=all_jev + ["math_24"]),
        # 0.5% Random Neurons Control
        dict(name="jev_rand_0p5pct", preset="0p5pct", recipe="base:1.0", fit_mode="raw", rng_seed=42, suites=all_jev),
        # 6 Specialist 99.5%-Deleted Micro-Jevs (Decision-Logit Pullback + Adaptive 40L + Donor OBS)
        dict(name="jev_shell_0p5_dec", preset="0p5pct_adapt", recipe="jev_shell@decision:1.0", fit_mode="donor", donor_fit_bank="jev_shell", alpha=10.0, persist=True, suites=["jev_shell", "jev_bug", "jev_legal"]),
        dict(name="jev_bug_0p5_dec", preset="0p5pct_adapt", recipe="jev_bug@decision:1.0", fit_mode="donor", donor_fit_bank="jev_bug", alpha=10.0, persist=True, suites=["jev_bug", "jev_shell"]),
        dict(name="jev_router_0p5_dec", preset="0p5pct_adapt", recipe="jev_router@decision:1.0", fit_mode="donor", donor_fit_bank="jev_router", alpha=10.0, persist=True, suites=["jev_router"]),
        dict(name="jev_entail_0p5_dec", preset="0p5pct_adapt", recipe="jev_entail@decision:1.0", fit_mode="donor", donor_fit_bank="jev_entail", alpha=10.0, persist=True, suites=["jev_entail"]),
        dict(name="jev_legal_0p5_dec", preset="0p5pct_adapt", recipe="jev_legal@decision:1.0", fit_mode="donor", donor_fit_bank="jev_legal", alpha=10.0, persist=True, suites=["jev_legal", "jev_shell"]),
        dict(name="jev_chess_0p5_dec", preset="0p5pct_adapt", recipe="jev_chess@decision:1.0", fit_mode="donor", donor_fit_bank="jev_chess", alpha=10.0, persist=True, suites=["jev_chess"]),
        # Loudness vs Pullback vs Raw-Slice Ablations at 99.5% Deleted!
        dict(name="jev_shell_0p5_loud", preset="0p5pct_adapt", recipe="jev_shell@loudness:1.0", fit_mode="donor", donor_fit_bank="jev_shell", alpha=10.0, suites=["jev_shell"]),
        dict(name="jev_shell_0p5_pb", preset="0p5pct_adapt", recipe="jev_shell@pullback:1.0", fit_mode="donor", donor_fit_bank="jev_shell", alpha=10.0, suites=["jev_shell"]),
        dict(name="jev_shell_0p5_raw", preset="0p5pct_adapt", recipe="jev_shell@decision:1.0", fit_mode="raw", suites=["jev_shell"]),
        dict(name="jev_bug_0p5_loud", preset="0p5pct_adapt", recipe="jev_bug@loudness:1.0", fit_mode="donor", donor_fit_bank="jev_bug", alpha=10.0, suites=["jev_bug"]),
        dict(name="jev_bug_0p5_pb", preset="0p5pct_adapt", recipe="jev_bug@pullback:1.0", fit_mode="donor", donor_fit_bank="jev_bug", alpha=10.0, suites=["jev_bug"]),
        dict(name="jev_bug_0p5_raw", preset="0p5pct_adapt", recipe="jev_bug@decision:1.0", fit_mode="raw", suites=["jev_bug"]),
        # 99.9%-Deleted Ghost Micro-Jevs (0.1% kept = 32M routed params!)
        dict(name="jev_shell_0p1_dec", preset="0p1pct", recipe="jev_shell@decision:1.0", fit_mode="donor", donor_fit_bank="jev_shell", alpha=10.0, persist=True, suites=["jev_shell"]),
        dict(name="jev_legal_0p1_dec", preset="0p1pct", recipe="jev_legal@decision:1.0", fit_mode="donor", donor_fit_bank="jev_legal", alpha=10.0, persist=True, suites=["jev_legal"]),
        dict(name="jev_router_0p1_dec", preset="0p1pct", recipe="jev_router@decision:1.0", fit_mode="donor", donor_fit_bank="jev_router", alpha=10.0, persist=True, suites=["jev_router"]),
        dict(name="jev_chess_0p1_dec", preset="0p1pct", recipe="jev_chess@decision:1.0", fit_mode="donor", donor_fit_bank="jev_chess", alpha=10.0, persist=True, suites=["jev_chess"]),
    ]
    write_spec("wave1_jev", w1)

    # -------------------------------------------------------------------------
    # Wave 2A & 2B: The 6B Specialist Cartridge Menu (9 Distinct 6B Minds!)
    # Cross-evaluated across suites to prove crisp diagonal specialization.
    # -------------------------------------------------------------------------
    cross_suites = ["math_24", "regex_sql_24", "rust_borrow_16", "socratic_16", "redteam_16", "creative_16"]
    w2a = [
        dict(name="6b_base", preset="6b", recipe="base:1.0", fit_mode="base", suites=cross_suites + ["scicode_12"]),
        dict(name="6b_math", preset="6b", recipe="base:0.35+math:1.0", fit_mode="base", persist=True, suites=cross_suites + ["scicode_12"]),
        dict(name="6b_regex_sql", preset="6b", recipe="base:0.35+regex_sql:1.0", fit_mode="base", persist=True, suites=cross_suites),
    ]
    w2b = [
        dict(name="6b_rust_borrow", preset="6b", recipe="base:0.35+rust_borrow:1.0", fit_mode="base", persist=True, suites=cross_suites),
        dict(name="6b_socratic", preset="6b", recipe="base:0.35+socratic:1.0", fit_mode="base", persist=True, suites=cross_suites),
        dict(name="6b_creative", preset="6b", recipe="base:0.35+creative:1.0", fit_mode="base", persist=True, suites=cross_suites),
    ]
    w2c = [
        dict(name="6b_redteam", preset="6b", recipe="base:0.35+redteam:1.0", fit_mode="base", persist=True, suites=cross_suites),
        dict(name="6b_python", preset="6b", recipe="base:0.35+python:1.0", fit_mode="base", persist=True, suites=cross_suites + ["scicode_12"]),
        dict(name="6b_philosophy", preset="6b", recipe="base:0.35+philosophy:1.0", fit_mode="base", persist=True, max_tokens=2048, suites=["philosophy_16", "math_24", "creative_16", "socratic_16"]),
    ]
    write_spec("wave2a_6b", w2a)
    write_spec("wave2b_6b", w2b)
    write_spec("wave2c_6b", w2c)

    # -------------------------------------------------------------------------
    # Wave 3: Extreme Accordion Stretch ("How Much Math Fits in 1%?")
    #         + Loudness vs Local-L2 vs Pullback Showdown!
    # -------------------------------------------------------------------------
    w3a = [
        dict(name="math_10b", preset="10b", recipe="base:0.35+math:1.0", fit_mode="base", suites=["math_24"]),
        dict(name="math_4b", preset="4b", recipe="base:0.35+math:1.0", fit_mode="base", suites=["math_24"]),
        dict(name="math_3b", preset="3b", recipe="base:0.35+math:1.0", fit_mode="base", persist=True, suites=["math_24", "regex_sql_24"]),
        dict(name="math_1pct_flat", preset="1pct", recipe="base:0.25+math:1.0", fit_mode="base", suites=["math_24"]),
        dict(name="math_1pct_adapt", preset="1pct_adapt", recipe="base:0.25+math:1.0", fit_mode="base", persist=True, suites=["math_24"]),
    ]
    w3b = [
        dict(name="math_1pct_donor", preset="1pct_adapt", recipe="math:1.0", fit_mode="donor", donor_fit_bank="math", alpha=10.0, persist=True, suites=["math_24"]),
        dict(name="math_1pct_raw", preset="1pct_adapt", recipe="math:1.0", fit_mode="raw", suites=["math_24"]),
        dict(name="math_0p5pct_donor", preset="0p5pct_adapt", recipe="math:1.0", fit_mode="donor", donor_fit_bank="math", alpha=10.0, persist=True, suites=["math_24"]),
        dict(name="math_0p1pct_donor", preset="0p1pct", recipe="math:1.0", fit_mode="donor", donor_fit_bank="math", alpha=10.0, suites=["math_24"]),
        # Loudness vs L2 vs Consumer Pullback Showdown at 3B & 1%!
        dict(name="math_3b_loudness", preset="3b", recipe="math@loudness:1.0", fit_mode="base", suites=["math_24"]),
        dict(name="math_3b_l2", preset="3b", recipe="math@l2:1.0", fit_mode="base", suites=["math_24"]),
        dict(name="math_3b_pullback", preset="3b", recipe="math@pullback:1.0", fit_mode="base", suites=["math_24"]),
        dict(name="rx_3b_loudness", preset="3b", recipe="regex_sql@loudness:1.0", fit_mode="base", suites=["regex_sql_24"]),
        dict(name="rx_3b_pullback", preset="3b", recipe="regex_sql@pullback:1.0", fit_mode="base", suites=["regex_sql_24"]),
    ]
    write_spec("wave3a_accordion", w3a)
    write_spec("wave3b_stretch_showdown", w3b)

    # -------------------------------------------------------------------------
    # Wave 4: 1 -> 128 Distillation-Scale Trace Scaling & Programmed Reasoning Core
    # -------------------------------------------------------------------------
    w4a = [
        dict(name="math_6b_k1", preset="6b", recipe="base:0.35+math_distill_128_k1:1.0", fit_mode="base", suites=["math_24"]),
        dict(name="math_6b_k4", preset="6b", recipe="base:0.35+math_distill_128_k4:1.0", fit_mode="base", suites=["math_24"]),
        dict(name="math_6b_k16", preset="6b", recipe="base:0.35+math_distill_128_k16:1.0", fit_mode="base", suites=["math_24"]),
        dict(name="math_6b_k64", preset="6b", recipe="base:0.35+math_distill_128_k64:1.0", fit_mode="base", suites=["math_24"]),
        dict(name="math_6b_k128", preset="6b", recipe="base:0.35+math_distill_128_k128:1.0", fit_mode="base", persist=True, suites=["math_24"]),
    ]
    w4b = [
        dict(name="math_1pct_k1", preset="1pct_adapt", recipe="math_distill_128_k1:1.0", fit_mode="donor", donor_fit_bank="math_distill_128_k1", alpha=10.0, suites=["math_24"]),
        dict(name="math_1pct_k16", preset="1pct_adapt", recipe="math_distill_128_k16:1.0", fit_mode="donor", donor_fit_bank="math_distill_128_k16", alpha=10.0, suites=["math_24"]),
        dict(name="math_1pct_k128", preset="1pct_adapt", recipe="math_distill_128_k128:1.0", fit_mode="donor", donor_fit_bank="math_distill_128_k128", alpha=10.0, persist=True, suites=["math_24"]),
        # Deliberately Programmed 6B & 3B Reasoning Cores (6 orthogonal primitives!)
        dict(
            name="core_6b_programmed",
            preset="6b",
            recipe="base:0.5+math:0.5+python:0.5+logic:0.5+redteam:0.4+regex_sql:0.3+socratic:0.2",
            fit_mode="base",
            persist=True,
            suites=["math_24", "regex_sql_24", "redteam_16", "scicode_12", "super_arena"],
        ),
        dict(
            name="core_3b_programmed",
            preset="3b",
            recipe="base:0.5+math:0.5+python:0.5+logic:0.5+redteam:0.4+regex_sql:0.3+socratic:0.2",
            fit_mode="base",
            persist=True,
            suites=["math_24", "regex_sql_24", "redteam_16", "scicode_12"],
        ),
    ]
    write_spec("wave4a_trace_scaling", w4a)
    write_spec("wave4b_distill_core", w4b)

    # -------------------------------------------------------------------------
    # Wave 5: Wacky Neuron Algebra Candy Shop (Add, Subtract, Franken, Pure-Donor!)
    # -------------------------------------------------------------------------
    w5 = [
        # Addition: Math + Python = Scientific Coder
        dict(name="alg_6b_math_plus_py", preset="6b", recipe="base:0.25+math:1.0+python:1.0", fit_mode="base", persist=True, suites=["math_24", "scicode_12", "redteam_16"]),
        # Negative Programming: Creative - Slop vs Pure Slop
        dict(name="alg_6b_creative_minus_slop", preset="6b", recipe="base:0.25+creative:1.0-slop:0.8", fit_mode="base", persist=True, suites=["creative_16", "math_24"]),
        dict(name="alg_6b_slop_control", preset="6b", recipe="base:0.25+slop:1.0", fit_mode="base", suites=["creative_16", "math_24"]),
        # Negative Programming: Math - Trivia
        dict(name="alg_6b_math_minus_trivia", preset="6b", recipe="base:0.25+math:1.0-trivia:0.8", fit_mode="base", persist=True, suites=["math_24", "super_arena"]),
        # Pure-Donor (ZERO base vault!)
        dict(name="alg_6b_math_pure_donor", preset="6b", recipe="math:1.0", fit_mode="base", suites=["math_24", "creative_16"]),
        dict(name="alg_6b_rust_pure_donor", preset="6b", recipe="rust_borrow:1.0", fit_mode="base", suites=["rust_borrow_16", "math_24"]),
        # 3-Trace Franken-Specialist (1 creative + 1 philosophy + 1 rust trace ONLY!)
        dict(name="alg_6b_franken_3trace", preset="6b", recipe="base:0.25+creative_k1:1.0+philosophy_k1:1.0+rust_borrow_k1:1.0", fit_mode="base", persist=True, max_tokens=2048, suites=["creative_16", "philosophy_16", "rust_borrow_16"]),
    ]
    write_spec("wave5_algebra", w5)
    print(f"Wrote all wave specs to {SPECS_DIR}")


if __name__ == "__main__":
    build_all_specs()
