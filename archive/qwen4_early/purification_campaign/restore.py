"""Prime Stage 1K's 0.375 calibration cache before the historical Stage 1N build."""

from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "frozen/unified_smooth_lab"))
import purify_pafc_stage1n_bf16 as n


@torch.no_grad()
def main():
    cache = ROOT / "cache/qwen4_35b_a3b"
    out = ROOT / "us_out"
    n.enforce_exact_det(0)
    engine = n.Qwen4BF16Engine(cache_dir=cache, ple_enabled=False)
    runner = n.PhaseRunner(engine, out)
    _, fams, ov = n.build_stage1j_families(engine.tokenizer, scan_repo=False)
    assert len(fams) == 50 and ov["overlap_count"] == 0 and ov["room4_sealed"]
    assert (
        n.sha256_file(n.SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16]
        == "d06734814ecaaabc"
    )
    path = out / "_cached_stage1k_l04_38_p0375.pt"
    if not path.exists():
        folder = n.StaticFoldedPAFCContextV3(
            engine, moe_layers=[], dn_layers=[], sh_layers=(0, 1, 2, 3)
        )
        try:
            n.apply_stage1i_static_fold(
                engine, folder, sh_scales_0123={0: 0.375, 1: 0.0, 2: 0.0, 3: 0.0}
            )
            n.harvest_stage1j_l00_38(engine, runner, fams, list(range(4, 39)), path)
        finally:
            assert folder.restore_pristine()["byte_exact_restored"]
    del runner
    # Keep the verified, pristine BF16 engine resident between 1K and 1N.
    n.Qwen4BF16Engine = lambda **kw: engine
    n.run_stage1n(cache, out)
    spec = next(out.glob("*oracle_spec.pt"))
    d = torch.load(spec, map_location="cpu", weights_only=True)
    assert (
        d["config_name"] == "N2_DivA122_B130_C135"
        and len(d["moe_dual_cfgs"]) == 35
        and len(d["dn_delta_w"]) == 15
    )
    print("spec", spec.name, n.sha256_file(spec))


if __name__ == "__main__":
    main()
