"""Bundle only lab code and the pinned reference metadata, never weights or probes from blind runs."""

import hashlib
import io
from pathlib import Path
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
PIN = "1aba91b28046e8f31d338e7aedc06db8530c22ce"


def bundle(target):
    with tarfile.open(target, "w:gz") as tf:

        def add(path, data):
            info = tarfile.TarInfo(str(path))
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

        helpers = [
            "vector_purify_lab/honest_eval.py",
            "vector_purify_lab/behavioral_portrait_eval.py",
            "vector_purify_lab/stage1_vector_anatomy_40L.py",
            "geometry_canvas/canvas_api.py",
            "geometry_canvas/jspace_qwen4_engine.py",
            "geometry_canvas/boundary/stage_and_probe_qwen4.py",
            "local_mac_lab/core_operators.py",
            "local_mac_lab/mac_core_runtime.py",
            "local_mac_lab/pack_teacher_quarry_nf4.py",
            "zero_text_stream/zt_engine_utils.py",
        ]
        helpers = [x for x in helpers if not x.startswith("vector_purify_lab/")] + [
            str(p.relative_to(LAB)) for p in (LAB / "vector_purify_lab").glob("*.py")
        ]
        for p in sorted((LAB / "unified_smooth_lab").glob("*.py")) + [
            LAB / h for h in helpers
        ]:
            rel = p.relative_to(LAB)
            if p.name in [
                "bf16_fast_engine.py",
                "qwen4_protocol_and_graders.py",
                "diag_dual_gain_and_l00_split_bf16.py",
                "triton_blackwell_kernels.py",
            ]:
                old = subprocess.check_output(
                    ["git", "show", f"{PIN}:research/qwen4_35b_lab/{rel}"], cwd=LAB
                )
                add(Path("frozen") / rel, old)
                if p.name.startswith("qwen4_protocol"):
                    assert (
                        hashlib.sha256(old).hexdigest().startswith("d06734814ecaaabc")
                    )
            add(Path("us_workspace") / rel, p.read_bytes())
        for p in [
            LAB / "rcm_recovery/common.py",
            LAB / "rcm_recovery/scoring.py",
            HERE / "out/directions.safetensors",
            *(LAB / "pathways").glob("*.py"),
            LAB / "pathways/out/provenance.json",
            LAB / "pathways/bootstrap.sh",
            *HERE.glob("*.py"),
        ]:
            add(p.relative_to(LAB), p.read_bytes())


if __name__ == "__main__":
    bundle(HERE / "out/lab.tar.gz")
