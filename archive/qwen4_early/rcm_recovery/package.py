"""Build an explicit allowlist. No credentials, training data, run transcripts or sealed tests."""

import tarfile
import ast
from common import ROOT, LAB, US, TOPIA, OUT, sha, save, load
import hashlib


def build():
    members = {}
    for base, names, prefix in [
        (
            ROOT,
            "bootstrap.sh experiment.py run_gpu.sh common.py extract.py out/inputs.json out/attested/audit.json",
            "",
        ),
        (
            US,
            "bf16_fast_engine.py triton_blackwell_kernels.py routed_subspace_core.py qwen4_protocol_and_graders.py",
            "unified_smooth_lab/",
        ),
        (LAB / "geometry_canvas", "canvas_api.py", "unified_smooth_lab/"),
        (
            LAB / "geometry_canvas/boundary",
            "stage_and_probe_qwen4.py",
            "unified_smooth_lab/",
        ),
        (
            TOPIA / "topia/protocol",
            "__init__.py tokenizer.py tool_parser.py encoding_qwen4.py",
            "topia/protocol/",
        ),
    ]:
        for name in names.split():
            members[prefix + name] = (base / name).read_bytes()
    with tarfile.open(OUT / "attested/extraction.tar.gz") as original:
        for name in ["selection.py", "export_rcm_from_h100.py"]:
            data = original.extractfile(name).read()
            if (
                hashlib.sha256(data).hexdigest()
                != load(OUT / "attested/audit.json")["scripts"][name]
            ):
                raise ValueError("archive mismatch")
            members[name] = data
    with tarfile.open(OUT / "attested/eval.tar.gz") as original:
        for name in [
            "cold.py",
            "diag_rebalance_confidence_xray_bf16.py",
            "probes.py",
            "h100.py",
            "repair.py",
        ]:
            members[name] = original.extractfile(name).read()
    # The full research modules import unrelated experiments and evaluation sets.
    # Preserve only the exact helper definitions reached by live inference.
    for module, function in [
        ("phase52_dispatch_fusions_and_falsify", "compact_qwen4_cache"),
        ("peak_restore_deconfound_bf16", "eval_split_nl"),
        ("oracle_35b_unified_ctx_wiener_bf16", "_apply_sym_mat"),
    ]:
        tree = ast.parse((US / (module + ".py")).read_bytes())
        (node,) = [
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == function
        ]
        header = """from __future__ import annotations
import torch
import torch.nn.functional as F
from bf16_fast_engine import shared_expert_exact, linear_m1_exact
"""
        members[f"unified_smooth_lab/{module}.py"] = (
            header + ast.unparse(node) + "\n"
        ).encode()
    import io

    dest = OUT / "rerun.tar.gz"
    hashes = {}
    with tarfile.open(dest, "w:gz") as tar:
        for name, data in sorted(members.items()):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
            hashes[name] = hashlib.sha256(data).hexdigest()
    save(OUT / "rerun.json", dict(files=hashes, archive=sha(dest)))


if __name__ == "__main__":
    build()
