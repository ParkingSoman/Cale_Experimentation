from pathlib import Path
import sys
import tempfile
import tarfile
import shutil

with tempfile.TemporaryDirectory() as t:
    d = Path(t)
    with tarfile.open("out/lab.tar.gz") as tf:
        tf.extractall(d, filter="data")
    shutil.copytree(
        d / "us_workspace",
        d / "frozen",
        dirs_exist_ok=True,
        copy_function=lambda s, t: t if Path(t).exists() else shutil.copy(s, t),
    )
    (d / "frozen/local_mac_lab/kit").symlink_to(
        Path(__file__).resolve().parents[1] / "local_mac_lab/kit"
    )
    sys.path.insert(0, str(d / "frozen/unified_smooth_lab"))
    import purify_pafc_stage1n_bf16 as n

    n.run_smoke()
