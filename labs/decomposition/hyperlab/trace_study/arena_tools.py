"""Use a workspace-only write policy for subprocesses in the existing tool harness."""

from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch
from contextlib import contextmanager


@contextmanager
def isolated_tools():
    original = subprocess.run

    def checked(cmd, *args, **kwargs):
        if not kwargs.get("cwd"):
            return original(cmd, *args, **kwargs)
        ws = Path(kwargs["cwd"]).resolve()
        if not ws.is_relative_to(Path(tempfile.gettempdir()).resolve()) or '"' in str(
            ws
        ):
            raise RuntimeError(f"Unexpected workspace {ws}")
        profile = f"""(version 1)
(allow default)
(deny network* file-write*)
(deny file-read-data (subpath "/Users") (subpath "/Volumes"))
(allow file-read-data (subpath "{sys.base_prefix}") (subpath "{sys.prefix}"))
(allow file-read* file-write* (subpath "{ws}") (literal "/dev/null"))"""
        kwargs["env"] = dict(
            HOME=str(ws),
            TMPDIR=str(ws),
            PATH=f"{sys.prefix}/bin:/usr/bin:/bin",
            PYTHONDONTWRITEBYTECODE="1",
        )
        return original(["/usr/bin/sandbox-exec", "-p", profile, *cmd], *args, **kwargs)

    with patch.object(subprocess, "run", checked):
        with tempfile.TemporaryDirectory() as td:
            check = checked(
                [
                    sys.executable,
                    "-c",
                    "import json, pathlib; pathlib.Path('answer').write_text('ok')",
                ],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=10,
            )
            if check.returncode or not (Path(td) / "answer").exists():
                raise RuntimeError(f"Cannot isolate tool workspace: {check}")
        yield
