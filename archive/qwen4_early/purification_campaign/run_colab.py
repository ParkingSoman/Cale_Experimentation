"""Single-session controller for the approved campaign. No background retries."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import tarfile
import budget
import package_lab

HERE = Path(__file__).resolve().parent
SESSION = budget.SESSION
OUT = budget.OUT


def invoke(op, *args, timeout=180):
    result = subprocess.run(
        ["colab", op, "-s", SESSION, *map(str, args)],
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    print(result.stdout[-1300:], result.stderr[-380:], flush=True)
    result.check_returncode()
    return result.stdout + result.stderr


def kernel(code):
    with tempfile.NamedTemporaryFile("w", suffix=".py") as f:
        f.write(code)
        f.flush()
        return invoke("exec", "-f", f.name, "--timeout", "90", timeout=120)


def launch(phase):
    if phase == "bootstrap":
        invoke("upload", OUT / "lab.tar.gz", "/content/lab.tar.gz")
        invoke("exec", "-f", HERE / "bootstrap_colab.py", "--timeout", "90")
    else:
        kernel(f"""import subprocess,pathlib
root=pathlib.Path('/content')
assert (root/'us_out/READY').exists()
with open(root/'recovery_{phase}.log','x') as log:
    job=subprocess.Popen(['python3','-u','purification_campaign/campaign.py','{phase}'],cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('Running',job.pid)
""")


def archive(dest):
    kernel("""import subprocess
subprocess.run("cd /content && tar czf /content/campaign.tgz recovery*.log $(ls -d us_out results 2>/dev/null)",shell=True,check=True)
""")
    invoke("download", "/content/campaign.tgz", dest)
    with tarfile.open(dest) as f:
        f.extractall(dest.parent / dest.stem, filter="data")


def run():
    os.chdir(HERE)
    OUT.mkdir(exist_ok=True)
    package_lab.bundle(OUT / "lab.tar.gz")
    balance, rate, count = budget.read()
    if count or rate or balance < 240.30:
        raise RuntimeError(
            "Verify balance and active assignments before a new allocation"
        )
    if any((OUT / x).exists() for x in ("released", "usage.jsonl", "phase")):
        raise RuntimeError("Existing allocation ledger")
    subprocess.run(
        ["colab", "new", "--gpu", "H100", "-s", SESSION],
        env={**os.environ, "COLAB_CLI_ASSIGN_RETRIES": "0"},
        timeout=150,
        check=True,
    )
    watcher = None
    dest = None
    try:
        watcher = subprocess.Popen([sys.executable, "-B", "budget.py"])
        dest = OUT / ("run_" + str(int(time.time())))
        dest.mkdir()
        for phase, category in [
            ("bootstrap", "restore"),
            ("restore", "restore"),
            ("bands", "atlas"),
            ("atlas", "atlas"),
            ("purify", "trials"),
            ("compress", "trials"),
        ]:
            if watcher.poll() is not None:
                raise RuntimeError("Monitor stopped")
            (OUT / "phase").write_text(category)
            launch(phase)
            marker = (
                "us_out/READY" if phase == "bootstrap" else f"results/{phase}/done.json"
            )
            while watcher.poll() is None:
                time.sleep(20)
                if watcher.poll() is not None:
                    raise RuntimeError("Monitor stopped")
                status = kernel(f"""from pathlib import Path
print('COMPLETE_OK' if Path('/content/{marker}').exists() else 'RUNNING' if job.poll() is None else 'FAILED_EXIT')
""")
                if "COMPLETE_OK" in status:
                    break
                if "FAILED_EXIT" in status:
                    raise RuntimeError(phase)
            else:
                raise RuntimeError("Monitor stopped")
            archive(dest / f"{phase}.tgz")
    except BaseException:
        if dest and watcher and watcher.poll() is None:
            archive(dest / "partial.tgz")
        raise
    finally:
        if watcher is None or watcher.poll() != 0:
            budget.stop()
        (OUT / "released").touch()
        if watcher is not None:
            watcher.wait(timeout=65)
        print("Final usage", budget.read(), flush=True)


if __name__ == "__main__":
    run()
