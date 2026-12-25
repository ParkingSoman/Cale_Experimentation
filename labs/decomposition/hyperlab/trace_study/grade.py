"""Offline grading inside a restricted process. Do not run model code unsandboxed."""

import json
import re
import sys
import ast
import multiprocessing as mp
from pathlib import Path
from evalplus.data import get_human_eval_plus
from evalplus.eval import untrusted_check, PASS
from evalplus.gen.util import trusted_exec

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parents[1] / "out/neuron_tree/nt_fast/hyperlab/trace_study_v1"
CASES = {x["id"]: x for x in json.loads((ROOT / "frozen.json").read_text())}
ORACLES = {}


def logic(c, t):
    t = t.replace("*", "").replace("$", "")
    if c["skill"] == "deduction":
        m = re.search(r"(?<!\d)([01][ ,]*[01][ ,]*[01])(?!\d)", t)
        v = re.sub("[ ,]", "", m[1]) if m else None
        return v == c["answer"], v
    m = re.search(
        r"(?i)(?:\ba\s*=\s*)?(?<![\d-])(\d+)\s*[,;]\s*(?:b\s*=\s*)?(\d+)(?!\d)", t
    )
    v = list(map(int, m.groups())) if m else None
    return v in c["answer"], v


def check_python(p, t):
    blocks = re.findall(
        r"^\s*\x60{3}(?:python3?|py)?\s*\n(.*?)\x60{3}", t, re.S | re.M | re.I
    )
    code = (blocks[0] if blocks else t).strip()
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return False, "syntax"
    if not any(
        isinstance(x, ast.FunctionDef) and x.name == p["entry_point"] for x in tree.body
    ):
        return False, "missing function"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = (
                [node.module]
                if isinstance(node, ast.ImportFrom)
                else [x.name for x in node.names]
            )
            if any(
                n
                not in (
                    "typing",
                    "random",
                    "string",
                    "re",
                    "math",
                    "itertools",
                    "collections",
                    "functools",
                    "heapq",
                    "bisect",
                    "operator",
                    "statistics",
                    "fractions",
                    "decimal",
                    "numpy",
                    "__future__",
                )
                for n in names
            ):
                return False, "unsupported import"
        if (isinstance(node, ast.Attribute) and node.attr.startswith("__")) or (
            isinstance(node, ast.Name)
            and node.id
            in {
                "eval",
                "exec",
                "open",
                "input",
                "__import__",
                "compile",
                "globals",
                "locals",
                "getattr",
                "setattr",
            }
        ):
            return False, "unsupported operation"
    for group in ("base", "plus"):
        inputs = p[group + "_input"]
        key = (p["task_id"], group)
        if key not in ORACLES:
            ORACLES[key] = trusted_exec(
                p["prompt"] + p["canonical_solution"],
                inputs,
                p["entry_point"],
                record_time=True,
            )
        expected, times = ORACLES[key]
        status, _ = untrusted_check(
            "humaneval",
            code,
            inputs,
            p["entry_point"],
            expected,
            p["atol"],
            times,
            fast_check=True,
        )
        if status != PASS:
            return False, group + " " + status
    return True, "base+plus"


def main():
    mp.set_start_method("fork", force=True)
    data = get_human_eval_plus()
    import ctypes
    import os
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (90, 90))
    os.chdir(os.environ["TMPDIR"])
    lib = ctypes.CDLL("/usr/lib/libsandbox.1.dylib")
    err = ctypes.c_char_p()
    if (
        lib.sandbox_init(os.environ.pop("STUDY_PROFILE").encode(), 0, ctypes.byref(err))
        != 0
    ):
        raise RuntimeError(err.value)
    assert not os.access(ROOT / "grade.py", os.W_OK)
    print("grader isolated", file=sys.stderr)
    if "self" in sys.argv:
        assert logic({"skill": "deduction", "answer": "101"}, "**J, K, Y = 1, 0, 1**")[
            0
        ]
        for c in CASES.values():
            if c["skill"] == "python":
                p = data[c["answer"]]
                ok, status = check_python(p, p["prompt"] + p["canonical_solution"])
                assert ok, (c["answer"], status)
                assert not check_python(
                    p, "def " + p["entry_point"] + "(*args): return None"
                )[0]
            else:
                right = (
                    c["answer"]
                    if c["skill"] == "deduction"
                    else str(tuple(c["answer"][0]))
                )
                assert logic(c, right)[0] and not logic(c, "a=0,b=29")[0]
        print("self-test OK", file=sys.stderr)
        return
    for name in sys.argv[1:]:
        scores = []
        code = OUT / f"code_{name}.json"
        for pack in [None] if code.exists() else [0, 1]:
            src = code if pack is None else OUT / f"test_{name}_{pack}.json"
            rows = json.loads(src.read_text())
            assert (
                len({r["id"] for r in rows})
                == len(rows)
                == (24 if pack is None else 36)
            )
            for r in rows:
                c = CASES[r["id"]]
                assert (pack is None or c["pack"] == pack) and r["prompt"] == c[
                    "prompt"
                ]
                t = r["text"].split("</think>")[-1].split("<|im_end|>")[0].strip()
                if r["stop_reason"] != "eos" or (
                    name != "3bnative" and "</think>" not in r["text"]
                ):
                    ok, detail = False, "unfinished"
                elif c["skill"] == "python":
                    ok, detail = check_python(data[c["answer"]], t)
                else:
                    ok, detail = logic(c, t)
                scores.append(
                    dict(
                        id=c["id"],
                        skill=c["skill"],
                        pack=c["pack"],
                        cross=c["cross"],
                        ok=ok,
                        detail=detail,
                        stop=r["stop_reason"],
                        tokens=r["n_gen"],
                    )
                )
        print(json.dumps([name, scores]), flush=True)


if __name__ == "__main__":
    main()
