#!/usr/bin/env python3
"""Speed of one llama-server setup in a growing agent-style session, with no repeated text.

usage: LLAMA_SERVER=... LLAMACPP_REPO=... bench_session.py LABEL MODEL.gguf CTX SIZES [llama-server args...]
The session reads real files (llama.cpp's own docs at tag b13171) until the context reaches each of SIZES, then gives
three SQL or regex tasks in a row. Replies are greedy, end by themselves or stop at 300 tokens, and stay in the context.
LLAMACPP_REPO is a llama.cpp clone that has the tag. Before loading, it waits until the CPU is under 5% busy.
One JSON line per run is added to out/session-results.jsonl.
"""
import json, os, subprocess as sp, sys, threading, time, urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
SERVER, REPO, REV = os.getenv("LLAMA_SERVER", "llama-server"), os.environ["LLAMACPP_REPO"], "b13171"
U = f"http://127.0.0.1:{os.getenv('PORT', '8096')}"
SYSTEM = "You are a coding agent. Files you have read are shown in the conversation. Answer the current task briefly."
TASKS = [
    "Our tool logs runs in SQLite: runs(id, model, started_at, tokens, seconds). Write the query for average tokens per second per model, slowest first.",
    "Write a regex that pulls the flag name and its default out of lines such as '--ctx-size N (default: 4096)'. Name the two groups.",
    "In the same database, find models that had no run in the last 7 days. started_at is ISO text.",
    "Add an index that helps the per-model queries and explain in one sentence why it helps.",
    "Write a regex that matches Markdown links to relative paths but not to http or https URLs.",
    "Return the three longest runs of each model, using a window function.",
    "errors(run_id, code, message) refers to runs(id). List each model with its error rate in percent, including models without errors.",
    "Write a regex that checks a release tag such as b13171: the letter b, then 4 to 6 digits, nothing else.",
    "Write one UPDATE that sets seconds to NULL where it is zero or negative, and the SELECT I should run first to preview it.",
    "Show the running total of tokens per day for the current month.",
    "Write a regex that finds environment variables such as LLAMA_ARG_CTX_SIZE in the docs, without matching lower-case names.",
    "Two runs count as duplicates when model and started_at are equal. Delete all but the lowest id.",
]


def git(*a):
    return sp.check_output(["git", "-C", REPO, *a], text=True)


def post(path, body, timeout=900):
    r = urllib.request.Request(U + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))


def tok(s):
    return post("/tokenize", {"content": s, "parse_special": True, "add_special": False})["tokens"]


def gpu_mib():
    return int(sp.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).split()[0])


def cpu_busy(sec=3):
    def read():
        v = [int(x) for x in open("/proc/stat").readline().split()[1:9]]
        return sum(v), v[3] + v[4]
    (a, i), _ = read(), time.sleep(sec)
    b, j = read()
    return round(100 * (1 - (j - i) / (b - a)), 1)


label, model, ctx, sizes, extra = sys.argv[1], sys.argv[2], int(sys.argv[3]), [int(x) for x in sys.argv[4].split(",")], sys.argv[5:]
assert 3 * len(sizes) <= len(TASKS)
for _ in range(60):
    busy = cpu_busy()
    if busy < 5:
        break
res = {"label": label, "model": Path(model).name, "ctx": ctx, "args": extra, "env": {k: v for k, v in os.environ.items() if k.startswith("LLAMA_KV_")},
       "cpu_busy_before_pct": busy, "gpu_mib_before": gpu_mib(), "runs": []}
log = open(OUT / f"session-{label}.log", "w")
srv = sp.Popen([SERVER, "-m", model, "--port", U.rsplit(":", 1)[1], "-c", str(ctx), "-np", "1", "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
                "-t", "8", "--jinja", *extra], stdout=log, stderr=log)
peak, stop = [0], threading.Event()


def watch():
    while not stop.wait(0.25):
        peak[0] = max(peak[0], gpu_mib())


threading.Thread(target=watch, daemon=True).start()
try:
    t0 = time.time()
    while True:
        if srv.poll() is not None:
            raise RuntimeError(f"server exited with {srv.returncode}")
        try:
            urllib.request.urlopen(U + "/health", timeout=2)
            break
        except OSError:
            time.sleep(0.2)
    res["load_s"] = round(time.time() - t0, 1)
    first = post("/apply-template", {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "@@"}]})["prompt"]
    head, tail = first.split("@@")
    turn = "<|im_end|>\n" + head[head.rindex("<|im_start|>"):]
    files = iter(git("ls-tree", "-r", "--name-only", REV, "docs", "tools", "examples").split("\n"))
    session, buf, n = tok(head), [], 0
    for size in sizes:
        new = []
        while len(session) + len(new) < size:      # the last file is cut to land on the size
            if not buf:
                f = next(files)
                if not f.endswith(".md"):
                    continue
                buf = tok(f"File: {f}\n\n{git('show', f'{REV}:{f}')}\n\n")
            k = size - len(session) - len(new)
            new, buf = new + buf[:k], buf[k:]
        for i in range(3):
            session += new + tok(f"\n\nTask: {TASKS[n]}" + tail)
            r = post("/completion", {"prompt": session, "n_predict": 300, "temperature": 0, "cache_prompt": True, "return_tokens": True})
            t, g = r["timings"], r["tokens"]
            grams = [tuple(g[j:j + 4]) for j in range(len(g) - 3)]
            res["runs"].append({"size": size, "context": len(session), "read": t["prompt_n"], "read_tok_s": round(t["prompt_per_second"]), "reply": t["predicted_n"],
                                "tok_s": round(t["predicted_per_second"], 1), "new_4grams": round(len(set(grams)) / max(1, len(grams)), 2)})
            session += (g if g[-1:] != tok("<|im_end|>") else g[:-1]) + tok(turn)
            new, n = [], n + 1
except Exception as e:
    res["error"] = repr(e)
finally:
    stop.set()
    srv.terminate()
    try:
        srv.wait(30)
    except sp.TimeoutExpired:
        srv.kill()
res["gpu_mib_peak"], res["cpu_busy_after_pct"] = peak[0], cpu_busy()
print(json.dumps(res))
with open(OUT / "session-results.jsonl", "a") as f:
    f.write(json.dumps(res) + "\n")
sys.exit("error" in res)
