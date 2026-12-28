#!/usr/bin/env python3
"""Smoke test for a grouped-experts GGUF on the patched llama-server.

usage: test_gguf.py {answers|speed|probs} MODEL-00001-of-00002.gguf CTX [llama-server args...]
  answers: greedy answers to a few prompts    speed: decode and prompt speed at growing context
  probs:   top next-token probabilities, to compare GPU and CPU runs
Set LLAMA_SERVER to the patched binary. One JSON line per run is added to out/gguf-results.jsonl.
"""
import json, os, subprocess as sp, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
SERVER = os.getenv("LLAMA_SERVER", "llama-server")
PORT = os.getenv("PORT", "8099")
U = f"http://127.0.0.1:{PORT}"
PROMPTS = {
    "sql": [
        "Write a SQLite SELECT returning the second-highest distinct pts from scores(player, pts). Reply with the SQL only.",
        "SQLite table orders(id, cust, amount, day). Return each cust with their total amount, only totals above 100, largest first. Reply with the SQL only."],
    "math": [
        "Evaluate the integral from t = 0 to t = pi/2 of (4*cos(t) + 2*sin(t)) dt. End with FINAL: <number>.",
        "What is 7^13 mod 11? End with FINAL: <number>."],
}


def post(path, body, timeout=170):
    r = urllib.request.Request(U + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))


def vram():
    return int(sp.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]))


mode, model, ctx, extra = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4:]
cart = model.name.split("-00001")[0]
res = {"mode": mode, "cartridge": cart, "ctx": int(ctx), "args": extra, "vram_before": vram(), "runs": []}
log = open(OUT / "gguf-server.log", "w")
srv = sp.Popen([SERVER, "-m", model, "--port", PORT, "-ngl", "99", "-ot", "token_embd=CPU", "-c", ctx,
                "-np", "1", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-t", "8", "-ub", "1024", "--jinja", *extra],
               stdout=log, stderr=log)
try:
    t0 = time.time()
    while True:
        if srv.poll() is not None:
            raise RuntimeError(f"server exited with {srv.returncode}, see out/gguf-server.log")
        try:
            urllib.request.urlopen(U + "/health", timeout=2)
            break
        except OSError:
            time.sleep(0.2)
    res["load_s"], res["vram"] = round(time.time() - t0, 1), vram()
    if mode == "answers":
        for q in PROMPTS["sql" if "sql" in cart else "math"]:
            r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": q}], "temperature": 0, "max_tokens": 1500})
            m, t = r["choices"][0]["message"], r["timings"]
            res["runs"].append({"q": q, "answer": m.get("content"), "thinking_chars": len(m.get("reasoning_content") or ""),
                                "finish": r["choices"][0]["finish_reason"], "tokens": t["predicted_n"], "tok_s": round(t["predicted_per_second"], 1)})
    else:
        text = (HERE / "cartridge_to_gguf.py").read_text() * 40
        toks = post("/tokenize", {"content": text})["tokens"]
        if mode == "speed":
            for n in [x for x in (500, 8000, 24000, 50000) if x + 200 < int(ctx)]:
                t = post("/completion", {"prompt": toks[:n], "n_predict": 150, "ignore_eos": True, "temperature": 0, "cache_prompt": True})["timings"]
                res["runs"].append({"ctx_tokens": n, "prompt_tok_s": round(t["prompt_per_second"]), "tok_s": round(t["predicted_per_second"], 1)})
        else:
            for n in (3, 40, 600):
                r = post("/completion", {"prompt": toks[:n], "n_predict": 1, "temperature": 0, "n_probs": 8, "cache_prompt": False})
                res["runs"].append({"n": n, "top": [(p["id"], round(p["logprob"], 3)) for p in r["completion_probabilities"][0]["top_logprobs"]]})
    res["vram_peak"] = vram()
except Exception as e:
    res["error"] = repr(e)
finally:
    srv.terminate()
    try:
        srv.wait(20)
    except sp.TimeoutExpired:
        srv.kill()
print(json.dumps(res, indent=1, ensure_ascii=False))
with open(OUT / "gguf-results.jsonl", "a") as f:
    f.write(json.dumps(res, ensure_ascii=False) + "\n")
