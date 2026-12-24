"""Stage 0: Download Qwen3.5-2B & Build 5 Completely Disjoint Evaluation Suites + Training Streams.

Runs on GPU cluster using `/tmp/gpu_scratch/vllm-env/bin/python` (ZERO `datasets` or `pyarrow` dependency —
fetches clean real datasets directly via HuggingFace Datasets Server JSON API + deterministic stress generator!).

Produces:
  1. `/tmp/gpu_scratch/models/qwen3.5-2b/` (cached Qwen3.5-2B model weights & tokenizer)
  2. `/tmp/gpu_scratch/m1_llm/eval_bundle.pt` containing:
       - 5 disjoint test suites (`128` seqs x `128` tokens = `16,384` tokens each, `81,920` total):
           * `prose_test`          (WikiText-2 raw test)
           * `code_test`           (Real Python/JS/C++ source code)
           * `math_test`           (GSM8K / MATH-500 problems & solutions)
           * `foreign_struct_test` (Multilingual Wikipedia zh/fr/es/de/ar + JSON/Markdown)
           * `weird_stress_test`   (Deterministic zero-seed adversarial / high-tension stress suite)
       - Disjoint training & held corpora for Stage-3 converged yardsticks & Check 1 (Seen Prose vs Unseen):
           * `prose_held` (64 seqs), `prose_train` (2,048 seqs from WikiText-103 train — zero test overlap!)
           * `diverse_held` (64 seqs balanced), `diverse_train` (2,048 seqs balanced across Prose/Code/Math/Foreign)
       - 5 pure-weight-norm Layer-22 canonical cuts (`c2p, c12p, c37p, c50p, c75p`)
       - Disjoint 2-branch capability cut (`cap_dial`: Code-leaning `D_A` vs Foreign/Prose-leaning `D_B` on Layer 22,
         identified strictly from training streams — NEVER touching test suites!)
  3. `/tmp/gpu_scratch/m1_llm/stage0_sanity.json` verifying:
       - Exact 0%-cut identity KL `< 1e-4` across all 5 suites
       - Exact `Z` (raw deleted) KL & perplexity damage across all 5 cuts x 5 suites
       - Zero token-block overlap between train/held and test splits!
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
import torch
from huggingface_hub import snapshot_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_common as lc  # noqa: E402


def fetch_hf_rows(dataset: str, config: str, split: str, target_chars: int, offset: int = 0, field_candidates=None, max_pages: int = 60):
    """Fetch clean real text rows from HuggingFace Datasets Server REST API (pure stdlib JSON)."""
    texts = []
    tot_chars = 0
    cur_off = offset
    for _ in range(max_pages):
        q = urllib.parse.urlencode({
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": cur_off,
            "length": 100,
        })
        url = f"https://datasets-server.huggingface.co/rows?{q}"
        req = urllib.request.Request(url, headers={"User-Agent": "cale-m1-llm/1.0"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rows = data.get("rows", [])
        if not rows:
            break
        for r in rows:
            row = r.get("row", {})
            parts = []
            if field_candidates:
                for fc in field_candidates:
                    if isinstance(fc, tuple):
                        vals = [str(row.get(k, "")).strip() for k in fc if row.get(k)]
                        if vals:
                            parts.append("\n".join(vals))
                            break
                    else:
                        v = row.get(fc)
                        if isinstance(v, str) and len(v.strip()) > 10:
                            parts.append(v.strip())
                            break
            else:
                for v in row.values():
                    if isinstance(v, str) and len(v.strip()) > 20:
                        parts.append(v.strip())
                        break
            if parts:
                s = parts[0]
                texts.append(s)
                tot_chars += len(s)
        cur_off += len(rows)
        if tot_chars >= target_chars or len(rows) < 100:
            break
    return texts, tot_chars


def fetch_first_working(specs, target_chars: int, label: str):
    """Try candidate HF datasets in order until one yields enough clean real text."""
    for ds, cfg, spl, off, fields in specs:
        try:
            texts, nch = fetch_hf_rows(ds, cfg, spl, target_chars=target_chars, offset=off, field_candidates=fields)
            if nch >= min(target_chars // 2, 30000):
                print(f"  [{label}] Loaded {ds} ({cfg}/{spl}@{off}): {len(texts)} rows, {nch:,} chars", flush=True)
                return texts, f"{ds}:{cfg}:{spl}@{off}"
            print(f"  [{label}] {ds} ({cfg}/{spl}) returned only {nch} chars, trying next...", flush=True)
        except Exception as e:
            print(f"  [{label}] {ds} ({cfg}/{spl}) failed ({e}), trying next...", flush=True)
    raise RuntimeError(f"All dataset candidates failed for {label}")


def build_weird_stress_texts(n_docs: int = 160) -> list:
    """100% deterministic zero-seed weird / high-tension stress suite (scrambled code, hex, mixed scripts, traps)."""
    docs = []
    scripts = [
        "αβγδεζηθικλμνξοπρστυφχψω∑∏∫√∞≈≠≤≥",
        "漢字仮名交じり文情報処理高速化構造解析",
        "Приветмирнейронныесетивычислениеградиент",
        "مرحبابالعالمالذكاءالاصطناعيالشبكاتالعصبية",
        "def fn(x): return [(k^0x5F)>>2 for k in range(x) if (k&3)!=1]",
        "SELECT t0.id, COALESCE(t1.val, -999.04) FROM tbl_9a JOIN tbl_0f ON t0.k = t1.k;",
        '{"node_id": "x9F-02", "edges": [[0, 7, -0.412], [7, 31, 0.991]], "flags": [true, null, false]}',
        "0xdeadbeef 0x7fff00a1 0x0040c81b 0x99e2a4f0 0x12345678 0xabcdef01",
    ]
    ops = ["=>", "::", "!==", "&&", "||", "^=", "<<=", ">>=", "??", "->", "<=>", "~/", "$#", "@@", "%%"]
    for idx in range(n_docs):
        mode = idx % 4
        h = hashlib.sha256(f"weird_stress_doc_{idx}".encode()).digest()
        vals = [b for b in h]
        lines = []
        if mode == 0:
            # Mode 0: Hex / base64-like key-value telemetry + unusual delimiters
            for j in range(18):
                hh = hashlib.sha256(f"m0_{idx}_{j}".encode()).hexdigest()
                lines.append(f"[{j:02d}|{hh[:8]}]{ops[(vals[j % 32] + j) % len(ops)]}0x{hh[8:20]} :: {hh[20:36]} ;")
        elif mode == 1:
            # Mode 1: Scrambled multi-script + math + code splice
            for j in range(14):
                s1 = scripts[(idx + j) % len(scripts)]
                s2 = scripts[(idx * 3 + j + 2) % len(scripts)]
                cut1 = (vals[j % 32] % max(len(s1) - 6, 1))
                cut2 = (vals[(j + 7) % 32] % max(len(s2) - 6, 1))
                lines.append(f"{s1[cut1:cut1+12]} {ops[(idx+j)%len(ops)]} {s2[cut2:cut2+14]} // #{(idx*17+j)%997}")
        elif mode == 2:
            # Mode 2: Deeply nested brackets & adversarial repetition-with-mutation traps
            tok_base = f"tok_{(idx % 29):02d}"
            for j in range(12):
                d = (j % 5) + 1
                ob = "([{<"[j % 4] * d
                cb = ")]}>"[j % 4] * d
                lines.append(f"{ob}{tok_base}_{j}, {tok_base}_{j^3}, {(idx*j)%101}{cb} {ops[j % len(ops)]} {cb}{ob}")
        else:
            # Mode 3: Reversed / interleaved ASCII + synthetic tabular matrices
            for j in range(14):
                row_nums = [f"{((vals[(j + k) % 32] - 128) / 17.0):+.3f}" for k in range(6)]
                lines.append(f"R{j:02d} | " + " | ".join(row_nums) + f" | {scripts[(idx + j) % 4][:8][::-1]}")
        docs.append("\n".join(lines))
    return docs


def tokenize_into_blocks(tok, texts: list, seq_len: int, n_seqs: int, drop_prefix_tokens: int = 0) -> torch.Tensor:
    """Concatenate real text documents with EOS separators and slice into exact `(n_seqs, seq_len)` LongTensor."""
    eos = tok.eos_token_id if tok.eos_token_id is not None else 0
    buf = []
    need = drop_prefix_tokens + n_seqs * seq_len
    for t in texts:
        ids = tok.encode(t, add_special_tokens=False)
        if len(ids) < 8:
            continue
        buf.extend(ids)
        buf.append(eos)
        if len(buf) >= need:
            break
    if len(buf) < need:
        raise RuntimeError(f"Not enough tokens: got {len(buf)}, needed {need}")
    arr = np.asarray(buf[drop_prefix_tokens:need], dtype=np.int64).reshape(n_seqs, seq_len)
    return torch.from_numpy(arr)


def block_hashes(blocks: torch.Tensor) -> set:
    return {hashlib.sha1(b.numpy().tobytes()).hexdigest() for b in blocks}


@torch.no_grad()
def find_disjoint_capability_branches(text_model, code_blocks: torch.Tensor, foreign_blocks: torch.Tensor, layer_idx: int, n_per_branch: int = 128):
    """Find two clean disjoint Layer-22 neuron groups (Code-leaning `D_A` vs Foreign-leaning `D_B`) using TRAIN slices only."""
    dev = next(text_model.parameters()).device
    mdtype = next(text_model.parameters()).dtype
    blk = text_model.layers[layer_idx]
    mlp = blk.mlp
    M = mlp.gate_proj.out_features

    def mean_sq_act(blocks):
        h_pa, _ = lc.forward_to_layer_post_attn(text_model, blocks[:48], layer_idx=layer_idx, bs=16)
        acc = torch.zeros(M, dtype=torch.float64, device=dev)
        cnt = 0
        for i in range(0, len(h_pa), 16):
            u = blk.post_attention_layernorm(h_pa[i:i + 16].to(device=dev, dtype=mdtype))
            a = (mlp.act_fn(mlp.gate_proj(u)) * mlp.up_proj(u)).float()
            acc += (a ** 2).reshape(-1, M).double().sum(dim=0)
            cnt += a.shape[0] * a.shape[1]
        return (acc / max(cnt, 1)).cpu().numpy()

    e_code = mean_sq_act(code_blocks)
    e_for = mean_sq_act(foreign_blocks)
    # Require non-trivial energy and rank by log-ratio so D_A strongly prefers Code and D_B strongly prefers Foreign!
    eps = 1e-6
    tot = e_code + e_for
    med_e = float(np.median(tot))
    active = tot >= 0.5 * med_e
    ratio = np.log((e_code + eps) / (e_for + eps))
    score_code = np.where(active, ratio, -1e9)
    score_for = np.where(active, -ratio, -1e9)
    D_A = sorted(int(x) for x in np.argsort(-score_code)[:n_per_branch])
    set_A = set(D_A)
    D_B = sorted([int(x) for x in np.argsort(-score_for) if int(x) not in set_A][:n_per_branch])
    assert len(set(D_A) & set(D_B)) == 0
    assert len(D_A) == n_per_branch and len(D_B) == n_per_branch
    mean_lr_A = round(float(ratio[D_A].mean()), 3)
    mean_lr_B = round(float(ratio[D_B].mean()), 3)
    assert mean_lr_A > 0.5, f"D_A (code) not selective enough: {mean_lr_A}"
    assert mean_lr_B < -0.5, f"D_B (foreign) not selective enough: {mean_lr_B}"
    D_all = sorted(D_A + D_B)
    K_all = sorted(i for i in range(M) if i not in set(D_all))
    return dict(
        D_A=D_A, D_B=D_B, D_all=D_all, K_all=K_all,
        label_A="code_branch", label_B="foreign_branch",
        mean_logratio_A=mean_lr_A,
        mean_logratio_B=mean_lr_B,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--model_dir", default="/tmp/gpu_scratch/models/qwen3.5-2b")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--layer_idx", type=int, default=lc.DEFAULT_LAYER_IDX)
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--n_test", type=int, default=128)
    ap.add_argument("--n_held", type=int, default=64)
    ap.add_argument("--n_train", type=int, default=2048)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.smoke:
        args.n_test, args.n_held, args.n_train = 16, 8, 64

    print(f"=== Stage 0: Qwen3.5-2B Testbed & 5-Suite Bundle | layer={args.layer_idx} | smoke={args.smoke} ===", flush=True)

    # 1) Download model cleanly once (skip vision weights if not needed? Keep full snapshot for transformers compat)
    if not os.path.exists(os.path.join(args.model_dir, "config.json")):
        print(f"Downloading {args.model_id} -> {args.model_dir} ...", flush=True)
        os.makedirs(args.model_dir, exist_ok=True)
        snapshot_download(repo_id=args.model_id, local_dir=args.model_dir)
    else:
        print(f"Using cached model at {args.model_dir}", flush=True)

    text_model, lm_head, tok, cfg = lc.load_qwen35_text_backbone(args.model_dir, dtype=lc.DEFAULT_DTYPE, dev=lc.DEV)
    print(
        f"Loaded text backbone: layers={cfg.num_hidden_layers}, d={cfg.hidden_size}, M={cfg.intermediate_size}, "
        f"vocab={cfg.vocab_size}, layer[{args.layer_idx}]={cfg.layer_types[args.layer_idx]}, "
        f"layer[{args.layer_idx+1}]={cfg.layer_types[args.layer_idx+1]}",
        flush=True,
    )

    # 2) Fetch 4 completely disjoint real corpora + deterministic 5th weird stress suite
    ch_test = args.n_test * args.seq_len * 6
    ch_held = args.n_held * args.seq_len * 6
    ch_tr_prose = args.n_train * args.seq_len * 6
    ch_tr_sub = (args.n_train // 4) * args.seq_len * 6

    provenance = {}
    prose_te_txts, provenance["prose_test"] = fetch_first_working([
        ("Salesforce/wikitext", "wikitext-2-raw-v1", "test", 0, ["text"]),
    ], target_chars=ch_test, label="prose_test")

    prose_hd_txts, provenance["prose_held"] = fetch_first_working([
        ("Salesforce/wikitext", "wikitext-2-raw-v1", "validation", 0, ["text"]),
    ], target_chars=ch_held, label="prose_held")

    prose_tr_txts, provenance["prose_train"] = fetch_first_working([
        ("Salesforce/wikitext", "wikitext-103-raw-v1", "train", 0, ["text"]),
        ("Salesforce/wikitext", "wikitext-2-raw-v1", "train", 0, ["text"]),
    ], target_chars=ch_tr_prose, label="prose_train")

    code_te_txts, provenance["code_test"] = fetch_first_working([
        ("Nan-Do/code-search-net-python", "default", "train", 0, ["code", "original_string"]),
        ("flytech/python-codes-25k", "default", "train", 0, ["output", "text"]),
        ("iamtarun/python_code_instructions_18k_alpaca", "default", "train", 0, ["output", "prompt"]),
        ("google-research-datasets/mbpp", "full", "test", 0, ["code"]),
    ], target_chars=ch_test, label="code_test")

    code_tr_txts, provenance["code_train"] = fetch_first_working([
        ("Nan-Do/code-search-net-python", "default", "train", 3000, ["code", "original_string"]),
        ("flytech/python-codes-25k", "default", "train", 3000, ["output", "text"]),
        ("iamtarun/python_code_instructions_18k_alpaca", "default", "train", 3000, ["output", "prompt"]),
        ("google-research-datasets/mbpp", "full", "train", 0, ["code"]),
    ], target_chars=ch_tr_sub + ch_held, label="code_train")

    math_te_txts, provenance["math_test"] = fetch_first_working([
        ("openai/gsm8k", "main", "test", 0, [("question", "answer")]),
        ("HuggingFaceH4/MATH-500", "default", "test", 0, [("problem", "solution")]),
    ], target_chars=ch_test, label="math_test")

    math_tr_txts, provenance["math_train"] = fetch_first_working([
        ("openai/gsm8k", "main", "train", 0, [("question", "answer")]),
        ("meta-math/MetaMathQA", "default", "train", 0, [("query", "response")]),
    ], target_chars=ch_tr_sub + ch_held, label="math_train")

    # Foreign languages (zh + fr + es + de) + structured JSON — strict equal per-language block quotas!
    langs = ("zh", "fr", "es", "de")
    for_te_by_lang, for_tr_by_lang = {}, {}
    for lang in langs:
        tx_te, p_te = fetch_first_working([
            ("wikimedia/wikipedia", f"20231101.{lang}", "train", 0, ["text"]),
        ], target_chars=ch_test // 2, label=f"for_{lang}_test")
        tx_tr, p_tr = fetch_first_working([
            ("wikimedia/wikipedia", f"20231101.{lang}", "train", 2000, ["text"]),
        ], target_chars=(ch_tr_sub + ch_held) // 2, label=f"for_{lang}_train")
        provenance[f"foreign_{lang}_test"] = p_te
        provenance[f"foreign_{lang}_train"] = p_tr
        # Interleave real multilingual prose and structured JSON records derived from them
        for_te_by_lang[lang] = [
            json.dumps({"lang": lang, "id": k, "excerpt": s[:600], "tokens_est": len(s.split())}, ensure_ascii=False)
            if k % 5 == 0 else s
            for k, s in enumerate(tx_te)
        ]
        for_tr_by_lang[lang] = [
            json.dumps({"lang": lang, "id": 2000 + k, "excerpt": s[:600], "tokens_est": len(s.split())}, ensure_ascii=False)
            if k % 5 == 0 else s
            for k, s in enumerate(tx_tr)
        ]

    weird_txts = build_weird_stress_texts(n_docs=max(200, args.n_test * 2))
    provenance["weird_stress_test"] = "deterministic_zero_seed_stress_v1"

    # 3) Tokenize into clean exact `(N, seq_len)` blocks
    prose_test = tokenize_into_blocks(tok, prose_te_txts, args.seq_len, args.n_test)
    prose_held = tokenize_into_blocks(tok, prose_hd_txts, args.seq_len, args.n_held)
    prose_train = tokenize_into_blocks(tok, prose_tr_txts, args.seq_len, args.n_train)

    code_test = tokenize_into_blocks(tok, code_te_txts, args.seq_len, args.n_test)
    n_sub = args.n_train // 4
    n_hd_sub = args.n_held // 4
    code_tr_full = tokenize_into_blocks(tok, code_tr_txts, args.seq_len, n_sub + n_hd_sub)
    code_held, code_train = code_tr_full[:n_hd_sub], code_tr_full[n_hd_sub:]

    math_test = tokenize_into_blocks(tok, math_te_txts, args.seq_len, args.n_test)
    math_tr_full = tokenize_into_blocks(tok, math_tr_txts, args.seq_len, n_sub + n_hd_sub)
    math_held, math_train = math_tr_full[:n_hd_sub], math_tr_full[n_hd_sub:]

    # Equal quota per language (zh / fr / es / de) interleaved so no single script dominates!
    q_te = args.n_test // len(langs)
    q_hd = n_hd_sub // len(langs)
    q_tr = n_sub // len(langs)
    te_per_l = [tokenize_into_blocks(tok, for_te_by_lang[lg], args.seq_len, q_te) for lg in langs]
    tr_full_per_l = [tokenize_into_blocks(tok, for_tr_by_lang[lg], args.seq_len, q_hd + q_tr) for lg in langs]
    # Interleave across languages along axis 0: [zh0, fr0, es0, de0, zh1, ...]
    foreign_test = torch.stack(te_per_l, dim=1).reshape(args.n_test, args.seq_len)
    foreign_held = torch.stack([t[:q_hd] for t in tr_full_per_l], dim=1).reshape(n_hd_sub, args.seq_len)
    foreign_train = torch.stack([t[q_hd:q_hd + q_tr] for t in tr_full_per_l], dim=1).reshape(n_sub, args.seq_len)

    weird_test = tokenize_into_blocks(tok, weird_txts, args.seq_len, args.n_test)

    diverse_held = torch.cat([prose_held[:n_hd_sub], code_held, math_held, foreign_held], dim=0)
    diverse_train = torch.cat([prose_train[:n_sub], code_train, math_train, foreign_train], dim=0)

    # Strict zero-overlap audit between every test split and training/held splits
    test_h = block_hashes(prose_test) | block_hashes(code_test) | block_hashes(math_test) | block_hashes(foreign_test) | block_hashes(weird_test)
    train_h = block_hashes(prose_train) | block_hashes(diverse_train) | block_hashes(prose_held) | block_hashes(diverse_held)
    overlap = len(test_h & train_h)
    assert overlap == 0, f"Data leakage detected: {overlap} overlapping token blocks!"
    print(f"Verified 0 overlapping token blocks between train/held and all 5 test suites.", flush=True)

    # 4) Compute pure weight-norm canonical cuts & disjoint capability dialing branches
    mlp22 = text_model.layers[args.layer_idx].mlp
    cuts = lc.compute_weight_norm_cuts(mlp22)
    cap_dial = find_disjoint_capability_branches(text_model, code_train, foreign_train, layer_idx=args.layer_idx, n_per_branch=128)
    print(f"Capability branches (train-only): D_A(code) logratio={cap_dial['mean_logratio_A']}, D_B(foreign) logratio={cap_dial['mean_logratio_B']}", flush=True)

    # 5) Sanity check: 0%-cut identity KL < 1e-4 & raw Z baseline damage across all 5 suites x 5 cuts!
    test_suites = {
        "prose": prose_test,
        "code": code_test,
        "math": math_test,
        "foreign_struct": foreign_test,
        "weird_stress": weird_test,
    }
    sanity = dict(
        model_id=args.model_id,
        layer_idx=args.layer_idx,
        seq_len=args.seq_len,
        n_test=args.n_test,
        n_train=args.n_train,
        overlap_blocks=overlap,
        provenance=provenance,
        identity_kl={},
        z_damage={},
    )

    cached_eval = {}
    for sn, ids in test_suites.items():
        h_pa, h_fin = lc.forward_to_layer_post_attn(text_model, ids, layer_idx=args.layer_idx, bs=16)
        cached_eval[sn] = (h_pa, h_fin, ids)
        r_id, kl_id = lc.eval_candidate_from_layer(text_model, lm_head, h_pa, h_fin, ids, mlp22, layer_idx=args.layer_idx, bs=8)
        assert float(kl_id.max()) < 1e-4, f"Identity KL failed on {sn}: {kl_id.max()}"
        sanity["identity_kl"][sn] = dict(mean_kl=r_id["kl"], max_kl=round(float(kl_id.max()), 7), ppl_teacher=r_id["ppl_teacher"])
        print(f"  [Identity {sn:<14}] mean_kl={r_id['kl']:.2e} max_kl={kl_id.max():.2e} teacher_ppl={r_id['ppl_teacher']:.2f}", flush=True)

    for cn, cinfo in cuts.items():
        mZ = lc.make_Z_mlp(mlp22, cinfo["D"])
        sanity["z_damage"][cn] = {}
        msg = []
        for sn, (h_pa, h_fin, ids) in cached_eval.items():
            rZ, _ = lc.eval_candidate_from_layer(text_model, lm_head, h_pa, h_fin, ids, mZ, layer_idx=args.layer_idx, bs=8)
            sanity["z_damage"][cn][sn] = rZ
            msg.append(f"{sn}:{rZ['kl']:.4f}(ppl={rZ['ppl_student']:.1f})")
        print(f"  [Raw Z {cn:<4} ({len(cinfo['D']):4d} del)] " + " | ".join(msg), flush=True)

    bundle = dict(
        model_id=args.model_id,
        model_dir=args.model_dir,
        layer_idx=args.layer_idx,
        seq_len=args.seq_len,
        test_suites=test_suites,
        prose_held=prose_held,
        prose_train=prose_train,
        diverse_held=diverse_held,
        diverse_train=diverse_train,
        cuts=cuts,
        cap_dial=cap_dial,
        provenance=provenance,
    )
    bundle_p = os.path.join(args.out_dir, "eval_bundle.pt")
    torch.save(bundle, bundle_p)
    sanity["elapsed_sec"] = round(time.time() - t0, 1)
    sanity_p = os.path.join(args.out_dir, "stage0_sanity.json")
    json.dump(sanity, open(sanity_p, "w"), indent=1)
    print(f"Saved {bundle_p} and {sanity_p} in {sanity['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
