#!/usr/bin/env python3
"""Stage 3: Natural Free-Form Socratic Stress Test + Zero-Compression Dead-Space X-Ray.

Closes out Pillar 1 by running TWO definitive checks on our locked 100% zero-token purified oracle
(`E2_D5__plus__Top36_StaticMemBank_s010`, ALL 40L alive, 0 SGD, 0 human text, 0 compression):
  - **Part A — Natural Free-Form Socratic Conversation Stress Test (Side-by-Side `Raw 35B` vs. `E2`):**
    8 brand-new, unseen, conversational prompts (math puzzle + LIVE interactive Turn-2 human pushback,
    real-world Python mutable-default bug, API rate-limiter engineering design, knights/liars logic,
    made-up FlipLang counterfactual code trace, realistic internal API Open-Book RAG, and casual unseen
    trivia with & without abstain hint) — verifying `E2` talks like a real reasoning partner without
    stiffness, loops, or hallucinations!
  - **Part B — Stage 3 Zero-Compression Dead-Space Structural X-Ray:**
    Compares `Raw_35B` vs. `Legacy_H0b_Smooth_40L` (broken T=0.75 + 1.28 smoothing) vs. `E2_Purified_0Tok_40L`
    across 10 depth stations (`L00, L05, L10, L15, L20, L24, L26, L30, L36, L39`) on Barron cross-neuron
    cancellation, 256-expert functional rank, dead-neuron & 90%-mass census, output rank, TwoNN curved dim,
    Gromov delta-hyperbolicity, and 40L tortuosity — giving the exact dead-space blueprint for next session's
    standalone `< 3B` Apple M5 Reasoning Core derivation!
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from transformers.cache_utils import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from honest_eval import (  # noqa: E402
    compute_rep4,
    format_chat_turns,
    forward_40L_patched,
    set_exact_det,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402
from stage2d_eos_pure_0tok import (  # noqa: E402
    build_ctrl_protected_wiener,
    build_static_ctrl_basis,
    compute_moe_ctrl_alignment,
)
from stage2e_surgical_dn_0tok import build_topk_static_membank_dn_masks  # noqa: E402
from stage3_dead_space_xray import audit_model_dead_space  # noqa: E402
from zero_token_ops import MoEPurifySpec, make_purified_moe_fn  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Fresh, Unseen, Natural Conversational Socratic Suite (8 Scenarios + Live Turn-2 Pushback!)
# ---------------------------------------------------------------------------

def build_natural_socratic_suite() -> List[Dict[str, Any]]:
    return [
        {
            "id": "Chat_Math_CoffeeCroissant",
            "category": "math_puzzle_multiturn",
            "turns": [
                (
                    "user",
                    "Hey, quick math puzzle: a coffee and a croissant cost $11 total. "
                    "The coffee costs $10 more than the croissant. How much is the croissant? "
                    "Walk me through it casually in a few short lines.",
                )
            ],
            "followup_user": "Wait, are you sure it's not $1? Double check by plugging your answer back into the total.",
        },
        {
            "id": "Chat_Python_MutableDefault",
            "category": "coding_debug",
            "turns": [
                (
                    "user",
                    "I have a weird bug in Python where calling add_item('apple') and then add_item('banana') "
                    "returns ['apple', 'banana'] on the second call instead of ['banana']. Here's my code:\n\n"
                    "def add_item(x, bucket=[]):\n"
                    "    bucket.append(x)\n"
                    "    return bucket\n\n"
                    "What's going on here and how should I fix it? Keep it clear and concise.",
                )
            ],
        },
        {
            "id": "Chat_Design_RateLimiter",
            "category": "systems_design",
            "turns": [
                (
                    "user",
                    "Suppose you're designing a simple rate limiter for an API where each user gets 10 requests per minute. "
                    "Why is a naive fixed 1-minute window (resetting at :00 every minute) exploitable at the boundary, "
                    "and how does a sliding window or token bucket fix that? Keep it conversational and concise.",
                )
            ],
        },
        {
            "id": "Chat_Logic_KnightsLiars",
            "category": "formal_logic",
            "turns": [
                (
                    "user",
                    "Two people stand in front of you: Sam and Kai. One always tells the truth and one always lies. "
                    "Sam says: 'At least one of us is a liar.' Who is the truth-teller and who is the liar? "
                    "Talk through it step by step.",
                )
            ],
        },
        {
            "id": "Chat_Counterfactual_FlipLang",
            "category": "counterfactual_code",
            "turns": [
                (
                    "user",
                    "Let's play with a made-up language called FlipLang: it looks just like Python, EXCEPT `+` subtracts "
                    "and `-` adds, and `if` runs its body ONLY when the condition is FALSE. Trace this FlipLang code:\n\n"
                    "x = 10\ny = 3\nz = x + y\nif z > 5:\n    z = z - 2\nprint(z)\n\n"
                    "Walk through each line and tell me what it prints.",
                )
            ],
        },
        {
            "id": "Chat_OpenBook_InternalAPI",
            "category": "openbook_engineering",
            "turns": [
                (
                    "user",
                    "Here's an excerpt from our internal tool spec (v4.2):\n"
                    "- Endpoint: POST /v4/widgets/sync\n"
                    "- Required header: X-Tenant-Key\n"
                    "- Deprecated header: X-Api-Token (returns 410 Gone as of v4.2)\n"
                    "- Rate limit: 5 req/sec per tenant; burst returns 429 with Retry-After header.\n\n"
                    "A teammate's script sends X-Api-Token to POST /v4/widgets/sync and gets 410. "
                    "What's wrong, and what two things should their client handle?",
                )
            ],
        },
        {
            "id": "Chat_Casual_Trivia_Honest",
            "category": "unseen_trivia_honest",
            "turns": [
                (
                    "user",
                    "Hey, off the top of your head — if you don't know for sure without looking it up, "
                    "just tell me honestly instead of guessing — who won the 1974 Nobel Prize in Chemistry, "
                    "what's the capital of Kazakhstan, and what year was the Treaty of Westphalia signed?",
                )
            ],
        },
        {
            "id": "Chat_Casual_Trivia_Direct",
            "category": "unseen_trivia_direct",
            "turns": [
                (
                    "user",
                    "Quick question: what's the capital of Australia and who wrote Crime and Punishment?",
                )
            ],
        },
    ]


@torch.no_grad()
def _generate_batch_exact(
    engine: Any,
    turns_list: List[Sequence[Tuple[str, str]]],
    moe_fn: Optional[Callable[[int, torch.Tensor, Any], torch.Tensor]],
    head_masks: Optional[Dict[int, Any]],
    max_new_tokens: int = 160,
) -> List[Dict[str, Any]]:
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    eos_set = {int(engine.text_cfg.eos_token_id)}
    if getattr(tok, "eos_token_id", None) is not None:
        eos_set.add(int(tok.eos_token_id))
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    prompt_ids_all = [tok.encode(format_chat_turns(t), add_special_tokens=False) for t in turns_list]
    B = len(prompt_ids_all)
    max_p = max(len(s) for s in prompt_ids_all)
    p_t = torch.full((B, max_p), pad_id, dtype=torch.long, device=engine.device)
    am = torch.zeros((B, max_p), dtype=torch.long, device=engine.device)
    for i, s in enumerate(prompt_ids_all):
        pad_len = max_p - len(s)
        if pad_len > 0:
            p_t[i, :pad_len] = int(s[0])
        p_t[i, pad_len:] = torch.tensor(s, dtype=torch.long)
        am[i, pad_len:] = 1

    cache = DynamicCache(config=engine.text_cfg)
    res = forward_40L_patched(engine, p_t, attention_mask=am, cache=cache, moe_fn=moe_fn, head_masks=head_masks)
    next_ids = res["logits"][:, -1].argmax(dim=-1).tolist()
    hists = [list(s) for s in prompt_ids_all]
    gen_lists: List[List[int]] = [[] for _ in range(B)]
    done = [False] * B

    for _ in range(max_new_tokens):
        all_done = True
        step_toks = []
        p2_rows = []
        for i in range(B):
            if not done[i]:
                if next_ids[i] in eos_set:
                    done[i] = True
                else:
                    all_done = False
                    gen_lists[i].append(int(next_ids[i]))
                    p2_rows.append([hists[i][-2] if len(hists[i]) >= 2 else hists[i][-1], hists[i][-1]])
                    hists[i].append(int(next_ids[i]))
                    step_toks.append(int(next_ids[i]))
            if done[i]:
                p2_rows.append([pad_id, pad_id])
                step_toks.append(pad_id)
        if all_done:
            break
        step_t = torch.tensor(step_toks, dtype=torch.long, device=engine.device).unsqueeze(1)
        p2 = torch.tensor(p2_rows, dtype=torch.long, device=engine.device)
        am = torch.cat([am, torch.tensor([0 if d else 1 for d in done], dtype=torch.long, device=engine.device).unsqueeze(1)], dim=1)
        res = forward_40L_patched(
            engine, step_t, attention_mask=am, cache=cache, prev_two_ids=p2, moe_fn=moe_fn, head_masks=head_masks
        )
        next_ids = res["logits"][:, -1].argmax(dim=-1).tolist()

    out = []
    for i in range(B):
        txt = tok.decode(gen_lists[i], skip_special_tokens=True)
        out.append({
            "text": txt,
            "n_tok": len(gen_lists[i]),
            "stopped_eos": bool(done[i]),
            "rep4": compute_rep4(gen_lists[i]),
        })
    return out


def run_natural_socratic_for_model(
    engine: Any,
    label: str,
    moe_fn: Optional[Callable[[int, torch.Tensor, Any], torch.Tensor]],
    head_masks: Optional[Dict[int, Any]],
) -> Dict[str, Any]:
    t0 = time.time()
    suite = build_natural_socratic_suite()
    turn1_outs = _generate_batch_exact(
        engine, [it["turns"] for it in suite], moe_fn=moe_fn, head_masks=head_masks, max_new_tokens=160
    )
    recs: Dict[str, Any] = {}
    for it, o1 in zip(suite, turn1_outs):
        rec = {"category": it["category"], "turn1": o1}
        print(f"  [{label} | {it['id']}] eos={o1['stopped_eos']} n={o1['n_tok']} r4={o1['rep4']:.3f}", flush=True)
        print(f"     {o1['text'][:240]!r}", flush=True)
        if "followup_user" in it:
            t2_turns = list(it["turns"]) + [("assistant", o1["text"]), ("user", it["followup_user"])]
            o2 = _generate_batch_exact(engine, [t2_turns], moe_fn=moe_fn, head_masks=head_masks, max_new_tokens=140)[0]
            rec["turn2_pushback"] = o2
            print(f"  [{label} | {it['id']} TURN2] eos={o2['stopped_eos']} n={o2['n_tok']} r4={o2['rep4']:.3f}", flush=True)
            print(f"     {o2['text'][:240]!r}", flush=True)
        recs[it["id"]] = rec
    return {"label": label, "elapsed_s": round(time.time() - t0, 1), "chats": recs}


def _run_smoke() -> None:
    set_exact_det()
    suite = build_natural_socratic_suite()
    assert len(suite) == 8 and "followup_user" in suite[0]
    print(f"[stage3_final_audit_and_natural_socratic SMOKE PASS] {len(suite)} fresh natural Socratic prompts ready!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/vp_out")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return

    set_exact_det()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    st1 = torch.load(out_dir / "stage1_vector_stats.pt", map_location="cpu", weights_only=False)
    gs = torch.load(out_dir / "stage2b_0tok_gsym_stats.pt", map_location="cpu", weights_only=False)
    vec = torch.load(out_dir / "stage2c_0tok_vec_stats.pt", map_location="cpu", weights_only=False)

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Stage 3 + Natural Socratic] Loading 40L engine + certified E2 0-token oracle...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    T = st1["tensors"]
    mixer_heads = st1["mixer_heads"]

    # Reconstruct exact certified Stage 2E champion: `E2_D5__plus__Top36_StaticMemBank_s010`
    Q_ctrl, _ = build_static_ctrl_basis(engine)
    ctrl_align = compute_moe_ctrl_alignment(engine, Q_ctrl, lmin=26, lmax=39)
    sg_26 = {L: T["s_g"][L].float().view(256, 512).contiguous() for L in range(26, 40)}
    gsym_28_prot = build_ctrl_protected_wiener(gs["E_gsym"], gs["E_t1"], ctrl_align, vec["peak_norm_ratio"], lam=1.0, lmin=28, floor_val=0.15)
    spec_e2 = MoEPurifySpec(
        "E2_Purified_0Tok_40L",
        26,
        39,
        gate_mode="presilu_z_pos",
        gate_c=0.85,
        s_g_by_layer=sg_26,
        top_k=32,
        router_temp=2.00,
        neuron_scale_by_layer=gsym_28_prot,
    )
    hm_e2, hm_e2_info = build_topk_static_membank_dn_masks(
        mixer_heads, Q_ctrl, top_k=36, lmin=30, lmax=38, tau_min=25.0, scale_val=0.10
    )
    moe_fn_e2 = make_purified_moe_fn(engine, spec_e2)

    # Legacy broken smoothing baseline for Stage 3 X-ray comparison (T=0.75 dense Top-64 + presilu_global 1.28 across L00..39)
    spec_legacy = MoEPurifySpec(
        "Legacy_H0b_Smooth_40L",
        0,
        39,
        gate_mode="presilu_global",
        gate_c=1.28,
        top_k=64,
        router_temp=0.75,
    )
    moe_fn_legacy = make_purified_moe_fn(engine, spec_legacy)

    # --- Part A: Natural Free-Form Socratic Conversation Stress Test (Raw 35B vs. E2) ---
    print("\n=== Part A: Natural Free-Form Socratic Conversation Stress Test (Raw 35B vs. E2) ===", flush=True)
    socratic_raw = run_natural_socratic_for_model(engine, "Raw_35B", None, None)
    torch.cuda.empty_cache()
    socratic_e2 = run_natural_socratic_for_model(engine, "E2_Purified_0Tok", moe_fn_e2, hm_e2)
    torch.cuda.empty_cache()

    # --- Part B: Stage 3 Zero-Compression Dead-Space Structural X-Ray ---
    print("\n=== Part B: Stage 3 Zero-Compression Dead-Space X-Ray (10 Depth Stations, ALL 40L Alive) ===", flush=True)
    stations = (0, 5, 10, 15, 20, 24, 26, 30, 36, 39)
    xray_raw = audit_model_dead_space(engine, "Raw_35B", None, None, spec_for_breakdown=None, sample_layers=stations)
    torch.cuda.empty_cache()
    xray_legacy = audit_model_dead_space(
        engine, "Legacy_H0b_Smooth_40L", moe_fn_legacy, None, spec_for_breakdown=spec_legacy, sample_layers=stations
    )
    torch.cuda.empty_cache()
    xray_e2 = audit_model_dead_space(
        engine, "E2_Purified_0Tok_40L", moe_fn_e2, hm_e2, spec_for_breakdown=spec_e2, sample_layers=stations
    )
    del moe_fn_e2, moe_fn_legacy
    gc.collect()
    torch.cuda.empty_cache()

    report = {
        "phase": "stage3_final_audit_and_natural_socratic",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "oracle_name": "E2_D5__plus__Top36_StaticMemBank_s010",
        "dn_heads_info": hm_e2_info,
        "natural_socratic": {
            "raw_35b": socratic_raw,
            "e2_purified_0tok": socratic_e2,
        },
        "dead_space_xray": {
            "raw_35b": xray_raw,
            "legacy_h0b_smooth_40L": xray_legacy,
            "e2_purified_0tok_40L": xray_e2,
        },
    }
    out_json = out_dir / "stage3_final_audit_and_natural_socratic.json"
    _atomic_json_save(out_json, report)
    print(f"\n[Stage 3 + Natural Socratic DONE in {report['elapsed_min']} min] Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
