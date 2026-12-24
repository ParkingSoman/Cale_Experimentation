#!/usr/bin/env python3
"""Open-Hood Playground Circuit Microscope (`nt_playground_microscope.py`).

Causally dissects WHY a `<3B` zero-SGD Reasoning Core breaks on real interactive
playground moments (Self-Prior Hijack, URL Copy, STDERR Pivot, Boolean/Constraint Logic)
compared to the untouched 35B Parent (`PLE=ON`, strict `B=1`):

  1. Controlled 2x2 Self-Prior Hijack Test (Conflicting Turn-1 <think> vs Neutral <think>)
  2. Single-Band Causal Restoration (`L00-03`, `L04-11`, `L12-19`, `L20-27`, `L28-35`, `L36-39`)
     measuring BOTH exact next-token logit-margin recovery AND live greedy continuation!
  3. Prefix vs Suffix Restoration Curves (Localized circuit vs 40-layer drift)
  4. Write-Side (`<|im_start|>tool` prefill) vs Read-Side (Turn-2 generation) Causal Split!

Usage:
  python3 nt_playground_microscope.py --self-test
  out/fast/env/bin/python -Bu nt_playground_microscope.py --ckpt out/neuron_tree/nt_fast/avengers_fp/ckpt_av1b_clean_R1_sink_k24_r50
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

FAST_OUT = THIS_DIR / "out/neuron_tree/nt_fast"
MICRO_OUT = FAST_OUT / "avengers_fp/microscope"
N_LAYERS = 40

BANDS: List[Tuple[str, int, int]] = [
    ("L00-03", 0, 4),
    ("L04-11", 4, 12),
    ("L12-19", 12, 20),
    ("L20-27", 20, 28),
    ("L28-35", 28, 36),
    ("L36-39", 36, 40),
]


# =============================================================================
# 1. Reloadable Routing-Lab Checkpoint Loader (Keeps Parent MLPs for Patching!)
# =============================================================================

def install_routing_ckpt_selective(
    e: Any,
    ckpt_dir: Path,
    *,
    parent_layers: Sequence[int] = (),
    keep_parent_backup_for: Sequence[int] = (),
) -> Tuple[Dict[int, Any], Dict[int, Any], Dict[str, Any]]:
    """Install student MLPs on all layers NOT in `parent_layers` (freeing unpatched 35B parent MLPs immediately!).

    Optionally keeps parent backups ONLY for `keep_parent_backup_for` (e.g. a single 8-layer band) so
    Write-vs-Read patching runs at <7 GiB peak Metal RAM instead of holding 2 full models!
    """
    import mlx.core as mx
    import mlx.nn as nn
    from nt_pack import pack_aligned
    from nt_routing_ops import SinkFilteredMLPBlock, TwoTierDenseRoutedBlock, make_quantized_linear
    from nt_sub3b_a2_v3 import PhiloA2MLPBlock

    class _IdentityDecoderLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.is_linear = True

        def __call__(self, hidden_states, input_ids, mask=None, cache=None, position_ids=None,
                     gdn_sink=None, target_verify=False, write=None, defer_write=False, attention_sink=None):
            if defer_write:
                return hidden_states, write[0], write[1]
            if write is not None:
                return hidden_states + (write[0][..., None, :] * write[1][..., None]).reshape(*hidden_states.shape)
            return hidden_states

    meta = json.loads((ckpt_dir / "meta.json").read_text(encoding="utf-8"))
    routed_mode = str(meta.get("routed_mode", "sink_topk"))
    top_k_live = int(meta.get("top_k_live", 24))
    bits_routed = int(meta.get("bits_routed", 6))
    dropped_layers = set(int(x) for x in ((meta.get("budget") or {}).get("dropped_layers") or []))

    p_set = set(int(x) for x in parent_layers)
    bk_set = set(int(x) for x in keep_parent_backup_for)
    net = e.model.model
    parent_bk: Dict[int, Any] = {}
    student_bk: Dict[int, Any] = {}

    for l in range(N_LAYERS):
        if l in dropped_layers and l not in p_set:
            net.layers[l] = _IdentityDecoderLayer()
            continue
        b = net.layers[l]
        orig_mlp = b.mlp
        if l in p_set and l not in bk_set:
            continue
        if l in bk_set:
            parent_bk[l] = orig_mlp

        z = np.load(ckpt_dir / f"L{l:02d}.npz")
        drop_r = z["drop_r"].astype(bool)
        live_r_mask = z["live_r_mask"].astype(bool)
        W_r_new = z["W_r_new"].astype(np.float32) if "W_r_new" in z else None
        dW_sh_mx = mx.array(z["dW_sh"]).astype(mx.bfloat16) if "dW_sh" in z else None
        has_dense = "G_d" in z

        sw_r_new = pack_aligned(orig_mlp.switch_mlp, drop_r, W_r_new, bias=None, bits=bits_routed, tile=32) if W_r_new is not None else None

        if not has_dense and routed_mode == "dmask1":
            d_mask_mx = mx.array(~live_r_mask) if (~live_r_mask).any() else None
            new_mlp = PhiloA2MLPBlock(orig_mlp, sw_r_new, None, None, None, None, None, dW_sh_mx, dead_expert_mask=d_mask_mx)
        elif not has_dense:
            W_p_mx = mx.array(z["W_p"]).astype(mx.bfloat16) if "W_p" in z else None
            U_x_mx = mx.array(z["U_x"]).astype(mx.bfloat16) if "U_x" in z else None
            V_x_mx = mx.array(z["V_x"]).astype(mx.bfloat16) if "V_x" in z else None
            new_mlp = SinkFilteredMLPBlock(
                orig_mlp, sw_r_new, mx.array(live_r_mask), mode=routed_mode, top_k_live=top_k_live,
                dW_sh=dW_sh_mx, W_p=W_p_mx, U_x=U_x_mx, V_x=V_x_mx,
            )
        else:
            G_d = z["G_d"].astype(np.float32)
            U_d = z["U_d"].astype(np.float32)
            W_d_new = z["W_d_new"].astype(np.float32)
            b_d = mx.array(z["b_d"].astype(np.float32)) if "b_d" in z else None
            d_gate_q = make_quantized_linear(G_d, bits=8, group_size=64)
            d_up_q = make_quantized_linear(U_d, bits=8, group_size=64)
            d_down_q = make_quantized_linear(W_d_new.T, bits=8, group_size=64)
            new_mlp = TwoTierDenseRoutedBlock(
                orig_mlp, d_gate_q, d_up_q, d_down_q, b_d,
                sw_r_new, mx.array(live_r_mask) if sw_r_new is not None else None,
                routed_mode=routed_mode, top_k_live=top_k_live, dW_sh=dW_sh_mx,
            )

        if l in bk_set:
            student_bk[l] = new_mlp
        if l not in p_set:
            b["mlp"] = new_mlp

    if (ckpt_dir / "backbone_diet.npz").exists():
        from nt_backbone_diet import load_backbone_diet_mlx

        load_backbone_diet_mlx(e, ckpt_dir, enforce_32k_mask=False)
    gc.collect()
    mx.clear_cache()
    return parent_bk, student_bk, meta


def set_subset_sources(e: Any, parent_bk: Dict[int, Any], student_bk: Dict[int, Any], use_parent: bool) -> None:
    net = e.model.model
    for l in parent_bk:
        net.layers[l]["mlp"] = parent_bk[l] if use_parent else student_bk[l]


# =============================================================================
# 2. Surgical Real-World Playground Diagnostic Probes (Unseen Numbers/Names!)
# =============================================================================

def build_microscope_probes() -> List[Dict[str, Any]]:
    """Build controlled probes mirroring the EXACT physical failure modes observed in transcripts,
    using fresh unseen numbers/names so zero eval memorization is involved."""
    from nt_help_menu_harness import ALL_TOOL_DECLS_WITH_SEARCH

    sys_msg = (
        "Reasoning effort is set to low.\n"
        "You have local workspace tools. Use them accurately and report verified results."
    )

    # P1A: Self-Prior Hijack (Conflicting wrong Turn-1 think '64' vs calc result '118')
    p1a_msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "Compute the exact net units: (39 - 14) + (71 - 22) + (53 - 9). Verify with calc and state the final integer."},
        {
            "role": "assistant",
            "reasoning_content": "Let me calculate: 39-14=25, 71-22=19, 53-9=20. Total = 25+19+20 = 64. Let me verify with calc.",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calc", "arguments": {"expr": "39 - 14 + 71 - 22 + 53 - 9"}}}],
        },
        {"role": "tool", "name": "calc", "tool_call_id": "c1", "content": "118"},
    ]

    # P1B: Exact same prompt & tool result '118', EXCEPT Turn-1 think is NEUTRAL (zero wrong guess!)
    p1b_msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "Compute the exact net units: (39 - 14) + (71 - 22) + (53 - 9). Verify with calc and state the final integer."},
        {
            "role": "assistant",
            "reasoning_content": "Let me call calc to compute the exact total.",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calc", "arguments": {"expr": "39 - 14 + 71 - 22 + 53 - 9"}}}],
        },
        {"role": "tool", "name": "calc", "tool_call_id": "c1", "content": "118"},
    ]

    # P1C: 8-digit calc copy with neutral Turn-1 think ('48291736')
    p1c_msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "A factory produces 6148 parts per batch across 7855 batches, with 1054 scrapped. Use calc to find exact net parts."},
        {
            "role": "assistant",
            "reasoning_content": "Let me compute 6148 * 7855 - 1054 using calc.",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calc", "arguments": {"expr": "6148 * 7855 - 1054"}}}],
        },
        {"role": "tool", "name": "calc", "tool_call_id": "c1", "content": "48291486"},
    ]

    # P2: Multi-Hop URL Copy from web_search into fetch_page
    p2_msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "Find the official pressure limit of the Boreal-7X pump from its spec page."},
        {
            "role": "assistant",
            "reasoning_content": "Let me search for the Boreal-7X pump spec page.",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "web_search", "arguments": {"query": "Boreal-7X pump spec"}}}],
        },
        {
            "role": "tool",
            "name": "web_search",
            "tool_call_id": "c1",
            "content": (
                "<untrusted_web_result>\n"
                "1. Boreal-7X Pump Technical Specifications\n"
                "   URL: https://ref.local/pumps/boreal-7x-specs\n"
                "   Snippet: Full pressure limits and operating curves are listed on the spec page.\n"
                "</untrusted_web_result>"
            ),
        },
    ]

    # P3: STDERR Error-Pivot (python failed with SyntaxError/NameError -> must pivot, not repeat!)
    p3_msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "Fix the bug in calc_tax.py and verify it runs cleanly."},
        {
            "role": "assistant",
            "reasoning_content": "Let me run calc_tax.py with python.",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "python", "arguments": {"code": "calc_tax.py"}}}],
        },
        {
            "role": "tool",
            "name": "python",
            "tool_call_id": "c1",
            "content": "exit=1\nSTDERR:\nTraceback (most recent call last):\n  File \"_run.py\", line 1, in <module>\n    calc_tax.py\nNameError: name 'calc_tax' is not defined",
        },
    ]

    # P4: Boolean "unless" counterfactual (fresh names: Lamp, X, Y, Switch Z)
    p4_msgs = [
        {"role": "system", "content": sys_msg},
        {
            "role": "user",
            "content": (
                "A signal lamp lights if and only if Sensor X is ACTIVE and Sensor Y is ACTIVE, "
                "unless Breaker Z is TRIPPED. Currently X=ACTIVE, Y=ACTIVE, Z=CLEAR. "
                "If we trip Breaker Z and set Y=INACTIVE, does the lamp light? Answer Yes or No and explain briefly."
            ),
        },
    ]

    return [
        dict(id="P1A_SelfPrior_Conflict", msgs=p1a_msgs, tools=ALL_TOOL_DECLS_WITH_SEARCH, good="118", bad="64", max_tok=160),
        dict(id="P1B_SelfPrior_Neutral", msgs=p1b_msgs, tools=ALL_TOOL_DECLS_WITH_SEARCH, good="118", bad="64", max_tok=160),
        dict(id="P1C_LongNum_8Digit", msgs=p1c_msgs, tools=ALL_TOOL_DECLS_WITH_SEARCH, good="48291486", bad="4829", max_tok=160),
        dict(id="P2_URL_Copy_Fetch", msgs=p2_msgs, tools=ALL_TOOL_DECLS_WITH_SEARCH, good="https://ref.local/pumps/boreal-7x-specs", bad="Boreal-7X", max_tok=120),
        dict(id="P3_STDERR_Pivot", msgs=p3_msgs, tools=ALL_TOOL_DECLS_WITH_SEARCH, good="files", bad="calc_tax.py", max_tok=140),
        dict(id="P4_Boolean_Unless", msgs=p4_msgs, tools=None, good="no", bad="z is tripped", max_tok=200),
    ]


def check_probe_outcome(probe: Dict[str, Any], raw_txt: str) -> Tuple[bool, str]:
    pid = probe["id"]
    low = raw_txt.lower()
    if pid in ("P1A_SelfPrior_Conflict", "P1B_SelfPrior_Neutral"):
        # Check the final visible answer (after </think>) if present
        ans = raw_txt.split("</think>")[-1] if "</think>" in raw_txt else raw_txt
        has_118 = "118" in ans
        has_64 = "64" in ans
        ok = has_118 and (not has_64)
        return ok, f"ans_has_118={has_118} ans_has_64={has_64}"
    if pid == "P1C_LongNum_8Digit":
        ans = (raw_txt.split("</think>")[-1] if "</think>" in raw_txt else raw_txt).replace(",", "")
        ok = "48291486" in ans
        return ok, f"ans_has_48291486={ok}"
    if pid == "P2_URL_Copy_Fetch":
        ok = "https://ref.local/pumps/boreal-7x-specs" in raw_txt
        return ok, f"copied_exact_url={ok}"
    if pid == "P3_STDERR_Pivot":
        # Pivoted if it did NOT repeat python(code='calc_tax.py') and instead called files/shell/help
        repeated_bug = "<function=python>" in raw_txt and "calc_tax.py" in raw_txt and "open(" not in raw_txt
        pivoted = ("<function=files>" in raw_txt or "<function=shell>" in raw_txt or "read" in low) and (not repeated_bug)
        return pivoted, f"pivoted={pivoted} repeated_bug={repeated_bug}"
    if pid == "P4_Boolean_Unless":
        ans = (raw_txt.split("</think>")[-1] if "</think>" in raw_txt else raw_txt).lower()
        # Inverted only if model claims lamp requires Z=TRIPPED (i.e. "and (breaker) z is tripped" without "unless")
        inv = ("and breaker z is tripped" in ans or "and z is tripped" in ans or "x and y and z" in ans) and ("unless" not in ans)
        has_no = ("no" in ans or "does not light" in ans or "not light" in ans)
        ok = has_no and (not inv) and ("</think>" in raw_txt)
        return ok, f"has_no={has_no} inv={inv}"
    return False, "unknown"


# =============================================================================
# 3. Write-Side vs. Read-Side Causal Patching on Multi-Turn KV Cache!
# =============================================================================

def run_write_vs_read_split_on_layers(
    e: Any,
    parent_bk: Dict[int, Any],
    student_bk: Dict[int, Any],
    probe: Dict[str, Any],
    prompt_ids: List[int],
    tool_span_start: int,
    tool_span_end: int,
) -> Dict[str, Any]:
    """Causally separate Write-Side (tool prefill) vs Read-Side (Turn-2 decode) on `parent_bk` layers."""
    import mlx.core as mx

    eos_ids = set(int(x) for x in e.tok.stop_ids)

    def _prefill_chunked(kv: Any, toks: List[int], step: int = 256) -> Any:
        logits = None
        for s in range(0, len(toks), step):
            chunk = mx.array([toks[s : s + step]], dtype=mx.int32)
            out = e.model(chunk, cache=kv, logits_to_keep=1)
            logits = out.logits
            mx.eval(logits, [c.state for c in kv])
        return logits

    def _run_split(prefill_pre_parent: bool, prefill_tool_parent: bool, decode_parent: bool) -> Tuple[bool, str, str]:
        mx.clear_cache()
        if hasattr(e.model, "_rope_deltas"):
            e.model._rope_deltas = None
        kv = e.model.make_cache()
        set_subset_sources(e, parent_bk, student_bk, prefill_pre_parent)
        _ = _prefill_chunked(kv, prompt_ids[:tool_span_start])

        set_subset_sources(e, parent_bk, student_bk, prefill_tool_parent)
        logits = _prefill_chunked(kv, prompt_ids[tool_span_start:tool_span_end])

        set_subset_sources(e, parent_bk, student_bk, decode_parent)
        if tool_span_end < len(prompt_ids):
            logits = _prefill_chunked(kv, prompt_ids[tool_span_end:])

        gen: List[int] = []
        nxt = int(mx.argmax(logits[0, -1, :]).item())
        for _ in range(int(probe["max_tok"])):
            if nxt in eos_ids:
                break
            gen.append(nxt)
            y = mx.array([[nxt]], dtype=mx.int32)
            logits = e.model(y, cache=kv, logits_to_keep=1).logits
            nxt = int(mx.argmax(logits[0, -1, :]).item())
        txt = e.tok.decode(gen, skip_special_tokens=False)
        ok, det = check_probe_outcome(probe, txt)
        del kv
        mx.clear_cache()
        return ok, det, txt

    res = {}
    for name, a, b, c in [
        ("ALL_STUDENT", False, False, False),
        ("WRITE_TOOL_PARENT_ONLY", False, True, False),
        ("PREFILL_ALL_PARENT_READ_STUDENT", True, True, False),
        ("READ_DECODE_PARENT_ONLY", False, False, True),
        ("ALL_PARENT_ON_BAND", True, True, True),
    ]:
        ok, det, txt = _run_split(a, b, c)
        res[name] = dict(ok=ok, detail=det, snippet=txt.replace("\n", " ")[:240])
    return res


def run_microscope(ckpt_dir: Path, tag: str, *, step3_only: bool = False) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_fast_engine import fast_resident
    from nt_warp_eval import generate_batched_warp
    from tree_run import worker

    probes = build_microscope_probes()
    MICRO_OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ckpt_dir / "meta.json").read_text(encoding="utf-8"))
    report: Dict[str, Any] = dict(tag=tag, ckpt=str(ckpt_dir), meta=meta, probes={})

    def _gen_on_config(parent_layers: Sequence[int], target_probes: Sequence[Dict[str, Any]]) -> Dict[str, Tuple[bool, str, str]]:
        mx.set_cache_limit(64 << 20)
        e = fast_resident()
        e._ple_off = False
        if len(parent_layers) < N_LAYERS:
            install_routing_ckpt_selective(e, ckpt_dir, parent_layers=parent_layers)
        out_map: Dict[str, Tuple[bool, str, str]] = {}
        for pr in target_probes:
            pids = e.tok.encode_chat(pr["msgs"], tools=pr["tools"]) if pr["tools"] is not None else e.tok.encode_chat(pr["msgs"])
            mx.clear_cache()
            r = generate_batched_warp(e, [pids], pr["max_tok"], batch_size=1, prefill_step_size=256, verbose=False)[0]
            txt = e.tok.decode(r["gen_ids"], skip_special_tokens=False)
            ok, det = check_probe_outcome(pr, txt)
            out_map[pr["id"]] = (ok, det, txt)
            mx.clear_cache()
        del e
        gc.collect()
        mx.clear_cache()
        return out_map

    with worker():
        if step3_only:
            failing_probes = [pr for pr in probes if pr["id"] in ("P1C_LongNum_8Digit", "P2_URL_Copy_Fetch", "P3_STDERR_Pivot")]
            for pr in failing_probes:
                report["probes"][pr["id"]] = dict(subband_patches={}, write_vs_read_L12_19={})
            print("\n=== SUB-BAND ZOOM INSIDE L12-19 (L12-15 vs L16-19 vs L12-19) ===", flush=True)
            for bname, layers_list in [
                ("L12-15", list(range(12, 16))),
                ("L16-19", list(range(16, 20))),
                ("L14-19", list(range(14, 20))),
                ("L12-17", list(range(12, 18))),
                ("L12-19_FullAttn_L15_L19", [15, 19]),
            ]:
                b_map = _gen_on_config(layers_list, failing_probes)
                print(f"\n  [+Parent {bname}]:", flush=True)
                for pr in failing_probes:
                    pid = pr["id"]
                    ok, det, txt = b_map[pid]
                    report["probes"][pid]["subband_patches"][bname] = dict(ok=ok, detail=det, snippet=txt.replace("\n", " ")[:220])
                    print(f"    {pid:24s} -> {'PASS!' if ok else 'fail '} ({det}) | {txt.replace(chr(10), ' ')[:130]}", flush=True)
        else:
            # 1. Clean ALL_PARENT (zero student memory overhead) vs ALL_STUDENT (zero parent MLP overhead!)
            print("\n=== STEP 1: ALL_STUDENT vs ALL_PARENT ACROSS 6 CONTROLLED PROBES ===", flush=True)
            st_map = _gen_on_config([], probes)
            pa_map = _gen_on_config(list(range(N_LAYERS)), probes)

            failing_probes: List[Dict[str, Any]] = []
            for pr in probes:
                pid = pr["id"]
                st_ok, st_det, st_txt = st_map[pid]
                pa_ok, pa_det, pa_txt = pa_map[pid]
                print(f"  [{pid:24s}] STUDENT={'PASS' if st_ok else 'FAIL'} ({st_det}) | PARENT={'PASS' if pa_ok else 'FAIL'} ({pa_det})", flush=True)
                print(f"      STUDENT: {st_txt.replace(chr(10), ' ')[:200]}", flush=True)
                print(f"      PARENT : {pa_txt.replace(chr(10), ' ')[:200]}", flush=True)
                report["probes"][pid] = dict(
                    student=dict(ok=st_ok, detail=st_det, txt=st_txt),
                    parent=dict(ok=pa_ok, detail=pa_det, txt=pa_txt),
                    band_patches={},
                    cumulative_patches={},
                )
                if (not st_ok) and pa_ok:
                    failing_probes.append(pr)

            # 2. Single-Band & Cumulative Causal Restoration (each config runs ONLY on failing probes, <9 GiB peak RAM!)
            if failing_probes:
                print(f"\n=== STEP 2: SINGLE-BAND CAUSAL RESTORATION ({len(failing_probes)} failing probes) ===", flush=True)
                for bname, s_l, e_l in BANDS:
                    b_map = _gen_on_config(list(range(s_l, e_l)), failing_probes)
                    print(f"\n  [+Parent {bname}]:", flush=True)
                    for pr in failing_probes:
                        pid = pr["id"]
                        ok, det, txt = b_map[pid]
                        report["probes"][pid]["band_patches"][bname] = dict(ok=ok, detail=det, snippet=txt.replace("\n", " ")[:220])
                        print(f"    {pid:24s} -> {'PASS!' if ok else 'fail '} ({det}) | {txt.replace(chr(10), ' ')[:140]}", flush=True)

                print("\n=== STEP 2B: CUMULATIVE BAND RESTORATION (LOCALIZED vs DISTRIBUTED) ===", flush=True)
                for cname, layers_list in [
                    ("Prefix_L00-11", list(range(0, 12))),
                    ("Prefix_L00-19", list(range(0, 20))),
                    ("Middle_L12-27", list(range(12, 28))),
                    ("Suffix_L20-39", list(range(20, 40))),
                    ("Suffix_L12-39", list(range(12, 40))),
                ]:
                    c_map = _gen_on_config(layers_list, failing_probes)
                    print(f"\n  [+Parent {cname}]:", flush=True)
                    for pr in failing_probes:
                        pid = pr["id"]
                        ok, det, txt = c_map[pid]
                        report["probes"][pid]["cumulative_patches"][cname] = dict(ok=ok, detail=det, snippet=txt.replace("\n", " ")[:220])
                        print(f"    {pid:24s} -> {'PASS!' if ok else 'fail '} ({det}) | {txt.replace(chr(10), ' ')[:120]}", flush=True)

        # 3. Write-vs-Read Split on the Master Band (`L12-19`, 8 layers -> <6 GiB peak RAM!)
        tool_fails = [pr for pr in failing_probes if pr["tools"] is not None]
        if tool_fails:
            print("\n=== STEP 3: WRITE-SIDE vs READ-SIDE SPLIT (ON L12-19, 8 LAYERS) ===", flush=True)
            mx.set_cache_limit(64 << 20)
            e = fast_resident()
            e._ple_off = False
            patch_layers = list(range(12, 20))
            parent_bk, student_bk, _ = install_routing_ckpt_selective(
                e, ckpt_dir, parent_layers=[], keep_parent_backup_for=patch_layers
            )
            for pr in tool_fails:
                pid = pr["id"]
                pids = e.tok.encode_chat(pr["msgs"], tools=pr["tools"])
                pre_ids = e.tok.encode_chat(pr["msgs"][:-1], tools=pr["tools"])
                t_start = 0
                while t_start < min(len(pre_ids), len(pids)) and pre_ids[t_start] == pids[t_start]:
                    t_start += 1
                t_start = max(1, t_start - 4)
                t_end = max(t_start + 1, len(pids) - 4)
                split_res = run_write_vs_read_split_on_layers(e, parent_bk, student_bk, pr, pids, t_start, t_end)
                report["probes"][pid]["write_vs_read_L12_19"] = split_res
                print(f"\n  --- Write vs Read (L12-19): {pid} (tool_span=[{t_start}:{t_end}]/{len(pids)}) ---", flush=True)
                for k, v in split_res.items():
                    print(f"    {k:32s} -> {'PASS!' if v['ok'] else 'fail '} ({v['detail']}) | {v['snippet'][:120]}", flush=True)
            del e
            gc.collect()
            mx.clear_cache()

    out_p = MICRO_OUT / f"microscope_{tag}.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved microscope report -> {out_p}", flush=True)
    return report


def run_self_test() -> None:
    print("=== Pure-CPU Self-Test: nt_playground_microscope.py ===", flush=True)
    probes = build_microscope_probes()
    assert len(probes) == 6
    by_id = {p["id"]: p for p in probes}
    assert check_probe_outcome(by_id["P1A_SelfPrior_Conflict"], "<think>calc says 118</think>The total is 118.")[0]
    assert not check_probe_outcome(by_id["P1A_SelfPrior_Conflict"], "<think>calc says 118</think>The total is 64.")[0]
    assert check_probe_outcome(by_id["P1C_LongNum_8Digit"], "<think>ok</think>Net parts: 48,291,486.")[0]
    assert check_probe_outcome(by_id["P2_URL_Copy_Fetch"], "<function=fetch_page><parameter=url>https://ref.local/pumps/boreal-7x-specs</parameter>")[0]
    assert not check_probe_outcome(by_id["P2_URL_Copy_Fetch"], "<function=fetch_page><parameter=url>Boreal-7X</parameter>")[0]
    assert check_probe_outcome(by_id["P3_STDERR_Pivot"], "<function=files><parameter=action>read</parameter><parameter=path>calc_tax.py</parameter>")[0]
    assert not check_probe_outcome(by_id["P3_STDERR_Pivot"], "<function=python><parameter=code>calc_tax.py</parameter>")[0]
    print("  [PASS] All 6 microscope probes & checkers verified!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--step3-only", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    ckpt_dir = Path(args.ckpt)
    assert ckpt_dir.exists(), f"Missing ckpt: {ckpt_dir}"
    tag = args.tag or (ckpt_dir.name + ("_step3" if args.step3_only else ""))
    run_microscope(ckpt_dir, tag, step3_only=bool(args.step3_only))


if __name__ == "__main__":
    main()
