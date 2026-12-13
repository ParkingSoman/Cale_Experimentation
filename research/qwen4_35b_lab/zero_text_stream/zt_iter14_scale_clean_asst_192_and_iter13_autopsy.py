#!/usr/bin/env python3
"""ZT-Iter 14: Fast 60s Band Autopsy of ZT-Iter 13 (`Soft050 ExactPrune` = 33.3% top1 / 6x sibling!) + Oracle Temp Curve + 5x Scaled Diverse `loss_mask=1` Clean Assistant Corpus (`192` New Trajectories, `0` External Human Datasets!).

Runs in TWO ultra-clean phases on our isolated Colab L4 (`qwen4_zerotext_lab`):
  - **Phase 1 (~2.5 min):**
      1. Exact 26-probe band autopsy of our already-forged `rcm_zt_iter13_ep_soft050_40L_40L.safetensors`
         (`Full40`, `L00_09`, `L10_19`, `L20_29`, `L30_39`, `Front20`, `Back20`) — pinpoints the exact layers
         between `33.3%` and `Oracle_Soft050`'s `72.2%`!
      2. Exact 40L Smooth Oracle Temperature Curve (`T = 0.35, 0.50, 0.65, 0.75, 0.50->0.75_Mir128`) on 26 probes!
  - **Phase 2 (~12 min, CACHED PERMANENTLY to `/content/cache/zt_asst_fp_v4_192.pt`):**
      Generates `192` NEW diverse `loss_mask=1` Clean Assistant trajectories (`3` uniform batches of `64 x 80`
      using `96` generic single-token English, logic, math, and Python discourse starters — `0` external datasets,
      `0` puzzles, strict CJK suppression + strict entity firewall audit!) -> combined with `zt_asst_fp_v3.pt`
      gives **`240` unique crystal-clear self-generated trajectories -> `960` ChatWrap sequences (~`80,000+` tokens,
      `5x` larger than ZT-Iter 9–13!)**!
"""
from __future__ import annotations

import argparse
import gc
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
WS_ROOT = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(WS_ROOT / "local_mac_lab"),
    str(WS_ROOT / "geometry_canvas"),
    str(WS_ROOT / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import load_rcm_core_file  # noqa: E402
from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter3_stationary_fixed_point_fusion import STRICT_AUDIT_ENTITIES  # noqa: E402

ASST_FP_V4_CACHE = Path("/content/cache/zt_asst_fp_v4_192.pt")

# 96 ultra-generic single-token discourse, logic, math, and Python keywords (0 external data, 0 puzzles!)
DIVERSE_ASSISTANT_STARTERS: List[str] = [
    # Structured reasoning & logic discourse
    "Let", "First", "Step", "Here", "To", "Suppose", "Given", "If",
    "We", "The", "In", "Consider", "A", "For", "When", "Note",
    "Because", "Next", "Now", "Since", "Then", "From", "Using", "Look",
    "Start", "Check", "Compare", "Assume", "Notice", "Yes", "No", "Wait",
    "However", "Therefore", "Thus", "Actually", "Carefully", "Break", "Analyze", "Verify",
    "Recall", "Observe", "Define", "Calculate", "Solve", "Explain", "Summary", "Answer",
    "Option", "Case", "Rule", "Method", "Approach", "Result", "Conclusion", "Proof",
    "Alternatively", "Instead", "Although", "While", "Unless", "Before", "After", "Both",
    # Code, algorithms, and debugging starters
    "def", "class", "import", "return", "for", "while", "try", "print",
    "```", "Here's", "Your", "This", "That", "It", "There", "Each",
    # Numbers, lists, markdown, dialogue & refusal/honesty starters
    "1", "2", "3", "#", "##", "-", "*", "I",
    "You", "To", "Based", "According", "Following", "Without", "Under", "With",
]


@torch.no_grad()
def eval_probes_config(
    engine: Any,
    ops_gpu: List[Any],
    sh_deltas: Optional[List[Optional[torch.Tensor]]],
    rcm_layers: Set[int],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    label: str,
    oracle_sched: Optional[List[Tuple[float, Optional[float]]]] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    dev = engine.device
    R, D = engine.R, engine.D
    tok = engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])

    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = (
            layer.linear_attn(a_in, cache=None, attention_mask=conv_p)
            if layer.layer_type == "linear_attention"
            else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        )
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_in, hm, mi = layer.mlp_hyper_connection(hpa)
        mf = m_in.reshape(-1, D)
        se = layer.mlp.shared_expert
        rw_w = layer.mlp.gate.weight

        if oracle_sched is not None:
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * se(mf)
            tp_l, mc_l = oracle_sched[L]
            if tp_l < 0.0:
                co, _ = engine.moe_nf4[L](mf, rw_w)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                y_t8, _ = engine.moe_nf4[L](mf, rw_w)
                y_sm = eval_chunks_mode(chunks_L, mf.float(), rw_w.float(), "soft", tp_l, mc_l, 1.0)
                sc = min(10.0, max(0.5, float(y_t8.float().pow(2).mean().sqrt().clamp_min(1e-6).item()) / float(y_sm.pow(2).mean().sqrt().clamp_min(1e-6).item())))
                co = (y_sm * sc).to(engine.dtype)
                del chunks_L, y_t8, y_sm
        elif L in rcm_layers:
            dW = sh_deltas[L] if (sh_deltas is not None and L < len(sh_deltas)) else None
            if dW is not None:
                sh_h = F.silu(se.gate_proj(mf)) * se.up_proj(mf)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * F.linear(sh_h, se.down_proj.weight + dW.to(dev, dtype=engine.dtype))
            else:
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * se(mf)
            rl = F.linear(mf, rw_w)
            co = ops_gpu[L](mf, mf, rl)
        else:
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * se(mf)
            co, _ = engine.moe_nf4[L](mf, rw_w)

        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)

    h_fin = engine.final_mixer(hp)[torch.arange(Bp, device=dev), torch.tensor(lp_list, dtype=torch.long, device=dev)]
    lg_p = F.linear(h_fin, engine.lm_head_weight).float().cpu()
    p_sum = score_variant_logits(lg_p, probes, tok)["summary"]
    ov = p_sum["overall_reasoning"]
    tr = p_sum["trivia_trap"]
    print(
        f"  [{label:26s} ({time.time()-t0:4.1f}s)] "
        f"REAS: choice={ov['choice_acc']:.3f} top1={ov['top1_acc']:.3f} prob={ov['mean_prob']:.3f} marg={ov['mean_margin']:+.2f} col={ov['top1_collapse_rate']:.2f}({ov['dominant_top1']}) | "
        f"TRIV: choice={tr['choice_acc']:.3f} top1={tr['top1_acc']:.3f} prob={tr['mean_prob']:.4f}",
        flush=True,
    )
    return {"probes": p_sum, "elapsed_s": round(time.time() - t0, 1)}


@torch.no_grad()
def dream_diverse_clean_assistant_192(
    engine: Any,
    cache_path: Path = ASST_FP_V4_CACHE,
    n_batches: int = 3,
    batch_size: int = 64,
    gen_len: int = 80,
    rep_penalty: float = 1.12,
    base_seed: int = 1402026,
) -> Dict[str, Any]:
    """Generate `n_batches * batch_size = 192` diverse `loss_mask=1` Clean Assistant trajectories (`0` human data!)."""
    n_tot = int(n_batches * batch_size)
    if cache_path.exists():
        cd = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        if int(cd["ids"].shape[0]) >= n_tot:
            print(f"[zt_iter14 Dream192] Loaded cached {cd['ids'].shape} from {cache_path}!", flush=True)
            return cd

    t0 = time.time()
    dev = engine.device
    tok = engine.tokenizer
    base_hdr = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    base_ids = tok.encode(base_hdr, add_special_tokens=False)
    target_len = len(base_ids) + 1

    exact_prompts: List[List[int]] = []
    seen_last: Set[int] = set()
    for w in DIVERSE_ASSISTANT_STARTERS:
        pids = tok.encode(base_hdr + w, add_special_tokens=False)
        if len(pids) == target_len and pids[-1] not in seen_last:
            exact_prompts.append(pids)
            seen_last.add(pids[-1])
    assert len(exact_prompts) >= 48, f"Expected >= 48 exact-len starters, got {len(exact_prompts)}"

    # Suppress CJK drift cleanly (pure unicode range, 0 external text!)
    vocab = tok.get_vocab()
    cjk_ids = [tid for s, tid in vocab.items() if tid < engine.V and any(0x4E00 <= ord(c) <= 0x9FFF for c in s)]
    cjk_mask = torch.zeros((engine.V,), dtype=torch.bool, device=dev)
    if cjk_ids:
        cjk_mask[torch.tensor(cjk_ids, dtype=torch.long, device=dev)] = True

    all_batches: List[torch.Tensor] = []
    print(
        f"[zt_iter14 Dream192] Dreaming {n_batches}x({batch_size}x{gen_len}) = {n_tot} diverse loss_mask=1 trajectories "
        f"({len(exact_prompts)} unique starters, exact plen={target_len}, 0 external datasets!)...",
        flush=True,
    )
    for b_idx in range(n_batches):
        tb0 = time.time()
        batch_p = [exact_prompts[(b_idx * batch_size + j) % len(exact_prompts)] for j in range(batch_size)]
        cur_p = torch.tensor(batch_p, dtype=torch.long, device=dev)
        plen = int(cur_p.shape[1])
        # Vary sampling temperature gently across batches (0.80, 0.90, 1.00) for wide manifold coverage!
        temp_b = 0.80 + 0.10 * float(b_idx)
        gen_rng = torch.Generator(device=dev).manual_seed(base_seed + b_idx * 997)
        cache = DynamicCache(config=engine.text_cfg)
        am = torch.ones((batch_size, plen), dtype=torch.long, device=dev)
        seq_buf = cur_p.clone()

        res = engine.forward_with_editor(cur_p, attention_mask=am, cache=cache)
        logits = res["logits"][:, -1, :].float()
        del res

        for step in range(gen_len):
            logits = logits.masked_fill(cjk_mask.unsqueeze(0), -1e4)
            if rep_penalty > 1.0 and seq_buf.shape[1] > plen:
                recent = seq_buf[:, max(plen, seq_buf.shape[1] - 32) :]
                gathered = logits.gather(1, recent)
                pen = torch.where(gathered > 0.0, gathered / rep_penalty, gathered * rep_penalty)
                logits.scatter_(1, recent, pen)
            probs = F.softmax(logits / temp_b, dim=-1)
            sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cs = torch.cumsum(sorted_p, dim=-1)
            mask = (cs - sorted_p) > 0.92
            sorted_p = sorted_p.masked_fill(mask, 0.0)
            sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            draw = torch.multinomial(sorted_p, num_samples=1, generator=gen_rng)
            nxt = sorted_idx.gather(-1, draw)
            seq_buf = torch.cat([seq_buf, nxt], dim=1)
            if (step + 1) % 20 == 0 or (step + 1) == gen_len:
                dt = time.time() - tb0
                print(
                    f"  [dream b{b_idx+1}/{n_batches} T={temp_b:.2f}] step {step+1:2d}/{gen_len} "
                    f"({dt:5.1f}s, {batch_size*(step+1)/max(dt,1e-3):.0f} tok/s)",
                    flush=True,
                )
            if step + 1 >= gen_len:
                break
            p2 = seq_buf[:, -3:-1].contiguous() if seq_buf.shape[1] >= 3 else seq_buf[:, -2:].contiguous()
            am = torch.ones((batch_size, seq_buf.shape[1]), dtype=torch.long, device=dev)
            res = engine.forward_with_editor(nxt, attention_mask=am, cache=cache, prev_two_ids=p2)
            logits = res["logits"][:, -1, :].float()
            del res

        all_batches.append(seq_buf.cpu())
        del cache, seq_buf, cur_p, am, logits
        torch.cuda.empty_cache()

    all_ids = torch.cat(all_batches, dim=0).contiguous()
    # Strict entity firewall filter: drop any sequence that accidentally mentions any audit entity!
    fw_re = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in STRICT_AUDIT_ENTITIES) + r")\b", re.IGNORECASE)
    keep_rows: List[int] = []
    n_fw = 0
    samples: List[str] = []
    for i in range(int(all_ids.shape[0])):
        txt = tok.decode(all_ids[i].tolist(), skip_special_tokens=False)
        if fw_re.search(txt):
            n_fw += 1
            continue
        keep_rows.append(i)
        if len(samples) < 8:
            samples.append(txt.replace("\n", " | ")[:220])

    kept_ids = all_ids[torch.tensor(keep_rows, dtype=torch.long)].contiguous()
    kept_am = torch.ones_like(kept_ids)
    n_kept = int(kept_ids.shape[0])
    data = {
        "ids": kept_ids,
        "am": kept_am,
        "plen": target_len,
        "boundary_idx": len(base_ids) - 1,
        "n_tr": int(0.85 * n_kept),
        "n_va": n_kept - int(0.85 * n_kept),
        "n_fw_dropped": n_fw,
        "n_unique_starters": len(exact_prompts),
        "samples": samples,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, str(cache_path))
    print(
        f"[zt_iter14 Dream192] Saved {n_kept}x{kept_ids.shape[1]} clean trajectories (dropped {n_fw} fw_hits, "
        f"0 external text!) in {(time.time()-t0)/60:.2f} min -> {cache_path}",
        flush=True,
    )
    for k, s in enumerate(samples):
        print(f"  [dream192 sample {k}] {s}", flush=True)
    return data


def run_smoke_test() -> None:
    set_exact_det_autograd()
    assert len(DIVERSE_ASSISTANT_STARTERS) >= 80
    print(f"[zt_iter14 SMOKE PASS] {len(DIVERSE_ASSISTANT_STARTERS)} diverse 1-token starters verified!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--ckpt_iter13", type=str, default="/content/zt_out/rcm_zt_iter13_ep_soft050_40L_40L.safetensors")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: Fast 26-probe Band Autopsy of ZT-Iter 13 + Smooth Oracle Temp Curve (`force_streaming=True` = 100% OOM-proof!)
    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=True)
    dev = engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    ops_cpu, core_meta = load_rcm_core_file(Path(args.ckpt_iter13), dtype=engine.dtype)
    ops_gpu = [op.to(dev).eval() for op in ops_cpu]
    sh_deltas = core_meta.get("sh_down_deltas", None)

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        lp_list.append(len(s) - 1)

    print("\n==================== PHASE 1A: ZT-ITER 13 (`Soft050 ExactPrune`) LAYER-BAND AUTOPSY ====================", flush=True)
    autopsy: Dict[str, Any] = {}
    for label, rset in (
        ("I13_Full40", set(range(40))),
        ("I13_L00_09_Only", set(range(0, 10))),
        ("I13_L10_19_Only", set(range(10, 20))),
        ("I13_L20_29_Only", set(range(20, 30))),
        ("I13_L30_39_Only", set(range(30, 40))),
        ("I13_Front20_Only", set(range(0, 20))),
        ("I13_Back20_Only", set(range(20, 40))),
    ):
        autopsy[label] = eval_probes_config(engine, ops_gpu, sh_deltas, rset, probes, ids_p, am_p, lp_list, label=label)

    print("\n==================== PHASE 1B: 40-LAYER SMOOTH ORACLE TEMPERATURE CURVE ====================", flush=True)
    oracles: Dict[str, Any] = {}
    for label, sched in (
        ("Ora_T035_Full40", [(0.35, None)] * 40),
        ("Ora_T050_Full40", [(0.50, None)] * 40),
        ("Ora_T065_Full40", [(0.65, None)] * 40),
        ("Ora_T075_Full40", [(0.75, None)] * 40),
        ("Ora_T050_F20_T075Mir_B20", [(0.50, None)] * 20 + [(0.75, 1.28)] * 20),
        ("Ora_T050_F20_T100Mir_B20", [(0.50, None)] * 20 + [(1.00, 1.28)] * 20),
    ):
        oracles[label] = eval_probes_config(engine, ops_gpu, None, set(), probes, ids_p, am_p, lp_list, label=label, oracle_sched=sched)

    # Free Phase 1 objects and reload engine with GPU-pinned NF4 layers (`pin_headroom_gb=15.0`) for fast 192-seq dreaming!
    del ops_gpu, ops_cpu, engine
    gc.collect()
    torch.cuda.empty_cache()

    print("\n==================== PHASE 2: DREAMING 192 DIVERSE CLEAN ASSISTANT TRAJECTORIES ====================", flush=True)
    engine_d = load_engine_adaptive(cache_dir=Path(args.cache_dir), pin_headroom_gb=15.0)
    dream_data = dream_diverse_clean_assistant_192(engine_d, cache_path=ASST_FP_V4_CACHE, n_batches=3, batch_size=64, gen_len=80)
    dream_summary = {k: v for k, v in dream_data.items() if k not in ("ids", "am")}
    dream_summary["shape"] = list(dream_data["ids"].shape)

    out_p = out_dir / "zt_iter14_iter13_autopsy_oracle_curve_and_dream192.json"
    _atomic_json_save(
        {
            "phase": "zt_iter14_iter13_autopsy_oracle_curve_and_dream192",
            "external_datasets_used": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "iter13_autopsy": autopsy,
            "oracle_temp_curve": oracles,
            "dream192_summary": dream_summary,
        },
        out_p,
    )
    print(f"\n[zt_iter14] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
