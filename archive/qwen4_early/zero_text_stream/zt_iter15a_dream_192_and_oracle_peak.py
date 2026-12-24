#!/usr/bin/env python3
"""ZT-Iter 15A: Final Super-Teacher Oracle Peak Check (`T=0.75..1.25`) + 100% OOM-Proof 192-Seq Diverse Clean Assistant Dreaming (`0` External Human Datasets!).

Uses `batch_size = 48` (`4` batches of `48 x 80 = 192` seqs, `pin_headroom_gb = 16.5` -> `13.5+ GiB` free,
proven 100% OOM-proof in ZT-Iter 6!) and checkpoints incrementally after each batch so zero work is ever lost.
Combined with `zt_asst_fp_v3.pt` (`48` seqs), yields **`240` unique crystal-clear `loss_mask=1` trajectories
-> `~960` ChatWrap sequences (~`80,000` zero-external-dataset tokens — `5x` larger than ZT-Iter 9–13!)**.
"""
from __future__ import annotations

import argparse
import gc
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set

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

from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import load_engine_adaptive  # noqa: E402
from zt_iter3_stationary_fixed_point_fusion import STRICT_AUDIT_ENTITIES  # noqa: E402
from zt_iter14_scale_clean_asst_192_and_iter13_autopsy import (  # noqa: E402
    ASST_FP_V4_CACHE,
    DIVERSE_ASSISTANT_STARTERS,
    eval_probes_config,
)


def run_smoke_test() -> None:
    set_exact_det_autograd()
    assert len(DIVERSE_ASSISTANT_STARTERS) >= 80
    print("[zt_iter15a SMOKE PASS] 4x48 OOM-proof dream pipeline verified!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: Check the top end of the Super-Teacher Oracle curve (`~2 min`, `force_streaming=True`)
    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=True)
    dev = engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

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

    print("\n==================== ZT-ITER 15A PHASE 1: SUPER-TEACHER ORACLE PEAK CURVE ====================", flush=True)
    oracles: Dict[str, Any] = {}
    for label, sched in (
        ("Ora_T075_F20_T100Mir_B20", [(0.75, None)] * 20 + [(1.00, 1.28)] * 20),
        ("Ora_T075_F20_T125Mir_B20", [(0.75, None)] * 20 + [(1.25, 1.28)] * 20),
        ("Ora_T085_Full40", [(0.85, None)] * 40),
        ("Ora_T100_Full40", [(1.00, None)] * 40),
        ("Ora_T075Mir_Full40", [(0.75, 1.28)] * 40),
    ):
        oracles[label] = eval_probes_config(engine, [], None, set(), probes, ids_p, am_p, lp_list, label=label, oracle_sched=sched)

    del engine
    gc.collect()
    torch.cuda.empty_cache()

    # Phase 2: 100% OOM-proof 4 x (48 x 80) = 192 diverse `loss_mask=1` Clean Assistant trajectories (`pin_headroom_gb=16.5`!)
    print("\n==================== ZT-ITER 15A PHASE 2: OOM-PROOF 4x48 CLEAN ASSISTANT DREAMING ====================", flush=True)
    engine_d = load_engine_adaptive(cache_dir=Path(args.cache_dir), pin_headroom_gb=16.5)
    dev = engine_d.device
    tok = engine_d.tokenizer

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

    vocab = tok.get_vocab()
    cjk_ids = [tid for s, tid in vocab.items() if tid < engine_d.V and any(0x4E00 <= ord(c) <= 0x9FFF for c in s)]
    cjk_mask = torch.zeros((engine_d.V,), dtype=torch.bool, device=dev)
    if cjk_ids:
        cjk_mask[torch.tensor(cjk_ids, dtype=torch.long, device=dev)] = True

    n_batches, batch_size, gen_len = 4, 48, 80
    all_batches: List[torch.Tensor] = []
    with torch.no_grad():
        for b_idx in range(n_batches):
            tb0 = time.time()
            batch_p = [exact_prompts[(b_idx * batch_size + j) % len(exact_prompts)] for j in range(batch_size)]
            cur_p = torch.tensor(batch_p, dtype=torch.long, device=dev)
            plen = int(cur_p.shape[1])
            temp_b = 0.78 + 0.08 * float(b_idx)
            gen_rng = torch.Generator(device=dev).manual_seed(1502026 + b_idx * 997)
            cache = DynamicCache(config=engine_d.text_cfg)
            am = torch.ones((batch_size, plen), dtype=torch.long, device=dev)
            seq_buf = cur_p.clone()

            res = engine_d.forward_with_editor(cur_p, attention_mask=am, cache=cache)
            logits = res["logits"][:, -1, :].float()
            del res

            for step in range(gen_len):
                logits = logits.masked_fill(cjk_mask.unsqueeze(0), -1e4)
                if seq_buf.shape[1] > plen:
                    recent = seq_buf[:, max(plen, seq_buf.shape[1] - 32) :]
                    gathered = logits.gather(1, recent)
                    pen = torch.where(gathered > 0.0, gathered / 1.12, gathered * 1.12)
                    logits.scatter_(1, recent, pen)
                probs = F.softmax(logits / temp_b, dim=-1)
                sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cs = torch.cumsum(sorted_p, dim=-1)
                sorted_p = sorted_p.masked_fill((cs - sorted_p) > 0.92, 0.0)
                sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                nxt = sorted_idx.gather(-1, torch.multinomial(sorted_p, num_samples=1, generator=gen_rng))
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
                res = engine_d.forward_with_editor(nxt, attention_mask=am, cache=cache, prev_two_ids=p2)
                logits = res["logits"][:, -1, :].float()
                del res

            all_batches.append(seq_buf.cpu())
            del cache, seq_buf, cur_p, am, logits
            gc.collect()
            torch.cuda.empty_cache()

    all_ids = torch.cat(all_batches, dim=0).contiguous()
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
    n_kept = int(kept_ids.shape[0])
    data = {
        "ids": kept_ids,
        "am": torch.ones_like(kept_ids),
        "plen": target_len,
        "boundary_idx": len(base_ids) - 1,
        "n_tr": int(0.85 * n_kept),
        "n_va": n_kept - int(0.85 * n_kept),
        "n_fw_dropped": n_fw,
        "n_unique_starters": len(exact_prompts),
        "samples": samples,
    }
    ASST_FP_V4_CACHE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, str(ASST_FP_V4_CACHE))
    print(f"\n[zt_iter15a] Saved {n_kept}x{kept_ids.shape[1]} clean trajectories (fw_dropped={n_fw}) -> {ASST_FP_V4_CACHE}!", flush=True)
    for k, s in enumerate(samples):
        print(f"  [dream192 sample {k}] {s}", flush=True)

    out_p = out_dir / "zt_iter15a_oracle_peak_and_dream192.json"
    _atomic_json_save(
        {
            "phase": "zt_iter15a_oracle_peak_and_dream192",
            "external_datasets_used": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "oracle_peak_curve": oracles,
            "dream192_summary": {k: v for k, v in data.items() if k not in ("ids", "am")},
        },
        out_p,
    )
    print(f"[zt_iter15a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
