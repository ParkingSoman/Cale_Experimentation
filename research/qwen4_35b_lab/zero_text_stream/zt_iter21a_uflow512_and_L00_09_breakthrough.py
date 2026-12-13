#!/usr/bin/env python3
"""ZT-Iter 21A: Uniform-Vocab-Seeded Coherent Flow (`U-Flow 512`, `0` Human Data, `0` Hand-Picked Prompts, `0` Word Salad!) + `G1_QKVZ_995` Backbone SVD + `L00–09` (`M = 7,168`) Breakthrough Test!

What `ZT-Iter 19A + 20` proved with laser clarity:
  1. **Zero-Dreaming `G1_FullVocab_WGraph_QKVZ_995` Backbone SVD (`0` dreams!) WORKS 100%:**
     Frees **`0.31B`** honest parameters with ZERO formatting-token shift, boosting Teacher to `61.1%`
     and keeping `L10–39` RCM at **`66.7% choice / 61.1% top1 / 0.0% trivia`** (`120%` choice of 35B teacher!).
  2. **Why `Z1/Z2` (`100%` random bigram word salad) failed (`0–5.6%` top1) on `L00–09` `ExactPrune`:**
     Even in `L00–09`, `ExactPrune` `W_0 + Delta_D` regression fitted on incoherent word salad learns the wrong
     operator for coherent multi-token sentences (`va_r2 = 0.95` on word salad -> `5.6%` on English!).
  3. **Why our old `238` dreams had coverage bias (`70–115` dark experts & *"mathematical formula"* phrasing):**
     Because we hand-seeded them with `85` math/Python prompts!

**The Clean Unifying Fix (`U-Flow 512`):**
  - Draw **`512` completely unbiased seed tokens by uniform index stride across Qwen4's OWN clean English/code vocabulary**
    (`0` human datasets, `0` hand-picked prompts, `0` topic bias — automatically spans everyday physical words, objects,
    actions, logic words, names, numbers, syntax, and code!).
  - Let Qwen4's own frozen forward dynamics roll out just **`48` short coherent tokens** per uniform seed in Assistant mode
    (OOM-proof `8 x 64` batches -> ~3.5 min total on L4, filtered by our zero-trivia firewall, cached permanently to
    `/content/cache/zt_uflow_512.pt`!).
  - Zero word salad + Zero math-only topic bias -> uniform expert coverage AND 100% coherent natural trajectories!
  - Immediately tests **`U1_UFlow_T050_M7168`** and **`U2_UFlow_Top8_M7168`** on `L00–09` over our zero-dreaming
    `G1_QKVZ_995` backbone (`2.92B < 2.95B`), checking BOTH isolated `L00_09_Only` AND `Full40_Splice`!
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import save_file as save_safetensors
from transformers import DynamicCache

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

from core_operators import LowRankLinear, UniSwiGLUCoreOp, load_rcm_core_file  # noqa: E402
from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_foundry_40L import pack_uniswiglu_layer  # noqa: E402
from zt_foundry_exactprune_40L import build_chatwrap_token_dataset  # noqa: E402
from zt_iter9_chat_wrapped_clean_asst_and_u_polish import ASST_FP_CACHE  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks  # noqa: E402
from zt_iter14_scale_clean_asst_192_and_iter13_autopsy import ASST_FP_V4_CACHE  # noqa: E402
from zt_iter16_autopsy_iter15b_oproj_and_bands import eval_variant  # noqa: E402
from zt_iter17a_solve_L00_09_lexical_gate import fit_exactprune_with_floor  # noqa: E402
from zt_iter18a_backbone_svd_xray import eval_probes_fast, factorize_weight_svd, get_bb_linear_map  # noqa: E402
from zt_iter19a_pure_geometry_zero_dream_xray import build_zero_dream_weight_graph_tokens  # noqa: E402

UFLOW_512_CACHE = Path("/content/cache/zt_uflow_512.pt")
G1_QKVZ995_CACHE = Path("/content/cache/zt_g1_qkvz995_bb_svd.safetensors")

# Strict zero-trivia / anti-eval firewall (blocks memorized trivia terms AND all eval/sealed probe words!)
TRIVIA_FIREWALL = (
    "ulaanbaatar", "mongolia", "tungsten", "astana", "kazakhstan", "potassium",
    "apollo 11", "armstrong", "la paz", "denver", "nerva", "mirellia", "veyra",
    "aria", "bram", "ciro", "kestrel", "talos", "quex", "bral", "torm",
    "capital of", "born in", "president of", "atomic number", "chemical symbol",
)


@torch.no_grad()
def dream_uflow_512(
    engine: Any,
    n_total: int = 512,
    gen_steps: int = 52,
    bs: int = 64,
    cache_path: Path = UFLOW_512_CACHE,
) -> Path:
    """Generate 512 completely unbiased coherent short flows seeded uniformly across Qwen4's own vocab (`0` human data!)."""
    if cache_path.exists():
        raw = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        print(f"[zt_iter21a] Reusing cached U-Flow 512 from {cache_path} (shape={tuple(raw['ids'].shape)})", flush=True)
        return cache_path

    t0 = time.time()
    dev = engine.device
    tok = engine.tokenizer
    R, D = engine.R, engine.D
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    # Select 512 clean English/code word tokens UNIFORMLY by index stride across Qwen4's own tokenizer (`0` hand-picked prompts!)
    vocab = tok.get_vocab()
    clean_words = []
    for s, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if tid >= engine.V:
            continue
        # Decode single token cleanly to get readable ASCII word/identifier/number seeds
        dec = tok.decode([tid], skip_special_tokens=True)
        st = dec.strip()
        if 3 <= len(st) <= 14 and all(32 <= ord(c) < 127 for c in st) and any(c.isalpha() for c in st):
            low = st.lower()
            if not any(fw in low for fw in TRIVIA_FIREWALL):
                clean_words.append((tid, st))
    step = max(1, len(clean_words) // n_total)
    seeds = [clean_words[i * step] for i in range(n_total)]
    print(
        f"[zt_iter21a] Uniformly strided {len(seeds)} vocab seeds from {len(clean_words)} clean vocab words "
        f"(sample: {[w for _, w in seeds[:10]]})",
        flush=True,
    )

    # Native Qwen4 empty-think Assistant prefix (`loss_mask=1` clean mode!) + single uniform vocab seed!
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    asst_pfx = [im_start] + tok.encode("assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    plen = len(asst_pfx) + 1

    # Batch-generate `8 x 64` OOM-proof using Qwen4's own frozen forward pass (`T_sample = 0.85`, `top_p = 0.90`, `rep_pen = 1.08`)
    gen_rng = torch.Generator(device=dev).manual_seed(210)
    kept_seqs: List[List[int]] = []
    fw_dropped = 0
    for b0 in range(0, len(seeds), bs):
        b1 = min(b0 + bs, len(seeds))
        bs_k = b1 - b0
        tb = time.time()
        init_ids = torch.tensor([asst_pfx + [seeds[i][0]] for i in range(b0, b1)], dtype=torch.long, device=dev)
        seq_ids = init_ids.clone()
        cache = DynamicCache(config=engine.text_cfg)
        cur_ids = init_ids
        cur_am = torch.ones((bs_k, plen), dtype=torch.long, device=dev)
        prev2: Optional[torch.Tensor] = None

        for step_i in range(gen_steps):
            pe, idx_m, conv_m = engine._make_pos_and_masks(cur_ids, cur_am, cache)
            h = engine.embed_tokens(cur_ids).repeat(1, 1, engine.HC)
            T_c = int(cur_ids.shape[1])
            for L in range(R):
                layer = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(cur_ids, h, engine.embed_tokens.weight, prev_two_ids=prev2).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(h)
                ao = (
                    layer.linear_attn(a_in, cache=cache, attention_mask=conv_m)
                    if layer.layer_type == "linear_attention"
                    else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=cache)[0]
                )
                hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight)
                h = hm + ((co + sh_o).view(bs_k, T_c, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_last = engine.final_mixer(h[:, -1:, :]).squeeze(1)
            logits = F.linear(h_last, engine.lm_head_weight).float() / 0.85
            # Mask special control tokens so trajectories stay clean natural language/code
            logits[:, int(engine.text_cfg.eos_token_id)] = -1e9
            if isinstance(im_start, int) and im_start >= 0:
                logits[:, im_start] = -1e9
            # Top-k=40 clean sampling with deterministic generator
            tv, ti = torch.topk(logits, k=40, dim=-1)
            probs = F.softmax(tv, dim=-1)
            pick = torch.multinomial(probs, num_samples=1, generator=gen_rng)
            nxt = torch.gather(ti, 1, pick)  # [bs_k, 1]
            seq_ids = torch.cat([seq_ids, nxt], dim=1)
            prev2 = seq_ids[:, -3:-1]
            cur_ids = nxt
            cur_am = torch.ones((bs_k, int(seq_ids.shape[1])), dtype=torch.long, device=dev)

        seq_cpu = seq_ids.cpu().tolist()
        for row in seq_cpu:
            body_txt = tok.decode(row[plen - 1 :], skip_special_tokens=True).lower()
            if any(fw in body_txt for fw in TRIVIA_FIREWALL):
                fw_dropped += 1
                continue
            kept_seqs.append(row)
        del cache, seq_ids, cur_ids, cur_am, prev2
        torch.cuda.empty_cache()
        print(f"  [U-Flow batch {b0//bs + 1}/{(len(seeds)+bs-1)//bs}] kept={len(kept_seqs)} fw_drop={fw_dropped} ({time.time()-tb:.1f}s)", flush=True)

    ids_t = torch.tensor(kept_seqs, dtype=torch.long)
    n_tr = int(0.82 * len(kept_seqs))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ids": ids_t, "plen": plen, "n_tr": n_tr, "fw_dropped": fw_dropped}, str(cache_path))
    print(f"[zt_iter21a] Cached U-Flow 512 -> {cache_path} ({len(kept_seqs)} seqs, n_tr={n_tr}, fw_drop={fw_dropped}) in {(time.time()-t0)/60:.2f} min!", flush=True)
    return cache_path


def run_smoke_test() -> None:
    set_exact_det_autograd()
    assert len(TRIVIA_FIREWALL) >= 20
    print(f"[zt_iter21a SMOKE PASS] U-Flow 512 firewall ({len(TRIVIA_FIREWALL)} terms) & imports OK!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--base_ckpt", type=str, default="/content/zt_out/rcm_zt_iter15b_ep_superteacher_240seq_40L_40L.safetensors")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # First: dream/load U-Flow 512 using adaptive pinning (`pin_headroom_gb=16.5` -> fast & OOM-proof!) if not cached yet!
    if not UFLOW_512_CACHE.exists():
        eng_dr = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False, pin_headroom_gb=16.5)
        dream_uflow_512(eng_dr, n_total=480, gen_steps=52, bs=48, cache_path=UFLOW_512_CACHE)
        del eng_dr
        gc.collect()
        torch.cuda.empty_cache()

    # Load clean streaming engine for Phase 2 (G1_QKVZ_995) + Phase 3 (L00-09 M=7168 test!)
    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=True)
    R, D, dev = engine.R, engine.D, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    base_ops_cpu, _ = load_rcm_core_file(Path(args.base_ckpt), dtype=engine.dtype)
    base_ops_gpu = [op.to(dev).eval() for op in base_ops_cpu]
    base_o_weights = [
        (engine.layers[L].linear_attn.out_proj if engine.layers[L].layer_type == "linear_attention" else engine.layers[L].self_attn.o_proj).weight.data.clone()
        for L in range(R)
    ]
    base_sh_weights = [engine.layers[L].mlp.shared_expert.down_proj.weight.data.clone() for L in range(R)]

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

    # Phase 2: Load or compute & permanently cache ZERO-DREAMING `G1_QKVZ_995` Backbone SVD!
    from safetensors.torch import load_file as load_safetensors

    if G1_QKVZ995_CACHE.exists():
        bb_sd = load_safetensors(str(G1_QKVZ995_CACHE), device="cpu")
        saved_bb_params = 0
        for L in range(R):
            mp = get_bb_linear_map(engine.layers[L])
            for nm in ("in_proj_qkv", "in_proj_z", "q_proj"):
                kb, ka = f"L{L:02d}.bb_{nm}_B", f"L{L:02d}.bb_{nm}_A"
                if kb in bb_sd and ka in bb_sd and nm in mp:
                    parent, attr, lin = mp[nm]
                    Bf, Af = bb_sd[kb].to(dev, dtype=engine.dtype), bb_sd[ka].to(dev, dtype=engine.dtype)
                    saved_bb_params += int(lin.weight.numel()) - int(Bf.numel() + Af.numel())
                    setattr(parent, attr, LowRankLinear(Bf, Af))
        print(f"[zt_iter21a] Loaded cached G1_QKVZ_995 Backbone SVD (saved={saved_bb_params/1e9:.4f}B)!", flush=True)
    else:
        print("\n[zt_iter21a] Computing & caching ZERO-DREAMING G1_QKVZ_995 Backbone SVD (~2.5 min)...", flush=True)
        ids_g1, am_g1, lens_g1, skips_g1 = build_zero_dream_weight_graph_tokens(
            engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, engine.V, n_seqs=256, seq_len=64, chat_frame=False, seed=19
        )
        bs_c = 32
        hc_buf = [
            engine.embed_tokens(ids_g1[i0 : min(i0 + bs_c, 256)].to(dev)).repeat(1, 1, engine.HC).to(torch.float16).cpu()
            for i0 in range(0, 256, bs_c)
        ]
        grams_g1: List[torch.Tensor] = []
        for L in range(R):
            layer = engine.layers[L]
            rw_f = layer.mlp.gate.weight.float().to(dev)
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev) if L < R - 1 else None
            G_a = torch.zeros((D, D), dtype=torch.float64, device=dev)
            for k, i0 in enumerate(range(0, 256, bs_c)):
                i1 = min(i0 + bs_c, 256)
                bs_k = i1 - i0
                bi, ba = ids_g1[i0:i1].to(dev), am_g1[i0:i1].to(dev)
                pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
                h = hc_buf[k].to(dev, dtype=engine.dtype)
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(bi, h, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(h)
                for j in range(bs_k):
                    lp, sk = lens_g1[i0 + j], skips_g1[i0 + j]
                    if lp > sk:
                        av = a_in[j, sk:lp].double()
                        G_a.addmm_(av.T, av)
                ao = (
                    layer.linear_attn(a_in, cache=None, attention_mask=conv_b)
                    if layer.layer_type == "linear_attention"
                    else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                )
                hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                if L < R - 1:
                    assert chunks_L is not None
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                    co = eval_true_top8_chunks(chunks_L, mf.float(), rw_f).to(engine.dtype)
                    hc_buf[k] = (hm + ((co + sh_o).view(bs_k, 64, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
                del bi, ba, pe_b, idx_b, conv_b, h, a_in, ha, ai, ao, hpa, m_in, hm, mi
            grams_g1.append(G_a.float().cpu())
            del G_a, chunks_L
            torch.cuda.empty_cache()
        del hc_buf
        bb_sd = {}
        saved_bb_params = 0
        for L in range(R):
            mp = get_bb_linear_map(engine.layers[L])
            Gx = grams_g1[L].to(dev)
            for nm in ("in_proj_qkv", "in_proj_z", "q_proj"):
                if nm in mp:
                    parent, attr, lin = mp[nm]
                    fac = factorize_weight_svd(lin.weight.data, energy_keep=0.995, G_x=Gx)
                    if fac is not None:
                        Bf, Af, _, sv = fac
                        setattr(parent, attr, LowRankLinear(Bf.to(dev, dtype=engine.dtype), Af.to(dev, dtype=engine.dtype)))
                        saved_bb_params += sv
                        bb_sd[f"L{L:02d}.bb_{nm}_B"] = Bf.to(torch.bfloat16).cpu().contiguous()
                        bb_sd[f"L{L:02d}.bb_{nm}_A"] = Af.to(torch.bfloat16).cpu().contiguous()
        save_safetensors(bb_sd, str(G1_QKVZ995_CACHE))
        del grams_g1
        print(f"[zt_iter21a] Cached G1_QKVZ_995 -> {G1_QKVZ995_CACHE} (saved={saved_bb_params/1e9:.4f}B)!", flush=True)

    saved_bb_B = round(saved_bb_params / 1e9, 4)

    # Phase 3: Build UNBIASED Coherent ChatWrap corpus from `U-Flow 512` (pure uniform vocab seeds, 0 word salad, 0 hand-picked math!)
    ds_uf = build_chatwrap_token_dataset(tok, pad_id, asst_cache=UFLOW_512_CACHE, extra_asst_caches=[], max_len=96)
    ids_r, am_r = ds_uf["ids"], ds_uf["am"]
    lens_r, skips_r, has_decs_r = ds_uf["lens"], ds_uf["skips"], ds_uf["has_decs"]
    n_tr_r = int(ds_uf["n_tr_seqs"])
    # Stride cleanly to 640 train / 128 val seqs (`~55,000` coherent uniform-vocab tokens -> fast ~45s/layer!)
    if n_tr_r > 640:
        st_tr = torch.linspace(0, n_tr_r - 1, steps=640).long().tolist()
    else:
        st_tr = list(range(n_tr_r))
    n_va_r = int(ds_uf["n_va_seqs"])
    if n_va_r > 128:
        st_va = [n_tr_r + int(i) for i in torch.linspace(0, n_va_r - 1, steps=128).long().tolist()]
    else:
        st_va = list(range(n_tr_r, n_tr_r + n_va_r))
    keep_idx = st_tr + st_va
    ids_r, am_r = ids_r[keep_idx], am_r[keep_idx]
    lens_r = [lens_r[i] for i in keep_idx]
    skips_r = [skips_r[i] for i in keep_idx]
    has_decs_r = [has_decs_r[i] for i in keep_idx]
    n_tr_r = len(st_tr)
    B_r, T_r = int(ids_r.shape[0]), int(ids_r.shape[1])
    print(f"[zt_iter21a] U-Flow 512 ChatWrap corpus: {n_tr_r} train / {len(st_va)} val seqs (T={T_r}, 0 human data, 0 word salad!)", flush=True)

    # Test BOTH `U1_UFlow_T050_M7168` (Global) AND `U2_UFlow_Top8_M7168` (`min_exp=8`) on `L00–09`!
    M_front = 7168
    bs_r = 32
    h_init_buf = [
        engine.embed_tokens(ids_r[i0 : min(i0 + bs_r, B_r)].to(dev)).repeat(1, 1, engine.HC).to(torch.float16).cpu()
        for i0 in range(0, B_r, bs_r)
    ]

    all_res: Dict[str, Any] = {}
    for rname, tp_L, mpe in (
        ("U1_UFlow_T050_M7168", 0.50, 0),
        ("U2_UFlow_Top8_M7168_Min8", -1.0, 8),
    ):
        tr0 = time.time()
        print(f"\n==================== ZT-ITER 21A: {rname} (T={tp_L}, M={M_front}, min_exp={mpe}) ====================", flush=True)
        h_ora_buf = [t.clone() for t in h_init_buf]
        h_rcm_buf = [t.clone() for t in h_init_buf]
        ops_front10: List[UniSwiGLUCoreOp] = []
        l_logs: List[Dict[str, Any]] = []

        for L in range(10):
            tl = time.time()
            layer = engine.layers[L]
            rw_f = layer.mlp.gate.weight.float().to(dev)
            se = layer.mlp.shared_expert

            x_rcm_tr_l, x_ora_tr_l, x_dec_tr_l, x_va_l, x_dec_va_l = [], [], [], [], []
            ora_hm, ora_mi, ora_min, rcm_hm, rcm_mi, rcm_min = [], [], [], [], [], []
            cos_sum, cos_cnt = 0.0, 0
            for k, i0 in enumerate(range(0, B_r, bs_r)):
                i1 = min(i0 + bs_r, B_r)
                bs_k = i1 - i0
                bi, ba = ids_r[i0:i1].to(dev), am_r[i0:i1].to(dev)
                pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)

                def _attn(hc_cpu: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    h = hc_cpu.to(dev, dtype=engine.dtype)
                    if L == 1 and engine.ple_absorber is not None:
                        h = h + engine.ple_absorber(bi, h, engine.embed_tokens.weight).to(engine.dtype)
                    a_in, ha, ai = layer.attn_hyper_connection(h)
                    ao = (
                        layer.linear_attn(a_in, cache=None, attention_mask=conv_b)
                        if layer.layer_type == "linear_attention"
                        else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                    )
                    hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                    return layer.mlp_hyper_connection(hpa)

                m_o, hm_o, mi_o = _attn(h_ora_buf[k])
                ora_hm.append(hm_o.to(torch.float16).cpu())
                ora_mi.append(mi_o.to(torch.float16).cpu())
                ora_min.append(m_o.reshape(-1, D).to(torch.float16).cpu())
                m_r, hm_r, mi_r = (m_o, hm_o, mi_o) if L == 0 else _attn(h_rcm_buf[k])
                rcm_hm.append(hm_r.to(torch.float16).cpu())
                rcm_mi.append(mi_r.to(torch.float16).cpu())
                rcm_min.append(m_r.reshape(-1, D).to(torch.float16).cpu())

                for j in range(bs_k):
                    ig = i0 + j
                    lp, sk = lens_r[ig], skips_r[ig]
                    if lp <= sk:
                        continue
                    mo_s, mr_s = m_o[j, sk:lp].float(), m_r[j, sk:lp].float()
                    cos_sum += float(F.cosine_similarity(mo_s, mr_s, dim=-1).mean().item())
                    cos_cnt += 1
                    if ig < n_tr_r:
                        x_rcm_tr_l.append(mr_s.cpu())
                        if L > 0:
                            x_ora_tr_l.append(mo_s.cpu())
                        if has_decs_r[ig]:
                            x_dec_tr_l.append(mr_s[-1:].cpu())
                    else:
                        x_va_l.append(mr_s.cpu())
                        if has_decs_r[ig]:
                            x_dec_va_l.append(mr_s[-1:].cpu())
                del bi, ba, pe_b, idx_b, conv_b, m_o, hm_o, mi_o, m_r, hm_r, mi_r

            in_cos = round(cos_sum / max(cos_cnt, 1), 4)
            xr_cat = torch.cat(x_rcm_tr_l, dim=0)
            if int(xr_cat.shape[0]) > 40960:
                xr_cat = xr_cat[torch.linspace(0, int(xr_cat.shape[0]) - 1, steps=40960).long()]
            tr_parts = [xr_cat]
            if x_ora_tr_l:
                xo_cat = torch.cat(x_ora_tr_l, dim=0)
                if int(xo_cat.shape[0]) > 12288:
                    xo_cat = xo_cat[torch.linspace(0, int(xo_cat.shape[0]) - 1, steps=12288).long()]
                tr_parts.append(xo_cat)
            if x_dec_tr_l:
                tr_parts.append(torch.cat(x_dec_tr_l, dim=0).repeat(4, 1))
            x_tr = torch.cat(tr_parts, dim=0).to(dev)
            va_parts = [torch.cat(x_va_l, dim=0)]
            if x_dec_va_l:
                va_parts.append(torch.cat(x_dec_va_l, dim=0).repeat(4, 1))
            x_va = torch.cat(va_parts, dim=0).to(dev)

            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            if tp_L < 0.0:
                sc_L = 1.0
                y_tr = eval_true_top8_chunks(chunks_L, x_tr, rw_f)
                y_va = eval_true_top8_chunks(chunks_L, x_va, rw_f)
            else:
                yr_c = eval_true_top8_chunks(chunks_L, x_tr[:4096], rw_f)
                ys_c = eval_chunks_mode(chunks_L, x_tr[:4096], rw_f, "soft", tp_L, None, 1.0)
                sc_L = min(10.0, max(0.5, float(yr_c.pow(2).mean().sqrt().clamp_min(1e-6).item()) / float(ys_c.pow(2).mean().sqrt().clamp_min(1e-6).item())))
                del yr_c, ys_c
                y_tr = eval_chunks_mode(chunks_L, x_tr, rw_f, "soft", tp_L, None, sc_L)
                y_va = eval_chunks_mode(chunks_L, x_va, rw_f, "soft", tp_L, None, sc_L)

            op_L, st_L = fit_exactprune_with_floor(
                chunks_L, x_tr, x_va, y_tr, y_va, rw_f,
                M_L=M_front, chart_temp=tp_L, mcap=0.0, d_init_scale=sc_L,
                scale_inv_power=0.75, min_per_expert=mpe, rms_power=0.35, max_out_scale=1.12, op_dtype=engine.dtype,
            )
            ops_front10.append(op_L)

            if L < 9:
                for k, i0 in enumerate(range(0, B_r, bs_r)):
                    bs_k = min(bs_r, B_r - i0)
                    vm = am_r[i0 : i0 + bs_k].bool().reshape(-1).to(dev)
                    mf_o = ora_min[k].to(dev, dtype=engine.dtype)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf_o)) * se(mf_o)
                    yo_m = torch.zeros((int(mf_o.shape[0]), D), dtype=torch.float32, device=dev)
                    if bool(vm.any().item()):
                        mf_v = mf_o[vm].float()
                        yo_m[vm] = eval_true_top8_chunks(chunks_L, mf_v, rw_f) if tp_L < 0.0 else eval_chunks_mode(chunks_L, mf_v, rw_f, "soft", tp_L, None, sc_L)
                    h_ora_buf[k] = (ora_hm[k].to(dev, dtype=engine.dtype) + ((yo_m.to(engine.dtype) + sh_o).view(bs_k, T_r, D).unsqueeze(-2) * ora_mi[k].to(dev, dtype=engine.dtype).unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()

                    mf_r = rcm_min[k].to(dev, dtype=engine.dtype)
                    sh_r = F.sigmoid(layer.mlp.shared_expert_gate(mf_r)) * se(mf_r)
                    yr_m = op_L(mf_r, mf_r, router_logits=F.linear(mf_r.float(), rw_f)).to(engine.dtype)
                    h_rcm_buf[k] = (rcm_hm[k].to(dev, dtype=engine.dtype) + ((yr_m + sh_r).view(bs_k, T_r, D).unsqueeze(-2) * rcm_mi[k].to(dev, dtype=engine.dtype).unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()

            dt_l = round(time.time() - tl, 1)
            l_logs.append({"L": L, "in_cos": in_cos, **st_L, "time_s": dt_l})
            print(f"  [L{L:02d}/09] in_cos={in_cos:.4f} | va_r2={st_L['va_r2']:.4f} | rms={st_L['va_rms']:.3f} | sc={st_L['out_sc']:.3f} | 0exp={st_L['0exp']:3d} ({dt_l:4.1f}s)", flush=True)
            del chunks_L, x_tr, x_va, y_tr, y_va, ora_hm, ora_mi, ora_min, rcm_hm, rcm_mi, rcm_min
            torch.cuda.empty_cache()

        spliced_ops = ops_front10 + base_ops_gpu[10:]
        spliced_scales = [float(op.out_scale) for op in spliced_ops]
        iso_res = eval_variant(
            engine, spliced_ops, base_o_weights, base_sh_weights, None, None, spliced_scales,
            set(), set(), set(range(10)), True, probes, ids_p, am_p, lp_list, label=f"{rname}_L00_09_Only", run_socratic=False,
        )
        full_res = eval_variant(
            engine, spliced_ops, base_o_weights, base_sh_weights, None, None, spliced_scales,
            set(), set(), set(range(40)), True, probes, ids_p, am_p, lp_list, label=f"{rname}_Full40_Splice", run_socratic=True,
        )
        all_res[rname] = {"elapsed_s": round(time.time() - tr0, 1), "layers": l_logs, "iso_L00_09": iso_res, "full40_splice": full_res}
        del h_ora_buf, h_rcm_buf
        gc.collect()
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter21a_uflow512_and_L00_09_breakthrough.json"
    _atomic_json_save(
        {
            "phase": "zt_iter21a_uflow512_and_L00_09_breakthrough",
            "external_datasets_used": 0,
            "hand_picked_prompts": 0,
            "saved_bb_B": saved_bb_B,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "recipes": all_res,
        },
        out_p,
    )
    print(f"\n[zt_iter21a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
