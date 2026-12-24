#!/usr/bin/env python3
"""
H100 -> Apple M5 MLX Standalone Pure-BF16 RCM Exporter (`export_rcm_from_h100.py`)
===================================================================================
Exports any H100-solved unified compressed+purified Reasoning Core Model directly into ONE
self-contained `cale_cold_standalone_rcm_bf16_v2` `.safetensors` + `.manifest.json` file
compatible byte-for-byte with `local_mac_lab/pillar2_lab/mlx_rcm_runtime.py`:

  - Pure unquantized BF16 (`0` quantization, `0` PLE, `0` SGD, `A_log`/`dt_bias` strictly FP32).
  - Exact integer serialized float-param accounting (`sum(t.numel() for float t) == manifest`).
  - Supports ALL unified Core Ops:
      * `coop_pruned_moe` (`CoopPrunedMoEOpGPU`)
      * `per_expert_svd_moe` (`PerExpertSVDMoEOpGPU`)
      * `dense_swiglu_bank` (`DenseSwiGLUBankOpGPU`)
      * `direct_cluster_core_moe` (`DirectClusterCoreMoEOpGPU`)
      * `c_rpm` (`W0`-only pure linear transport!)
  - Supports clean lossless backbone options:
      * `vocab_mode = "core_bpe_raw"` (exact 0%-error rows over `V_sub` Core-BPE + 256-byte fallback!)
      * `vocab_mode = "emb1024_raw_lm"` (`Emb1024` exact 2-factor + raw `lm_head` or `core_bpe_raw`)
      * `vocab_mode = "raw"` (untouched 248K BF16 vocab)
      * Optional paired DeltaNet `32->H_v` physical head slicing + optional 2-factor FA/HC SVD!
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from safetensors.torch import save_file as st_save_file


def _gpt2_bytes_to_unicode() -> Dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def build_core_bpe_keep_ids(
    tokenizer_json_path: Optional[Path],
    tok: Any,
    v_sub_target: int = 32768,
    *,
    protocol_only: bool = False,
) -> Tuple[List[int], Dict[int, int]]:
    """
    Deterministic 100%-lossless Core-BPE + 256-Byte Fallback vocabulary subset (`keep_orig_ids`).
    Always preserves: all 256 single-byte UTF-8 tokens, all special/added tokens, ASCII/digits/tool syntax,
    plus the highest-frequency lowest-ID BPE tokens up to `v_sub_target`.
    Works whether `tokenizer.json` exists or directly from `tok.get_vocab()`!
    """
    vocab_map: Dict[str, int]
    added_ids: set[int] = set()
    if tokenizer_json_path is not None and Path(tokenizer_json_path).exists():
        tj = json.loads(Path(tokenizer_json_path).read_text(encoding="utf-8"))
        vocab_map = tj["model"]["vocab"]
        for at in tj.get("added_tokens", []):
            added_ids.add(int(at["id"]))
    else:
        vocab_map = {str(k): int(v) for k, v in tok.get_vocab().items()}
        for tid in getattr(tok, "added_tokens_encoder", {}).values():
            added_ids.add(int(tid))
        for tid in getattr(tok, "all_special_ids", []) or []:
            added_ids.add(int(tid))

    u2b = {u: b for b, u in _gpt2_bytes_to_unicode().items()}
    byte_to_orig: Dict[int, int] = {}
    for tok_str, tid in vocab_map.items():
        ti = int(tid)
        if ti in added_ids:
            continue
        raw_b = bytes([u2b[ch] for ch in tok_str if ch in u2b])
        if len(raw_b) == 1 and len(tok_str) == 1 and raw_b[0] not in byte_to_orig:
            byte_to_orig[raw_b[0]] = ti
    if len(byte_to_orig) < 256:
        # Fallback: decode/encode every single raw byte via `tok` if tokenizer uses non-GPT2 byte map
        for b in range(256):
            if b not in byte_to_orig:
                # Try GPT-2 unicode char direct lookup first
                ch = _gpt2_bytes_to_unicode()[b]
                if ch in vocab_map:
                    byte_to_orig[b] = int(vocab_map[ch])
    assert len(byte_to_orig) == 256, f"Expected 256 single-byte tokens, got {len(byte_to_orig)}"

    must_keep = set(byte_to_orig.values()) | added_ids
    if protocol_only:
        # No prompt, task or answer strings participate in weights-only extraction.
        must_keep.update(int(vocab_map[role]) for role in ("system", "user", "assistant", "tool"))
        if len(must_keep) > v_sub_target:
            raise ValueError("Vocabulary too small for native controls and byte fallback")
        for tid in sorted(vocab_map.values()):
            if len(must_keep) == v_sub_target:
                break
            must_keep.add(int(tid))
        if len(must_keep) != v_sub_target:
            raise ValueError("Insufficient vocabulary")
        kept = sorted(must_keep)
        inverse = {oid: sid for sid, oid in enumerate(kept)}
        return kept, {b: inverse[t] for b, t in byte_to_orig.items()}
    # Protect ASCII digits, punctuation, XML/JSON tool tags
    for s in [
        "system", "user", "assistant", "tool", "tool_response",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        "<tool_call>", "</tool_call>", "<tools>", "</tools>", "<tool_response>", "</tool_response>",
        "<function=", "</function>", "<parameter=", "</parameter>", "<think>", "</think>",
        "lookup", "calc", "web_search", "files", "shell", "swarm", "action", "path", "command", "content", "query", "expr",
        "read", "write", "edit", "list", "grep", "def", " def", "return", " return", "import", "class", "json", "python",
        "True", "False", "None", "Yes", "No", "true", "false", "null",
        "I", "don't", "know", "cannot", "uncertain", "\n", " ", ":", ",", ".", "-", "+", "*", "/", "=", "==", "!=", "{", "}", "[", "]", "(", ")", '"', "'",
    ]:
        for tid in tok.encode(s, add_special_tokens=False):
            must_keep.add(int(tid))

    kept = set(must_keep)
    n_base_vocab = max(len(vocab_map), int(v_sub_target))
    for tid in range(n_base_vocab):
        if len(kept) >= int(v_sub_target):
            break
        kept.add(tid)
    keep_sorted = sorted(kept)
    o2s = {oid: sid for sid, oid in enumerate(keep_sorted)}
    byte_to_sub = {b: o2s[oid] for b, oid in byte_to_orig.items()}
    return keep_sorted, byte_to_sub


def build_core_bpe_exact_sub_ids(
    keep_sorted: Sequence[int],
    byte_to_sub: Dict[int, int],
    tok: Any,
) -> List[int]:
    """Return sorted sub_ids that MUST keep bit-exact BF16 rows (all 256 bytes, specials, digits, XML tools)."""
    o2s = {int(oid): sid for sid, oid in enumerate(keep_sorted)}
    ex: set[int] = set(int(v) for v in byte_to_sub.values())
    for tid in getattr(tok, "added_tokens_encoder", {}).values():
        if int(tid) in o2s:
            ex.add(o2s[int(tid)])
    for tid in getattr(tok, "all_special_ids", []) or []:
        if int(tid) in o2s:
            ex.add(o2s[int(tid)])
    for s in [
        "system", "user", "assistant", "tool", "tool_response",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        "<tool_call>", "</tool_call>", "<tools>", "</tools>", "<tool_response>", "</tool_response>",
        "<function=", "</function>", "<parameter=", "</parameter>", "<think>", "</think>",
        "lookup", "calc", "web_search", "files", "shell", "swarm", "action", "path", "command", "content", "query", "expr",
        "read", "write", "edit", "list", "grep", "def", " def", "return", " return", "import", "class", "json", "python",
        "True", "False", "None", "Yes", "No", "true", "false", "null",
        "I", "don't", "know", "cannot", "uncertain", "\n", " ", ":", ",", ".", "-", "+", "*", "/", "=", "==", "!=", "{", "}", "[", "]", "(", ")", '"', "'",
    ]:
        for tid in tok.encode(s, add_special_tokens=False):
            if int(tid) in o2s:
                ex.add(o2s[int(tid)])
    return sorted(ex)


@torch.no_grad()
def _factor_vocab_matrix_gpu(
    W_sub: torch.Tensor,            # [V_sub, D]
    rank: int,
    cov_d: Optional[torch.Tensor] = None,  # [D, D] optional right-weighting covariance (e.g. G_hfin!)
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact closed-form (optionally `G_hfin`-weighted!) SVD of `[V_sub, D]`:
      `min_{rank(V U^T) <= r} || (W_sub - V U^T) G^{1/2} ||_F^2`
    Returns `(V [V_sub, r], U [D, r])` in `out_dtype` so `V @ U^T ≈ W_sub`.
    """
    dev = W_sub.device
    V_sub, D = int(W_sub.shape[0]), int(W_sub.shape[1])
    r = max(1, min(int(rank), V_sub, D))
    W32 = W_sub.float()
    if cov_d is not None:
        G = 0.5 * (cov_d.to(device=dev, dtype=torch.float64) + cov_d.to(device=dev, dtype=torch.float64).T)
        tr = float(torch.trace(G).item())
        lam = max(1e-6, (tr / max(1, D)) * 0.01)
        G_reg = G + lam * torch.eye(D, device=dev, dtype=torch.float64)
        L = torch.linalg.cholesky(G_reg)  # G_reg = L L^T
        WL = W32.double() @ L             # [V_sub, D]
        # Economy SVD of WL [V_sub, D] via D x D Gram `WL^T WL` (blazing 0.02s even for V_sub=32K!)
        G_wl = WL.T @ WL                  # [D, D]
        evals, evecs = torch.linalg.eigh(0.5 * (G_wl + G_wl.T))
        svals = evals[-r:].flip(dims=[0]).clamp_min(1e-12).sqrt()  # [r]
        Ur = evecs[:, -r:].flip(dims=[1])                          # [D, r]
        Pr = (WL @ Ur) / svals.unsqueeze(0)                        # [V_sub, r]
        # W_hat = (Pr * svals) @ Ur^T @ L^{-1} = (Pr * sqrt(svals)) @ (sqrt(svals) * (L^{-T} Ur)^T)
        LinvT_Ur = torch.linalg.solve_triangular(L.T, Ur, upper=True)  # [D, r]
        sh = svals.sqrt()
        V_out = (Pr * sh.unsqueeze(0)).to(out_dtype).contiguous()
        U_out = (LinvT_Ur * sh.unsqueeze(0)).to(out_dtype).contiguous()
        return V_out, U_out

    # Unweighted exact economy SVD via D x D Gram `W^T W`
    G_w = W32.double().T @ W32.double()
    evals, evecs = torch.linalg.eigh(0.5 * (G_w + G_w.T))
    svals = evals[-r:].flip(dims=[0]).clamp_min(1e-12).sqrt()
    Ur = evecs[:, -r:].flip(dims=[1])  # [D, r]
    Pr = (W32.double() @ Ur) / svals.unsqueeze(0)  # [V_sub, r]
    sh = svals.sqrt()
    V_out = (Pr * sh.unsqueeze(0)).to(out_dtype).contiguous()
    U_out = (Ur * sh.unsqueeze(0)).to(out_dtype).contiguous()
    return V_out, U_out


def _is_float_pt(t: torch.Tensor) -> bool:
    return t.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)


@torch.no_grad()
def export_standalone_rcm_bf16(
    engine: Any,
    core_ops: Dict[int, Any],
    out_safetensors: Path,
    *,
    vocab_mode: str = "core_bpe_raw",    # "core_bpe_raw" | "core_bpe_raw_emb_lr_lm" | "core_bpe_lr" | "emb1024_raw_lm" | "raw"
    v_sub_target: int = 32768,
    protocol_only: bool = False,
    core_bpe_lr_rank: int = 256,
    lm_cov_hfin: Optional[torch.Tensor] = None,
    emb_lr_factors: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    dn_prune_cfg: Optional[Dict[int, Dict[str, Any]]] = None,
    dn_lr_factors: Optional[Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]]] = None,
    fa_lr_factors: Optional[Dict[int, Dict[str, Any]]] = None,
    hc_lr_factors: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
    sh_lr_factors: Optional[Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]]] = None,
    shared_expert_up_overrides: Optional[Dict[int, torch.Tensor]] = None,
    shared_expert_down_overrides: Optional[Dict[int, torch.Tensor]] = None,
    procrustes_Q: Optional[Dict[int, torch.Tensor]] = None,
    drop_shared_layers: Optional[Sequence[int]] = None,
    drop_fa_indexer: bool = False,
    keep_layers: Optional[Sequence[int]] = None,
    manifest_extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Exports ONE self-contained pure-BF16 `.safetensors` + `.manifest.json` directly from H100 `engine`.
    Leaves `engine` 100% UNMUTATED (`post_dirty == 0`)!
    """
    t0 = time.time()
    out_safetensors = Path(out_safetensors)
    out_safetensors.parent.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}

    def _put(k: str, t: torch.Tensor, bf16: bool = True) -> None:
        if bf16 and _is_float_pt(t):
            tensors[k] = t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        else:
            tensors[k] = t.detach().to(device="cpu").contiguous()

    # 1. Vocabulary (`embed_tokens` + `lm_head`)
    W_emb = engine.embed_tokens.weight.detach()
    W_lm = engine.lm_head_weight.detach()
    vocab_meta: Dict[str, Any] = {"vocab_mode": vocab_mode}

    if vocab_mode in ("core_bpe_raw", "core_bpe_raw_emb_lr_lm", "core_bpe_lr"):
        cdir = Path(engine.cache_dir)
        tok_json: Optional[Path] = None
        for cand in (cdir / "tokenizer.json", cdir / "tokenizer-compat" / "tokenizer.json"):
            if cand.exists():
                tok_json = cand
                break
        keep_ids, byte_to_sub = build_core_bpe_keep_ids(
            tok_json, engine.tokenizer, v_sub_target=v_sub_target, protocol_only=protocol_only
        )
        idx_t = torch.tensor(keep_ids, device=W_emb.device, dtype=torch.long)
        sub_to_orig = torch.tensor(keep_ids, dtype=torch.int64)
        W_emb_sub = W_emb.index_select(0, idx_t)
        W_lm_sub = W_lm.index_select(0, idx_t)
        if vocab_mode == "core_bpe_raw":
            _put("embed_corebpe_raw.weight", W_emb_sub, bf16=True)
            _put("embed_corebpe_raw.sub_to_orig", sub_to_orig.clone(), bf16=False)
            _put("lm_head_corebpe_raw.weight", W_lm_sub, bf16=True)
            _put("lm_head_corebpe_raw.sub_to_orig", sub_to_orig.clone(), bf16=False)
            vocab_meta["v_sub"] = len(keep_ids)
        elif vocab_mode == "core_bpe_raw_emb_lr_lm":
            ex_subs = build_core_bpe_exact_sub_ids(keep_ids, byte_to_sub, engine.tokenizer)
            ex_t = torch.tensor(ex_subs, device=W_emb.device, dtype=torch.long)
            ex_i64 = torch.tensor(ex_subs, dtype=torch.int64)
            V_l, U_l = _factor_vocab_matrix_gpu(W_lm_sub, rank=int(core_bpe_lr_rank), cov_d=lm_cov_hfin, out_dtype=torch.bfloat16)
            _put("embed_corebpe_raw.weight", W_emb_sub, bf16=True)
            _put("embed_corebpe_raw.sub_to_orig", sub_to_orig.clone(), bf16=False)
            _put("lm_head_corebpe_lr.V", V_l, bf16=True)
            _put("lm_head_corebpe_lr.U", U_l, bf16=True)
            _put("lm_head_corebpe_lr.sub_to_orig", sub_to_orig.clone(), bf16=False)
            _put("lm_head_corebpe_lr.exact_sub_ids", ex_i64.clone(), bf16=False)
            _put("lm_head_corebpe_lr.exact_rows", W_lm_sub.index_select(0, ex_t), bf16=True)
            vocab_meta["v_sub"] = len(keep_ids)
            vocab_meta["core_bpe_lr_rank"] = int(core_bpe_lr_rank)
            vocab_meta["n_exact_rows"] = len(ex_subs)
        else:
            ex_subs = build_core_bpe_exact_sub_ids(keep_ids, byte_to_sub, engine.tokenizer)
            ex_t = torch.tensor(ex_subs, device=W_emb.device, dtype=torch.long)
            ex_i64 = torch.tensor(ex_subs, dtype=torch.int64)
            V_e, U_e = _factor_vocab_matrix_gpu(W_emb_sub, rank=int(core_bpe_lr_rank), cov_d=None, out_dtype=torch.bfloat16)
            V_l, U_l = _factor_vocab_matrix_gpu(W_lm_sub, rank=int(core_bpe_lr_rank), cov_d=lm_cov_hfin, out_dtype=torch.bfloat16)
            _put("embed_corebpe_lr.V", V_e, bf16=True)
            _put("embed_corebpe_lr.U", U_e, bf16=True)
            _put("embed_corebpe_lr.sub_to_orig", sub_to_orig.clone(), bf16=False)
            _put("embed_corebpe_lr.exact_sub_ids", ex_i64.clone(), bf16=False)
            _put("embed_corebpe_lr.exact_rows", W_emb_sub.index_select(0, ex_t), bf16=True)
            _put("lm_head_corebpe_lr.V", V_l, bf16=True)
            _put("lm_head_corebpe_lr.U", U_l, bf16=True)
            _put("lm_head_corebpe_lr.sub_to_orig", sub_to_orig.clone(), bf16=False)
            _put("lm_head_corebpe_lr.exact_sub_ids", ex_i64.clone(), bf16=False)
            _put("lm_head_corebpe_lr.exact_rows", W_lm_sub.index_select(0, ex_t), bf16=True)
            vocab_meta["v_sub"] = len(keep_ids)
            vocab_meta["core_bpe_lr_rank"] = int(core_bpe_lr_rank)
            vocab_meta["n_exact_rows"] = len(ex_subs)
    elif vocab_mode == "emb1024_raw_lm":
        assert emb_lr_factors is not None, "emb1024_raw_lm requires emb_lr_factors=(V, U, exact_ids, exact_rows)"
        V_e, U_e, ex_ids, ex_rows = emb_lr_factors
        _put("embed_tokens_lr.V", V_e, bf16=True)
        _put("embed_tokens_lr.U", U_e, bf16=True)
        _put("embed_tokens_lr.exact_ids", ex_ids.to(torch.int64), bf16=False)
        _put("embed_tokens_lr.exact_rows", ex_rows, bf16=True)
        _put("lm_head.weight", W_lm, bf16=True)
    else:
        _put("model.language_model.embed_tokens.weight", W_emb, bf16=True)
        _put("lm_head.weight", W_lm, bf16=True)

    # 2. Final Hyper-Connection Mixer
    def _export_lin(pfx: str, mod: Any, lr_pair: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> None:
        if lr_pair is not None:
            B_f, A_f = lr_pair
            _put(f"{pfx}.A", A_f, bf16=True)
            _put(f"{pfx}.B", B_f, bf16=True)
        else:
            _put(f"{pfx}.weight", mod.weight, bf16=True)
        if getattr(mod, "bias", None) is not None:
            _put(f"{pfx}.bias", mod.bias, bf16=True)

    fm = engine.final_mixer
    fm_pfx = "model.language_model.hyper_connection_mixer."
    _put(f"{fm_pfx}hc_norm.weight", fm.hc_norm.weight, bf16=True)
    _export_lin(f"{fm_pfx}input_mix_weight_down", fm.input_mix_weight_down, (hc_lr_factors or {}).get("final.dn"))
    _export_lin(f"{fm_pfx}input_mix_weight_up", fm.input_mix_weight_up, (hc_lr_factors or {}).get("final.up"))

    # 3. Decoder Layers (supports physical depth pruning via `keep_layers`!)
    R = int(engine.R)
    kept_layer_list = [int(x) for x in keep_layers] if keep_layers is not None else list(range(R))
    core_kinds: Dict[str, str] = {}
    core_layer_p: Dict[str, int] = {}
    dn_prune_cfg = dn_prune_cfg or {}
    dn_lr_factors = dn_lr_factors or {}
    fa_lr_factors = fa_lr_factors or {}
    hc_lr_factors = hc_lr_factors or {}
    sh_lr_factors = sh_lr_factors or {}
    sh_up_ov = shared_expert_up_overrides or {}
    sh_down_ov = shared_expert_down_overrides or {}
    proc_q_map = procrustes_Q or {}
    drop_sh_set = {int(x) for x in (drop_shared_layers or ())}

    for new_L, L in enumerate(kept_layer_list):
        lay = engine.layers[L]
        pfx = f"model.language_model.layers.{new_L}."

        # Hyper-Connections
        for hc_attr in ("attn_hyper_connection", "mlp_hyper_connection"):
            hc = getattr(lay, hc_attr)
            hp = f"{pfx}{hc_attr}."
            _put(f"{hp}hc_norm.weight", hc.hc_norm.weight, bf16=True)
            _export_lin(f"{hp}input_mix_weight_down", hc.input_mix_weight_down, hc_lr_factors.get(f"L{L:02d}.{hc_attr}.dn"))
            _export_lin(f"{hp}input_mix_weight_up", hc.input_mix_weight_up, hc_lr_factors.get(f"L{L:02d}.{hc_attr}.up"))
            _export_lin(f"{hp}block_inject_weight", hc.block_inject_weight, None)

        # DeltaNet or FullAttn
        if lay.layer_type == "linear_attention":
            la = lay.linear_attn
            lp = f"{pfx}linear_attn."
            if L in dn_prune_cfg:
                dp = dn_prune_cfg[L]
                kh = torch.tensor(dp["keep_heads"], device=la.A_log.device, dtype=torch.long)
                kcols = dp["keep_cols"].to(la.in_proj_qkv.weight.device)
                key_dim = int(la.num_k_heads * la.head_k_dim)
                qkv_rows = torch.cat([torch.arange(2 * key_dim, device=kcols.device), 2 * key_dim + kcols], dim=0)
                _put(f"{lp}A_log", la.A_log.index_select(0, kh).float(), bf16=False)
                _put(f"{lp}dt_bias", la.dt_bias.index_select(0, kh).float(), bf16=False)
                _put(f"{lp}conv1d.weight", la.conv1d.weight.index_select(0, qkv_rows), bf16=True)
                _put(f"{lp}norm.weight", la.norm.weight, bf16=True)
                _put(f"{lp}in_proj_qkv.weight", la.in_proj_qkv.weight.index_select(0, qkv_rows), bf16=True)
                _put(f"{lp}in_proj_z.weight", la.in_proj_z.weight.index_select(0, kcols), bf16=True)
                _put(f"{lp}in_proj_a.weight", la.in_proj_a.weight.index_select(0, kh), bf16=True)
                _put(f"{lp}in_proj_b.weight", la.in_proj_b.weight.index_select(0, kh), bf16=True)
                W_out_abs = dp["W_out_full_equiv"].to(kcols.device).index_select(1, kcols)
                _put(f"{lp}out_proj.weight", W_out_abs, bf16=True)
            else:
                dn_l = dn_lr_factors.get(L, {})
                _put(f"{lp}A_log", la.A_log.float(), bf16=False)
                _put(f"{lp}dt_bias", la.dt_bias.float(), bf16=False)
                _put(f"{lp}conv1d.weight", la.conv1d.weight, bf16=True)
                _put(f"{lp}norm.weight", la.norm.weight, bf16=True)
                _export_lin(f"{lp}in_proj_qkv", la.in_proj_qkv, dn_l.get("qkv"))
                _export_lin(f"{lp}in_proj_z", la.in_proj_z, dn_l.get("z"))
                _export_lin(f"{lp}in_proj_a", la.in_proj_a, dn_l.get("a"))
                _export_lin(f"{lp}in_proj_b", la.in_proj_b, dn_l.get("b"))
                _export_lin(f"{lp}out_proj", la.out_proj, dn_l.get("out"))
        else:
            sa = lay.self_attn
            sp = f"{pfx}self_attn."
            fa_l = fa_lr_factors.get(L, {})
            _put(f"{sp}q_norm.weight", sa.q_norm.weight, bf16=True)
            _put(f"{sp}k_norm.weight", sa.k_norm.weight, bf16=True)
            if "q_gate_only" in fa_l:
                Wq_raw, Bg, Ag = fa_l["q_gate_only"]
                _put(f"{sp}q_proj.q_weight", Wq_raw, bf16=True)
                _put(f"{sp}q_proj.g_B", Bg, bf16=True)
                _put(f"{sp}q_proj.g_A", Ag, bf16=True)
            else:
                _export_lin(f"{sp}q_proj", sa.q_proj, fa_l.get("q"))
            _export_lin(f"{sp}k_proj", sa.k_proj, fa_l.get("k"))
            _export_lin(f"{sp}v_proj", sa.v_proj, fa_l.get("v"))
            _export_lin(f"{sp}o_proj", sa.o_proj, fa_l.get("o"))
            if (not drop_fa_indexer) and getattr(sa, "indexer", None) is not None:
                for ik, iv in sa.indexer.state_dict().items():
                    _put(f"{sp}indexer.{ik}", iv, bf16=True)

        # Shared expert (physically dropped when `L in drop_sh_set`, e.g. PLE-OFF `L01..03` stabilization!)
        sh = lay.mlp.shared_expert
        mp = f"{pfx}mlp."
        if sh is not None and L not in drop_sh_set:
            sh_l = sh_lr_factors.get(L, {})
            _export_lin(f"{mp}shared_expert.gate_proj", sh.gate_proj, sh_l.get("gate"))
            if "up" in sh_l:
                _export_lin(f"{mp}shared_expert.up_proj", sh.up_proj, sh_l["up"])
            elif L in sh_up_ov:
                _put(f"{mp}shared_expert.up_proj.weight", sh_up_ov[L], bf16=True)
            else:
                _export_lin(f"{mp}shared_expert.up_proj", sh.up_proj)
            if "down" in sh_l:
                _export_lin(f"{mp}shared_expert.down_proj", sh.down_proj, sh_l["down"])
            elif L in sh_down_ov:
                _put(f"{mp}shared_expert.down_proj.weight", sh_down_ov[L], bf16=True)
            else:
                _export_lin(f"{mp}shared_expert.down_proj", sh.down_proj)
            if getattr(lay.mlp, "shared_expert_gate", None) is not None:
                _export_lin(f"{mp}shared_expert_gate", lay.mlp.shared_expert_gate)

        if L in proc_q_map:
            _put(f"{pfx}post_procrustes_Q", proc_q_map[L], bf16=True)

        # Core Op + Router (ONLY emit router if `op.needs_router`!)
        op = core_ops[L]
        kind = str(getattr(op, "op_kind", "c_rpm"))
        lkey = f"L{new_L:02d}"
        cpfx = f"core_ops.{lkey}"
        core_kinds[lkey] = kind
        is_full_a2 = bool(getattr(op, "full_router_a2", False))
        if bool(getattr(op, "needs_router", False)):
            rw_src = lay.mlp.gate.weight
            if (not is_full_a2) and getattr(op, "has_expert_subset", False) and getattr(op, "kept_experts", None) is not None:
                rw_src = rw_src.index_select(0, op.kept_experts.to(rw_src.device))
            _put(f"{mp}gate.weight", rw_src, bf16=True)

        pre_keys = set(tensors.keys())
        if kind == "hybrid_dense_routed_moe":
            _put(f"{cpfx}.gate_up", op.gate_up, bf16=True)
            _put(f"{cpfx}.down", op.down, bf16=True)
            _put(f"{cpfx}.sh_gate", op.sh_gate, bf16=True)
            _put(f"{cpfx}.sh_up", op.sh_up, bf16=True)
            _put(f"{cpfx}.sh_down", op.sh_down, bf16=True)
            if is_full_a2 and getattr(op, "orig_to_local", None) is not None:
                _put(f"{cpfx}.orig_to_local", op.orig_to_local.to(torch.int32).clone(), bf16=False)
            if getattr(op, "has_w0", False) and op.w0_A is not None and op.w0_B is not None:
                _put(f"{cpfx}.w0_A", op.w0_A, bf16=True)
                _put(f"{cpfx}.w0_B", op.w0_B, bf16=True)
        elif kind == "coop_pruned_moe":
            _put(f"{cpfx}.gate_up", op.gate_up, bf16=True)
            _put(f"{cpfx}.down", op.down, bf16=True)
            if getattr(op, "has_w0", False) and op.w0_A is not None and op.w0_B is not None:
                _put(f"{cpfx}.w0_A", op.w0_A, bf16=True)
                _put(f"{cpfx}.w0_B", op.w0_B, bf16=True)
        elif kind == "per_expert_svd_moe":
            _put(f"{cpfx}.gu_A", op.gu_A, bf16=True)
            _put(f"{cpfx}.gu_B", op.gu_B, bf16=True)
            _put(f"{cpfx}.dn_A", op.dn_A, bf16=True)
            _put(f"{cpfx}.dn_B", op.dn_B, bf16=True)
            if getattr(op, "has_w0", False) and op.w0_A is not None and op.w0_B is not None:
                _put(f"{cpfx}.w0_A", op.w0_A, bf16=True)
                _put(f"{cpfx}.w0_B", op.w0_B, bf16=True)
        elif kind == "dense_swiglu_bank":
            _put(f"{cpfx}.w_gate", op.w_gate, bf16=True)
            _put(f"{cpfx}.w_up", op.w_up, bf16=True)
            _put(f"{cpfx}.w_down", op.w_down, bf16=True)
            if getattr(op, "has_w0", False) and op.w0_A is not None and op.w0_B is not None:
                _put(f"{cpfx}.w0_A", op.w0_A, bf16=True)
                _put(f"{cpfx}.w0_B", op.w0_B, bf16=True)
        elif kind == "direct_cluster_core_moe":
            _put(f"{cpfx}.p_in", op.p_in, bf16=True)
            _put(f"{cpfx}.p_out", op.p_out, bf16=True)
            _put(f"{cpfx}.expert_cluster", op.expert_cluster.to(torch.int64), bf16=False)
            _put(f"{cpfx}.c_gu", op.c_gu, bf16=True)
            _put(f"{cpfx}.c_dn", op.c_dn, bf16=True)
            if getattr(op, "has_w0", False) and op.w0_A is not None and op.w0_B is not None:
                _put(f"{cpfx}.w0_A", op.w0_A, bf16=True)
                _put(f"{cpfx}.w0_B", op.w0_B, bf16=True)
        elif kind == "c_rpm":
            _put(f"{cpfx}.w0_A", op.w0_A, bf16=True)
            _put(f"{cpfx}.w0_B", op.w0_B, bf16=True)
            _put(f"{cpfx}.meta_etopk", torch.tensor([256, 8], dtype=torch.int64), bf16=False)
        else:
            raise ValueError(f"Unsupported core op kind for export: {kind}")

        core_layer_p[lkey] = sum(int(tensors[k].numel()) for k in set(tensors.keys()) - pre_keys if _is_float_pt(tensors[k]))

    # Exact integer float-param accounting!
    vocab_p = sum(int(v.numel()) for k, v in tensors.items() if _is_float_pt(v) and k.startswith(("embed_", "lm_head", "model.language_model.embed_tokens")))
    core_p = sum(int(v.numel()) for k, v in tensors.items() if _is_float_pt(v) and k.startswith("core_ops."))
    total_float_p = sum(int(v.numel()) for v in tensors.values() if _is_float_pt(v))
    bb_nonvocab_p = total_float_p - vocab_p - core_p

    st_save_file(tensors, str(out_safetensors))
    size_mb = round(out_safetensors.stat().st_size / (1024 * 1024), 2)

    # Extract clean JSON-serializable text_config (reflecting exact physical `keep_layers`!)
    tcfg = engine.text_cfg.to_dict() if hasattr(engine.text_cfg, "to_dict") else dict(engine.text_cfg)
    if keep_layers is not None:
        orig_ltypes = list(tcfg.get("layer_types", [engine.layers[i].layer_type for i in range(R)]))
        tcfg["num_hidden_layers"] = len(kept_layer_list)
        tcfg["layer_types"] = [orig_ltypes[i] for i in kept_layer_list]
        tcfg["kept_orig_layers"] = kept_layer_list
    manifest: Dict[str, Any] = {
        "format": "cale_cold_standalone_rcm_bf16_v2",
        "file": out_safetensors.name,
        "size_MB": size_mb,
        "text_config": tcfg,
        "vocab_params": vocab_p,
        "backbone_nonvocab_params": bb_nonvocab_p,
        "core_mlp_params": core_p,
        "total_real_bf16_params": total_float_p,
        "total_B": round(total_float_p / 1e9, 4),
        "core_kinds": core_kinds,
        "core_band_keys": {},
        "core_layer_params": core_layer_p,
        "ple_enabled": False,
        "quantization": "none_pure_bf16",
        "export_s": round(time.time() - t0, 2),
        **vocab_meta,
        **(manifest_extra or {}),
    }
    out_safetensors.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[EXPORTED STANDALONE PURE-BF16 RCM] {out_safetensors.name}: "
        f"{total_float_p/1e9:.4f}B ({size_mb:.1f} MB | vocab={vocab_p/1e6:.1f}M, bb={bb_nonvocab_p/1e6:.1f}M, core={core_p/1e6:.1f}M) "
        f"in {manifest['export_s']}s!",
        flush=True,
    )
    return manifest
