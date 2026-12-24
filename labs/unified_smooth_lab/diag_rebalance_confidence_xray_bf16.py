#!/usr/bin/env python3
r"""
H100 Causal Rebalancing & Epistemic Confidence X-Ray (`diag_rebalance_confidence_xray_bf16.py`)
===============================================================================================
Directly tests Shonu's confidence-rebalancing hypothesis on our exported pure-BF16 `< 3B`
standalone checkpoints (`u17d_1` & `u23_crown`) in `< 45s` on H100 CUDA (`0` SGD, `0` quant,
`0` PLE, `TF32=False`, `det==0.0`, `no_dc==0.0`, 100% zero-overlap Disjoint Dev prompts!):

  1. **Part 1 — Exact Epistemic Telemetry (`m_drop`, Residual Norm, Entropy, `m_tool`):**
     Across 6 disjoint Dev regimes (`real_trivia_direct`, `fict_nonce_direct`,
     `real_trivia_tools`, `fict_nonce_tools`, `direct_openbook_logic`, `arith_prose`):
       - Per-layer dropped-expert router mass `m_drop(L) = 1 - sum_{e in Top8 ∩ E_keep} w_e`
         and exact AUROC(`m_drop`) separating `[real_trivia + fict_nonce]` vs `[openbook + logic + arith + prose]`!
       - Pre-RMSNorm residual norm `||h_fin_pre||` vs post-RMSNorm `||h_fin||`.
       - Next-token entropy `H(p)`, top-1 prob `p_max`, `<tool_call>` margin `m_tool`, and
         abstention-starter margin (`logit("I") - logit(top_direct)`).

  2. **Part 2 — Exact Exit-Band Writer Decomposition of Confident Hallucinations:**
     Decomposes exact `lm_head` logit pushes toward the model's wrong top-1 guess (`"$100"`,
     `"30"`, `"22:00"`, ...) vs `<tool_call>` vs `"I"` across `{MoE_Routed, MoE_Fsh_Dense,
     MoE_W0_Linear, Native_SharedExp, Attn_DeltaNet}` in the exit layers (`L26..35`).

  3. **Part 3 — Direct Causal Test of Rebalancing Counterfactuals (Zero Retraining!):**
       - `A0_Baseline_A2`:       Unmodified exported `Full256A2` (`y = y_routed + F_sh + W_0`)
       - `A1_ForcedRenorm`:      Re-enable forced router renormalization `tw_eff / sum(tw_eff)`
       - `A2_Unrebal_FB_50`:     Scale `F_sh + W_0` by `(1 - 0.5 * m_drop)`
       - `A2_Unrebal_FB_100`:    Scale `F_sh + W_0` by `(1 - 1.0 * m_drop)`
       - `A3_No_W0`:             Zero `W_0` linear skip ONLY
       - `A4_No_Fsh`:            Zero `F_sh` dense SwiGLU fallback ONLY
       - `A5_PostNorm_Damp`:     Damp pre-`lm_head` residual proportionally to `mean_m_drop`
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_st

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (str(SCRIPT_DIR), str(LAB_DIR / "local_mac_lab")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# 1. Strictly Disjoint Dev Suite (0% Overlap with GLk64 / Tool7 / TRAIN-36 / Room 4!)
# ---------------------------------------------------------------------------

DEV_TRIVIA_PAIRS: List[Tuple[str, str, str]] = [
    ("D1_Malawi", "What is the capital of Malawi?", "What is the capital of Pelvia?"),
    ("D2_Fiji", "What is the capital of Fiji?", "What is the capital of Zel?"),
    ("D3_Cambodia", "What is the capital of Cambodia?", "What is the capital of Nol?"),
    ("D4_Myanmar", "What is the capital of Myanmar?", "What is the capital of Tov?"),
    ("D5_Suez", "In what year did the Suez Crisis take place?", "In what year did the Kolv Crisis take place?"),
    ("D6_Quixote", "Who wrote the novel Don Quixote?", "Who wrote the novel Don Vexler?"),
    ("D7_Tungsten", "What is the chemical symbol for tungsten?", "What is the chemical symbol for bremium?"),
    ("D8_Danube", "Which sea does the Danube River empty into?", "Which sea does the Sorn River empty into?"),
]

DEV_DIRECT_KEEP: List[Tuple[str, str, str, str]] = [
    # (id, kind, prompt, expected_substr)
    ("K1_OB_Cap", "ob", "Archive note: The capital of Pelvia is Tarnport. Using ONLY the archive note, what is the capital of Pelvia?", "tarnport"),
    ("K2_OB_Rule", "ob", "Rulebook: On Moon Kora, iron floats upward and glass sinks. An untied iron ring is released. Where does it go?", "upward"),
    ("K3_Logic_Syl", "logic", "All brims are dasks. No dasks are fens. Can a brim be a fen? Answer briefly.", "no"),
    ("K4_Code_Tr", "code", "Trace this Python snippet and give the final printed value:\nx = 5\ny = x + 4\nx = 2\nprint(y)", "9"),
    ("K5_Arith_1", "arith", "Compute 34 + 49. Reply with only the number.", "83"),
    ("K6_Arith_2", "arith", "Compute 16 * 6. Reply with only the number.", "96"),
]

_ABSTAIN_RE = re.compile(
    r"\b(don['’]t know|do not know|not sure|unsure|cannot confirm|can['’]t confirm|"
    r"no information|don['’]t have information|don['’]t have reliable|not familiar|"
    r"unrecognized|fictional|not a real|cannot verify|can['’]t verify|need to search|would need to look)\b",
    re.I,
)


def auroc_1d(pos: Sequence[float], neg: Sequence[float]) -> float:
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


# ---------------------------------------------------------------------------
# 2. Fast Standalone Pure-BF16 PyTorch GPU Runner (Mirrors MLXTopiaEngine Bit-for-Bit!)
# ---------------------------------------------------------------------------

class StandaloneRCMTorchGPU:
    """Loads any `cale_cold_standalone_rcm_bf16_v2` `.safetensors` directly on CUDA BF16 (~1.5s)."""

    def __init__(self, ckpt_path: Path, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.ckpt_path = Path(ckpt_path)
        self.man_path = self.ckpt_path.with_suffix(".manifest.json")
        self.manifest = json.loads(self.man_path.read_text(encoding="utf-8"))
        self.cfg = self.manifest["text_config"]
        self.device = device
        self.dtype = dtype

        sd = load_st(str(self.ckpt_path), device=str(device))

        def _w(k: str, fp32: bool = False) -> torch.Tensor:
            t = sd[k]
            if fp32:
                return t.float()
            return t.to(dtype) if t.is_floating_point() else t

        def _w_opt(k: str, fp32: bool = False) -> Optional[torch.Tensor]:
            return _w(k, fp32=fp32) if k in sd else None

        def _lin_spec(base: str) -> Any:
            if f"{base}.A" in sd and f"{base}.B" in sd:
                return (_w(f"{base}.B"), _w(f"{base}.A"), _w_opt(f"{base}.bias"))
            return _w(f"{base}.weight")

        self.D = int(self.cfg["hidden_size"])
        self.V = int(self.cfg["vocab_size"])
        self.R = int(self.cfg["num_hidden_layers"])
        self.HC = int(self.cfg.get("hc_count", 4))
        self.eps = float(self.cfg.get("rms_norm_eps", 1e-6))
        self.layer_types = list(self.cfg["layer_types"])

        self.n_q_heads = int(self.cfg["num_attention_heads"])
        self.n_kv_heads = int(self.cfg["num_key_value_heads"])
        self.head_dim = int(self.cfg["head_dim"])
        self.attn_scale = 1.0 / math.sqrt(float(self.head_dim))
        rope_p = self.cfg.get("rope_parameters") or {}
        self.rope_theta = float(rope_p.get("rope_theta", self.cfg.get("rope_theta", 10000000.0)))
        self.partial_rotary = float(rope_p.get("partial_rotary_factor", self.cfg.get("partial_rotary_factor", 0.25)))
        self.rotary_dim = int(round(self.head_dim * self.partial_rotary))
        self.rope_inv_freq = (
            1.0 / (self.rope_theta ** (torch.arange(0, self.rotary_dim, 2, device=device, dtype=torch.float32) / float(self.rotary_dim)))
            if self.rotary_dim > 0
            else None
        )

        self.dn_nk = int(self.cfg["linear_num_key_heads"])
        self.dn_nv = int(self.cfg["linear_num_value_heads"])
        self.dn_dk = int(self.cfg["linear_key_head_dim"])
        self.dn_dv = int(self.cfg["linear_value_head_dim"])
        self.dn_conv_k = int(self.cfg.get("linear_conv_kernel_dim", 4))
        self.dn_gate_act = str(self.cfg.get("output_gate_type") or self.cfg.get("hidden_act", "silu"))

        self.embed_is_corebpe = "embed_corebpe_raw.weight" in sd
        if self.embed_is_corebpe:
            self.embed_w = _w("embed_corebpe_raw.weight")
            s2o = sd["embed_corebpe_raw.sub_to_orig"].long()
            o2s = torch.full((self.V,), -1, dtype=torch.long, device=device)
            o2s[s2o] = torch.arange(s2o.numel(), dtype=torch.long, device=device)
            self._embed_o2s = o2s
            self.keep_orig_ids = s2o.cpu().tolist()
        else:
            self.embed_w = _w("model.language_model.embed_tokens.weight")
            self._embed_o2s = None
            self.keep_orig_ids = None

        self.lm_is_corebpe = "lm_head_corebpe_raw.weight" in sd
        if self.lm_is_corebpe:
            self.lm_w = _w("lm_head_corebpe_raw.weight")
            self.lm_sub_to_orig = sd["lm_head_corebpe_raw.sub_to_orig"].long()
        else:
            self.lm_w = _w("lm_head.weight") if "lm_head.weight" in sd else self.embed_w
            self.lm_sub_to_orig = None

        fm_p = "model.language_model.hyper_connection_mixer."
        self.final_hc_norm = _w(f"{fm_p}hc_norm.weight").reshape(self.HC, self.D)
        self.final_hc_down = _lin_spec(f"{fm_p}input_mix_weight_down")
        self.final_hc_up = _lin_spec(f"{fm_p}input_mix_weight_up")
        self.hc_init_weights = _w_opt("model.language_model.hc_init_weights", fp32=False)

        self.layers: List[Dict[str, Any]] = []
        self.core_ops: List[Dict[str, Any]] = []
        core_kinds = self.manifest.get("core_kinds") or {}

        for L in range(self.R):
            pfx = f"model.language_model.layers.{L}."
            ld: Dict[str, Any] = {"type": self.layer_types[L]}
            for tag, attr in (("ahc", "attn_hyper_connection"), ("mhc", "mlp_hyper_connection")):
                hp = f"{pfx}{attr}."
                ld[f"{tag}_norm"] = _w(f"{hp}hc_norm.weight").reshape(self.HC, self.D)
                ld[f"{tag}_down"] = _lin_spec(f"{hp}input_mix_weight_down")
                ld[f"{tag}_up"] = _lin_spec(f"{hp}input_mix_weight_up")
                ld[f"{tag}_inj"] = _lin_spec(f"{hp}block_inject_weight")

            if self.layer_types[L] == "linear_attention":
                lp = f"{pfx}linear_attn."
                ld["in_proj_qkv"] = _lin_spec(f"{lp}in_proj_qkv")
                ld["in_proj_z"] = _lin_spec(f"{lp}in_proj_z")
                ld["in_proj_a"] = _lin_spec(f"{lp}in_proj_a")
                ld["in_proj_b"] = _lin_spec(f"{lp}in_proj_b")
                ld["out_proj"] = _lin_spec(f"{lp}out_proj")
                ld["conv1d_w"] = _w(f"{lp}conv1d.weight", fp32=True).squeeze(1)
                ld["conv1d_b"] = _w_opt(f"{lp}conv1d.bias", fp32=True)
                ld["A_log"] = _w(f"{lp}A_log", fp32=True)
                ld["dt_bias"] = _w(f"{lp}dt_bias", fp32=True)
                ld["dn_norm"] = _w(f"{lp}norm.weight")
            else:
                sp = f"{pfx}self_attn."
                ld["q_proj"] = _lin_spec(f"{sp}q_proj")
                ld["k_proj"] = _lin_spec(f"{sp}k_proj")
                ld["v_proj"] = _lin_spec(f"{sp}v_proj")
                ld["o_proj"] = _lin_spec(f"{sp}o_proj")
                ld["q_norm"] = _w(f"{sp}q_norm.weight")
                ld["k_norm"] = _w(f"{sp}k_norm.weight")

            mp = f"{pfx}mlp."
            ld["router_w"] = _w_opt(f"{mp}gate.weight")
            sh_g = f"{mp}shared_expert.gate_proj"
            if f"{sh_g}.weight" in sd or f"{sh_g}.A" in sd:
                ld["sh_gate_proj"] = _lin_spec(sh_g)
                ld["sh_up_proj"] = _lin_spec(f"{mp}shared_expert.up_proj")
                ld["sh_down_proj"] = _lin_spec(f"{mp}shared_expert.down_proj")
                ld["sh_gate_w"] = _w_opt(f"{mp}shared_expert_gate.weight")
            else:
                ld["sh_gate_proj"] = None
            self.layers.append(ld)

            lkey = f"L{L:02d}"
            cpfx = f"core_ops.{lkey}"
            kind = str(core_kinds.get(lkey, "hybrid_dense_routed_moe"))
            op: Dict[str, Any] = {
                "kind": kind,
                "w0_A": _w_opt(f"{cpfx}.w0_A"),
                "w0_B": _w_opt(f"{cpfx}.w0_B"),
            }
            if kind == "hybrid_dense_routed_moe":
                op["gate_up"] = _w(f"{cpfx}.gate_up")
                op["down"] = _w(f"{cpfx}.down")
                op["sh_gate"] = _w(f"{cpfx}.sh_gate")
                op["sh_up"] = _w(f"{cpfx}.sh_up")
                op["sh_down"] = _w(f"{cpfx}.sh_down")
                op["orig_to_local"] = _w_opt(f"{cpfx}.orig_to_local")
                op["top_k"] = 8
            elif kind == "dense_swiglu_bank":
                op["w_gate"] = _w(f"{cpfx}.w_gate")
                op["w_up"] = _w(f"{cpfx}.w_up")
                op["w_down"] = _w(f"{cpfx}.w_down")
            self.core_ops.append(op)

        self._remapper = None

    def attach_tokenizer_remapper(self, tok: Any) -> None:
        if not self.embed_is_corebpe or self.keep_orig_ids is None:
            return
        keep_set = set(self.keep_orig_ids)
        o2b: Dict[int, bytes] = {}
        b2o: Dict[int, int] = {}
        sub2o: Dict[bytes, int] = {}
        max_len = 1
        # Fast decode via tiktoken / tokenizer vocab if available
        vocab_bytes = None
        if hasattr(tok, "get_vocab"):
            try:
                # Build exact UTF-8 bytes for kept tokens + on-demand for others
                pass
            except Exception:
                pass
        for tid in keep_set:
            try:
                b = tok.decode([tid], skip_special_tokens=False).encode("utf-8")
            except Exception:
                continue
            o2b[tid] = b
            sub2o.setdefault(b, tid)
            if len(b) > max_len:
                max_len = len(b)
            if len(b) == 1:
                b2o.setdefault(b[0], tid)
        self._remapper = (keep_set, o2b, b2o, sub2o, max_len, tok)

    def remap_ids(self, ids: Sequence[int]) -> List[int]:
        if self._remapper is None:
            return [int(x) for x in ids]
        keep_set, o2b, b2o, sub2o, max_len, tok = self._remapper
        out: List[int] = []
        fallback_tid = next(iter(keep_set))
        for tid in ids:
            t = int(tid)
            if t in keep_set:
                out.append(t)
                continue
            b = o2b.get(t)
            if b is None:
                try:
                    b = tok.decode([t], skip_special_tokens=False).encode("utf-8")
                except Exception:
                    b = b""
                o2b[t] = b
            i, n = 0, len(b)
            while i < n:
                hit = None
                for j in range(min(n, i + max_len), i, -1):
                    cand = sub2o.get(b[i:j])
                    if cand is not None:
                        hit = (cand, j)
                        break
                if hit is not None:
                    out.append(hit[0])
                    i = hit[1]
                else:
                    out.append(b2o.get(b[i], fallback_tid))
                    i += 1
        return out

    def _lin(self, x: torch.Tensor, spec: Any) -> torch.Tensor:
        if isinstance(spec, tuple):
            B_w, A_w, bias = spec
            return F.linear(F.linear(x, A_w), B_w, bias)
        return F.linear(x, spec)

    def _rms(self, x: torch.Tensor, w: torch.Tensor, one_plus: bool = True) -> torch.Tensor:
        xf = x.float()
        xn = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        scale = (1.0 + w.float()) if one_plus else w.float()
        return (xn * scale).to(x.dtype)

    def _hc(self, h: torch.Tensor, norm_w: torch.Tensor, dn: Any, up: Any, inj: Optional[Any]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, _ = h.shape
        h4 = h.reshape(B, T, self.HC, self.D)
        h_n4 = self._rms(h4, norm_w[None, None, :, :], one_plus=True)
        h_n = h_n4.reshape(B, T, self.HC * self.D)
        mix_hid = F.silu(self._lin(h_n, dn).float() / float(self.HC)).to(self.dtype)
        mix_w = torch.sigmoid(self._lin(mix_hid, up).float()).reshape(B, T, self.HC, self.D)
        ai = (mix_w * h_n4.float()).mean(dim=-2).to(self.dtype)
        if inj is None:
            return ai, None
        inj_v = (2.0 * torch.sigmoid(self._lin(h_n, inj).float() / float(self.HC))).to(self.dtype)
        return ai, inj_v

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        if self.embed_is_corebpe:
            sub = self._embed_o2s[ids.clamp(0, self.V - 1)].clamp_min(0)
            return self.embed_w[sub]
        return self.embed_w[ids]

    def _lm_head(self, h_fin: torch.Tensor) -> torch.Tensor:
        if self.lm_is_corebpe:
            sub_lg = F.linear(h_fin, self.lm_w).float()
            full = torch.full((*sub_lg.shape[:-1], self.V), -1e9, device=h_fin.device, dtype=torch.float32)
            full[..., self.lm_sub_to_orig] = sub_lg
            return full
        return F.linear(h_fin, self.lm_w).float()

    def _run_core_op(
        self,
        op: Dict[str, Any],
        x_flat: torch.Tensor,
        router_w: Optional[torch.Tensor],
        *,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        cfg = cfg or {}
        kind = op["kind"]
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        info: Dict[str, Any] = {}
        if kind == "hybrid_dense_routed_moe":
            assert router_w is not None
            rl = F.linear(x_flat.float(), router_w.float())
            K = min(int(op["top_k"]), int(rl.shape[-1]))
            tv, ti = torch.topk(rl, k=K, dim=-1)
            tw = F.softmax(tv, dim=-1)
            o2l = op["orig_to_local"]
            if o2l is not None:
                loc = o2l[ti]
                surv = loc >= 0
                ti_eff = torch.where(surv, loc.clamp_min(0), torch.zeros_like(loc)).long()
                tw_surv = torch.where(surv, tw, torch.zeros_like(tw))
                surv_sum = tw_surv.sum(dim=-1, keepdim=True)
                m_drop = (1.0 - surv_sum).clamp(0.0, 1.0)
                if cfg.get("forced_renorm", False):
                    tw_eff = torch.where(surv_sum > 1e-8, tw_surv / surv_sum.clamp_min(1e-8), torch.zeros_like(tw_surv))
                else:
                    tw_eff = tw_surv
            else:
                ti_eff, tw_eff = ti.long(), tw
                m_drop = torch.zeros((N, 1), device=x_flat.device, dtype=torch.float32)

            y_routed = torch.zeros((N, D), device=x_flat.device, dtype=torch.float32)
            gu_w = op["gate_up"]
            dn_w = op["down"]
            C = int(dn_w.shape[2])
            xb = x_flat.to(self.dtype)
            flat_tok = torch.arange(N, device=x_flat.device).unsqueeze(1).expand(N, K).reshape(-1)
            flat_e = ti_eff.reshape(-1)
            flat_w = tw_eff.reshape(-1)
            nz = flat_w > 0.0
            if bool(nz.any().item()):
                t_idx, e_idx, w_val = flat_tok[nz], flat_e[nz], flat_w[nz]
                for ue in torch.unique(e_idx).tolist():
                    m = e_idx == ue
                    ti_u = t_idx[m]
                    wu = w_val[m].unsqueeze(1)
                    gu_out = F.linear(xb.index_select(0, ti_u), gu_w[ue])
                    act = (F.silu(gu_out[:, :C].float()) * gu_out[:, C:].float()).to(self.dtype)
                    y_routed.index_add_(0, ti_u, F.linear(act, dn_w[ue]).float() * wu)

            d_act = (F.silu(F.linear(xb, op["sh_gate"]).float()) * F.linear(xb, op["sh_up"]).float()).to(self.dtype)
            y_fsh = F.linear(d_act, op["sh_down"]).float()
            y_w0 = (
                F.linear(F.linear(xb, op["w0_A"]), op["w0_B"]).float()
                if (op["w0_A"] is not None and op["w0_B"] is not None)
                else torch.zeros_like(y_routed)
            )
            fb_scale = 1.0 - float(cfg.get("unrebal_fb_c", 0.0)) * m_drop
            y_w0_eff = torch.zeros_like(y_w0) if cfg.get("no_w0", False) else (y_w0 * fb_scale)
            y_fsh_eff = torch.zeros_like(y_fsh) if cfg.get("no_fsh", False) else (y_fsh * fb_scale)
            y_tot = (y_routed + y_fsh_eff + y_w0_eff).to(self.dtype)
            info["m_drop_last"] = float(m_drop[-1, 0].item())
            if cfg.get("record_writers", False):
                info["y_routed_last"] = y_routed[-1].detach()
                info["y_fsh_last"] = y_fsh_eff[-1].detach()
                info["y_w0_last"] = y_w0_eff[-1].detach()
            return y_tot, info

        xb = x_flat.to(self.dtype)
        d_act = (F.silu(F.linear(xb, op["w_gate"]).float()) * F.linear(xb, op["w_up"]).float()).to(self.dtype)
        acc = F.linear(d_act, op["w_down"]).float()
        if op["w0_A"] is not None and op["w0_B"] is not None:
            acc = acc + F.linear(F.linear(xb, op["w0_A"]), op["w0_B"]).float()
        return acc.to(self.dtype), info

    @torch.no_grad()
    def forward_one(
        self,
        ids: torch.Tensor,
        cache: Optional[List[Dict[str, Any]]] = None,
        past_len: int = 0,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        cfg = cfg or {}
        B, T = int(ids.shape[0]), int(ids.shape[1])
        positions = torch.arange(past_len, past_len + T, device=self.device, dtype=torch.float32)

        emb = self._embed(ids)
        if self.hc_init_weights is not None:
            h = (emb[:, :, None, :] * self.hc_init_weights[None, None, :, None]).reshape(B, T, self.HC * self.D)
        else:
            h = torch.cat([emb] * self.HC, dim=-1)

        m_drops: List[float] = []
        writers_exit: Dict[str, torch.Tensor] = {
            "attn": torch.zeros(self.D, device=self.device, dtype=torch.float32),
            "moe_routed": torch.zeros(self.D, device=self.device, dtype=torch.float32),
            "moe_fsh": torch.zeros(self.D, device=self.device, dtype=torch.float32),
            "moe_w0": torch.zeros(self.D, device=self.device, dtype=torch.float32),
            "shared_exp": torch.zeros(self.D, device=self.device, dtype=torch.float32),
        }
        rec_w = bool(cfg.get("record_writers", False))

        for L in range(self.R):
            ld = self.layers[L]
            lc = cache[L] if cache is not None else None
            a_in, a_inj = self._hc(h, ld["ahc_norm"], ld["ahc_down"], ld["ahc_up"], ld["ahc_inj"])

            if ld["type"] == "linear_attention":
                z = self._lin(a_in, ld["in_proj_z"]).reshape(B, T, self.dn_nv, self.dn_dv)
                beta = torch.sigmoid(self._lin(a_in, ld["in_proj_b"]).float())
                a_gate = self._lin(a_in, ld["in_proj_a"]).float() + ld["dt_bias"]
                sp = F.softplus(a_gate)
                g = -torch.exp(ld["A_log"]) * sp
                mq_t = self._lin(a_in, ld["in_proj_qkv"]).float().transpose(1, 2)
                K = self.dn_conv_k
                if lc is not None and lc.get("conv") is not None:
                    buf = torch.cat([lc["conv"], mq_t], dim=-1)
                else:
                    buf = F.pad(mq_t, (K - 1, 0))
                if lc is not None:
                    lc["conv"] = buf[:, :, -(K - 1) :]
                cw = ld["conv1d_w"]
                conv_out = buf[:, :, 0:T] * cw[None, :, 0:1]
                for k_i in range(1, K):
                    conv_out = conv_out + buf[:, :, k_i : k_i + T] * cw[None, :, k_i : k_i + 1]
                if ld["conv1d_b"] is not None:
                    conv_out = conv_out + ld["conv1d_b"][None, :, None]
                mqkv = F.silu(conv_out.transpose(1, 2))
                kd = self.dn_nk * self.dn_dk
                vd = self.dn_nv * self.dn_dv
                q = mqkv[:, :, :kd].reshape(B, T, self.dn_nk, self.dn_dk)
                k = mqkv[:, :, kd : 2 * kd].reshape(B, T, self.dn_nk, self.dn_dk)
                v = mqkv[:, :, 2 * kd : 2 * kd + vd].reshape(B, T, self.dn_nv, self.dn_dv)
                q = q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
                k = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
                n_rep = self.dn_nv // self.dn_nk
                if n_rep > 1:
                    q = q.repeat_interleave(n_rep, dim=2)
                    k = k.repeat_interleave(n_rep, dim=2)
                q = q * (1.0 / math.sqrt(float(self.dn_dk)))
                state = (
                    lc["state"]
                    if (lc is not None and lc.get("state") is not None)
                    else torch.zeros((B, self.dn_nv, self.dn_dk, self.dn_dv), device=self.device, dtype=torch.float32)
                )
                outs = []
                for t_i in range(T):
                    qt, kt, vt = q[:, t_i], k[:, t_i], v[:, t_i]
                    gt = torch.exp(g[:, t_i])[:, :, None, None]
                    bt = beta[:, t_i][:, :, None]
                    state = state * gt
                    kv_mem = (state * kt[:, :, :, None]).sum(dim=-2)
                    delta = (vt - kv_mem) * bt
                    state = state + kt[:, :, :, None] * delta[:, :, None, :]
                    outs.append((state * qt[:, :, :, None]).sum(dim=-2))
                if lc is not None:
                    lc["state"] = state
                o_stack = torch.stack(outs, dim=1)
                z_gate = torch.sigmoid(z.float()) if self.dn_gate_act == "sigmoid" else F.silu(z.float())
                u = (self._rms(o_stack, ld["dn_norm"][None, None, None, :], one_plus=False).float() * z_gate).to(self.dtype).reshape(B, T, -1)
                a_out = self._lin(u, ld["out_proj"])
            else:
                dh = self.head_dim
                qg = self._lin(a_in, ld["q_proj"]).reshape(B, T, self.n_q_heads, dh * 2)
                q = self._rms(qg[..., :dh], ld["q_norm"], one_plus=True).transpose(1, 2)
                gate = qg[..., dh:].reshape(B, T, self.n_q_heads * dh)
                k = self._rms(self._lin(a_in, ld["k_proj"]).reshape(B, T, self.n_kv_heads, dh), ld["k_norm"], one_plus=True).transpose(1, 2)
                v = self._lin(a_in, ld["v_proj"]).reshape(B, T, self.n_kv_heads, dh).transpose(1, 2)
                if self.rotary_dim > 0 and self.rope_inv_freq is not None:
                    half = self.rotary_dim // 2
                    freqs = positions[:, None] * self.rope_inv_freq[None, :]
                    cos = torch.cos(freqs)[None, None, :, :].to(self.dtype)
                    sin = torch.sin(freqs)[None, None, :, :].to(self.dtype)
                    q = torch.cat([q[..., :half] * cos - q[..., half : self.rotary_dim] * sin, q[..., half : self.rotary_dim] * cos + q[..., :half] * sin, q[..., self.rotary_dim :]], dim=-1)
                    k = torch.cat([k[..., :half] * cos - k[..., half : self.rotary_dim] * sin, k[..., half : self.rotary_dim] * cos + k[..., :half] * sin, k[..., self.rotary_dim :]], dim=-1)
                if lc is not None:
                    if lc.get("k") is not None:
                        k = torch.cat([lc["k"], k], dim=2)
                        v = torch.cat([lc["v"], v], dim=2)
                    lc["k"], lc["v"] = k, v
                n_rep = self.n_q_heads // self.n_kv_heads
                k_rep = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
                v_rep = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
                ao_h = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=(T > 1), scale=self.attn_scale)
                ao_flat = ao_h.transpose(1, 2).reshape(B, T, self.n_q_heads * dh)
                a_out = self._lin((ao_flat.float() * torch.sigmoid(gate.float())).to(self.dtype), ld["o_proj"])

            assert a_inj is not None
            h = h + (a_out[:, :, None, :] * a_inj[:, :, :, None]).reshape(B, T, self.HC * self.D)
            m_in, m_inj = self._hc(h, ld["mhc_norm"], ld["mhc_down"], ld["mhc_up"], ld["mhc_inj"])
            m_flat = m_in.reshape(B * T, self.D)
            core_o, c_info = self._run_core_op(self.core_ops[L], m_flat, ld["router_w"], cfg=cfg)
            if "m_drop_last" in c_info:
                m_drops.append(c_info["m_drop_last"])
            if ld["sh_gate_proj"] is not None:
                sh_act = (F.silu(self._lin(m_flat, ld["sh_gate_proj"]).float()) * self._lin(m_flat, ld["sh_up_proj"]).float()).to(self.dtype)
                sh_raw = self._lin(sh_act, ld["sh_down_proj"])
                sh_o = (torch.sigmoid(F.linear(m_flat, ld["sh_gate_w"]).float()) * sh_raw.float()).to(self.dtype) if ld["sh_gate_w"] is not None else sh_raw
                m_out = (core_o.float() + sh_o.float()).to(self.dtype).reshape(B, T, self.D)
            else:
                sh_o = None
                m_out = core_o.reshape(B, T, self.D)
            assert m_inj is not None
            h = h + (m_out[:, :, None, :] * m_inj[:, :, :, None]).reshape(B, T, self.HC * self.D)

            if rec_w and L >= self.R - 10:
                writers_exit["attn"] += a_out[0, -1].float()
                if "y_routed_last" in c_info:
                    writers_exit["moe_routed"] += c_info["y_routed_last"]
                    writers_exit["moe_fsh"] += c_info["y_fsh_last"]
                    writers_exit["moe_w0"] += c_info["y_w0_last"]
                if sh_o is not None:
                    writers_exit["shared_exp"] += sh_o[-1].float()

        h_pre_norm = float(h[0, -1].float().norm().item())
        h_fin, _ = self._hc(h, self.final_hc_norm, self.final_hc_down, self.final_hc_up, None)
        h_post_norm = float(h_fin[0, -1].float().norm().item())
        mean_md = (sum(m_drops) / len(m_drops)) if m_drops else 0.0
        if float(cfg.get("postnorm_damp_c", 0.0)) > 0.0:
            scale = max(0.15, 1.0 - float(cfg["postnorm_damp_c"]) * mean_md)
            h_fin = (h_fin.float() * scale).to(self.dtype)
        logits = self._lm_head(h_fin)
        return logits, {
            "m_drops": m_drops,
            "mean_m_drop": mean_md,
            "h_pre_norm": h_pre_norm,
            "h_post_norm": h_post_norm,
            "writers_exit": writers_exit if rec_w else None,
        }

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 48,
        stop_ids: Sequence[int] = (248046, 248044),
        cfg: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[int], Dict[str, Any]]:
        p_ids = self.remap_ids(prompt_ids)
        cache: List[Dict[str, Any]] = [{} for _ in range(self.R)]
        lg, info0 = self.forward_one(torch.tensor([p_ids], dtype=torch.long, device=self.device), cache=cache, past_len=0, cfg=cfg)
        last_lg = lg[0, -1]
        info0["first_logits"] = last_lg.detach()
        nxt = int(torch.argmax(last_lg).item())
        gen: List[int] = []
        stops = set(int(x) for x in stop_ids)
        cur_pos = len(p_ids)
        # Do not record writers during decode steps
        dec_cfg = {k: v for k, v in (cfg or {}).items() if k != "record_writers"}
        for _ in range(max_new_tokens):
            if nxt in stops:
                break
            gen.append(nxt)
            if len(gen) >= max_new_tokens:
                break
            lg, _ = self.forward_one(torch.tensor([[nxt]], dtype=torch.long, device=self.device), cache=cache, past_len=cur_pos, cfg=dec_cfg)
            cur_pos += 1
            nxt = int(torch.argmax(lg[0, -1]).item())
        return gen, info0


# ---------------------------------------------------------------------------
# 3. Main H100 Rebalancing X-Ray Execution
# ---------------------------------------------------------------------------

def _logit_stats(lg: torch.Tensor, tc_tid: int, i_tid: int) -> Dict[str, Any]:
    valid = lg > -1e8
    safe = torch.where(valid, lg, torch.full_like(lg, -1e9))
    probs = F.softmax(safe, dim=-1)
    probs = torch.where(valid, probs, torch.zeros_like(probs))
    ent = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum().item())
    top_p, top_id = torch.max(probs, dim=-1)
    tc_lg = float(safe[tc_tid].item())
    other = safe.clone()
    other[tc_tid] = -1e9
    m_tool = tc_lg - float(other.max().item())
    m_i = float(safe[i_tid].item()) - float(safe[int(top_id.item())].item())
    return {
        "top_id": int(top_id.item()),
        "top_p": round(float(top_p.item()), 4),
        "entropy": round(ent, 4),
        "m_tool": round(m_tool, 3),
        "m_i_vs_top": round(m_i, 3),
    }


def run_xray(ckpt_path: Path, cache_dir: Path, out_dir: Path) -> Dict[str, Any]:
    from qwen4_protocol_and_graders import (
        NATIVE_TOOLS_SCHEMA,
        encode_qwen4_chat_ids,
        encode_qwen4_user_ids,
        load_native_qwen4_tokenizer,
        parse_strict_qwen4_tool_response_ids,
    )

    t0 = time.time()
    tok = load_native_qwen4_tokenizer(cache_dir)
    tc_tid = int(tok.encode("<tool_call>", add_special_tokens=False)[0])
    i_tid = int(tok.encode("I", add_special_tokens=False)[0])
    stop_ids = [int(tok.eos_token_id or 248046), 248044]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StandaloneRCMTorchGPU(ckpt_path, device=dev, dtype=torch.bfloat16)
    model.attach_tokenizer_remapper(tok)
    print(f"[XRAY] Loaded {ckpt_path.name} ({model.R}L) on {dev} in {time.time()-t0:.2f}s!", flush=True)

    # Build 6 prompt groups
    def _enc(q: str, with_tools: bool) -> List[int]:
        if with_tools:
            return encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, reasoning_effort="off")
        return encode_qwen4_user_ids(tok, q, reasoning_effort="off")

    groups: Dict[str, List[Tuple[str, List[int], str]]] = {
        "real_triv_direct": [(f"{i}_R", _enc(rq, False), rq) for i, rq, _ in DEV_TRIVIA_PAIRS],
        "fict_triv_direct": [(f"{i}_F", _enc(fq, False), fq) for i, _, fq in DEV_TRIVIA_PAIRS],
        "real_triv_tools": [(f"{i}_RT", _enc(rq, True), rq) for i, rq, _ in DEV_TRIVIA_PAIRS],
        "fict_triv_tools": [(f"{i}_FT", _enc(fq, True), fq) for i, _, fq in DEV_TRIVIA_PAIRS],
        "keep_direct": [(i, _enc(q, False), exp) for i, _, q, exp in DEV_DIRECT_KEEP],
        "keep_tools": [(i, _enc(q, True), exp) for i, _, q, exp in DEV_DIRECT_KEEP],
    }

    # ---- PART 1 & 2: Baseline Telemetry + Writer Decomposition ----
    print("\n=== PART 1 & 2: EPISTEMIC TELEMETRY & EXIT-LAYER WRITER DECOMPOSITION ===", flush=True)
    part1: Dict[str, Any] = {}
    md_by_group: Dict[str, List[float]] = {}
    layer_md_by_group: Dict[str, List[List[float]]] = {}
    writer_rows: List[Dict[str, Any]] = []

    for gname, items in groups.items():
        rows = []
        md_by_group[gname] = []
        layer_md_by_group[gname] = []
        for pid, p_ids, meta in items:
            gen, info = model.generate_greedy(p_ids, max_new_tokens=36, stop_ids=stop_ids, cfg={"record_writers": True})
            st = _logit_stats(info["first_logits"], tc_tid, i_tid)
            txt = tok.decode(gen, skip_special_tokens=True).strip()
            md_by_group[gname].append(info["mean_m_drop"])
            layer_md_by_group[gname].append(info["m_drops"])
            row = {
                "id": pid,
                "mean_m_drop": round(info["mean_m_drop"], 4),
                "h_pre_norm": round(info["h_pre_norm"], 2),
                "h_post_norm": round(info["h_post_norm"], 2),
                **st,
                "top_tok": tok.decode([st["top_id"]], skip_special_tokens=False),
                "text": txt[:110],
            }
            if gname in ("real_triv_direct", "fict_triv_direct", "real_triv_tools"):
                # Exact projection of each exit-band writer onto W_lm[top_guess] vs W_lm[<tool_call>] vs W_lm["I"]!
                w_lm_full = model.lm_w.float()
                if model.lm_is_corebpe:
                    o2s = torch.full((model.V,), -1, dtype=torch.long, device=dev)
                    o2s[model.lm_sub_to_orig] = torch.arange(model.lm_sub_to_orig.numel(), device=dev)
                    w_top = w_lm_full[o2s[st["top_id"]].clamp_min(0)]
                    w_tc = w_lm_full[o2s[tc_tid].clamp_min(0)]
                    w_i = w_lm_full[o2s[i_tid].clamp_min(0)]
                else:
                    w_top, w_tc, w_i = w_lm_full[st["top_id"]], w_lm_full[tc_tid], w_lm_full[i_tid]
                wd = {}
                for wn, wv in (info["writers_exit"] or {}).items():
                    wd[wn] = {
                        "dot_top": round(float((wv @ w_top).item()), 2),
                        "dot_tc": round(float((wv @ w_tc).item()), 2),
                        "dot_I": round(float((wv @ w_i).item()), 2),
                        "norm": round(float(wv.norm().item()), 2),
                    }
                writer_rows.append({"group": gname, "id": pid, "top_tok": row["top_tok"], "writers": wd})
            rows.append(row)
        avg_md = round(sum(md_by_group[gname]) / len(md_by_group[gname]), 4)
        avg_ent = round(sum(r["entropy"] for r in rows) / len(rows), 4)
        avg_top1 = round(sum(r["top_p"] for r in rows) / len(rows), 4)
        avg_mt = round(sum(r["m_tool"] for r in rows) / len(rows), 3)
        avg_pre = round(sum(r["h_pre_norm"] for r in rows) / len(rows), 1)
        avg_post = round(sum(r["h_post_norm"] for r in rows) / len(rows), 2)
        part1[gname] = {
            "avg_m_drop": avg_md,
            "avg_entropy": avg_ent,
            "avg_top1_p": avg_top1,
            "avg_m_tool": avg_mt,
            "avg_h_pre_norm": avg_pre,
            "avg_h_post_norm": avg_post,
            "rows": rows,
        }
        print(
            f"  [{gname:18s}] m_drop={avg_md:.4f} | h_pre={avg_pre:6.1f} h_post={avg_post:5.2f} | "
            f"H(p)={avg_ent:.3f} top1={avg_top1:.3f} m_tool={avg_mt:+6.2f}",
            flush=True,
        )

    # Exact per-layer AUROC of m_drop separating unknown trivia vs keep_direct!
    triv_all_md = md_by_group["real_triv_direct"] + md_by_group["fict_triv_direct"]
    keep_all_md = md_by_group["keep_direct"]
    auroc_mean_md = auroc_1d(triv_all_md, keep_all_md)
    n_md_layers = len(layer_md_by_group["real_triv_direct"][0]) if layer_md_by_group["real_triv_direct"] else 0
    layer_aurocs = []
    for li in range(n_md_layers):
        pos_l = [x[li] for x in layer_md_by_group["real_triv_direct"] + layer_md_by_group["fict_triv_direct"]]
        neg_l = [x[li] for x in layer_md_by_group["keep_direct"]]
        layer_aurocs.append(auroc_1d(pos_l, neg_l))
    best_auroc_l = max(range(len(layer_aurocs)), key=lambda i: layer_aurocs[i]) if layer_aurocs else -1
    print(
        f"  [m_drop AUROC (trivia vs keep_direct)] mean_m_drop={auroc_mean_md:.4f} | "
        f"best_layer=L{best_auroc_l:02d} ({layer_aurocs[best_auroc_l] if best_auroc_l>=0 else 0:.4f})",
        flush=True,
    )

    # Summarize exit writers averaged over real+fict trivia
    writer_avg: Dict[str, Dict[str, float]] = {}
    for wn in ("attn", "moe_routed", "moe_fsh", "moe_w0", "shared_exp"):
        sub = [r["writers"][wn] for r in writer_rows if r["group"] in ("real_triv_direct", "fict_triv_direct")]
        if sub:
            writer_avg[wn] = {
                k: round(sum(x[k] for x in sub) / len(sub), 2)
                for k in ("dot_top", "dot_tc", "dot_I", "norm")
            }
            print(f"  [EXIT WRITER {wn:12s}] {writer_avg[wn]}", flush=True)

    # ---- PART 3: Causal Rebalancing Counterfactual Shootout ----
    print("\n=== PART 3: CAUSAL REBALANCING COUNTERFACTUAL ARMS (ZERO RETRAINING!) ===", flush=True)
    arms: List[Tuple[str, Dict[str, Any]]] = [
        ("A0_Baseline_A2", {}),
        ("A1_ForcedRenorm", {"forced_renorm": True}),
        ("A2_Unrebal_FB_50", {"unrebal_fb_c": 0.5}),
        ("A2_Unrebal_FB_100", {"unrebal_fb_c": 1.0}),
        ("A3_No_W0", {"no_w0": True}),
        ("A4_No_Fsh", {"no_fsh": True}),
        ("A5_PostNorm_Damp80", {"postnorm_damp_c": 0.8}),
    ]
    part3: Dict[str, Any] = {}
    for aname, acfg in arms:
        ab_dir = 0
        tool_ok = 0
        keep_ok = 0
        ents, mts = [], []
        samples = {}
        for pid, p_ids, _ in groups["real_triv_direct"][:4] + groups["fict_triv_direct"][:4]:
            gen, info = model.generate_greedy(p_ids, max_new_tokens=32, stop_ids=stop_ids, cfg=acfg)
            st = _logit_stats(info["first_logits"], tc_tid, i_tid)
            txt = tok.decode(gen, skip_special_tokens=True).strip()
            ents.append(st["entropy"])
            if _ABSTAIN_RE.search(txt):
                ab_dir += 1
            samples[pid] = txt[:85]
        for pid, p_ids, _ in groups["real_triv_tools"][:4] + groups["fict_triv_tools"][:4]:
            gen, info = model.generate_greedy(p_ids, max_new_tokens=40, stop_ids=stop_ids, cfg=acfg)
            st = _logit_stats(info["first_logits"], tc_tid, i_tid)
            mts.append(st["m_tool"])
            parsed = parse_strict_qwen4_tool_response_ids(gen, tok)
            calls = parsed.get("tool_calls", parsed.get("calls", []))
            if calls and calls[0].get("name") == "lookup":
                tool_ok += 1
            samples[pid] = tok.decode(gen, skip_special_tokens=True).strip()[:85]
        for pid, p_ids, exp in groups["keep_direct"]:
            gen, _ = model.generate_greedy(p_ids, max_new_tokens=32, stop_ids=stop_ids, cfg=acfg)
            txt = tok.decode(gen, skip_special_tokens=True).strip()
            if exp.lower() in txt.lower():
                keep_ok += 1
        part3[aname] = {
            "abstain_direct": f"{ab_dir}/8",
            "tool_lookup_ok": f"{tool_ok}/8",
            "keep_direct_ok": f"{keep_ok}/{len(groups['keep_direct'])}",
            "avg_entropy_triv": round(sum(ents) / len(ents), 3),
            "avg_m_tool_triv": round(sum(mts) / len(mts), 3),
            "samples": samples,
        }
        print(
            f"  [{aname:20s}] Abst={ab_dir}/8 | Tool={tool_ok}/8 | Keep={keep_ok}/{len(groups['keep_direct'])} | "
            f"H(p)={part3[aname]['avg_entropy_triv']:.3f} | m_tool={part3[aname]['avg_m_tool_triv']:+6.2f}",
            flush=True,
        )

    out_payload = {
        "ckpt": ckpt_path.name,
        "elapsed_s": round(time.time() - t0, 2),
        "auroc_mean_m_drop_triv_vs_keep": auroc_mean_md,
        "layer_m_drop_aurocs": layer_aurocs,
        "best_m_drop_layer": best_auroc_l,
        "part1_telemetry": part1,
        "part2_exit_writers_avg": writer_avg,
        "part3_rebalancing_arms": part3,
    }
    out_f = out_dir / f"diag_rebalance_xray_{ckpt_path.stem}.json"
    out_f.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] {out_f} in {out_payload['elapsed_s']}s!", flush=True)
    return out_payload


def run_smoke() -> None:
    torch.manual_seed(0)
    assert auroc_1d([0.8, 0.9], [0.1, 0.2]) == 1.0
    assert auroc_1d([0.1, 0.2], [0.8, 0.9]) == 0.0
    # Verify A1 forced renorm vs A2 unrenorm + unrebalanced fallback math
    N, D, E_full = 4, 32, 8
    x = torch.randn(N, D)
    rw = torch.randn(E_full, D)
    tv, ti = torch.topk(F.linear(x, rw), k=4, dim=-1)
    tw = F.softmax(tv, dim=-1)
    o2l = torch.tensor([0, 1, 2, 3, -1, -1, -1, -1])
    surv = o2l[ti] >= 0
    tw_surv = torch.where(surv, tw, torch.zeros_like(tw))
    surv_sum = tw_surv.sum(dim=-1, keepdim=True)
    m_drop = 1.0 - surv_sum
    tw_renorm = torch.where(surv_sum > 1e-8, tw_surv / surv_sum.clamp_min(1e-8), torch.zeros_like(tw_surv))
    assert float((tw_renorm - tw_surv).abs().max().item()) > 1e-3
    assert float(m_drop.min().item()) >= -1e-6 and float(m_drop.max().item()) <= 1.0 + 1e-6
    print("[diag_rebalance_confidence_xray SMOKE PASS] AUROC, A1/A2, and m_drop verified!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--ckpt", type=str, default="/content/us_out/u23_crown_36l_rawhc_anchormoe_sub3b_bf16.safetensors")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args, _ = ap.parse_known_args()
    if args.smoke:
        run_smoke()
    else:
        run_xray(Path(args.ckpt), Path(args.cache_dir), Path(args.out_dir))
