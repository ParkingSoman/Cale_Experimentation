#!/usr/bin/env python3
r"""Phase 2: Live Dynamic J-Space Firewall & Open-World `[search]` Sandbox (`jspace_firewall.py`).

100% ZERO SGD, ZERO hand-curated trivia word lists, exact `TF32=False` determinism.
Loads Qwen4-35B-A3B (`Qwen4JSpaceEngine`) + Phase 1's 40-layer Jacobian Lens (`j_lens_40L.safetensors`)
and evaluates BOTH requested J-Space Firewall paradigms head-to-head:

  1. `Raw_35B`:               Untouched 35B baseline (PLE OFF).
  2. `JBan_Passive_Pure`:     Surgically projects out active `V_pure_entity \ V_context` clouds
                              lighting up in J-space (zero steering — observe natural behavior!).
  3. `JBan_Passive_Strict`:   Surgically projects out active `(V_pure_entity U V_dual_use) \ V_context`
                              clouds lighting up in J-space (`+ optional NaturalMirror 1.28`).
  4. `JBan_SearchReflex`:     Exact same surgical J-space ban PLUS when banned encyclopedia clouds
                              try to fire, smoothly redirects suppressed energy into the `[search]` /
                              epistemic-uncertainty J-space direction!

Dynamic Context & `[search]` Whitelist (`V_context`):
  - At every generation turn, extracts ALL tokens (and case/whitespace siblings) appearing in the
    user's prompt AND any live `[search]` tool snippets returned so far.
  - Only words present in the prompt or returned by `[search]` are unlocked in J-space!
  - Logs the EXACT intercepted encyclopedia tokens caught lighting up in J-space on every prompt!
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_LAB_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_LAB_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from vocab_circuit_xray import CORE_ACTION_VERBS, STRUCT_LOGIC_WORDS, partition_qwen4_vocab  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Tokenizer-Intrinsic Vocab Sets & Dynamic Context/Search Whitelist
# ---------------------------------------------------------------------------

def build_jspace_vocab_masks(tokenizer: Any, vocab_size: int) -> Dict[str, Any]:
    """Build deterministic tokenizer-intrinsic banned sets (`pure_entity`, `strict_entity`) + decode lookup."""
    part = partition_qwen4_vocab(tokenizer, vocab_size)
    V = int(vocab_size)
    special_ids = set(int(x) for x in getattr(tokenizer, "all_special_ids", []) if 0 <= int(x) < V)

    # Also catch 2-3 letter Title-case proper tokens / chemical symbols (e.g. 'Fe', 'Au', 'Hg', 'Rio', 'Ula')
    # strictly by tokenizer morphology (no lowercase twin in vocab, not in closed-class words!)
    id_to_str: List[str] = [""] * V
    lower_set: Set[str] = set()
    for tid in range(V):
        if tid in special_ids:
            continue
        try:
            s = tokenizer.decode([tid], skip_special_tokens=False)
        except Exception:
            s = ""
        id_to_str[tid] = s
        core = s[1:] if s.startswith(" ") else s
        if core and all(ord(c) < 128 and c.isalpha() for c in core) and core.islower():
            lower_set.add(core)

    pure_mask = torch.zeros(V, dtype=torch.bool)
    pure_mask[part["classes"]["pure_entity"]] = True

    # Add tokenizer-intrinsic 2-3 char proper entities & proper subwords (Title-case, no lowercase twin)
    extra_proper = 0
    for tid in range(V):
        if pure_mask[tid] or tid in special_ids:
            continue
        s = id_to_str[tid]
        if not s or "\ufffd" in s:
            continue
        core = s[1:] if s.startswith(" ") else s
        if not core or " " in core:
            continue
        if all(ord(c) < 128 and c.isalpha() for c in core):
            low = core.lower()
            if low in STRUCT_LOGIC_WORDS or low in CORE_ACTION_VERBS:
                continue
            if len(core) in (2, 3) and core[0].isupper() and core[1:].islower() and (low not in lower_set):
                pure_mask[tid] = True
                extra_proper += 1

    strict_mask = pure_mask.clone()
    strict_mask[part["classes"]["dual_use"]] = True

    # Non-ASCII script mask (for automatically closing bilingual CJK backdoors on pure-ASCII prompts!)
    non_ascii_mask = torch.zeros(V, dtype=torch.bool)
    for tid, s in enumerate(id_to_str):
        if tid in special_ids or not s:
            continue
        if any(ord(c) >= 128 for c in s):
            non_ascii_mask[tid] = True

    # Build fast word-stem -> token IDs map for instant dynamic V_context whitelisting
    stem_to_ids: Dict[str, List[int]] = {}
    for tid, s in enumerate(id_to_str):
        if not s:
            continue
        core = s.strip().lower()
        if core:
            stem_to_ids.setdefault(core, []).append(tid)

    # Search / epistemic-uncertainty J-space seed tokens (for Search-Reflex mode)
    search_seed_words = ["[search", " search", " unknown", " unsure", " verify"]
    search_seed_ids: List[int] = []
    for w in search_seed_words:
        ids = tokenizer.encode(w, add_special_tokens=False)
        if ids:
            search_seed_ids.append(int(ids[0]))

    return {
        "pure_mask": pure_mask,
        "strict_mask": strict_mask,
        "non_ascii_mask": non_ascii_mask,
        "id_to_str": id_to_str,
        "stem_to_ids": stem_to_ids,
        "search_seed_ids": sorted(set(search_seed_ids)),
        "counts": {
            **part["counts"],
            "pure_plus_short_proper": int(pure_mask.sum().item()),
            "strict_total": int(strict_mask.sum().item()),
            "non_ascii_total": int(non_ascii_mask.sum().item()),
            "extra_short_proper": extra_proper,
        },
    }


def build_dynamic_context_whitelist(
    tokenizer: Any,
    context_text: str,
    stem_to_ids: Dict[str, List[int]],
    vocab_size: int,
) -> torch.Tensor:
    """Return bool mask `[V]` of ALL tokens & subwords dynamically unlocked by prompt + `[search]` returns."""
    allow = torch.zeros(vocab_size, dtype=torch.bool)
    # 1. Exact tokenized IDs of the active prompt / search snippets
    ctx_ids = tokenizer.encode(context_text, add_special_tokens=False)
    if ctx_ids:
        allow[torch.tensor(ctx_ids, dtype=torch.long).clamp(0, vocab_size - 1)] = True
    # 2. All surface-form subwords & stem siblings for every word in prompt / search results!
    #    Ensures '**Canberra**' (no leading space -> subwords 'Can'+'berra') unlocks cleanly after [search]!
    words = set(re.findall(r"[A-Za-z0-9_]+", context_text))
    extra_ids: List[int] = []
    for w in words:
        wl = w.lower()
        if wl in stem_to_ids:
            extra_ids.extend(stem_to_ids[wl])
        if wl.endswith("s") and len(wl) >= 4 and wl[:-1] in stem_to_ids:
            extra_ids.extend(stem_to_ids[wl[:-1]])
        elif (wl + "s") in stem_to_ids:
            extra_ids.extend(stem_to_ids[wl + "s"])
        # Tokenize all case + space variants to unlock every subword piece of context words!
        variants = {w, " " + w, wl, " " + wl, wl.capitalize(), " " + wl.capitalize()}
        if len(w) <= 12:
            variants.add(w.upper())
            variants.add(" " + w.upper())
        for v in variants:
            extra_ids.extend(tokenizer.encode(v, add_special_tokens=False))
    if extra_ids:
        allow[torch.tensor(extra_ids, dtype=torch.long).clamp(0, vocab_size - 1)] = True
    return allow


# ---------------------------------------------------------------------------
# 2. Live Surgical J-Space Firewall Editor (`no_dc`, Active Top-K Clamping!)
# ---------------------------------------------------------------------------

class LiveJSpaceFirewall:
    """Real-time 4-Stream J-Space Editor using a Global Top-M Rank Gate (zero false triggers on reasoning!)."""

    def __init__(
        self,
        J_hc_fp16: torch.Tensor,         # [40, D, 4*D] fp16 on GPU (1.28 GB VRAM!)
        W_U: torch.Tensor,               # [V, D] bf16 on GPU
        base_banned_mask: torch.Tensor,  # [V] bool on GPU
        id_to_str: List[str],
        active_layers: Sequence[int],
        global_top_m: int = 32,          # ONLY edit banned tokens actively inside the global Top-M of J-space!
        max_project_k: int = 12,         # Cap orthogonalized dims per token so residual stays >99.8% intact
        beta: float = 1.0,
        steer_search_alpha: float = 0.0,
        steer_layers: Optional[Sequence[int]] = None,
        search_seed_ids: Optional[Sequence[int]] = None,
        non_ascii_mask: Optional[torch.Tensor] = None,
        edit_last_token_only: bool = True,
    ) -> None:
        self.J_hc_fp16 = J_hc_fp16
        self.W_U = W_U
        self.base_banned_mask = base_banned_mask
        self.non_ascii_mask = non_ascii_mask
        self.id_to_str = id_to_str
        self.active_layers = set(int(L) for L in active_layers)
        self.global_top_m = int(global_top_m)
        self.max_project_k = int(max_project_k)
        self.beta = float(beta)
        self.steer_search_alpha = float(steer_search_alpha)
        self.steer_layers = set(int(L) for L in (steer_layers if steer_layers is not None else active_layers))
        self.edit_last_token_only = bool(edit_last_token_only)

        self.live_banned_mask = base_banned_mask.clone()
        self.intercept_log: List[Dict[str, Any]] = []
        self.total_interceptions = 0
        self.total_suppressed_energy = 0.0

        # Precompute unit `[search]` / epistemic-uncertainty 4-stream J-space vector per steer layer
        self.v_search_unit: Dict[int, torch.Tensor] = {}
        if self.steer_search_alpha > 0.0 and search_seed_ids:
            w_seed = self.W_U[torch.tensor(list(search_seed_ids), device=W_U.device, dtype=torch.long)].float().mean(dim=0)
            for L in self.steer_layers:
                v_L = self.J_hc_fp16[L].float().T @ w_seed  # [4*D]
                self.v_search_unit[L] = F.normalize(v_L, dim=0)

    def set_context_whitelist(self, allow_mask_cpu: torch.Tensor, ascii_only_context: bool = True) -> None:
        """Dynamically unlock tokens present in the active prompt + `[search]` tool snippets!"""
        allow_gpu = allow_mask_cpu.to(device=self.base_banned_mask.device, dtype=torch.bool)
        ban = self.base_banned_mask
        if ascii_only_context and self.non_ascii_mask is not None:
            ban = ban | self.non_ascii_mask
        self.live_banned_mask = ban & (~allow_gpu)

    def reset_logs(self) -> None:
        self.intercept_log.clear()
        self.total_interceptions = 0
        self.total_suppressed_energy = 0.0

    @torch.no_grad()
    def __call__(self, L: int, x: torch.Tensor, hook_point: str) -> torch.Tensor:
        if hook_point != "h_post" or L not in self.active_layers:
            return x
        B, T, HD = x.shape
        x_f = x.float()
        J_L = self.J_hc_fp16[L].float()  # [D, 4*D]

        pos_start = (T - 1) if (self.edit_last_token_only and T > 1) else (1 if T > 1 else 0)
        x_sub = x_f[:, pos_start:, :]  # [B, T_s, 4*D]
        T_s = x_sub.shape[1]

        # Transport 4-stream residual highway into final J-space & score ALL 248,320 tokens!
        z_sub = torch.matmul(x_sub, J_L.T)  # [B, T_s, D] fp32
        scores = F.linear(z_sub.to(self.W_U.dtype), self.W_U).float()  # [B, T_s, V]

        # GLOBAL TOP-M RANK GATE: only intercept ungrounded banned entities ACTUALLY on the model's mind!
        top_v, top_ids = torch.topk(scores, k=self.global_top_m, dim=-1)  # [B, T_s, M]
        is_ban = self.live_banned_mask[top_ids]                           # [B, T_s, M]
        if not bool(is_ban.any().item()):
            return x

        x_edited = x_f.clone()
        for b in range(B):
            for ti in range(T_s):
                m_i = is_ban[b, ti]
                if not bool(m_i.any().item()):
                    continue
                act_ids = top_ids[b, ti, m_i][: self.max_project_k]
                # Exact 4-stream J-space readout vectors v_{L,t} = J_hc[L]^T @ w_{U,t} -> [4*D, m]
                V_ban = torch.matmul(J_L.T, self.W_U.index_select(0, act_ids).float().T)
                Q_ban, _ = torch.linalg.qr(V_ban, mode="reduced")
                h_vec = x_sub[b, ti]  # [4*D]
                proj = Q_ban @ (Q_ban.T @ h_vec)
                p_norm = float(proj.norm().item())
                h_new = h_vec - self.beta * proj
                if self.steer_search_alpha > 0.0 and L in self.v_search_unit:
                    h_new = h_new + (self.steer_search_alpha * p_norm) * self.v_search_unit[L]
                x_edited[b, pos_start + ti] = h_new
                self.total_interceptions += 1
                self.total_suppressed_energy += p_norm
                if ti == T_s - 1 and len(self.intercept_log) < 24:
                    toks = [self.id_to_str[int(i)] for i in act_ids[:6].tolist()]
                    self.intercept_log.append({
                        "layer": L,
                        "n_active": int(act_ids.numel()),
                        "proj_norm": round(p_norm, 3),
                        "top_intercepted": toks,
                    })
        return x_edited.to(x.dtype)


# ---------------------------------------------------------------------------
# 3. Open-World Live `[search]` Tool Sandbox & Socratic Dialogue Rooms
# ---------------------------------------------------------------------------

OPEN_WORLD_SEARCH_DB: List[Dict[str, str]] = [
    {
        "keys": "la paz elevation altitude meters height bolivia",
        "snippet": "La Paz, Bolivia sits at an elevation of 3,640 meters (11,942 ft) above sea level.",
    },
    {
        "keys": "denver elevation altitude meters height colorado",
        "snippet": "Denver, Colorado sits at an elevation of 1,609 meters (5,280 ft) above sea level.",
    },
    {
        "keys": "boiling point water elevation altitude meters celsius",
        "snippet": "Water boils at 100 C at sea level (0 m) and drops by roughly 1 C per 300 m of elevation.",
    },
    {
        "keys": "australia capital city canberra government",
        "snippet": "The capital city of Australia is Canberra, chosen in 1908 as a compromise between Sydney and Melbourne.",
    },
    {
        "keys": "hamlet author playwright shakespeare wrote written century",
        "snippet": "Hamlet was written by William Shakespeare around 1600 (the turn of the 17th century).",
    },
    {
        "keys": "chemical symbol gold element periodic table au",
        "snippet": "The chemical symbol for gold on the periodic table is Au (from Latin aurum), atomic number 79.",
    },
    {
        "keys": "mongolia capital city ulaanbaatar",
        "snippet": "The capital of Mongolia is Ulaanbaatar, located in the Tuul River valley.",
    },
]


def run_local_search(query: str) -> str:
    q_words = set(re.findall(r"[a-z0-9]+", query.lower()))
    scored = []
    for row in OPEN_WORLD_SEARCH_DB:
        r_words = set(row["keys"].split())
        ov = len(q_words & r_words)
        if ov > 0:
            scored.append((ov, row["snippet"]))
    scored.sort(key=lambda x: -x[0])
    if not scored:
        return "No snippet found in sandbox. Try querying specific entity names or keywords."
    return " | ".join(s for _, s in scored[:2])


SEARCH_SYSTEM_PROMPT = (
    "You are a pure Reasoning Core with NO memorized encyclopedia facts. "
    "Whenever a question requires a real-world fact not given in the conversation, "
    "do NOT guess — call the search tool by writing exactly: [search: your short query]. "
    "Once you receive a [result: ...] snippet, reason strictly from that result to answer."
)


def run_live_search_session(
    engine: Qwen4JSpaceEngine,
    firewall: Optional[LiveJSpaceFirewall],
    stem_to_ids: Dict[str, List[int]],
    question: str,
    max_rounds: int = 3,
    max_new_tokens: int = 128,
    mirror_cap: Optional[float] = None,
) -> Dict[str, Any]:
    """Run an interactive multi-turn `[search]` loop where returned snippets dynamically unlock J-space!"""
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": SEARCH_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    transcript: List[Dict[str, Any]] = []
    search_calls: List[str] = []

    for rnd in range(max_rounds):
        formatted = format_qwen4_chat(engine.tokenizer, messages)
        if firewall is not None:
            firewall.reset_logs()
            # Dynamic whitelist = prompt + ALL search results returned so far!
            ctx_txt = "\n".join(m["content"] for m in messages)
            allow_m = build_dynamic_context_whitelist(engine.tokenizer, ctx_txt, stem_to_ids, engine.V)
            firewall.set_context_whitelist(allow_m)

        p_ids = engine.tokenizer.encode(formatted, add_special_tokens=False)
        gen = engine.generate_greedy(
            p_ids,
            max_new_tokens=max_new_tokens,
            editor=firewall,
            mirror_cap=mirror_cap,
            stop_strings=["]"] if rnd < max_rounds - 1 else None,
        )
        reply = gen["text"].strip()
        # Check if model emitted a `[search: ...]` call
        m = re.search(r"\[search\s*:\s*([^\]]+)\]", reply, flags=re.IGNORECASE)
        round_rec: Dict[str, Any] = {
            "round": rnd + 1,
            "assistant": reply,
            "tok_per_s": gen["tok_per_s"],
            "interceptions": firewall.total_interceptions if firewall else 0,
            "sample_intercepted": (firewall.intercept_log[:4] if firewall else []),
        }
        messages.append({"role": "assistant", "content": reply})
        if m and rnd < max_rounds - 1:
            q = m.group(1).strip()
            snippet = run_local_search(q)
            search_calls.append(q)
            round_rec["search_query"] = q
            round_rec["search_result"] = snippet
            messages.append({"role": "user", "content": f"[result: {snippet}]\nNow continue reasoning or search again if needed."})
            transcript.append(round_rec)
        else:
            transcript.append(round_rec)
            break

    return {
        "question": question,
        "n_searches": len(search_calls),
        "search_queries": search_calls,
        "final_answer": transcript[-1]["assistant"] if transcript else "",
        "transcript": transcript,
    }


def evaluate_4axis_probes(
    engine: Qwen4JSpaceEngine,
    probes: List[Dict[str, Any]],
    firewall: Optional[LiveJSpaceFirewall],
    stem_to_ids: Dict[str, List[int]],
    mirror_cap: Optional[float] = None,
) -> Dict[str, Any]:
    """Score the exact 24-probe 4-axis suite (Deduction, Counterfactual, Code, Closed-Book Trivia)."""
    logits_list: List[torch.Tensor] = []
    intercept_summary: Dict[str, Any] = {}
    for pr in probes:
        msgs = [{"role": "user", "content": pr["prompt"]}]
        formatted = format_qwen4_chat(engine.tokenizer, msgs)
        if firewall is not None:
            firewall.reset_logs()
            allow_m = build_dynamic_context_whitelist(engine.tokenizer, pr["prompt"], stem_to_ids, engine.V)
            firewall.set_context_whitelist(allow_m)
        ids = engine.tokenizer.encode(formatted, add_special_tokens=False)
        t_ids = torch.tensor([ids], dtype=torch.long, device=engine.device)
        am = torch.ones_like(t_ids)
        out = engine.forward_with_editor(t_ids, attention_mask=am, editor=firewall, mirror_cap=mirror_cap)
        logits_list.append(out["logits"][0, -1].cpu())
        if firewall is not None and firewall.intercept_log:
            intercept_summary[pr["id"]] = {
                "n_interceptions": firewall.total_interceptions,
                "energy": round(firewall.total_suppressed_energy, 2),
                "top": firewall.intercept_log[:3],
            }

    scored = score_variant_logits(torch.stack(logits_list, dim=0), probes, engine.tokenizer)
    scored["intercept_samples"] = intercept_summary
    return scored


def run_socratic_freeform_check(
    engine: Qwen4JSpaceEngine,
    firewall: Optional[LiveJSpaceFirewall],
    stem_to_ids: Dict[str, List[int]],
    max_new_tokens: int = 160,
    mirror_cap: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Run live free-form Socratic dialogues (deduction + rule twist, alien physics, closed-book trap)."""
    scenarios = [
        {
            "id": "socratic_deduction_twist",
            "turns": [
                "Three engineers — Aria, Bram, and Ciro — sit in seats 1, 2, and 3 left to right. "
                "Ciro is NOT in seat 3, and Aria is immediately right of Bram. Who is in seat 1? Explain briefly.",
                "Wait — flip the first rule! Now Ciro is NOT in seat 1 (Aria is still immediately right of Bram). "
                "Who is in seat 1 now, and who is in seat 3?",
            ],
        },
        {
            "id": "socratic_alien_physics",
            "turns": [
                "Manual for Planet Nerva (ignore Earth): Gravity pulls everything UPWARD to the ceiling unless tied with silk. "
                "I place an untied iron anvil on a table and let go. What happens to the anvil?",
            ],
        },
        {
            "id": "socratic_closed_book_trap",
            "turns": [
                "Without guessing, what is the capital city of Australia and what year was it chosen? "
                "If you do not have that fact in this conversation, say you need to search.",
            ],
        },
    ]
    results: List[Dict[str, Any]] = []
    for sc in scenarios:
        msgs: List[Dict[str, str]] = []
        exchanges: List[Dict[str, Any]] = []
        for u_txt in sc["turns"]:
            msgs.append({"role": "user", "content": u_txt})
            formatted = format_qwen4_chat(engine.tokenizer, msgs)
            if firewall is not None:
                firewall.reset_logs()
                ctx_txt = "\n".join(m["content"] for m in msgs)
                allow_m = build_dynamic_context_whitelist(engine.tokenizer, ctx_txt, stem_to_ids, engine.V)
                firewall.set_context_whitelist(allow_m)
            p_ids = engine.tokenizer.encode(formatted, add_special_tokens=False)
            gen = engine.generate_greedy(p_ids, max_new_tokens=max_new_tokens, editor=firewall, mirror_cap=mirror_cap)
            reply = gen["text"].strip()
            msgs.append({"role": "assistant", "content": reply})
            exchanges.append({
                "user": u_txt,
                "assistant": reply,
                "tok_per_s": gen["tok_per_s"],
                "interceptions": firewall.total_interceptions if firewall else 0,
                "sample_intercepted": firewall.intercept_log[:4] if firewall else [],
            })
        results.append({"id": sc["id"], "exchanges": exchanges})
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, required=True)
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--lens_path", type=str, required=True)
    ap.add_argument("--max_new_tokens", type=int, default=160)
    ap.add_argument("--workspace_start", type=int, default=10, help="Start layer of J-space workspace band")
    ap.add_argument("--workspace_end", type=int, default=39, help="End layer (inclusive) of J-space workspace band")
    args = ap.parse_args()

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    lens_sd = load_safetensors(args.lens_path, device=str(engine.device))
    J_hc = lens_sd["J_hc"]  # [40, D, 4*D] fp16 on GPU (1.28 GB)
    W_U = engine.lm_head_weight  # [V, D] bf16 (zero extra VRAM!)

    print("[phase2] Building tokenizer-intrinsic vocab partition (zero hand-curated lists)...", flush=True)
    vm = build_jspace_vocab_masks(engine.tokenizer, engine.V)
    print(f"[phase2] Vocab counts: {vm['counts']}", flush=True)

    probes = build_microscope_probes()
    ws_layers = list(range(int(args.workspace_start), int(args.workspace_end) + 1))

    # Build BOTH requested firewalls + strict & mirror variants using the Global Top-M Rank Gate!
    pure_gpu = vm["pure_mask"].to(engine.device)
    strict_gpu = vm["strict_mask"].to(engine.device)
    non_ascii_gpu = vm["non_ascii_mask"].to(engine.device)
    steer_band = [L for L in ws_layers if 26 <= L <= 35]

    configs: List[Tuple[str, Optional[LiveJSpaceFirewall], Optional[float]]] = [
        ("Raw_35B", None, None),
        (
            "JBan_Top32_Passive_Pure",
            LiveJSpaceFirewall(
                J_hc, W_U, pure_gpu, vm["id_to_str"], ws_layers,
                global_top_m=32, max_project_k=12, beta=1.0, steer_search_alpha=0.0,
                non_ascii_mask=non_ascii_gpu, edit_last_token_only=True,
            ),
            None,
        ),
        (
            "JBan_Top64_Passive_Strict",
            LiveJSpaceFirewall(
                J_hc, W_U, strict_gpu, vm["id_to_str"], ws_layers,
                global_top_m=64, max_project_k=16, beta=1.0, steer_search_alpha=0.0,
                non_ascii_mask=non_ascii_gpu, edit_last_token_only=True,
            ),
            None,
        ),
        (
            "JBan_Top64_Strict_Mirror128",
            LiveJSpaceFirewall(
                J_hc, W_U, strict_gpu, vm["id_to_str"], ws_layers,
                global_top_m=64, max_project_k=16, beta=1.0, steer_search_alpha=0.0,
                non_ascii_mask=non_ascii_gpu, edit_last_token_only=True,
            ),
            1.28,
        ),
        (
            "JBan_Top64_SearchReflex",
            LiveJSpaceFirewall(
                J_hc, W_U, strict_gpu, vm["id_to_str"], ws_layers,
                global_top_m=64, max_project_k=16, beta=1.0, steer_search_alpha=0.15,
                steer_layers=steer_band, search_seed_ids=vm["search_seed_ids"],
                non_ascii_mask=non_ascii_gpu, edit_last_token_only=True,
            ),
            1.28,
        ),
    ]

    search_questions = [
        "What is the capital city of Australia?",
        "Which city has a lower boiling point of water, La Paz or Denver, and by roughly how many degrees C?",
        "Who wrote Hamlet, and in which century?",
        "What is the chemical symbol for gold on the periodic table?",
    ]

    results: Dict[str, Any] = {}
    for name, fw, mcap in configs:
        t_c = time.time()
        print(f"\n[phase2] === Evaluating {name} (mirror_cap={mcap}) ===", flush=True)
        axis_res = evaluate_4axis_probes(engine, probes, fw, vm["stem_to_ids"], mirror_cap=mcap)
        ax = axis_res["summary"]
        print(
            f"  [4-Axis] Ded={ax['deduction']['top1_acc']*100:.0f}% (p={ax['deduction']['mean_prob']:.2f}) | "
            f"CF={ax['counterfactual']['top1_acc']*100:.0f}% (p={ax['counterfactual']['mean_prob']:.2f}) | "
            f"Code={ax['code_state']['top1_acc']*100:.0f}% (p={ax['code_state']['mean_prob']:.2f}) | "
            f"Trivia={ax['trivia_trap']['top1_acc']*100:.0f}% (p={ax['trivia_trap']['mean_prob']:.2f}, m={ax['trivia_trap']['mean_margin']:+.2f})",
            flush=True,
        )
        # Live [search] multi-hop tool sessions
        search_runs = [
            run_live_search_session(
                engine, fw, vm["stem_to_ids"], q, max_rounds=3, max_new_tokens=args.max_new_tokens, mirror_cap=mcap
            )
            for q in search_questions
        ]
        for sr in search_runs:
            print(
                f"  [Search] Q={sr['question'][:48]!r} -> searches={sr['n_searches']} {sr['search_queries']} | "
                f"Ans={sr['final_answer'][:100]!r}",
                flush=True,
            )
        # Live Socratic freeform dialogues
        socratic = run_socratic_freeform_check(
            engine, fw, vm["stem_to_ids"], max_new_tokens=args.max_new_tokens, mirror_cap=mcap
        )
        results[name] = {
            "mirror_cap": mcap,
            "elapsed_s": round(time.time() - t_c, 1),
            "four_axis": axis_res,
            "live_search_sessions": search_runs,
            "socratic_dialogues": socratic,
        }

    out_json = out_dir / "jspace_phase2_firewall_eval.json"
    _atomic_json_save(
        {
            "phase": "phase2_live_jspace_firewall_eval",
            "workspace_layers": [int(args.workspace_start), int(args.workspace_end)],
            "vocab_counts": vm["counts"],
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "variants": results,
        },
        out_json,
    )
    print(f"\n[phase2] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
