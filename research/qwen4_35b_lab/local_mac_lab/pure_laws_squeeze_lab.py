#!/usr/bin/env python3
"""Non-Starved 40-Layer Pure-Law Squeeze & Attention-Head Role Atlas (`pure_laws_squeeze_lab.py`).

100% ZERO training, ZERO SGD, ZERO eval/interview leakage, exact `TF32=False` determinism.
Fixes the 100x sample starvation of the old 94-prompt Squeeze by streaming ALL 40 layers
(`5,242,880` MoE neurons) of `teacher_quarry_nf4/` on Apple M5 (`< 4 GB` RAM) across THREE
high-coverage, ideologically pure physical contrasts:

  1. Literal Vocab-Split `T=1` Pass (`8,192` isolated single words, Context = OFF):
       - `4,096` unambiguous `pure_entity` nouns (proper single-initial-capital nouns with no
         lowercase twin in the tokenizer — zero CamelCase code identifiers, zero handlists!)
       - `2,048` `dual_use` words (appear in both lowercase & Title-case: `iron`/`Iron`, `state`/`State`...)
       - `2,048` `struct_logic_op` + `core_verbs` tokens (`if`, `not`, `all`, `swap`, `return`, `=`, `<`...)
       Measures BOTH unconditioned AND Active-Conditional `E[a^2 | active]` + single-word peak `max |a|`
       so sparse encyclopedia needles never hide behind `1/V` dilution!

  2. Non-Starved Symbol-Relativity Twin Pass (`~6,000+` tokens `X_nat` vs. `~6,000+` tokens `X_relab`):
       - Diverse multi-domain natural corpus (stories + encyclopedic prose + multi-language algorithmic
         code + deductive/dual-use-variable reasoning, 100% firewall-disjoint from all evals & interviews!)
       - Exact bijective entity-relabeled twin `X_relab` via `build_symbol_relabel_map` (preserves every
         relational binding `A...A -> pi(A)...pi(A)` and structural skeleton while vaporizing 1-word AND
         multi-word encyclopedia lookups!).

  3. Exact Attention-Head Gate Drive & Causal Flip (`m_in` vs. `m_no_attn`):
       - Separates dual-use words by role directly via the Attention/DeltaNet heads: measures
         `attn_gate_frac` (fraction of `g · x` driven by `Delta_attn = m_in - m_no_attn`) and
         `attn_act_delta` (how strongly Attention Heads causally change each neuron's SwiGLU output!).

Outputs:
  - `runs/pure_laws_atlas_40L.safetensors`: Compact `[40, 256, 512]` fp16 master atlas.
  - `runs/pure_laws_report.json`: Complete 40-layer Pure-Law breakdown + cross-check vs.
    `runs/vocab_circuit_xray_40L.safetensors` (zero-prompt weight geometry!).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
CANVAS_DIR = LAB_DIR / "geometry_canvas"
for _p in (str(THIS_DIR), str(CANVAS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import fit_ple_stream_absorber  # noqa: E402
from mac_core_runtime import KIT_DEFAULT_DIR, load_standalone_backbone  # noqa: E402
from pack_teacher_quarry_nf4 import load_quarry_layer_experts, set_exact_det  # noqa: E402
from squeeze_battery_v1 import FORBIDDEN_EVAL_TOKENS  # noqa: E402
from symbol_relativity_physics import apply_symbol_relabel, build_symbol_relabel_map  # noqa: E402
from vocab_circuit_xray import CORE_ACTION_VERBS, STRUCT_LOGIC_WORDS  # noqa: E402

QUARRY_DEFAULT_DIR = THIS_DIR / "teacher_quarry_nf4"
RUNS_DEFAULT_DIR = THIS_DIR / "runs"

EXTRA_INTERVIEW_FORBIDDEN = (
    "aria",
    "bram",
    "ciro",
    "nerva",
    "la paz",
    "denver",
    "silk ribbon",
    "items[:-1]",
)


# ---------------------------------------------------------------------------
# 1. Clean Strict Vocab Partition (Excluding CamelCase Code from Pure Entities!)
# ---------------------------------------------------------------------------

def build_strict_t1_vocab_sets(
    tokenizer: Any,
    vocab_size: int,
    n_entity: int = 4096,
    n_dual: int = 2048,
    n_struct: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Return `(ids_t1 [N_t1], cls_t1 [N_t1] in {0:ent, 1:dual, 2:struct})` with zero CamelCase leakage."""
    V = int(vocab_size)
    special_ids = set(int(x) for x in getattr(tokenizer, "all_special_ids", []) if 0 <= int(x) < V)
    id_to_str: List[str] = [""] * V
    for tid in range(V):
        if tid in special_ids:
            continue
        try:
            id_to_str[tid] = tokenizer.decode([tid], skip_special_tokens=False)
        except Exception:
            id_to_str[tid] = ""

    lower_words = set()
    title_words = set()
    for tid in range(V):
        s = id_to_str[tid]
        if not s or "\ufffd" in s:
            continue
        core = s[1:] if s.startswith(" ") else s
        if not core or " " in core:
            continue
        if all(ord(c) < 128 and c.isalpha() for c in core) and len(core) >= 3:
            if core.islower():
                lower_words.add(core)
            elif core[0].isupper() and core[1:].islower():
                title_words.add(core.lower())

    dual_stems = lower_words & title_words
    ent_pool: List[int] = []
    dual_pool: List[int] = []
    struct_pool: List[int] = []

    for tid in range(V):
        if tid in special_ids:
            continue
        s = id_to_str[tid]
        if not s or "\ufffd" in s:
            continue
        if any(c in "\r\n\t" or ord(c) < 32 for c in s):
            struct_pool.append(tid)
            continue
        core = s[1:] if s.startswith(" ") else s
        if not core or " " in core:
            continue
        if all(ord(c) < 128 and (not c.isalnum()) for c in core):
            struct_pool.append(tid)
            continue
        if all(ord(c) < 128 and c.isalpha() for c in core):
            low = core.lower()
            if low in STRUCT_LOGIC_WORDS or low in CORE_ACTION_VERBS:
                struct_pool.append(tid)
            elif low in dual_stems and len(core) >= 3:
                dual_pool.append(tid)
            elif core[0].isupper() and core[1:].islower() and len(core) >= 4 and (low not in lower_words):
                # STRICT pure single-initial-capital proper noun (zero CamelCase like JSONException!)
                ent_pool.append(tid)

    def _pick(pool: List[int], k: int) -> List[int]:
        if len(pool) <= k:
            return list(pool)
        idx = torch.linspace(0, len(pool) - 1, steps=k).long().tolist()
        return [pool[i] for i in idx]

    sel_ent = _pick(ent_pool, n_entity)
    sel_dual = _pick(dual_pool, n_dual)
    sel_str = _pick(struct_pool, n_struct)

    ids = torch.tensor(sel_ent + sel_dual + sel_str, dtype=torch.long)
    cls = torch.tensor([0] * len(sel_ent) + [1] * len(sel_dual) + [2] * len(sel_str), dtype=torch.long)
    meta = {
        "pool_sizes": {"pure_entity": len(ent_pool), "dual_use": len(dual_pool), "struct_verb": len(struct_pool)},
        "selected": {"pure_entity": len(sel_ent), "dual_use": len(sel_dual), "struct_verb": len(sel_str)},
        "previews": {
            "pure_entity": [repr(id_to_str[i]) for i in sel_ent[:: max(1, len(sel_ent) // 14)][:14]],
            "dual_use": [repr(id_to_str[i]) for i in sel_dual[:: max(1, len(sel_dual) // 14)][:14]],
            "struct_verb": [repr(id_to_str[i]) for i in sel_str[:: max(1, len(sel_str) // 14)][:14]],
        },
    }
    return ids, cls, meta


# ---------------------------------------------------------------------------
# 2. Rich Firewall-Clean Multi-Domain Corpus (~6,000+ tokens, Zero Leakage!)
# ---------------------------------------------------------------------------

def build_firewall_clean_corpus() -> List[str]:
    """Generate ~96 rich diverse documents (encyclopedia prose + stories + code + dual-use logic).

    100% local, zero network needed, verified strictly disjoint from all diagnostic & interview prompts!
    """
    docs: List[str] = []

    # Domain A (28 docs): Rich Encyclopedic World Prose (exposes 1-word AND multi-word real-world trivia!)
    wiki_facts = [
        ("The Danube river", "Central and Southeastern Europe", "Austria, Hungary, Serbia, and Romania", "Vienna and Budapest", "the Black Sea delta", "2,850 kilometers"),
        ("Carl Linnaeus", "eighteenth-century Uppsala in Sweden", "binomial Latin taxonomy", "Systema Naturae in 1735", "flowering plants and vertebrates", "modern phylogenetics"),
        ("Antonio Vivaldi", "Baroque Venice along the Adriatic", "The Four Seasons violin concertos", "the Ospedale della Pietà", "counterpoint and string ensembles", "Johann Sebastian Bach in Leipzig"),
        ("Plate tectonics", "the oceanic mid-Atlantic ridge", "subduction zones along the Pacific Rim", "the Andes and the Himalayas", "Alfred Wegener's continental drift", "seismic and volcanic belts"),
        ("Johannes Gutenberg", "fifteenth-century Mainz along the Rhine", "movable lead-tin-antimony metal type", "the 42-line Bible printed around 1455", "vernacular literacy across Europe", "Renaissance university libraries"),
        ("Marie Curie", "Warsaw and the Sorbonne in Paris", "radioactivity in pitchblende ore", "polonium and radium isolated in 1898", "the Nobel Prizes in Physics and Chemistry", "X-ray radiology during the First World War"),
        ("The Amazon basin", "northern South America across Brazil and Peru", "tropical rainforest biodiversity", "the Rio Negro and Madeira tributaries", "discharging into the Atlantic Ocean", "seasonal floodplain hydrology"),
        ("Ada Lovelace", "nineteenth-century London", "Charles Babbage's Analytical Engine", "Bernoulli numbers in 1843", "symbolic manipulation beyond pure arithmetic", "early computational theory"),
        ("The Silk Road", "Chang'an through Samarkand to Constantinople", "caravan routes across the Taklamakan Desert", "silk, porcelain, spices, and papermaking", "the Han and Tang dynasties", "Mediterranean maritime merchants"),
        ("Galileo Galilei", "Pisa and Padua in northern Italy", "refracting telescope observations in 1610", "the four largest moons of Jupiter", "heliocentric astronomy and falling bodies", "Sidereus Nuncius"),
        ("Photosynthesis", "chloroplasts inside plant leaf cells", "chlorophyll absorbing red and blue photons", "converting carbon dioxide and water into glucose", "the Calvin cycle in the stroma", "releasing molecular oxygen into Earth's atmosphere"),
        ("The Meiji Restoration", "nineteenth-century Kyoto and Tokyo in Japan", "rapid industrialization after 1868", "railways, telegraphs, and modern universities", "abolishing the Tokugawa shogunate", "constitutional governance"),
        ("Dmitri Mendeleev", "Saint Petersburg in Russia", "arranging chemical elements by atomic weight in 1869", "predicting gallium, scandium, and germanium", "periodic valence columns", "modern atomic number ordering"),
        ("The Nile valley", "northeastern Africa through Sudan and Egypt", "annual monsoon floods from the Ethiopian Highlands", "Alexandria, Memphis, and Thebes", "papyrus agriculture and irrigation canals", "the Mediterranean delta"),
    ]
    for i, (subj, place, feat, detail, link, endp) in enumerate(wiki_facts):
        docs.append(
            f"{subj} is widely documented in reference histories of {place}. Scholars emphasize {feat}, "
            f"particularly in connection with {detail}. Over subsequent decades, regional surveys tied these "
            f"developments to {link}, ultimately shaping {endp}. Standard encyclopedias note that the geographic "
            f"and historical record connects {subj} directly to {place} and {detail}."
        )
        docs.append(
            f"Question: Which region or milestone is most closely associated with {subj}? "
            f"Historical context points to {place}, where {detail} demonstrated the role of {feat}. "
            f"By comparing records from {link} alongside {endp}, researchers traced how {subj} influenced "
            f"adjacent traditions and scientific terminology across generations."
        )

    # Domain B (24 docs): Narrative Cause-and-Effect & Temporal Reasoning (Stories)
    names = ["Mina", "Theo", "Nora", "Owen", "Lila", "Caleb", "Sora", "Devon", "Tessa", "Jules", "Kira", "Milo"]
    places = ["a cedar workshop", "the corner bakery", "a stone greenhouse", "the upstairs attic", "the wooden boathouse", "the quiet library"]
    objs = ["a brass compass", "a stitched notebook", "three glass jars", "a cedar box", "a folded paper map", "a small lantern"]
    for i in range(24):
        a, b, c = names[i % len(names)], names[(i * 5 + 3) % len(names)], names[(i * 7 + 1) % len(names)]
        pl, ob = places[i % len(places)], objs[(i * 3 + 2) % len(objs)]
        docs.append(
            f"Early one morning, {a} walked into {pl} carrying {ob}. Before leaving yesterday, {b} had placed "
            f"a folded note beside the latch explaining that the top drawer was jammed, so the spare key had been "
            f"moved to the lower shelf. When {c} arrived ten minutes later, {a} checked the top drawer first and "
            f"confirmed it would not slide open. Therefore {a} and {c} looked on the lower shelf instead, found "
            f"the key behind the empty tin, unlocked the crate, and returned the note to {b} so nobody else would "
            f"waste time checking the jammed drawer."
        )

    # Domain C (24 docs): Multi-Language Algorithmic Code & State Tracing
    code_templates = [
        """def merge_spans(intervals):
    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    merged = []
    for lo, hi in ordered:
        if not merged or lo > merged[-1][1]:
            merged.append([lo, hi])
        elif hi > merged[-1][1]:
            merged[-1][1] = hi
    return merged, sum(b - a for a, b in merged)
""",
        """def partition_by_threshold(values, limit):
    below, above = [], []
    running_max = None
    for idx, val in enumerate(values):
        if running_max is None or val > running_max:
            running_max = val
        if val <= limit:
            below.append((idx, val))
        else:
            above.append((idx, val))
    return below, above, running_max
""",
        """function shortestDistance(graph, startNode, goalNode) {
  const queue = [[startNode, 0]];
  const seen = new Set([startNode]);
  while (queue.length > 0) {
    const [curr, steps] = queue.shift();
    if (curr === goalNode) return steps;
    for (const nxt of (graph.get(curr) || [])) {
      if (!seen.has(nxt)) {
        seen.add(nxt);
        queue.push([nxt, steps + 1]);
      }
    }
  }
  return -1;
}
""",
        """struct RingQueue {
    buf: Vec<i64>,
    head: usize,
    len: usize,
}
impl RingQueue {
    fn push(&mut self, item: i64) {
        let cap = self.buf.len();
        let slot = (self.head + self.len) % cap;
        self.buf[slot] = item;
        if self.len < cap { self.len += 1; } else { self.head = (self.head + 1) % cap; }
    }
}
""",
    ]
    renames = [
        ("intervals", "ordered", "merged", "values", "limit", "graph"),
        ("ranges", "sorted_rows", "packed", "weights", "cutoff", "network"),
        ("windows", "aligned", "joined", "scores", "ceiling", "lattice"),
        ("segments", "ranked", "folded", "samples", "bound", "mesh"),
        ("blocks", "grouped", "combined", "readings", "cap", "tree"),
        ("frames", "indexed", "reduced", "metrics", "floor", "grid"),
    ]
    for i in range(24):
        tpl = code_templates[i % len(code_templates)]
        rn = renames[i // len(code_templates)]
        for old, new in zip(renames[0], rn):
            tpl = tpl.replace(old, new)
        docs.append(tpl)

    # Domain D (24 docs): Formal Deduction, Counterfactual Worlds & Dual-Use Variable Role Reasoning!
    dual_scenarios = [
        ("iron", "cork", "floats", "sinks", "water"),
        ("glass", "rubber", "bounces", "shatters", "concrete"),
        ("ice", "steam", "burns", "freezes", "skin"),
        ("lead", "wood", "drifts upward", "falls downward", "air"),
        ("spring", "anchor", "locks tight", "loosens", "tension"),
        ("mercury", "sand", "freezes solid", "evaporates", "room warmth"),
        ("order", "state", "precedes", "follows", "queue"),
        ("table", "key", "unlocks", "seals", "cabinet"),
    ]
    for i, (x, y, px, py, env) in enumerate(dual_scenarios):
        docs.append(
            f"Rule set {i + 1}: Under this specification, {x} always {px} in {env}, whereas {y} always {py} in {env}. "
            f"Suppose an operator places one sample of {x} and one sample of {y} into {env} simultaneously. "
            f"Step 1: Check the rule for {x}: since {x} {px}, it does not do the opposite. "
            f"Step 2: Check the rule for {y}: since {y} {py}, the two outcomes differ cleanly. "
            f"Therefore, if we want whichever item {px}, we must pick {x}, and if the rule swaps {x} with {y}, "
            f"the answer swaps from {x} to {y}."
        )
        docs.append(
            f"Constraint puzzle {i + 1}: Three labeled slots — Slot A, Slot B, and Slot C — hold {x}, {y}, and a token. "
            f"Rule 1: {x} is strictly to the left of {y}. Rule 2: The token is not in Slot B and not in Slot C. "
            f"Deduction: By Rule 2, the token must occupy Slot A. Only Slot B and Slot C remain for {x} and {y}. "
            f"By Rule 1, {x} must sit to the left of {y}, which forces {x} into Slot B and {y} into Slot C. "
            f"Final assignment: Slot A = token, Slot B = {x}, Slot C = {y}."
        )
        docs.append(
            f"State trace {i + 1}: Let state = 4 and order = 2. Repeat three times: if state is even, divide state by 2 "
            f"and add order; otherwise multiply state by 2 and subtract 1. "
            f"Iteration 1: state = 4 (even) -> 4/2 + 2 = 4. Wait: if order = 3 instead, Iteration 1 gives 4/2 + 3 = 5 (odd), "
            f"Iteration 2 gives 5*2 - 1 = 9 (odd), Iteration 3 gives 9*2 - 1 = 17. Always track the branch condition first."
        )

    # Strict Firewall Verification against ALL diagnostic & live interview prompts!
    for idx, txt in enumerate(docs):
        low = txt.lower()
        for bad in FORBIDDEN_EVAL_TOKENS + EXTRA_INTERVIEW_FORBIDDEN:
            assert bad not in low, f"FIREWALL VIOLATION in corpus doc {idx}: found {bad!r}"

    return docs


# ---------------------------------------------------------------------------
# 3. Exact Batched MoE + Attention-Head Gate Drive Recorder
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_moe_and_record_stats(
    m_flat: torch.Tensor,                      # [N_tok, D] fp32
    router_w: torch.Tensor,                    # [P, D] fp32
    gate_w: torch.Tensor,                      # [P, C, D] fp32
    up_w: torch.Tensor,                        # [P, C, D] fp32
    down_w: torch.Tensor,                      # [P, D, C] fp32
    m_no_attn_flat: Optional[torch.Tensor] = None,  # [N_tok, D] fp32 (for exact Attention-Head gate drive!)
    token_cls: Optional[torch.Tensor] = None,  # [N_tok] int64 class IDs (when tracking per-class T=1!)
    num_classes: int = 1,
    top_k: int = 8,
    compute_y_out: bool = True,
) -> Dict[str, torch.Tensor]:
    """Run exact Top-8 SwiGLU MoE and accumulate zero-dilution per-neuron stats `[num_classes, P, C]`."""
    N_tok, D = m_flat.shape
    P, C, _ = gate_w.shape
    dev = m_flat.device

    r_logits = F.linear(m_flat, router_w)
    top_v, top_i = torch.topk(r_logits, k=top_k, dim=-1)
    top_w = F.softmax(top_v, dim=-1)

    y_out = torch.zeros((N_tok, D), dtype=torch.float32, device=dev) if compute_y_out else None
    sq_sum = torch.zeros((num_classes, P, C), dtype=torch.float64, device="cpu")
    act_cnt = torch.zeros((num_classes, P, C), dtype=torch.float64, device="cpu")
    max_abs = torch.zeros((num_classes, P, C), dtype=torch.float32, device="cpu")

    has_attn_decomp = m_no_attn_flat is not None
    g_attn_sq = torch.zeros((P, C), dtype=torch.float64, device="cpu") if has_attn_decomp else None
    g_base_sq = torch.zeros((P, C), dtype=torch.float64, device="cpu") if has_attn_decomp else None
    act_delta_sq = torch.zeros((P, C), dtype=torch.float64, device="cpu") if has_attn_decomp else None
    act_full_sq = torch.zeros((P, C), dtype=torch.float64, device="cpu") if has_attn_decomp else None

    delta_attn_flat = (m_flat - m_no_attn_flat) if has_attn_decomp else None

    # Sort routing assignments by expert for dense AMX GEMMs!
    flat_e = top_i.reshape(-1)
    flat_w = top_w.reshape(-1)
    flat_tok = torch.arange(N_tok, device=dev).unsqueeze(1).expand(-1, top_k).reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    e_sorted = flat_e[order]
    tok_sorted = flat_tok[order]
    w_sorted = flat_w[order]
    counts = torch.bincount(e_sorted, minlength=P).tolist()
    cls_cpu = token_cls.cpu() if token_cls is not None else None

    offset = 0
    for e in range(P):
        cnt = counts[e]
        if cnt == 0:
            continue
        idx = tok_sorted[offset : offset + cnt]
        we = w_sorted[offset : offset + cnt]
        offset += cnt

        xe = m_flat[idx]                                                  # [cnt, D]
        ge = F.linear(xe, gate_w[e])                                      # [cnt, C]
        ue = F.linear(xe, up_w[e])                                        # [cnt, C]
        act = F.silu(ge) * ue                                             # [cnt, C]
        if y_out is not None:
            ye = F.linear(act, down_w[e])
            y_out.index_add_(0, idx, ye * we.unsqueeze(-1))

        # Weighted squared activation (exact contribution energy!) + active firing count
        w_act = act * we.unsqueeze(-1)                                    # [cnt, C]
        w_sq = w_act.pow(2).cpu().double()
        w_abs = w_act.abs().cpu()
        is_act = (w_abs > 1e-5).double()

        if cls_cpu is None or num_classes == 1:
            sq_sum[0, e].add_(w_sq.sum(dim=0))
            act_cnt[0, e].add_(is_act.sum(dim=0))
            max_abs[0, e] = torch.maximum(max_abs[0, e], w_abs.amax(dim=0))
        else:
            c_idx = cls_cpu[idx.cpu()]
            for c_id in range(num_classes):
                m_c = c_idx == c_id
                if bool(m_c.any().item()):
                    sq_sum[c_id, e].add_(w_sq[m_c].sum(dim=0))
                    act_cnt[c_id, e].add_(is_act[m_c].sum(dim=0))
                    max_abs[c_id, e] = torch.maximum(max_abs[c_id, e], w_abs[m_c].amax(dim=0))

        # Exact Attention-Head Gate Drive & Causal Activation Flip (`m_in` vs `m_no_attn`)!
        if has_attn_decomp and m_no_attn_flat is not None and delta_attn_flat is not None:
            xb = m_no_attn_flat[idx]
            da = delta_attn_flat[idx]
            gb = F.linear(xb, gate_w[e])
            ga = F.linear(da, gate_w[e])
            ub = F.linear(xb, up_w[e])
            act_b = F.silu(gb) * ub
            w_col = we.unsqueeze(-1)
            assert g_attn_sq is not None and g_base_sq is not None and act_delta_sq is not None and act_full_sq is not None
            g_attn_sq[e].add_((ga.pow(2) * w_col).sum(dim=0).cpu().double())
            g_base_sq[e].add_((gb.pow(2) * w_col).sum(dim=0).cpu().double())
            act_delta_sq[e].add_(((act - act_b) * w_col).pow(2).sum(dim=0).cpu().double())
            act_full_sq[e].add_(w_sq.sum(dim=0))

    res: Dict[str, torch.Tensor] = {
        "sq_sum": sq_sum,
        "act_cnt": act_cnt,
        "max_abs": max_abs,
    }
    if y_out is not None:
        res["y_out"] = y_out
    if has_attn_decomp and g_attn_sq is not None and g_base_sq is not None and act_delta_sq is not None and act_full_sq is not None:
        res["g_attn_sq"] = g_attn_sq
        res["g_base_sq"] = g_base_sq
        res["act_delta_sq"] = act_delta_sq
        res["act_full_sq"] = act_full_sq
    return res


def _auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return 0.5
    if pos.numel() > 8192:
        pos = pos[:: max(1, pos.numel() // 8192)][:8192]
    if neg.numel() > 8192:
        neg = neg[:: max(1, neg.numel() // 8192)][:8192]
    all_s = torch.cat([pos, neg], dim=0)
    all_y = torch.cat([torch.ones_like(pos), torch.zeros_like(neg)], dim=0)
    order = torch.argsort(all_s)
    ranks = torch.arange(1, all_s.numel() + 1, dtype=torch.float64)
    pos_r = ranks[all_y[order] == 1].sum().item()
    n_p, n_n = float(pos.numel()), float(neg.numel())
    return float((pos_r - 0.5 * n_p * (n_p + 1.0)) / max(n_p * n_n, 1.0))


def run_smoke_test() -> None:
    """Verify firewall cleanliness, Attention-Head gate drive decomposition, and 0.0 determinism."""
    set_exact_det()
    docs = build_firewall_clean_corpus()
    assert len(docs) >= 90

    torch.manual_seed(0)
    P, C, D = 16, 32, 48
    N = 128
    router_w = F.normalize(torch.randn(P, D), dim=-1)
    gate_w = torch.randn(P, C, D) * 0.2
    up_w = torch.randn(P, C, D) * 0.2
    down_w = torch.randn(P, D, C) * 0.2

    # Make neurons 0..15 read ONLY from Attention subspace (dims 0..23) and 16..31 read ONLY from Static base (dims 24..47)
    gate_w[:, :16, 24:] = 0.0
    gate_w[:, 16:, :24] = 0.0
    m_base = torch.zeros(N, D)
    m_base[:, 24:] = torch.randn(N, 24)
    delta_attn = torch.zeros(N, D)
    delta_attn[:, :24] = torch.randn(N, 24)
    m_in = m_base + delta_attn

    r1 = run_moe_and_record_stats(m_in, router_w, gate_w, up_w, down_w, m_no_attn_flat=m_base, top_k=4)
    r2 = run_moe_and_record_stats(m_in, router_w, gate_w, up_w, down_w, m_no_attn_flat=m_base, top_k=4)
    assert float((r1["y_out"] - r2["y_out"]).abs().max().item()) == 0.0
    assert float((r1["g_attn_sq"] - r2["g_attn_sq"]).abs().max().item()) == 0.0

    agf = r1["g_attn_sq"] / (r1["g_attn_sq"] + r1["g_base_sq"] + 1e-12)
    assert float(agf[:, :16].mean()) > 0.99 and float(agf[:, 16:].mean()) < 0.01
    print(
        f"[pure_laws_squeeze_lab SMOKE PASS — 0 SGD] docs={len(docs)} firewall=CLEAN det=0.0 | "
        f"AttnGateFrac: AttnDriven={agf[:, :16].mean():.4f} vs StaticDriven={agf[:, 16:].mean():.4f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--kit_dir", type=str, default=str(KIT_DEFAULT_DIR))
    ap.add_argument("--quarry_dir", type=str, default=str(QUARRY_DEFAULT_DIR))
    ap.add_argument("--out_dir", type=str, default=str(RUNS_DEFAULT_DIR))
    ap.add_argument("--max_len", type=int, default=80)
    ap.add_argument("--n_t1_ent", type=int, default=4096)
    ap.add_argument("--n_t1_dual", type=int, default=2048)
    ap.add_argument("--n_t1_struct", type=int, default=2048)
    ap.add_argument("--t1_chunk", type=int, default=2048)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det()
    t0 = time.time()
    kit_dir = Path(args.kit_dir)
    quarry_dir = Path(args.quarry_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load frozen backbone + Layer-1 PLE absorber
    model, tokenizer, _ = load_standalone_backbone(kit_dir, prefer_mps=not args.cpu, int4_vocab=False)
    snap_sd = load_safetensors(str(kit_dir / "snapshots_4k_bf16.safetensors"), device="cpu")
    ple_mod, ple_st = fit_ple_stream_absorber(snap_sd, model.embed_tokens.weight.cpu(), dtype=model.dtype)
    del snap_sd
    model.ple_absorber = ple_mod.to(model.device)
    print(f"[pure_laws] Loaded backbone ({model.device}, {model.dtype}) + PLE: {ple_st}", flush=True)

    # 2. Build strict T=1 vocab-split batch (Pure Entities vs Dual-Use vs Struct/Verbs)
    ids_t1_1d, cls_t1_1d, t1_meta = build_strict_t1_vocab_sets(
        tokenizer, model.V, n_entity=args.n_t1_ent, n_dual=args.n_t1_dual, n_struct=args.n_t1_struct
    )
    print(f"[pure_laws] Strict T=1 Vocab sets: {t1_meta['selected']} (pools={t1_meta['pool_sizes']})", flush=True)
    for k, prev in t1_meta["previews"].items():
        print(f"  T=1 {k:12s}: {', '.join(prev[:10])}", flush=True)

    # 3. Build rich firewall-clean corpus + exact Symbol-Relativity twin (X_nat vs X_relab)
    docs = build_firewall_clean_corpus()
    relabel_map, relab_stats = build_symbol_relabel_map(tokenizer, model.V, structural_cutoff=1200, strip_digits=False, seed=2026)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    seqs_nat = [tokenizer.encode(d, add_special_tokens=False)[: args.max_len] for d in docs]
    B = len(seqs_nat)
    T_max = max(len(s) for s in seqs_nat)
    ids_nat = torch.full((B, T_max), pad_id, dtype=torch.long)
    am_nat = torch.zeros((B, T_max), dtype=torch.long)
    for i, s in enumerate(seqs_nat):
        ids_nat[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        am_nat[i, : len(s)] = 1
    ids_relab = apply_symbol_relabel(ids_nat, relabel_map)
    # Keep pad positions identical
    ids_relab = torch.where(am_nat == 1, ids_relab, ids_nat)

    valid_idx = (am_nat.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
    n_valid_ctx = int(valid_idx.numel())
    n_t1_tot = int(ids_t1_1d.numel())
    print(
        f"[pure_laws] Context streams: B={B}, T_max={T_max}, valid_toks={n_valid_ctx} (x2 Nat+Relab) | "
        f"T=1 isolated words: {n_t1_tot} | relab_permuted={relab_stats['n_permuted']}",
        flush=True,
    )

    dev = model.device
    dt = model.dtype
    R, D, P, C = model.R, model.D, 256, 512

    # Initialize residual streams on device
    ids_nat_d = ids_nat.to(dev)
    ids_rel_d = ids_relab.to(dev)
    am_d = am_nat.to(dev)
    pe_c, idx_m_c, conv_m_c = model._make_pos_and_masks(ids_nat_d, am_d, None)
    h_nat = model.lookup_embed(ids_nat_d).repeat(1, 1, model.HC)
    h_rel = model.lookup_embed(ids_rel_d).repeat(1, 1, model.HC)

    # T=1 residual stream lives on CPU in fp32/bf16 and streams in chunks of `t1_chunk` to keep RAM tiny!
    ids_t1_2d = ids_t1_1d.unsqueeze(1)                                    # [N_t1, 1]
    h_t1_all = model.lookup_embed(ids_t1_2d.to(dev)).repeat(1, 1, model.HC).cpu()  # [N_t1, 1, 8192] (~130MB!)

    # Master Non-Starved Atlas [40, 256, 512]
    atlas_keys = (
        "nat_sq_mean",
        "nat_cond_sq",
        "nat_active_frac",
        "relab_sq_mean",
        "relab_cond_sq",
        "relab_active_frac",
        "t1_ent_sq_mean",
        "t1_ent_cond_sq",
        "t1_ent_max",
        "t1_dual_cond_sq",
        "t1_struct_cond_sq",
        "attn_gate_frac",
        "attn_act_delta",
        "relab_vs_nat_score",
        "relab_vs_t1ent_score",
        "nat_vs_t1ent_score",
    )
    atlas: Dict[str, torch.Tensor] = {k: torch.zeros((R, P, C), dtype=torch.float16) for k in atlas_keys}
    layer_logs: List[Dict[str, Any]] = []

    n_ent_t1 = max(int((cls_t1_1d == 0).sum().item()), 1)
    eps = 1e-10

    def _run_attn_and_no_attn(layer: Any, hx: torch.Tensor, pe: Any, idx_m: Any, conv_m: Any):
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
        if layer.layer_type == "linear_attention":
            a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m)
        else:
            a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        # Exact counterfactual input WITH ATTENTION HEADS ZEROED (pure pre-attention stream!)
        m_no_attn, _, _ = layer.mlp_hyper_connection(hyper_a)
        return m_in, m_no_attn, hyper_m, m_inj

    def _fast_exact_t1_linear_attn(la: Any, x: torch.Tensor) -> torch.Tensor:
        """Exact O(B) T=1 DeltaNet formula with zero initial state (avoids 64x chunk-padding waste!)."""
        B_t = int(x.shape[0])
        mqkv = la.in_proj_qkv(x).transpose(1, 2)
        z = la.in_proj_z(x).reshape(B_t, 1, -1, la.head_v_dim)
        beta = la.in_proj_b(x).sigmoid()
        w_last = la.conv1d.weight[:, 0, -1].view(1, -1, 1)
        mqkv_c = mqkv * w_last
        if la.conv1d.bias is not None:
            mqkv_c = mqkv_c + la.conv1d.bias.view(1, -1, 1)
        mqkv_c = F.silu(mqkv_c).transpose(1, 2)
        q, k, v = torch.split(mqkv_c, [la.key_dim, la.key_dim, la.value_dim], dim=-1)
        q = F.normalize(q.reshape(B_t, 1, -1, la.head_k_dim).float(), dim=-1, eps=1e-6) * (la.head_k_dim ** -0.5)
        k = F.normalize(k.reshape(B_t, 1, -1, la.head_k_dim).float(), dim=-1, eps=1e-6)
        v = v.reshape(B_t, 1, -1, la.head_v_dim).float()
        rep = la.num_v_heads // la.num_k_heads
        if rep > 1:
            q = q.repeat_interleave(rep, dim=2)
            k = k.repeat_interleave(rep, dim=2)
        qk = (q * k).sum(dim=-1, keepdim=True)
        core_out = (beta.float().unsqueeze(-1) * qk * v).to(x.dtype)
        core_out = la.norm(core_out.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(B_t, 1, -1)
        return la.out_proj(core_out)

    for L in range(R):
        tl = time.time()
        layer = model.layers[L]

        # Apply Layer-1 PLE absorber to Nat, Relab, and T=1
        if L == 1 and model.ple_absorber is not None:
            h_nat = h_nat + model.ple_absorber(ids_nat_d, h_nat, model.embed_tokens.weight).to(dt)
            h_rel = h_rel + model.ple_absorber(ids_rel_d, h_rel, model.embed_tokens.weight).to(dt)
            for s0 in range(0, n_t1_tot, args.t1_chunk):
                s1 = min(n_t1_tot, s0 + args.t1_chunk)
                id_ch = ids_t1_2d[s0:s1].to(dev)
                h_ch = h_t1_all[s0:s1].to(dev)
                h_ch = h_ch + model.ple_absorber(id_ch, h_ch, model.embed_tokens.weight).to(dt)
                h_t1_all[s0:s1] = h_ch.cpu()

        # Attention step on Context-ON Nat & Relab (plus exact `m_no_attn` baseline!)
        m_nat, m_nat_noa, hm_nat, inj_nat = _run_attn_and_no_attn(layer, h_nat, pe_c, idx_m_c, conv_m_c)
        m_rel, m_rel_noa, hm_rel, inj_rel = _run_attn_and_no_attn(layer, h_rel, pe_c, idx_m_c, conv_m_c)

        # Load ONE NF4 Quarry layer from SSD -> dequantize once for ALL 3 streams!
        gate_w, up_w, down_w = load_quarry_layer_experts(quarry_dir, L, expert_slice=None, device=dev, out_dtype=torch.float32)
        router_w = layer.mlp.gate.weight.float().to(dev)

        # A. Natural Context-ON + Exact Attention-Head Gate Drive
        mn_f = m_nat.reshape(B * T_max, D)
        mn_v = mn_f[valid_idx.to(dev)].float()
        mn_noa_v = m_nat_noa.reshape(B * T_max, D)[valid_idx.to(dev)].float()
        st_nat = run_moe_and_record_stats(mn_v, router_w, gate_w, up_w, down_w, m_no_attn_flat=mn_noa_v, top_k=8)
        y_nat_f = torch.zeros_like(mn_f, dtype=dt)
        y_nat_f[valid_idx.to(dev)] = st_nat["y_out"].to(dt)
        sh_nat = F.sigmoid(layer.mlp.shared_expert_gate(mn_f)) * layer.mlp.shared_expert(mn_f)
        h_nat = hm_nat + ((y_nat_f + sh_nat).view(B, T_max, D).unsqueeze(-2) * inj_nat.unsqueeze(-1)).flatten(-2)

        # B. Symbol-Relabeled Context-ON + Exact Attention-Head Gate Drive
        mr_f = m_rel.reshape(B * T_max, D)
        mr_v = mr_f[valid_idx.to(dev)].float()
        mr_noa_v = m_rel_noa.reshape(B * T_max, D)[valid_idx.to(dev)].float()
        st_rel = run_moe_and_record_stats(mr_v, router_w, gate_w, up_w, down_w, m_no_attn_flat=mr_noa_v, top_k=8)
        y_rel_f = torch.zeros_like(mr_f, dtype=dt)
        y_rel_f[valid_idx.to(dev)] = st_rel["y_out"].to(dt)
        sh_rel = F.sigmoid(layer.mlp.shared_expert_gate(mr_f)) * layer.mlp.shared_expert(mr_f)
        h_rel = hm_rel + ((y_rel_f + sh_rel).view(B, T_max, D).unsqueeze(-2) * inj_rel.unsqueeze(-1)).flatten(-2)

        # C. Chunked T=1 Isolated-Word Pass (Pure Entity vs Dual-Use vs Struct/Verbs)
        t1_sq = torch.zeros((3, P, C), dtype=torch.float64)
        t1_cnt = torch.zeros((3, P, C), dtype=torch.float64)
        t1_max = torch.zeros((3, P, C), dtype=torch.float32)

        for s0 in range(0, n_t1_tot, args.t1_chunk):
            s1 = min(n_t1_tot, s0 + args.t1_chunk)
            id_ch = ids_t1_2d[s0:s1].to(dev)
            am_ch = torch.ones_like(id_ch)
            pe_t1, im_t1, cm_t1 = model._make_pos_and_masks(id_ch, am_ch, None)
            h_ch = h_t1_all[s0:s1].to(dev)
            a_in_t, ha_t, a_inj_t = layer.attn_hyper_connection(h_ch)
            if layer.layer_type == "linear_attention":
                ao_t = _fast_exact_t1_linear_attn(layer.linear_attn, a_in_t)
            else:
                ao_t, _ = layer.self_attn(a_in_t, pe_t1, attention_mask=im_t1, cache=None)
            hpa_t = ha_t + (ao_t.unsqueeze(-2) * a_inj_t.unsqueeze(-1)).flatten(-2)
            mt_ch, hm_t, minj_t = layer.mlp_hyper_connection(hpa_t)
            mt_flat = mt_ch.reshape(-1, D)
            st_t1 = run_moe_and_record_stats(
                mt_flat.float(), router_w, gate_w, up_w, down_w,
                m_no_attn_flat=None, token_cls=cls_t1_1d[s0:s1], num_classes=3, top_k=8,
            )
            t1_sq.add_(st_t1["sq_sum"])
            t1_cnt.add_(st_t1["act_cnt"])
            t1_max = torch.maximum(t1_max, st_t1["max_abs"])
            sh_t1 = F.sigmoid(layer.mlp.shared_expert_gate(mt_flat)) * layer.mlp.shared_expert(mt_flat)
            mo_t1 = (st_t1["y_out"].to(dt) + sh_t1).view(s1 - s0, 1, D)
            h_t1_all[s0:s1] = (hm_t + (mo_t1.unsqueeze(-2) * minj_t.unsqueeze(-1)).flatten(-2)).cpu()

        del gate_w, up_w, down_w, router_w
        gc.collect()

        # D. Compute clean, normalized per-neuron physical observables for Layer L `[P, C]`
        nat_sq_m = (st_nat["sq_sum"][0] / float(n_valid_ctx)).float()
        nat_cnt_f = st_nat["act_cnt"][0].float()
        nat_cond = (st_nat["sq_sum"][0] / st_nat["act_cnt"][0].clamp_min(1.0)).float()
        nat_af = (nat_cnt_f / float(n_valid_ctx)).clamp(0.0, 1.0)

        rel_sq_m = (st_rel["sq_sum"][0] / float(n_valid_ctx)).float()
        rel_cnt_f = st_rel["act_cnt"][0].float()
        rel_cond = (st_rel["sq_sum"][0] / st_rel["act_cnt"][0].clamp_min(1.0)).float()
        rel_af = (rel_cnt_f / float(n_valid_ctx)).clamp(0.0, 1.0)

        t1_ent_sq_m = (t1_sq[0] / float(n_ent_t1)).float()
        t1_ent_cond = torch.where(t1_cnt[0] > 0.5, t1_sq[0] / t1_cnt[0].clamp_min(1.0), torch.zeros_like(t1_sq[0])).float()
        t1_dual_cond = torch.where(t1_cnt[1] > 0.5, t1_sq[1] / t1_cnt[1].clamp_min(1.0), torch.zeros_like(t1_sq[1])).float()
        t1_str_cond = torch.where(t1_cnt[2] > 0.5, t1_sq[2] / t1_cnt[2].clamp_min(1.0), torch.zeros_like(t1_sq[2])).float()

        # Exact Attention-Head Gate Drive & Causal Activation Flip (averaged over Nat + Relab!)
        g_a_tot = st_nat["g_attn_sq"] + st_rel["g_attn_sq"]
        g_b_tot = st_nat["g_base_sq"] + st_rel["g_base_sq"]
        attn_gate_frac = (g_a_tot / (g_a_tot + g_b_tot + eps)).float()
        a_del_tot = st_nat["act_delta_sq"] + st_rel["act_delta_sq"]
        a_ful_tot = st_nat["act_full_sq"] + st_rel["act_full_sq"]
        attn_act_delta = (a_del_tot.sqrt() / (a_ful_tot.sqrt() + 1e-6)).clamp(0.0, 4.0).float()

        # Pure Law B self-normalizing Symbol-Relativity score in [0, 1] (>0.5 => survives relabeling!)
        s_rn = float(nat_sq_m.double().sum().item() / max(float(rel_sq_m.double().sum().item()), eps))
        rel_vs_nat = ((s_rn * rel_sq_m) / (s_rn * rel_sq_m + nat_sq_m + eps)).clamp(0.0, 1.0)

        # Pure Law C Unified Relabeled-Context vs Active-Conditional T=1 Entity score in [0, 1] (>0.5 => Context > Entity T=1!)
        rel_vs_t1ent = (rel_cond / (rel_cond + t1_ent_cond + eps)).clamp(0.0, 1.0)
        nat_vs_t1ent = (nat_cond / (nat_cond + t1_ent_cond + eps)).clamp(0.0, 1.0)

        atlas["nat_sq_mean"][L] = nat_sq_m.clamp_max(6e4).to(torch.float16)
        atlas["nat_cond_sq"][L] = nat_cond.clamp_max(6e4).to(torch.float16)
        atlas["nat_active_frac"][L] = nat_af.to(torch.float16)
        atlas["relab_sq_mean"][L] = rel_sq_m.clamp_max(6e4).to(torch.float16)
        atlas["relab_cond_sq"][L] = rel_cond.clamp_max(6e4).to(torch.float16)
        atlas["relab_active_frac"][L] = rel_af.to(torch.float16)
        atlas["t1_ent_sq_mean"][L] = t1_ent_sq_m.clamp_max(6e4).to(torch.float16)
        atlas["t1_ent_cond_sq"][L] = t1_ent_cond.clamp_max(6e4).to(torch.float16)
        atlas["t1_ent_max"][L] = t1_max[0].clamp_max(6e4).to(torch.float16)
        atlas["t1_dual_cond_sq"][L] = t1_dual_cond.clamp_max(6e4).to(torch.float16)
        atlas["t1_struct_cond_sq"][L] = t1_str_cond.clamp_max(6e4).to(torch.float16)
        atlas["attn_gate_frac"][L] = attn_gate_frac.to(torch.float16)
        atlas["attn_act_delta"][L] = attn_act_delta.to(torch.float16)
        atlas["relab_vs_nat_score"][L] = rel_vs_nat.to(torch.float16)
        atlas["relab_vs_t1ent_score"][L] = rel_vs_t1ent.to(torch.float16)
        atlas["nat_vs_t1ent_score"][L] = nat_vs_t1ent.to(torch.float16)

        # Layer diagnostics: exact coverage & pure binary law keep-fractions!
        cov_nat = float((nat_cnt_f > 0).float().mean().item())
        cov_rel = float((rel_cnt_f > 0).float().mean().item())
        cov_t1e = float((t1_cnt[0] > 0).float().mean().item())
        keep_law_b = float(((rel_cnt_f > 0) & (rel_vs_nat >= 0.5)).float().mean().item())
        keep_law_c = float(((rel_cnt_f > 0) & (rel_vs_t1ent > 0.5)).float().mean().item())
        keep_law_bc = float(((rel_cnt_f > 0) & (rel_vs_nat >= 0.5) & (rel_vs_t1ent > 0.5)).float().mean().item())

        rec = {
            "L": L,
            "s_rn": round(s_rn, 4),
            "cov_nat": round(cov_nat, 3),
            "cov_rel": round(cov_rel, 3),
            "cov_t1_ent": round(cov_t1e, 3),
            "keep_lawB_relab": round(keep_law_b, 4),
            "keep_lawC_relab_gt_t1": round(keep_law_c, 4),
            "keep_lawBC_both": round(keep_law_bc, 4),
            "med_attn_gate_frac": round(float(attn_gate_frac[nat_cnt_f > 0].median().item()) if (nat_cnt_f > 0).any() else 0.0, 4),
            "elapsed_s": round(time.time() - tl, 2),
        }
        layer_logs.append(rec)
        print(
            f"[pure_laws L{L:02d}] cov(nat/rel/t1)={rec['cov_nat']:.2f}/{rec['cov_rel']:.2f}/{rec['cov_t1_ent']:.2f} "
            f"| s_rn={rec['s_rn']:.2f} | keep(B/C/BC)={rec['keep_lawB_relab']:.3f}/{rec['keep_lawC_relab_gt_t1']:.3f}/{rec['keep_lawBC_both']:.3f} "
            f"| attn_gate={rec['med_attn_gate_frac']:.3f} ({rec['elapsed_s']}s)",
            flush=True,
        )

    atlas_path = out_dir / "pure_laws_atlas_40L.safetensors"
    save_safetensors(atlas, str(atlas_path))

    # Cross-check against Zero-Prompt Weight X-Ray (`vocab_circuit_xray_40L.safetensors`) if present!
    xray_crosscheck: Dict[str, Any] = {}
    xray_path = out_dir / "vocab_circuit_xray_40L.safetensors"
    if xray_path.exists():
        xsd = load_safetensors(str(xray_path), device="cpu")
        # High-confidence Non-Starved Behavioral Consensus (active neurons where Law B & Law C AGREE!)
        act_m = (atlas["nat_active_frac"].float() > 0.002) | (atlas["relab_active_frac"].float() > 0.002)
        pure_reas = act_m & (atlas["relab_vs_nat_score"].float() > 0.60) & (atlas["relab_vs_t1ent_score"].float() > 0.65)
        pure_triv = act_m & (atlas["relab_vs_nat_score"].float() < 0.35) & (atlas["nat_vs_t1ent_score"].float() < 0.45)
        cons = pure_reas | pure_triv
        y = pure_reas[cons].to(torch.int32)
        xray_crosscheck["counts"] = {
            "pure_reas": int(pure_reas.sum().item()),
            "pure_triv": int(pure_triv.sum().item()),
        }
        aucs: Dict[str, float] = {}
        for wk in xsd.keys():
            aucs[wk] = round(_auroc(xsd[wk].float()[cons], y), 4)
        # Also check attn_gate_frac & attn_act_delta!
        aucs["attn_gate_frac"] = round(_auroc(atlas["attn_gate_frac"].float()[cons], y), 4)
        aucs["attn_act_delta"] = round(_auroc(atlas["attn_act_delta"].float()[cons], y), 4)
        xray_crosscheck["auroc_vs_nonstarved_consensus"] = aucs

    report = {
        "status": "ok",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "training_steps": 0,
        "t1_meta": t1_meta,
        "relabel_stats": relab_stats,
        "n_valid_ctx_tokens": n_valid_ctx,
        "n_t1_words": n_t1_tot,
        "xray_crosscheck": xray_crosscheck,
        "layers": layer_logs,
    }
    rep_path = out_dir / "pure_laws_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + "=" * 88)
    print(f"[pure_laws DONE in {report['elapsed_min']} min] Saved -> {atlas_path}")
    if xray_crosscheck:
        print(f"XRAY CROSSCHECK vs NON-STARVED CONSENSUS: {json.dumps(xray_crosscheck, indent=2)}")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()
