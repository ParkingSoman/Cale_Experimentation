#!/usr/bin/env python3
"""Stage 2 — Zero-Training Extracted Reasoning Core (`25% -> 87.5%` Cut) + Automatic Lookup Router (`Qwen3.5-2B`).

ZERO probing. ZERO external text during extraction or repair. ZERO training steps.
Bit-for-bit `0.0` determinism (`TF32=False`, zero random seeds).

Builds directly on Stage 1's discovery:
  - True Steel-Frame Logic & Reading Hinges are separated from Filing-Cabinet Encyclopedia Leaves
    by 3 strictly scale-invariant (`D_c`) pure-weight axes WITHOUT penalizing rare sharp switches
    (Stage 1 proved penalizing `low open_rate` accidentally stripped rare sharp Math hinges!):
      1. `bridge_to_exit`     (drives downstream cross-word Attention/DeltaNet & MLP gates vs. exit)
      2. `exit_nonspikiness`  (broad structural exit direction vs. spiky single-word lookup leaf)
      3. `tree_fanout`        (downstream Parent-Open + Veto fan-out from saved 24-rung tree shards)

Tests aggressive multi-rung encyclopedia stripping across ALL 9 specialist rungs `14..22`
(`55,296` specialist neurons -> down to `6,912` at `87.5%` cut!):
  - Cut fractions: `25%`, `50%`, `75%`, `87.5%`
  - Arms:
      * `Baseline_LowestEnergy_Raw` & `Baseline_LowestEnergy_PW` (standard energy pruning)
      * `RCore_PureStruct_Raw` & `RCore_PureStruct_PW` (pure structural Hinge-vs.-Leaf ranking)
      * `RCore_EnergyStructural_Raw` & `RCore_EnergyStructural_PW` (structural role x intrinsic energy)
      * `Inverted_HingeKO_Raw` (control: deletes predicted Hinges, keeps Fact Leaves)
  - Repair (`_PW`): 0-step pure-weight Write-Only Cholesky repair from the saved 24-rung shards
    (`rung_14.pt .. rung_22.pt`, exact `sibling_corr_triu_fp16` + `neuron_rms_f32`, zero-constant
    intrinsic `trace_mean` regularization).

Grades every stripped model on BOTH:
  1. Practical Intelligence + End-to-End Automatic Search Routing (160-document local reference
     corpus with real lexical retrieval triggered purely by the Stripped Core's own native
     predictive entropy — ZERO oracle cheating!), AND
  2. Standard Milestone-1 5-suite `eval_bundle.pt` sanity (`prose / code / math / foreign / weird`).
"""
import argparse
import gc
import json
import math
import os
import re
import sys
import time
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import rcore_stage1_24rung_explorer as s1  # noqa: E402


# =============================================================================
# 1. Pure-Weight Unpack + 0-Step Write-Only Repair From Saved `rung_XX.pt`
# =============================================================================
def unpack_sym_triu_f32(triu_vec: torch.Tensor, M: int) -> torch.Tensor:
    mat = torch.zeros((M, M), dtype=torch.float32)
    iu = torch.triu_indices(M, M, offset=0)
    vals = triu_vec.float()
    mat[iu[0], iu[1]] = vals
    mat[iu[1], iu[0]] = vals
    return mat


@torch.no_grad()
def build_pure_weight_gram_from_shard(shard: Dict) -> torch.Tensor:
    """Reconstruct exact pure-weight uncentered neuron Gram `G_pw = D_rms @ C_twin @ D_rms` from `rung_XX.pt`."""
    rms = shard["neuron_rms_f32"].float()
    M = rms.numel()
    C = unpack_sym_triu_f32(shard["sibling_corr_triu_fp16"], M)
    C.fill_diagonal_(1.0)
    G = C * (rms.unsqueeze(1) * rms.unsqueeze(0))
    return 0.5 * (G + G.T)


@torch.no_grad()
def pure_weight_write_repair_single_rung(
    Wd_orig: torch.Tensor,      # (d, M) on dev
    G_pw_cpu: torch.Tensor,     # (M, M) float32 on CPU
    D_idx: torch.Tensor,        # (nD,) long
    dev: torch.device,
    reg_frac: float = 0.05,
) -> torch.Tensor:
    """0-step pure-weight Write-Only Cholesky repair (`0.00%` kept-neuron drift, exact `D == 0.0`).

    Solves `dWd_K = Wd_D @ G_DK @ (G_KK + lam * I)^{-1}` where `lam = reg_frac * mean(diag(G_KK))`
    uses only the rung's own intrinsic average neuron energy (zero training, zero external data).
    """
    d, M = Wd_orig.shape
    W_new = Wd_orig.clone()
    if D_idx.numel() == 0:
        return W_new

    mask_keep = torch.ones(M, dtype=torch.bool)
    mask_keep[D_idx.cpu()] = False
    K_idx = torch.nonzero(mask_keep, as_tuple=False).squeeze(1)
    if K_idx.numel() == 0:
        W_new.zero_()
        return W_new

    # Zero deleted outgoing wires strictly
    D_dev = D_idx.to(device=dev)
    K_dev = K_idx.to(device=dev)
    W_new[:, D_dev] = 0.0

    # Solve in float32 on GPU via exact Cholesky
    G_KK = G_pw_cpu.index_select(0, K_idx).index_select(1, K_idx).to(device=dev, dtype=torch.float32)
    G_KK = 0.5 * (G_KK + G_KK.T)
    G_DK = G_pw_cpu.index_select(0, D_idx.cpu()).index_select(1, K_idx).to(device=dev, dtype=torch.float32)

    trace_mean = float(G_KK.diagonal().mean().item())
    lam = max(1e-8, reg_frac * trace_mean)
    G_KK.diagonal().add_(lam)

    # Ensure strict SPD even if float16 triu unpacking introduced tiny negative tail eigenvalues
    for mult in (1.0, 4.0, 16.0, 64.0):
        try:
            L = torch.linalg.cholesky(G_KK)
            break
        except RuntimeError:
            G_KK.diagonal().add_(lam * mult)
    else:
        # Fallback: exact eigendecomposition clamp (still deterministic!)
        ev, V = torch.linalg.eigh(G_KK)
        ev = ev.clamp_min(lam)
        Wd_D = Wd_orig.index_select(1, D_dev).float()  # (d, nD)
        rhs = Wd_D @ G_DK                                # (d, nK)
        dWd_K = (rhs @ V) * (1.0 / ev).unsqueeze(0) @ V.T
        W_new[:, K_dev] = (Wd_orig.index_select(1, K_dev).float() + dWd_K).to(dtype=Wd_orig.dtype)
        return W_new

    Wd_D = Wd_orig.index_select(1, D_dev).float()        # (d, nD)
    rhs = (Wd_D @ G_DK).T                                # (nK, d)
    dWd_K = torch.cholesky_solve(rhs, L).T               # (d, nK)
    W_new[:, K_dev] = (Wd_orig.index_select(1, K_dev).float() + dWd_K).to(dtype=Wd_orig.dtype)
    return W_new


# =============================================================================
# 2. Pure-Weight Core Selector (`rcore_v2`: Stage-1 Validated 3-Axis Core Score)
# =============================================================================
def compute_rcore_v2_scores(rung_scores: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Build Stage-1-validated pure-weight Core rankings (ZERO `open_rate` penalty on rare Math hinges!).

    All inputs are strictly `D_c`-rescaling-invariant and `Pi`-permutation-invariant:
      - `rcore_pure_struct`: equal rank average of (`bridge_to_exit`, `exit_nonspikiness`, `tree_fanout`)
      - `rcore_energy_struct`: equal rank average of (`bridge_to_exit`, `exit_nonspikiness`, `tree_fanout`, `write_energy`)
        (keeps both high-impact trunk switches AND rare sharp structural hinges while stripping low-bridge spiky leaves!)
    """
    r_br = s1._rank_pct(rung_scores["bridge_to_exit"])
    r_ns = s1._rank_pct(rung_scores["exit_nonspikiness"])
    r_fo = s1._rank_pct(rung_scores["tree_fanout"])
    r_en = s1._rank_pct(rung_scores["write_energy"])

    pure_struct = (r_br + r_ns + r_fo) / 3.0
    energy_struct = (r_br + r_ns + r_fo + r_en) / 4.0
    return dict(
        rcore_pure_struct=pure_struct,
        rcore_energy_struct=energy_struct,
        lowest_energy=r_en,
    )


# =============================================================================
# 3. Local Reference Corpus & Real Lexical Search Engine (ZERO Oracle Cheating!)
# =============================================================================
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "of", "to", "for", "and", "or",
    "what", "which", "who", "when", "where", "how", "did", "do", "does", "with", "from", "by",
    "into", "that", "this", "it", "its", "as", "at", "be", "city", "year", "used", "makes",
}


def _tokenize_search(text: str) -> List[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in toks if len(t) > 1 and t not in _STOPWORDS]


class LocalBM25SearchIndex:
    """Clean, deterministic local search engine over 160 reference documents (64 fact docs + 32 novel + 64 distractors)."""

    def __init__(self, docs: List[str]):
        self.docs = list(docs)
        self.doc_toks = [_tokenize_search(d) for d in self.docs]
        self.doc_tf = [Counter(ts) for ts in self.doc_toks]
        self.doc_len = [max(1, len(ts)) for ts in self.doc_toks]
        self.avgdl = float(np.mean(self.doc_len))
        df = Counter()
        for tf in self.doc_tf:
            for w in tf:
                df[w] += 1
        N = len(self.docs)
        self.idf = {w: math.log(1.0 + (N - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def search_top1(self, query: str) -> Tuple[int, str, float]:
        qtoks = _tokenize_search(query)
        k1, b = 1.5, 0.75
        best_i = 0
        best_s = -1.0
        for i, tf in enumerate(self.doc_tf):
            dl = self.doc_len[i]
            s = 0.0
            for w in qtoks:
                f = tf.get(w, 0)
                if f > 0:
                    idf = self.idf.get(w, 0.0)
                    s += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self.avgdl))
            if s > best_s:
                best_s = s
                best_i = i
        return best_i, self.docs[best_i], best_s


def build_local_search_corpus(suites: Dict[str, List[Dict]]) -> Tuple[LocalBM25SearchIndex, List[str]]:
    """Build 160-doc corpus combining all 64 fact snippets, 32 novel snippets, and 64 plausible distractors."""
    # Extract the exact reference snippet strings from open_book_facts and open_book_novel
    fact_snips = []
    for it in suites["open_book_facts"]:
        # Last "Reference: ...\nQuestion:" line
        seg = it["prompt"].rsplit("Reference: ", 1)[1].split("\nQuestion:", 1)[0].strip()
        fact_snips.append(seg)
    novel_snips = []
    for it in suites["open_book_novel"]:
        seg = it["prompt"].rsplit("Reference: ", 1)[1].split("\nQuestion:", 1)[0].strip()
        novel_snips.append(seg)

    distractors = [
        "Almaty sits near the Tian Shan mountains and hosts Kazakhstan's oldest opera house.",
        "Sydney Opera House opened in 1973 on Bennelong Point overlooking Sydney Harbour in Australia.",
        "Geneva hosts the European headquarters of the United Nations along Lake Geneva in Switzerland.",
        "Toronto is home to the CN Tower and Canada's largest stock exchange.",
        "Rio de Janeiro hosts an annual Carnival festival beneath Sugarloaf Mountain in Brazil.",
        "Istanbul's Hagia Sophia has stood on the Bosphorus since the sixth century in Turkey.",
        "Auckland is known as the City of Sails in northern New Zealand.",
        "Casablanca features the Hassan II Mosque overlooking Morocco's Atlantic coastline.",
        "Lagos sits on a coastal lagoon and is Nigeria's busiest financial port.",
        "Yangon's Shwedagon Pagoda is a gilded landmark in southern Myanmar.",
        "Akureyri is a fishing and university center in northern Iceland.",
        "Tampere grew as an industrial textile hub between two lakes in Finland.",
        "Titanium is widely used in aerospace alloys for its high strength-to-weight ratio.",
        "Phosphorus is essential in DNA backbones and agricultural fertilizers.",
        "Magnesium burns with a bright white flame and forms lightweight alloys.",
        "Arsenic is a metalloid historically used in semiconductor gallium arsenide wafers.",
        "Lithium powers modern rechargeable batteries due to its low atomic mass.",
        "Silicon forms the crystalline substrate of almost all integrated microchips.",
        "Argon is an inert noble gas commonly used to shield welding arcs.",
        "Iodine is a violet-black halogen added in trace amounts to table salt.",
        "Sulfur forms bright yellow crystals near volcanic fumaroles.",
        "Tellurium is a rare metalloid used in cadmium telluride solar panels.",
        "Leo Tolstoy spent years drafting War and Peace on his Yasnaya Polyana estate.",
        "Jorge Luis Borges wrote labyrinthine short stories in Buenos Aires.",
        "Charlotte Bronte published Jane Eyre in 1847 under the pen name Currer Bell.",
        "Nathaniel Hawthorne set The Scarlet Letter in seventeenth-century Puritan Boston.",
        "Ernest Hemingway lived in Paris and Key West while writing spare modernist prose.",
        "Aldous Huxley imagined a genetically stratified society in Brave New World.",
        "Petrarch collected classical manuscripts during the early Italian Renaissance.",
        "Bram Stoker managed London's Lyceum Theatre while writing gothic fiction.",
        "Claude Monet built a water garden in Giverny to study shifting light on lilies.",
        "Salvador Dali joined the surrealist movement in Paris during the late 1920s.",
        "Johann Sebastian Bach served as cantor of St. Thomas Church in Leipzig.",
        "Tycho Brahe compiled decades of naked-eye planetary tables from Uraniborg.",
        "Louis Pasteur developed pasteurization and vaccines for anthrax and rabies.",
        "Isaac Newton published Principia Mathematica establishing classical mechanics.",
        "The Cold War space race accelerated after Sputnik orbited Earth in 1957.",
        "Apollo 8 became the first crewed spacecraft to orbit the Moon in December 1968.",
        "The Norman Conquest of England followed the Battle of Hastings in 1066.",
        "World War I began in July 1914 after tensions erupted across European alliances.",
        "Harland and Wolff constructed ocean liners in Belfast during the Edwardian era.",
        "The American Declaration of Independence was adopted in Philadelphia in 1776.",
        "Saturn's ring system consists mostly of water ice particles and rocky debris.",
        "Venus rotates slowly in the opposite direction to most planets in the solar system.",
        "Enceladus reflects almost all sunlight from its fresh icy crust around Saturn.",
        "Oxygen is produced continuously by photosynthetic cyanobacteria and land plants.",
        "Quartz is abundant in granite and sand and is used in electronic crystal oscillators.",
        "The human liver processes nutrients from the digestive tract and synthesizes bile.",
        "The Parana River flows from Brazil through Paraguay into the Rio de la Plata.",
        "Mount Kenya is an extinct stratovolcano straddling the equator in East Africa.",
        "The Bosphorus Strait links the Black Sea with the Sea of Marmara.",
        "The Gobi Desert is a cold rain-shadow desert stretching across Mongolia and China.",
        "Python's os.path and pathlib modules simplify cross-platform filesystem paths.",
        "Python's yield keyword suspends a generator function and resumes on the next call.",
        "Git fetch downloads remote objects without modifying the current working branch.",
        "HTTP 200 OK indicates that a client request succeeded on the web server.",
        "SQL WHERE clauses filter individual input rows before aggregation occurs.",
        "The Linux chown utility reassigns user and group ownership of files.",
        "The C stdlib.h header declares dynamic heap allocation functions like malloc and free.",
        "Secure Shell (SSH) uses TCP port 22 by default for encrypted remote logins.",
        "Python's collections.deque supports constant-time appends and pops at both ends.",
        "James Gosling led the team at Sun Microsystems that designed the Java language.",
        "Larry Wall released Perl in 1987 as a general-purpose text-processing language.",
        "Rust originated at Mozilla Research to guarantee memory safety without garbage collection.",
    ]
    all_docs = fact_snips + novel_snips + distractors
    return LocalBM25SearchIndex(all_docs), fact_snips


@torch.no_grad()
def evaluate_auto_routed_loop(
    text_model: nn.Module,
    lm_head: nn.Module,
    tok,
    closed_items: List[Dict],
    closed_per_item: Dict[str, List[float]],
    search_index: LocalBM25SearchIndex,
    teacher_known_mask: List[bool],
    dev: torch.device,
    dtype: torch.dtype,
    ent_thresholds: Sequence[float],
) -> Dict:
    """Real end-to-end Lookup-Routed Inference Loop (ZERO oracle cheating!).

    1. Runs BM25 lexical search over the 160-doc corpus for each closed-book question (measuring real
       retrieval hit rate!).
    2. Runs the Stripped Core Open-Book on the BM25-retrieved snippet (so retrieval errors genuinely count!).
    3. For each automatic entropy trigger threshold `H_thresh` (calibrated ONLY on Teacher's own
       entropy distribution — zero tuning on stripped errors!), routes `H_closed > H_thresh` to search
       and answers `H_closed <= H_thresh` directly from weights!
    """
    open_prefix = (
        "Using ONLY the Reference, answer each question with ONLY the single short answer.\n\n"
        "Reference: Lyon is a culinary hub in France, while Paris along the Seine is the national capital.\n"
        "Question: What is the capital city of France?\n"
        "Answer: Paris\n\n"
        "Reference: Helium uses He, while Oxygen is represented by the chemical symbol O.\n"
        "Question: What is the chemical symbol for Oxygen?\n"
        "Answer: O\n\n"
        "Reference: The armistice ended World War I in 1918, years after it began in 1914.\n"
        "Question: In which year did World War I end?\n"
        "Answer: 1918\n\n"
    )
    retrieved_items = []
    ret_exact_hits = 0
    for idx, it in enumerate(closed_items):
        doc_i, doc_txt, _ = search_index.search_top1(it["question"])
        if doc_i == idx:
            ret_exact_hits += 1
        retrieved_items.append(dict(
            prompt=open_prefix + f"Reference: {doc_txt}\nQuestion: {it['question']}\nAnswer:",
            target=it["target"],
            question=it["question"],
        ))

    _, ret_per_item = s1.evaluate_suites_exact(
        text_model, lm_head, tok, {"retrieved_open": retrieved_items}, dev=dev, dtype=dtype, bs=16,
    )
    ret_acc = ret_per_item["retrieved_open"]["acc"]
    cb_acc = closed_per_item["acc"]
    cb_ent = closed_per_item["ent"]
    km = [i for i, ok in enumerate(teacher_known_mask) if ok]

    operating_points = {}
    for th in ent_thresholds:
        all_hits = []
        km_hits = []
        km_routed = 0
        km_wrong_caught = 0
        km_wrong_total = 0
        for i in range(len(closed_items)):
            do_search = (cb_ent[i] > th)
            final_hit = ret_acc[i] if do_search else cb_acc[i]
            all_hits.append(final_hit)
            if teacher_known_mask[i]:
                km_hits.append(final_hit)
                if do_search:
                    km_routed += 1
                if cb_acc[i] < 0.5:
                    km_wrong_total += 1
                    if do_search and ret_acc[i] >= 0.5:
                        km_wrong_caught += 1
        operating_points[f"H_gt_{th:.2f}b"] = dict(
            all_acc=round(float(np.mean(all_hits)), 4),
            teacher_known_acc=round(float(np.mean(km_hits)), 4) if km_hits else 0.0,
            search_trigger_rate=round(km_routed / float(max(1, len(km))), 4),
            forgotten_caught_rate=round(km_wrong_caught / float(max(1, km_wrong_total)), 4) if km_wrong_total else 1.0,
        )

    return dict(
        bm25_top1_retrieval_acc=round(ret_exact_hits / float(len(closed_items)), 4),
        always_search_all_acc=round(float(np.mean(ret_acc)), 4),
        always_search_known_acc=round(float(np.mean([ret_acc[i] for i in km])), 4) if km else 0.0,
        operating_points=operating_points,
    )


# =============================================================================
# 4. Milestone-1 5-Suite Sanity Eval (`eval_bundle.pt` on remote GPU)
# =============================================================================
@torch.no_grad()
def eval_m1_five_suite_kl(
    text_model: nn.Module,
    lm_head: nn.Module,
    eval_bundle_path: str,
    dev: torch.device,
    teacher_cache: Optional[Dict] = None,
    n_seq_per_suite: int = 8,
) -> Tuple[Dict[str, float], Dict]:
    """Fast exact 248k-vocab KL against teacher on Milestone-1's 5 suites (prose/code/math/foreign/weird)."""
    if not os.path.exists(eval_bundle_path):
        return {}, {}
    eb = torch.load(eval_bundle_path, map_location="cpu", weights_only=False)
    suites_dict = eb.get("suites", eb)
    suites = ("prose", "code", "math", "foreign", "weird")

    build_teacher = (teacher_cache is None)
    if build_teacher:
        teacher_cache = {}

    kls = {}
    for sn in suites:
        if sn not in suites_dict:
            continue
        ids = suites_dict[sn]
        if isinstance(ids, dict):
            ids = ids.get("input_ids", ids.get("ids"))
        ids = ids[:n_seq_per_suite].to(device=dev, dtype=torch.long)  # (B, T)
        out = text_model(input_ids=ids, use_cache=False)
        h_fin = out.last_hidden_state[:, :-1, :].reshape(-1, out.last_hidden_state.shape[-1])  # (N, d)
        N_tok = h_fin.shape[0]

        if build_teacher:
            # Store compact exact teacher Bregman stats (neg_H_t, E_w_t) in float32!
            neg_H_list = []
            Ew_list = []
            W_lm_f = lm_head.weight.detach()
            for st in range(0, N_tok, 128):
                hb = h_fin[st:st + 128]
                z = (hb @ W_lm_f.T).float()
                lse = torch.logsumexp(z, dim=-1)
                p = (z - lse.unsqueeze(-1)).exp()
                # Exact expected word vector E_w_t = p @ W_lm
                Ew = (p.to(dtype=W_lm_f.dtype) @ W_lm_f).float()
                neg_H = (hb.float() * Ew).sum(dim=-1) - lse
                neg_H_list.append(neg_H.cpu())
                Ew_list.append(Ew.cpu())
            teacher_cache[sn] = (torch.cat(neg_H_list, dim=0), torch.cat(Ew_list, dim=0))
            kls[sn] = 0.0
        else:
            neg_H_t, Ew_t = teacher_cache[sn]
            W_lm_f = lm_head.weight.detach()
            kl_sum = 0.0
            for st in range(0, N_tok, 128):
                hb = h_fin[st:st + 128]
                z = (hb @ W_lm_f.T).float()
                lse = torch.logsumexp(z, dim=-1)
                ew_b = Ew_t[st:st + 128].to(device=dev)
                nh_b = neg_H_t[st:st + 128].to(device=dev)
                kl_b = nh_b + lse - (hb.float() * ew_b).sum(dim=-1)
                kl_sum += float(kl_b.sum().item())
            kls[sn] = round(kl_sum / float(N_tok), 5)

    if kls:
        all4 = [kls[s] for s in ("prose", "code", "math", "foreign") if s in kls]
        all5 = [kls[s] for s in suites if s in kls]
        if all4:
            kls["all4_mean_kl"] = round(float(np.mean(all4)), 5)
        if all5:
            kls["all5_mean_kl"] = round(float(np.mean(all5)), 5)
    return kls, teacher_cache


# =============================================================================
# 5. Local Smoke & Self-Test (< 3s)
# =============================================================================
@torch.no_grad()
def run_local_self_test():
    s1.set_exact_determinism()
    t0 = time.perf_counter()
    # 1) Test pure-weight Cholesky repair identity & exact deleted zero-mask on synthetic SPD Gram
    d, M = 32, 64
    rng = np.random.default_rng(0)
    A = torch.from_numpy(rng.standard_normal((128, M)).astype(np.float32))
    G = (A.T @ A) / 128.0
    Wd = torch.from_numpy(rng.standard_normal((d, M)).astype(np.float32))
    D_idx = torch.arange(0, 32, dtype=torch.long)

    W_id = pure_weight_write_repair_single_rung(Wd, G, torch.empty(0, dtype=torch.long), torch.device("cpu"))
    assert float((W_id - Wd).abs().max().item()) == 0.0, "Identity repair mismatch"

    W_rep1 = pure_weight_write_repair_single_rung(Wd, G, D_idx, torch.device("cpu"))
    W_rep2 = pure_weight_write_repair_single_rung(Wd, G, D_idx, torch.device("cpu"))
    assert float((W_rep1 - W_rep2).abs().max().item()) == 0.0, "Repair non-deterministic"
    assert float(W_rep1[:, D_idx].abs().max().item()) == 0.0, "Deleted wires not zero!"

    # Check output MSE drops vs raw deletion
    Y_true = A @ Wd.T
    W_raw = Wd.clone(); W_raw[:, D_idx] = 0.0
    mse_raw = float((A @ W_raw.T - Y_true).pow(2).mean().item())
    mse_rep = float((A @ W_rep1.T - Y_true).pow(2).mean().item())
    assert mse_rep < mse_raw, f"Repair did not reduce MSE: {mse_rep} >= {mse_raw}"

    # 2) Test local BM25 search over 160-doc corpus
    suites = s1.build_practical_intelligence_suites()
    idx, _ = build_local_search_corpus(suites)
    hits = sum(1 for i, it in enumerate(suites["closed_book_facts"]) if idx.search_top1(it["question"])[0] == i)
    ret_acc = hits / float(len(suites["closed_book_facts"]))

    res = dict(
        mode="stage2_self_test",
        pass_all=(mse_rep < mse_raw and ret_acc > 0.85),
        mse_raw=round(mse_raw, 4),
        mse_repaired=round(mse_rep, 4),
        bm25_160doc_top1_acc=round(ret_acc, 4),
        n_corpus_docs=len(idx.docs),
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    print(json.dumps(res, indent=2), flush=True)
    assert res["pass_all"], f"Stage 2 self-test failed: {res}"


# =============================================================================
# 6. Full Stage-2 Cluster Sweep (`25% / 50% / 75% / 87.5%` Across Rungs 14..22!)
# =============================================================================
@torch.no_grad()
def run_cluster_stage2(
    model_path: str,
    map_dir: str,
    scores_path: str,
    eval_bundle_path: str,
    out_dir: str,
    rungs: Sequence[int] = (14, 15, 16, 17, 18, 19, 20, 21, 22),
    cut_fracs: Sequence[float] = (0.25, 0.50, 0.75, 0.875),
):
    import llm_common as lc

    s1.set_exact_determinism()
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = s1.safe_best_dtype(dev)
    print(f"[Stage 2] dev={dev} dtype={dtype} rungs={list(rungs)} cuts={list(cut_fracs)}", flush=True)

    text_model, lm_head, tok, cfg = lc.load_qwen35_text_backbone(model_path, dtype=dtype, dev=str(dev))
    M = int(cfg.intermediate_size)
    n_total_params = sum(p.numel() for p in text_model.parameters())
    n_mlp_per_rung = 3 * int(cfg.hidden_size) * M  # gate + up + down

    # Load pre-computed Stage-1 pure-weight scores (< 8 MiB!) and reconstruct pure-weight Grams for Rungs 14..22
    saved_scores = torch.load(scores_path, map_location="cpu", weights_only=False)
    v2_scores = {r: compute_rcore_v2_scores(saved_scores[r]) for r in rungs}

    t_g = time.perf_counter()
    G_pw_map: Dict[int, torch.Tensor] = {}
    for r in rungs:
        sh = torch.load(os.path.join(map_dir, f"rung_{r:02d}.pt"), map_location="cpu", weights_only=False)
        G_pw_map[r] = build_pure_weight_gram_from_shard(sh)
        del sh
    gc.collect()
    print(f"  Loaded 9 pure-weight rung Grams (Rungs 14..22) in {time.perf_counter()-t_g:.1f}s", flush=True)

    # Build read-only suites & 160-doc local BM25 search corpus
    suites = s1.build_practical_intelligence_suites()
    search_index, _ = build_local_search_corpus(suites)

    # Evaluate Teacher (Unpruned 2B)
    teacher_sum, teacher_items = s1.evaluate_suites_exact(text_model, lm_head, tok, suites, dev=dev, dtype=dtype, bs=16)
    teacher_known_mask = [a >= 0.5 for a in teacher_items["closed_book_facts"]["acc"]]
    teacher_sum, teacher_items = s1.evaluate_suites_exact(
        text_model, lm_head, tok, suites, dev=dev, dtype=dtype,
        teacher_known_closed_mask=teacher_known_mask, bs=16,
    )
    # Calibrate 3 zero-cheating entropy thresholds strictly from the unpruned Teacher's own entropy on known facts!
    t_known_ents = [teacher_items["closed_book_facts"]["ent"][i] for i, ok in enumerate(teacher_known_mask) if ok]
    ent_thresholds = [
        round(float(np.quantile(t_known_ents, 0.75)), 2),
        round(float(np.quantile(t_known_ents, 0.90)), 2),
        round(float(np.quantile(t_known_ents, 0.95)), 2),
    ]
    # Ensure strictly increasing unique thresholds
    ent_thresholds = sorted(set(ent_thresholds + [0.50, 1.00, 1.50]))
    teacher_routed = evaluate_auto_routed_loop(
        text_model, lm_head, tok, suites["closed_book_facts"], teacher_items["closed_book_facts"],
        search_index, teacher_known_mask, dev=dev, dtype=dtype, ent_thresholds=ent_thresholds,
    )
    teacher_kl, teacher_kl_cache = eval_m1_five_suite_kl(text_model, lm_head, eval_bundle_path, dev=dev)
    print(
        f"  [Teacher 2B] params={n_total_params/1e9:.2f}B | closed_k=1.000 ({sum(teacher_known_mask)}/64) | "
        f"open_k={teacher_sum['open_book_facts']['teacher_known_acc']:.3f} | "
        f"novel={teacher_sum['open_book_novel']['acc']:.3f} | "
        f"reason={teacher_sum['pure_reasoning']['acc']:.3f} {teacher_sum['pure_reasoning']['by_sub']} | "
        f"bm25_ret={teacher_routed['bm25_top1_retrieval_acc']:.3f} | auto_th={ent_thresholds}",
        flush=True,
    )

    # Snapshot original Wg, Wu, Wd for Rungs 14..22 so we can mask ALL 3 matrices strictly to 0.0 and restore cleanly!
    orig_mlp = {
        r: (
            text_model.layers[r].mlp.gate_proj.weight.detach().clone(),
            text_model.layers[r].mlp.up_proj.weight.detach().clone(),
            text_model.layers[r].mlp.down_proj.weight.detach().clone(),
        )
        for r in rungs
    }

    def _eval_arm(arm_name: str, frac: float, key: str, pick_lowest: bool, do_repair: bool) -> Dict:
        e_del_fracs = []
        max_leak = 0.0
        n_del_total = 0
        for r in rungs:
            sc = v2_scores[r][key].double()
            ord_r = torch.argsort(sc, descending=(not pick_lowest), stable=True)
            k_del = int(round(M * frac))
            D_idx = ord_r[:k_del]
            n_del_total += k_del
            we = saved_scores[r]["write_energy"]
            e_del_fracs.append(float(we[D_idx].sum().item() / we.sum().clamp_min(1e-24).item()))

            Wg0, Wu0, Wd0 = orig_mlp[r]
            D_dev = D_idx.to(device=dev)
            Wg = Wg0.clone(); Wg[D_dev] = 0.0
            Wu = Wu0.clone(); Wu[D_dev] = 0.0
            if do_repair:
                Wd = pure_weight_write_repair_single_rung(Wd0, G_pw_map[r], D_idx, dev=dev, reg_frac=0.05)
            else:
                Wd = Wd0.clone(); Wd[:, D_dev] = 0.0

            # Hard assert 0.0 deleted-neuron leakage!
            leak = max(
                float(Wg[D_dev].abs().max().item()),
                float(Wu[D_dev].abs().max().item()),
                float(Wd[:, D_dev].abs().max().item()),
            ) if k_del > 0 else 0.0
            max_leak = max(max_leak, leak)

            text_model.layers[r].mlp.gate_proj.weight.copy_(Wg)
            text_model.layers[r].mlp.up_proj.weight.copy_(Wu)
            text_model.layers[r].mlp.down_proj.weight.copy_(Wd)

        assert max_leak == 0.0, f"Deleted leak > 0: {max_leak}"

        res_sum, res_items = s1.evaluate_suites_exact(
            text_model, lm_head, tok, suites, dev=dev, dtype=dtype,
            teacher_known_closed_mask=teacher_known_mask, bs=16,
        )
        routed = evaluate_auto_routed_loop(
            text_model, lm_head, tok, suites["closed_book_facts"], res_items["closed_book_facts"],
            search_index, teacher_known_mask, dev=dev, dtype=dtype, ent_thresholds=ent_thresholds,
        )
        m1_kls, _ = eval_m1_five_suite_kl(
            text_model, lm_head, eval_bundle_path, dev=dev, teacher_cache=teacher_kl_cache,
        )

        # Restore exact original weights
        for r in rungs:
            Wg0, Wu0, Wd0 = orig_mlp[r]
            text_model.layers[r].mlp.gate_proj.weight.copy_(Wg0)
            text_model.layers[r].mlp.up_proj.weight.copy_(Wu0)
            text_model.layers[r].mlp.down_proj.weight.copy_(Wd0)

        params_removed = n_del_total * 3 * int(cfg.hidden_size)
        spec_mlp_removed_pct = round(100.0 * frac, 1)
        backbone_non_embed = n_total_params - text_model.embed_tokens.weight.numel()
        non_embed_removed_pct = round(100.0 * params_removed / float(backbone_non_embed), 1)

        # Pick clean operating point at H > 1.00b for one-line summary log
        op_1b = routed["operating_points"].get("H_gt_1.00b", next(iter(routed["operating_points"].values())))
        rsub = res_sum["pure_reasoning"]["by_sub"]
        print(
            f"  [cut={frac*100:4.1f}% | {arm_name:28s}] delE={np.mean(e_del_fracs):.3f} | "
            f"CB_k={res_sum['closed_book_facts']['teacher_known_acc']:.3f} -> "
            f"AutoRoute={op_1b['teacher_known_acc']:.3f} (trig={op_1b['search_trigger_rate']:.2f}) | "
            f"OB_k={res_sum['open_book_facts']['teacher_known_acc']:.3f} | "
            f"Nov={res_sum['open_book_novel']['acc']:.3f} | "
            f"Reas={res_sum['pure_reasoning']['acc']:.3f} (M={rsub['math']:.2f} L={rsub['logic']:.2f} C={rsub['code']:.2f}) | "
            f"KL4={m1_kls.get('all4_mean_kl', -1):.3f}",
            flush=True,
        )
        return dict(
            cut_frac=frac,
            arm=arm_name,
            do_repair=do_repair,
            deleted_leak=max_leak,
            spec_mlp_removed_pct=spec_mlp_removed_pct,
            non_embed_backbone_removed_pct=non_embed_removed_pct,
            params_removed_m=round(params_removed / 1e6, 2),
            mean_write_energy_deleted_frac=round(float(np.mean(e_del_fracs)), 4),
            suites=res_sum,
            auto_routed=routed,
            m1_five_suite_kl=m1_kls,
        )

    sweep = {}
    out_json = os.path.join(out_dir, "rcore_stage2_lookup_core.json")

    for frac in cut_fracs:
        fkey = f"cut_{int(round(frac * 1000))}"
        print(f"\n=== Specialist Rungs 14..22 Cut = {frac*100:.1f}% ({int(round(M*frac))*len(rungs)} neurons stripped) ===", flush=True)
        arms_cfg = [
            ("Baseline_LowestEnergy_Raw", "lowest_energy", True, False),
            ("Baseline_LowestEnergy_PW", "lowest_energy", True, True),
            ("RCore_PureStruct_Raw", "rcore_pure_struct", True, False),
            ("RCore_PureStruct_PW", "rcore_pure_struct", True, True),
            ("RCore_EnergyStruct_Raw", "rcore_energy_struct", True, False),
            ("RCore_EnergyStruct_PW", "rcore_energy_struct", True, True),
            ("Inverted_HingeKO_Raw", "rcore_pure_struct", False, False),
        ]
        sweep[fkey] = {}
        for aname, key, pick_low, do_rep in arms_cfg:
            sweep[fkey][aname] = _eval_arm(aname, frac, key, pick_low, do_rep)

        # Save atomically after EVERY cut fraction!
        payload = dict(
            model_path=model_path,
            map_dir=map_dir,
            device=str(dev),
            gpu_name=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(dev)),
            dtype=str(dtype),
            rungs=list(rungs),
            total_params_b=round(n_total_params / 1e9, 3),
            non_embed_params_b=round((n_total_params - text_model.embed_tokens.weight.numel()) / 1e9, 3),
            specialist_9rung_mlp_params_b=round((len(rungs) * n_mlp_per_rung) / 1e9, 3),
            ent_thresholds=ent_thresholds,
            teacher=dict(suites=teacher_sum, auto_routed=teacher_routed, m1_five_suite_kl=teacher_kl),
            sweep=sweep,
            elapsed_sec=round(time.perf_counter() - t0, 2),
        )
        with open(out_json + ".tmp", "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(out_json + ".tmp", out_json)

    print(f"\n[DONE] Stage 2 saved -> {out_json} ({round(time.perf_counter() - t0, 2)}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["self_test", "cluster_stage2"], default="self_test")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--map_dir", default="/tmp/gpu_scratch/m1_llm/pw_whole_network_tree_qwen35_2b")
    ap.add_argument("--scores_path", default="/tmp/gpu_scratch/m1_llm/rcore_openbook_out/rcore_24rung_pw_scores.pt")
    ap.add_argument("--eval_bundle", default="/tmp/gpu_scratch/m1_llm/eval_bundle.pt")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/m1_llm/rcore_openbook_out")
    args = ap.parse_args()

    if args.mode == "self_test":
        run_local_self_test()
    else:
        run_cluster_stage2(
            model_path=args.model_path,
            map_dir=args.map_dir,
            scores_path=args.scores_path,
            eval_bundle_path=args.eval_bundle,
            out_dir=args.out_dir,
        )


if __name__ == "__main__":
    main()
