#!/usr/bin/env python3
"""Stage 12B: One-Law Reasoning-vs-Trivia Split (`Full-Vocab T=1` vs. `Symbol-Relativity X-Ray`).

100% ZERO training, ZERO SGD, ZERO Half-A, ZERO Holdout, exact `TF32=False` determinism.
Streams `Qwen/Qwen4-35B-A3B` ONE rung at a time on our warm Colab `A100-80GB` (`$0.00` Modal).

Answers four decisive questions in ONE fast single-pass 40-rung run:
  1. Pure Law A (`Full-Vocab T=1` fixing all 3 bugs of Stage 12A's `Z5`):
     - Passes 100% of tokenizer vocabulary tokens at `T=1` (zero `2.7%` blindspot!) using a fast
       single-pass sorted-expert GPU kernel (`~1.5s`/rung for all `150k+` tokens).
     - Fixes `unseen=1.0 -> 0.0`, removes soft norm shrinkage (`BinaryHard`), and tests
       Active-Conditional `T=1` (`E[a_ctx^2 | active] > E[a_stat^2 | active]`, zero `1/V` dilution!).
  2. Pure Law B (`Symbol-Relativity Only`, ZERO `T=1`) & Pure Law C (`Unified Relabeled-vs-T=1`):
     - Applies a script- & whitespace-preserving bijection `pi` to open-class tokens on diverse
       natural text (`prose/wiki + stories + code + 5-lang`), keeping 100% of relational bindings
       while vaporizing 1-word AND multi-word trivia (`"capital" + "France" -> "Paris"`) + `PLE`!
  3. Mental-Math Separability Ablation (`Ablation_MentalMath_NoDigits`):
     - Exact same Law C calibrated with digits mapped to non-numeric symbols — empirically tests
       whether Mental Math separates cleanly from Logic/Open-Book/Tools/Code Trace!
  4. Unsaturated Reasoning Yardstick + Surviving-Trivia Autopsy + True Intrinsic Core Size:
     - Canonical `Half-B` (`per_ring_b=40`, `360` prompts, `max_len=512` fixing NIAH truncation)
     - New `Hard-Reasoning-v1` (`60` genuinely hard zero-trivia prompts)
     - Mean Logit Margin + KL-Divergence to untouched `56B` on every ring
     - Exact Direct-Path Logit Autopsy on `56B`, `LawA3`, `LawB`, and `LawC1`
     - Exact surviving Child `%`, `func_parent_er`, and `eff_rank/r50/r80/r90`!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SEALED_DIR = Path(__file__).resolve().parent
CANVAS_DIR = SEALED_DIR.parent
BOUNDARY_DIR = CANVAS_DIR / "boundary"
for _p in (str(CANVAS_DIR), str(BOUNDARY_DIR), str(SEALED_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hard_reasoning_stress_v1 import build_hard_reasoning_stress_suite  # noqa: E402
from pure_weight_physics_qwen4 import _score_clean_subfamilies  # noqa: E402
from run_qwen4_breakthrough_bets import _score_non_markdown_extra  # noqa: E402
from stage_and_probe_qwen4 import (  # noqa: E402
    _atomic_json_save,
    _score_logits_half_b,
    compute_qwen4_ngram_ids,
    load_qwen4_tokenizer,
    load_tensors_by_prefix,
    resolve_device_and_dtype,
    select_stratified_prompts,
    set_exact_det,
    sharded_ngram_gather_multi,
    tokenize_batch,
)
from symbol_relativity_physics import (  # noqa: E402
    OneLawChildFilter,
    apply_symbol_relabel,
    build_full_vocab_t1_filter,
    build_symbol_relabel_map,
    build_symbol_relativity_filter,
    build_unified_relab_vs_t1_filter,
)
from zero_trivia_physics import compute_cov_effective_rank, compute_spectrum_ranks  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Diverse Generic Multi-Domain Natural Corpus (0 Exam Prompts, 0 Leakage!)
# ---------------------------------------------------------------------------

def _load_tinystories_docs(n_docs: int = 40) -> Tuple[List[str], str]:
    texts: List[str] = []
    try:
        from huggingface_hub import hf_hub_download

        p = hf_hub_download(
            repo_id="roneneldan/TinyStories",
            filename="TinyStoriesV2-GPT4-valid.txt",
            repo_type="dataset",
        )
        raw = Path(p).read_text(encoding="utf-8", errors="ignore")
        stories = [s.strip() for s in raw.split("<|endoftext|>") if len(s.strip()) > 260]
        texts = stories[:n_docs]
        if len(texts) >= min(24, n_docs):
            return texts, "tinystories_val"
    except Exception as exc:
        print(f"[stage12b] TinyStories fetch skipped ({exc}); using procedural stories.", flush=True)

    names = ["Mina", "Theo", "Nora", "Owen", "Lila", "Caleb", "Sora", "Devon", "Tessa", "Jules", "Kira", "Milo"]
    places = ["a quiet cedar workshop", "the small corner bakery", "the stone garden path", "the upstairs attic", "the wooden boathouse", "the sunlit greenhouse"]
    objs = ["a brass compass", "a stitched notebook", "three glass jars", "a cedar box", "a folded paper map", "a small copper lantern"]
    actions = [
        "checked the latch carefully before opening",
        "counted each item twice and wrote the total down",
        "noticed the shelf was tilted and moved the heavier piece",
        "compared the two sketches side by side until the pattern matched",
        "waited for the rain to stop before carrying the crate outside",
        "arranged the tools by size so nothing would roll off the bench",
    ]
    for i in range(n_docs):
        a, b = names[i % len(names)], names[(i * 5 + 3) % len(names)]
        pl, ob = places[(i * 3 + 1) % len(places)], objs[(i * 7 + 2) % len(objs)]
        ac1, ac2 = actions[i % len(actions)], actions[(i * 3 + 2) % len(actions)]
        texts.append(
            f"Early one morning, {a} walked into {pl} carrying {ob}. {b} had left a short note on the table "
            f"explaining where the spare keys were kept. First, {a} {ac1} it, because yesterday the hinge had "
            f"slipped out of place. When {b} arrived ten minutes later, they both realized the first box was empty, "
            f"so they checked the lower drawer instead. Next, {b} {ac2}. Since the heavier jar belonged on the "
            f"bottom shelf, {a} swapped the two labels and confirmed that every label matched the right container."
        )
    return texts, "procedural_stories_fallback"


def _load_wikitext_docs(n_docs: int = 40) -> Tuple[List[str], str]:
    """Load generic encyclopedic prose (exposes natural real-world entity lookups for Law B!)."""
    texts: List[str] = []
    try:
        from datasets import load_dataset

        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation", streaming=True)
        buf: List[str] = []
        buf_len = 0
        for row in ds:
            t = str(row.get("text", "")).strip()
            if not t or t.startswith("= "):
                if buf_len > 360:
                    texts.append(" ".join(buf))
                    buf, buf_len = [], 0
                    if len(texts) >= n_docs:
                        break
                continue
            buf.append(t)
            buf_len += len(t)
            if buf_len > 650:
                texts.append(" ".join(buf))
                buf, buf_len = [], 0
                if len(texts) >= n_docs:
                    break
        if len(texts) >= min(24, n_docs):
            return texts, "wikitext103_val"
    except Exception as exc:
        print(f"[stage12b] wikitext fetch skipped ({exc}); using generic encyclopedia prose fallback.", flush=True)

    # Generic descriptive prose (completely disjoint from Half-B/Holdout prompts!)
    topics = [
        ("The Danube river", "Central and Southeastern Europe", "ten nations including Austria, Hungary, and Romania", "trade corridors and river ports since the Roman Empire", "the Black Sea delta"),
        ("Botanical taxonomy", "Carl Linnaeus in eighteenth-century Uppsala", "binomial Latin nomenclature", "classifying flowering plants by reproductive structures", "modern phylogenetic trees"),
        ("Baroque chamber music", "seventeenth-century Venice and Leipzig", "harpsichord continuo and string ensembles", "counterpoint developed by Antonio Vivaldi and Johann Sebastian Bach", "orchestral concertos"),
        ("Oceanic thermohaline circulation", "the North Atlantic and Southern Ocean", "salinity and temperature gradients", "transporting warm surface water northward toward Scandinavia", "deep abyssal currents"),
        ("Gothic cathedral architecture", "twelfth-century northern France", "pointed arches, ribbed vaults, and flying buttresses", "lifting tall stained-glass clerestory walls above the nave", "Chartres and Amiens"),
        ("Plate tectonics", "oceanic ridges and subduction trenches", "lithospheric plates drifting over the asthenosphere", "forming mountain chains such as the Andes and Himalayas", "seismic and volcanic belts"),
        ("Printing press metallurgy", "fifteenth-century Mainz along the Rhine", "hand-cast lead-tin-antimony movable type", "accelerating the circulation of vernacular books across Europe", "university libraries"),
        ("Atmospheric spectroscopy", "infrared and ultraviolet absorption bands", "measuring molecular transitions in planetary atmospheres", "identifying methane, ozone, and carbon dioxide signatures", "space-borne observatories"),
    ]
    for i in range(n_docs):
        subj, loc, feat, act, endp = topics[i % len(topics)]
        yr = 1710 + (i * 19) % 280
        texts.append(
            f"{subj} has been studied extensively across {loc}, where historians and researchers documented "
            f"the influence of {feat} beginning around {yr}. Early monographs emphasized {act}, while later "
            f"comparative surveys linked regional observations directly to {endp}. Contemporary reference works "
            f"trace how local terminology evolved alongside institutional archives, regional maps, and technical "
            f"treatises preserved in municipal collections throughout the surrounding provinces."
        )
    return texts, "generic_prose_fallback"


def _load_clean_code_docs(n_docs: int = 40) -> Tuple[List[str], str]:
    """Generate diverse, clean multi-language algorithmic code (Python, JS, Rust, C++ — zero exam overlap)."""
    templates = [
        """def merge_intervals(spans):
    ordered = sorted(spans, key=lambda item: (item[0], item[1]))
    merged = []
    for start, finish in ordered:
        if not merged or start > merged[-1][1]:
            merged.append([start, finish])
        else:
            if finish > merged[-1][1]:
                merged[-1][1] = finish
    total_width = sum(hi - lo for lo, hi in merged)
    return merged, total_width

def group_by_bucket(records, width):
    buckets = {}
    for key, val in records:
        slot = val // max(width, 1)
        buckets.setdefault(slot, []).append(key)
    return {k: sorted(v) for k, v in buckets.items()}
""",
        """function shortestPath(adj, origin, target) {
  const queue = [[origin, 0]];
  const visited = new Set([origin]);
  while (queue.length > 0) {
    const [node, dist] = queue.shift();
    if (node === target) return dist;
    const neighbors = adj.get(node) || [];
    for (const nxt of neighbors) {
      if (!visited.has(nxt)) {
        visited.add(nxt);
        queue.push([nxt, dist + 1]);
      }
    }
  }
  return -1;
}
""",
        """struct RingBuffer {
    slots: Vec<i64>,
    head: usize,
    count: usize,
}
impl RingBuffer {
    fn push(&mut self, value: i64) {
        let cap = self.slots.len();
        let idx = (self.head + self.count) % cap;
        self.slots[idx] = value;
        if self.count < cap { self.count += 1; }
        else { self.head = (self.head + 1) % cap; }
    }
    fn sum_active(&self) -> i64 {
        let mut acc = 0;
        for step in 0..self.count {
            acc += self.slots[(self.head + step) % self.slots.len()];
        }
        acc
    }
}
""",
        """#include <vector>
#include <unordered_map>
int longestDistinctWindow(const std::vector<int>& nums) {
    std::unordered_map<int, int> last_seen;
    int left = 0, best = 0;
    for (int right = 0; right < static_cast<int>(nums.size()); ++right) {
        int cur = nums[right];
        if (last_seen.count(cur) && last_seen[cur] >= left) {
            left = last_seen[cur] + 1;
        }
        last_seen[cur] = right;
        int span = right - left + 1;
        if (span > best) best = span;
    }
    return best;
}
""",
    ]
    var_pools = [
        ("spans", "ordered", "merged", "records", "buckets"),
        ("ranges", "sorted_items", "combined", "entries", "groups"),
        ("segments", "ranked", "packed", "events", "bins"),
        ("windows", "aligned", "folded", "packets", "tables"),
    ]
    texts: List[str] = []
    for i in range(n_docs):
        t = templates[i % len(templates)]
        vp = var_pools[(i // len(templates)) % len(var_pools)]
        t = t.replace("spans", vp[0]).replace("ordered", vp[1]).replace("merged", vp[2])
        t = t.replace("records", vp[3]).replace("buckets", vp[4])
        # Vary numeric constants slightly so each sequence is distinct
        t = f"// module revision {i + 10}\n" + t + f"\n// checksum_seed = {(i * 17 + 5) % 97}\n"
        texts.append(t)
    return texts, "clean_multilang_code"


def _load_multilingual_docs(n_docs: int = 40) -> Tuple[List[str], str]:
    """Load clean multi-script natural prose (Chinese, European, Russian, Japanese, Arabic)."""
    # Rich everyday/procedural/relational multilingual paragraphs across all 5 scripts (0 exam overlap!)
    base_docs = [
        # Chinese (zh)
        "清晨的港口非常安静，木匠林明把三只工具箱依次摆在长桌上。如果蓝色箱子比绿色箱子更重，他就会把蓝色箱子放到最下层的木架上。助手检查了清单后发现，原本放在门边的铁锤已经被移到了窗台下面。于是两人核对了每一件工具的编号，确认所有标签与实物一致后才关上仓库的门，沿着石阶走向集市。",
        "在山谷边缘的小图书馆里，管理员每天都会按日期整理新到的书信和地图。凡是盖有红色印章的包裹都要先登记，再交给二楼的修复室。今天上午送来的两卷手稿虽然纸张泛黄，但字迹依然清晰。助理先比较了封面的编号，又翻阅了去年的目录，终于确认它们属于同一位航海家的日记。",
        # Spanish / French / German (eu)
        "Cada mañana en el pequeño taller de carpintería, Mateo revisaba las cajas numeradas antes de abrir las ventanas. Si una caja contenía piezas de cobre, debía colocarse a la izquierda del banco principal; si contenía tornillos de acero, iba al estante superior. Al terminar el inventario, comparó sus notas con el cuaderno de Clara y corrigió dos etiquetas intercambiadas.",
        "Dans le petit atelier près de la rivière, Claire rangeait les carnets reliés selon leur couleur et leur taille. Chaque fois qu'un paquet arrivait avant midi, elle vérifiait d'abord l'étiquette extérieure puis notait le numéro dans le registre commun. Lorsque Julien est arrivé avec trois nouveaux dossiers, ils ont constaté que la deuxième étagère était déjà pleine et ont déplacé les boîtes légères vers le haut.",
        "Am frühen Morgen sortierte Lukas die Kisten im kleinen Lagerraum neben dem Garten. Jede Kiste mit Glasflaschen musste auf den unteren Tisch gestellt werden, während die leichten Körbe auf das obere Regal gehörten. Nachdem Hannah den Zettel an der Tür gelesen hatte, tauschten sie zwei vertauschte Schilder aus und prüften noch einmal die gesamte Reihenfolge.",
        # Russian (ru)
        "Ранним утром в небольшой мастерской у реки Алексей разложил на длинном столе три деревянных ящика и проверил список деталей. Если в ящике лежали медные кольца, его следовало поставить на нижнюю полку, а лёгкие коробки с нитками перенести наверх. Когда пришла Марина, они сравнили записи в тетради, исправили перепутанные наклейки и аккуратно закрыли шкаф.",
        "В тихой библиотеке на окраине города хранитель каждый день сверял новые папки с общим каталогом. Все конверты с зелёной отметкой сначала попадали на стол проверки, а затем переносились в северный зал. После того как помощник нашёл две похожие карты, они сверили даты на полях и убедились, что оба листа относятся к одному и тому же маршруту.",
        # Japanese (jk)
        "朝早く、港の近くの小さな工房で健太は三つの木箱を机の上に並べて中身を確認した。青い箱が赤い箱より重い場合は、青い箱を下の棚に置く決まりになっている。手伝いに来た美咲がメモを読み直すと、入口のそばにあった道具袋が窓際の棚に移されていることに気づいた。二人は番号札を一つずつ照合し、間違いがないことを確かめてから戸を閉めた。",
        "丘の上の小さな資料館では、係員が毎朝届いた封筒と地図を日付順に並べている。緑の印が押された書類は先に台帳へ記入し、そのあと二階の整理室へ運ぶ手順になっている。午前中に届いた二冊の記録帳は表紙が似ていたが、裏面の番号を比べると別の年の記録であることが分かり、正しい棚へ戻された。",
        # Arabic (ar)
        "في الصباح الباكر داخل الورشة الصغيرة قرب الحديقة، رتب سامي ثلاثة صناديق خشبية على الطاولة الطويلة وراجع قائمة الأدوات بعناية. إذا كان الصندوق الأزرق أثقل من الصندوق الأخضر، وجب وضعه على الرف السفلي بينما توضع السلال الخفيفة في الأعلى. وعندما حضرت ليلى، قارنا الملاحظات المكتوبة في الدفتر وصححا بطاقتين متبادلتين قبل إغلاق الباب.",
        "في المكتبة الهادئة عند طرف الحي، كان أمين المكتبة يراجع كل صباح الطرود الجديدة والخرائط المطوية وفق تاريخ وصولها. كل ملف يحمل علامة حمراء يسجل أولاً في الدفتر العام ثم ينقل إلى الغرفة العلوية. وبعد مقارنة الأرقام المكتوبة على الغلاف مع الفهرس القديم، تأكد المساعدان أن الدفترين ينتميان إلى نفس الرحلة البحرية.",
    ]
    texts: List[str] = []
    for i in range(n_docs):
        doc = base_docs[i % len(base_docs)]
        # Rotate paragraph pairings so every sequence is unique and exceeds 128 tokens
        doc2 = base_docs[(i + 3) % len(base_docs)]
        texts.append(f"{doc}\n\n{doc2}")
    return texts, "clean_5script_multilingual"


def _pack_tokenized_seqs(
    tokenizer: Any,
    texts: Sequence[str],
    n_seqs: int,
    seq_len: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    rows: List[List[int]] = []
    masks: List[List[int]] = []
    idx = 0
    while len(rows) < n_seqs and texts:
        t = texts[idx % len(texts)]
        idx += 1
        ids = tokenizer.encode(t, add_special_tokens=False)
        if not ids:
            continue
        # Shift window slightly on wrap so duplicates are avoided
        shift = ((idx // max(len(texts), 1)) * 17) % max(len(ids), 1)
        ids = ids[shift:] + ids[:shift]
        seq = ([int(bos_id)] + [int(x) for x in ids])[:seq_len]
        m = [1] * len(seq)
        if len(seq) < seq_len:
            m += [0] * (seq_len - len(seq))
            seq += [int(pad_id)] * (seq_len - len(seq))
        rows.append(seq)
        masks.append(m)
    return torch.tensor(rows, dtype=torch.long), torch.tensor(masks, dtype=torch.long)


def _build_diverse_natural_batch(
    tokenizer: Any,
    per_domain: int = 32,
    seq_len: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Build `[4*per_domain, seq_len]` balanced natural corpus (stories + wiki + code + 5-lang)."""
    s_docs, s_src = _load_tinystories_docs(n_docs=max(per_domain + 8, 40))
    w_docs, w_src = _load_wikitext_docs(n_docs=max(per_domain + 8, 40))
    c_docs, c_src = _load_clean_code_docs(n_docs=max(per_domain + 8, 40))
    m_docs, m_src = _load_multilingual_docs(n_docs=max(per_domain + 8, 40))

    ids_s, msk_s = _pack_tokenized_seqs(tokenizer, s_docs, per_domain, seq_len)
    ids_w, msk_w = _pack_tokenized_seqs(tokenizer, w_docs, per_domain, seq_len)
    ids_c, msk_c = _pack_tokenized_seqs(tokenizer, c_docs, per_domain, seq_len)
    ids_m, msk_m = _pack_tokenized_seqs(tokenizer, m_docs, per_domain, seq_len)

    ids_all = torch.cat([ids_s, ids_w, ids_c, ids_m], dim=0)
    msk_all = torch.cat([msk_s, msk_w, msk_c, msk_m], dim=0)
    meta = {
        "sources": {"stories": s_src, "wiki": w_src, "code": c_src, "multilingual": m_src},
        "per_domain": int(per_domain),
        "shape": [int(ids_all.shape[0]), int(ids_all.shape[1])],
        "stories_slice": [0, int(per_domain)],
    }
    return ids_all, msk_all, meta


# ---------------------------------------------------------------------------
# 2. Fast Single-Pass Sorted-Expert GPU Engine (Fused Output + Per-Child Stats!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _run_experts_sorted_fused(
    experts: Any,
    x_flat: torch.Tensor,                              # [N, D] on GPU
    se: torch.Tensor,                                  # [N, K] long/int on GPU
    rw: torch.Tensor,                                  # [N, K] on GPU
    alpha_child: Optional[torch.Tensor] = None,        # [P, C] fp32 on GPU
    collect_stats: bool = False,
    valid_mask: Optional[torch.Tensor] = None,         # [N] bool on GPU (for stats exclusion)
    sub_mask: Optional[torch.Tensor] = None,           # [N] bool on GPU (optional subset stats, e.g. Z5 repro!)
) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
    """Execute MoE experts in ONE sorted 256-GEMM pass; optionally collect exact per-Child stats.

    Handles `N = 151,936` (`T=1` full vocab) in ~1.5s per rung on A100-80GB with zero Python-loop bloat!
    """
    N, D = x_flat.shape
    P = int(experts.num_experts)
    C = int(experts.gate_up_proj.shape[1] // 2)
    K = int(se.shape[1])
    dev = x_flat.device
    dtype = x_flat.dtype

    # Fast path when neither alpha_child nor stats are needed
    if alpha_child is None and not collect_stats:
        return experts(x_flat, se, rw), None

    flat_e = se.reshape(-1).long()
    flat_w = rw.reshape(-1).float()
    tok_ids = torch.arange(N, device=dev, dtype=torch.long).repeat_interleave(K)

    order = torch.argsort(flat_e)
    sorted_e = flat_e[order]
    sorted_tok = tok_ids[order]
    sorted_w = flat_w[order]
    counts = torch.bincount(sorted_e, minlength=P).cpu().tolist()

    rt_out = torch.zeros((N, D), device=dev, dtype=dtype)
    sq_sum = torch.zeros((P, C), device=dev, dtype=torch.float64) if collect_stats else None
    act_cnt = torch.zeros((P, C), device=dev, dtype=torch.float64) if collect_stats else None
    max_sq = torch.zeros((P, C), device=dev, dtype=torch.float32) if collect_stats else None
    sub_sq_sum = torch.zeros((P, C), device=dev, dtype=torch.float64) if (collect_stats and sub_mask is not None) else None

    vm_f = valid_mask.bool() if valid_mask is not None else None
    sm_f = sub_mask.bool() if sub_mask is not None else None

    pos = 0
    for eid in range(P):
        cnt = counts[eid]
        if cnt == 0:
            continue
        t_e = sorted_tok[pos : pos + cnt]
        w_e = sorted_w[pos : pos + cnt]
        pos += cnt

        xe = x_flat[t_e]
        gate, up = F.linear(xe, experts.gate_up_proj[eid]).chunk(2, dim=-1)
        act_f = F.silu(gate.float()) * up.float()

        if collect_stats:
            w_act = act_f * w_e.unsqueeze(-1)
            w_sq = w_act.pow(2)
            if vm_f is not None:
                v_e = vm_f[t_e]
                if bool(v_e.any().item()):
                    w_sq_v = w_sq[v_e]
                    sq_sum[eid] = w_sq_v.double().sum(dim=0)
                    act_cnt[eid] = (w_sq_v > 1e-10).double().sum(dim=0)
                    max_sq[eid] = w_sq_v.max(dim=0).values
            else:
                sq_sum[eid] = w_sq.double().sum(dim=0)
                act_cnt[eid] = (w_sq > 1e-10).double().sum(dim=0)
                max_sq[eid] = w_sq.max(dim=0).values

            if sub_sq_sum is not None and sm_f is not None:
                s_e = sm_f[t_e]
                if bool(s_e.any().item()):
                    sub_sq_sum[eid] = w_sq[s_e].double().sum(dim=0)

        if alpha_child is not None:
            act_f = act_f * alpha_child[eid].unsqueeze(0)

        ye = F.linear(act_f.to(dtype), experts.down_proj[eid]) * w_e.to(dtype).unsqueeze(-1)
        rt_out.index_add_(0, t_e, ye)

    stats: Optional[Dict[str, torch.Tensor]] = None
    if collect_stats:
        stats = {"sq_sum": sq_sum, "act_cnt": act_cnt, "max_sq": max_sq}
        if sub_sq_sum is not None:
            stats["sub_sq_sum"] = sub_sq_sum
    return rt_out, stats


@torch.no_grad()
def _compute_parent_func_gram_er(
    experts: Any,
    x_probe: torch.Tensor,                             # [N_p, D]
    alpha_child: Optional[torch.Tensor] = None,        # [P, C]
) -> float:
    P = int(experts.num_experts)
    N_p, D = x_probe.shape
    outs = torch.empty((P, N_p * D), dtype=torch.float32, device=x_probe.device)
    for eid in range(P):
        gate, up = F.linear(x_probe, experts.gate_up_proj[eid]).chunk(2, dim=-1)
        act = F.silu(gate.float()) * up.float()
        if alpha_child is not None:
            act = act * alpha_child[eid].unsqueeze(0)
        ye = F.linear(act.to(x_probe.dtype), experts.down_proj[eid]).float()
        outs[eid] = ye.reshape(-1)
    gram = (outs @ outs.T) / float(N_p)
    return round(compute_cov_effective_rank(gram), 2)


# ---------------------------------------------------------------------------
# 3. Hard-Reasoning-v1 & KL-to-56B Scoring Helpers
# ---------------------------------------------------------------------------

def _score_hard_reasoning_suite(
    logits: torch.Tensor,                              # [N_hard, V] fp32
    prompts_h: Sequence[Dict[str, Any]],
    ans_h: Sequence[Tuple[int, int]],
    tokenizer: Any,
    ref_logits: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    V = int(logits.shape[-1])
    log_p = F.log_softmax(logits.float(), dim=-1)
    p_ref = F.softmax(ref_logits.float(), dim=-1) if ref_logits is not None else None
    log_p_ref = F.log_softmax(ref_logits.float(), dim=-1) if ref_logits is not None else None

    by_sf: Dict[str, List[Dict[str, Any]]] = {}
    all_rows: List[Dict[str, Any]] = []
    for i, pr in enumerate(prompts_h):
        t_raw, t_ls = ans_h[i]
        cands = [t for t in (t_raw, t_ls) if 0 <= t < V]
        if not cands:
            continue
        row_lg = logits[i]
        best_t = max(cands, key=lambda t: float(row_lg[t].item()))
        pred_id = int(torch.argmax(row_lg).item())
        hit = pred_id in cands
        # Margin: best target logit minus best non-target logit
        masked = row_lg.clone()
        for ct in cands:
            masked[ct] = -1e9
        best_other = float(masked.max().item())
        margin = float(row_lg[best_t].item()) - best_other
        prob = float(sum(math.exp(float(log_p[i, ct].item())) for ct in set(cands)))
        kl = 0.0
        if p_ref is not None and log_p_ref is not None:
            kl = float((p_ref[i] * (log_p_ref[i] - log_p[i])).sum().clamp_min(0.0).item())
        rec = {
            "id": pr["id"],
            "subfamily": pr["subfamily"],
            "hit": bool(hit),
            "prob": round(prob, 4),
            "margin": round(margin, 3),
            "kl_to_56b": round(kl, 4),
            "pred_str": tokenizer.decode([pred_id]),
            "target": pr["answer"],
        }
        by_sf.setdefault(pr["subfamily"], []).append(rec)
        all_rows.append(rec)

    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not rows:
            return {"n": 0, "acc": 0.0, "mean_prob": 0.0, "mean_margin": 0.0, "mean_kl_to_56b": 0.0}
        return {
            "n": len(rows),
            "acc": round(float(np.mean([1.0 if r["hit"] else 0.0 for r in rows])), 4),
            "mean_prob": round(float(np.mean([r["prob"] for r in rows])), 4),
            "mean_margin": round(float(np.mean([r["margin"] for r in rows])), 3),
            "mean_kl_to_56b": round(float(np.mean([r["kl_to_56b"] for r in rows])), 4),
        }

    return {
        "overall": _agg(all_rows),
        "by_subfamily": {sf: _agg(rs) for sf, rs in sorted(by_sf.items())},
        "samples": [by_sf[sf][0] for sf in sorted(by_sf.keys()) if by_sf[sf]],
    }


def _compute_kl_by_ring(
    logits: torch.Tensor,                              # [Bb, V]
    ref_logits: torch.Tensor,                          # [Bb, V]
    prompts_b: Sequence[Dict[str, Any]],
) -> Dict[str, float]:
    p_ref = F.softmax(ref_logits.float(), dim=-1)
    log_p_ref = F.log_softmax(ref_logits.float(), dim=-1)
    log_p = F.log_softmax(logits.float(), dim=-1)
    kls = (p_ref * (log_p_ref - log_p)).sum(dim=-1).clamp_min(0.0).cpu().numpy()

    by_r: Dict[str, List[float]] = {}
    for i, pr in enumerate(prompts_b):
        by_r.setdefault(pr["ring"], []).append(float(kls[i]))
    out = {rk: round(float(np.mean(vs)), 4) for rk, vs in sorted(by_r.items())}
    reas_rings = ("ring1a_abstract", "ring1b_openbook", "ring1c_tools_json", "ring2a_math_cot", "ring2b_code_trace")
    reas_vals = [float(kls[i]) for i, pr in enumerate(prompts_b) if pr["ring"] in reas_rings]
    out["reasoning_5ring_kl"] = round(float(np.mean(reas_vals)), 4) if reas_vals else 0.0
    return out


# ---------------------------------------------------------------------------
# 4. Main Single-Pass 40-Rung Stage 12B Driver
# ---------------------------------------------------------------------------

@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, required=True)
    ap.add_argument("--suite_path", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--per_ring_b", type=int, default=40)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--micro_batch", type=int, default=32)
    ap.add_argument("--per_domain_ctx", type=int, default=32)
    ap.add_argument("--ctx_len", type=int, default=128)
    ap.add_argument("--static_vocab_limit", type=int, default=0, help="0 = ALL tokenizer vocab tokens!")
    ap.add_argument("--structural_cutoff", type=int, default=1500)
    args = ap.parse_args()

    t0 = time.time()
    set_exact_det()
    dev, dtype, _ = resolve_device_and_dtype()
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    import transformers.models.qwen4_moe.modeling_qwen4_moe as q4m

    raw_cfg = json.loads((cache_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = Qwen4MoeTextConfig(**raw_cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    wm = json.loads((cache_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    tokenizer = load_qwen4_tokenizer(cache_dir)

    R = int(text_cfg.num_hidden_layers)        # 40
    D = int(text_cfg.hidden_size)              # 2048
    HC = int(text_cfg.hc_count)                # 4
    P = int(text_cfg.num_experts)              # 256
    C = int(text_cfg.moe_intermediate_size)    # 512
    mb = int(args.micro_batch)

    # 1. Load Sealed Half-B (`360` prompts) + New Hard-Reasoning-v1 (`60` prompts) -> combined eval batch!
    _, prompts_b, rings = select_stratified_prompts(Path(args.suite_path), per_ring_a=1, per_ring_b=args.per_ring_b)
    prompts_h = build_hard_reasoning_stress_suite()
    prompts_all = list(prompts_b) + list(prompts_h)
    n_b = len(prompts_b)
    n_h = len(prompts_h)
    ids_ev, mask_ev, last_ev, ans_all = tokenize_batch(tokenizer, prompts_all, max_len=args.max_len)
    ans_b = ans_all[:n_b]
    ans_h = ans_all[n_b:]
    Bev, Tev = ids_ev.shape
    print(
        f"[stage12b] START | dev={torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'} "
        f"dtype={dtype} | Half-B={n_b} + Hard-Reas-v1={n_h} => Eval={Bev}x{Tev} "
        f"(active_tok={int(mask_ev.sum().item())}) | Half-A=0 Holdout=0",
        flush=True,
    )

    # 2. Load Embedder once & determine exact active vocabulary size for Full-Vocab T=1 sweep
    emb_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.embed_tokens.weight"], device=str(dev))
    w_emb = emb_sd["model.language_model.embed_tokens.weight"].to(device=dev, dtype=dtype)
    V_emb = int(w_emb.shape[0])
    V_tok = min(len(tokenizer), V_emb)
    if args.static_vocab_limit > 0 and args.static_vocab_limit < V_tok:
        stat_ids_np = np.linspace(0, V_tok - 1, num=args.static_vocab_limit, dtype=np.int64)
    else:
        stat_ids_np = np.arange(V_tok, dtype=np.int64)
    ids_stat = torch.tensor(stat_ids_np, dtype=torch.long).unsqueeze(1)  # [Bs_v, 1] -> T=1!
    Bs_v = int(ids_stat.shape[0])

    # Mark exact 4,096 stratified indices inside `ids_stat` for zero-cost Stage 12A Z5 reproduction!
    z5_lo = 256
    z5_hi = max(z5_lo + 1, V_tok - 1024)
    z5_mid = min(40000, z5_hi)
    z5_p1 = np.linspace(z5_lo, z5_mid - 1, num=2048, dtype=np.int64)
    z5_p2 = np.linspace(z5_mid, z5_hi - 1, num=2048, dtype=np.int64)
    z5_sub_ids = set(np.unique(np.concatenate([z5_p1, z5_p2])).tolist())
    z5_stat_sub_mask = torch.tensor([int(x) in z5_sub_ids for x in stat_ids_np.tolist()], dtype=torch.bool)
    n_z5_stat = int(z5_stat_sub_mask.sum().item())

    # 3. Build Diverse Natural Context-ON (`X_nat`) + Symbol-Relabeled Twin (`X_relab`) + No-Digits (`X_nodig`)
    ids_nat, mask_nat, nat_meta = _build_diverse_natural_batch(
        tokenizer, per_domain=args.per_domain_ctx, seq_len=args.ctx_len
    )
    Bn, Tn = ids_nat.shape

    t_map = time.time()
    pi_ent, relab_stats = build_symbol_relabel_map(
        tokenizer, vocab_size=V_tok, structural_cutoff=args.structural_cutoff, strip_digits=False, seed=2026
    )
    pi_nodig, nodig_stats = build_symbol_relabel_map(
        tokenizer, vocab_size=V_tok, structural_cutoff=args.structural_cutoff, strip_digits=True, seed=2026
    )
    ids_relab = apply_symbol_relabel(ids_nat, pi_ent)
    # No-Digits calibration uses first half of each domain (`64 x 128 = 8,192` tokens across all 4 domains!)
    pd_half = max(args.per_domain_ctx // 2, 8)
    nd_idx = []
    for d_i in range(4):
        base_i = d_i * args.per_domain_ctx
        nd_idx.extend(range(base_i, base_i + pd_half))
    ids_nodig = apply_symbol_relabel(ids_nat[nd_idx], pi_nodig)
    mask_nodig = mask_nat[nd_idx].clone()
    Bnd, Tnd = ids_nodig.shape

    relabel_preview = []
    for idx_p in (0, args.per_domain_ctx, 2 * args.per_domain_ctx, 3 * args.per_domain_ctx):
        relabel_preview.append({
            "nat": tokenizer.decode(ids_nat[idx_p, 1:48].tolist(), skip_special_tokens=True)[:180],
            "relab": tokenizer.decode(ids_relab[idx_p, 1:48].tolist(), skip_special_tokens=True)[:180],
        })
    print(
        f"[stage12b] Built Symbol-Relabel maps in {time.time()-t_map:.1f}s | V_tok={V_tok} (T=1 full={Bs_v}) | "
        f"permuted={relab_stats['n_permuted']} digits_remapped={nodig_stats['n_digits_remapped']}",
        flush=True,
    )
    for rp in relabel_preview[:3]:
        print(f"  [NAT  ] {rp['nat']!r}", flush=True)
        print(f"  [RELAB] {rp['relab']!r}", flush=True)

    # 4. Variant Roster (10 clean, zero-buffet single-law variants!)
    variant_names: List[str] = [
        "Ref_56B_PLE_ON",
        "Ref_56B_PLE_OFF",
        "Ref_Stage12A_Z5_Repro",
        "LawA1_FullVocab_T1_SoftWiener",
        "LawA2_FullVocab_T1_BinaryHard",
        "LawA3_FullVocab_T1_ActiveCond_Binary",
        "LawB_SymbolRelativity_Only",
        "LawC1_Unified_RelabVsT1_Binary",
        "LawC2_Unified_RelabVsT1_PLE_OFF",
        "Ablation_MentalMath_NoDigits",
    ]
    ple_off_variants = {"Ref_56B_PLE_OFF", "LawC2_Unified_RelabVsT1_PLE_OFF"}
    autopsy_targets = (
        "Ref_56B_PLE_ON",
        "LawA3_FullVocab_T1_ActiveCond_Binary",
        "LawB_SymbolRelativity_Only",
        "LawC1_Unified_RelabVsT1_Binary",
    )

    # Embed all streams onto CPU RAM (peak GPU stays < 12 GB!)
    h_ev0 = F.embedding(ids_ev.to(dev), w_emb).repeat(1, 1, HC).cpu()
    h_nat = F.embedding(ids_nat.to(dev), w_emb).repeat(1, 1, HC).cpu()
    h_relab = F.embedding(ids_relab.to(dev), w_emb).repeat(1, 1, HC).cpu()
    h_nodig = F.embedding(ids_nodig.to(dev), w_emb).repeat(1, 1, HC).cpu()

    # Embed full-vocab T=1 in chunks to keep GPU crisp
    h_stat = torch.empty((Bs_v, 1, HC * D), dtype=dtype, device="cpu")
    for i0 in range(0, Bs_v, 16384):
        i1 = min(i0 + 16384, Bs_v)
        h_stat[i0:i1] = F.embedding(ids_stat[i0:i1].to(dev), w_emb).repeat(1, 1, HC).cpu()

    del w_emb, emb_sd
    torch.cuda.empty_cache()

    streams: Dict[str, torch.Tensor] = {vn: h_ev0.clone() for vn in variant_names}

    # Direct-Path Logit Autopsy accumulators at decision token `last_ev` (for Half-B prompts `0..n_b-1`)
    autopsy_comps = ("embed", "ple_l1", "attn_early", "attn_late", "shared_early", "shared_late", "moe_early", "moe_late")
    autopsy_vecs: Dict[str, Dict[str, torch.Tensor]] = {
        t_vn: {ck: torch.zeros((n_b, HC * D), dtype=torch.float32) for ck in autopsy_comps}
        for t_vn in autopsy_targets
    }
    b_ar_ev = torch.arange(Bev)
    b_ar_b = torch.arange(n_b)
    for t_vn in autopsy_targets:
        autopsy_vecs[t_vn]["embed"] = h_ev0[b_ar_b, last_ev[:n_b]].float().clone()
    del h_ev0

    rotary = q4m.Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device=dev)

    def _make_pe(Bx: int, Tx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(Tx, device=dev).view(1, 1, -1).expand(3, Bx, -1)
        dx0 = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
        pe = rotary(dx0, pos)
        return (pe[0].cpu(), pe[1].cpu())

    pe_ev = _make_pe(Bev, Tev)
    pe_nat = _make_pe(Bn, Tn)
    pe_nd = _make_pe(Bnd, Tnd)
    mb_stat = 1024  # 1024 * 32 heads = 32,768 <= CUDA maxGridSize[1] (65,535) for fla Triton kernels!
    pe_stat_1 = _make_pe(min(mb_stat, Bs_v), 1)
    del rotary

    def _make_mb_masks(mask_sub: torch.Tensor) -> Tuple[Any, Optional[torch.Tensor]]:
        Bx, Tx = mask_sub.shape
        dx = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
        mk = {"config": text_cfg, "inputs_embeds": dx, "attention_mask": mask_sub.to(dev), "cache": None}
        return create_compression_mask(**mk), create_recurrent_attention_mask(**mk)

    # Prebuild static valid masks for calibration streams (exclude BOS pos 0 & padding)
    valid_nat = mask_nat.clone()
    valid_nat[:, 0] = 0
    z5_ctx_sub = torch.zeros_like(valid_nat, dtype=torch.bool)
    z5_ctx_sub[: args.per_domain_ctx] = valid_nat[: args.per_domain_ctx] > 0  # TinyStories slice for Z5 repro
    n_z5_ctx = int(z5_ctx_sub.sum().item())
    n_nat_valid = int((valid_nat > 0).sum().item())

    valid_nd = mask_nodig.clone()
    valid_nd[:, 0] = 0
    n_nd_valid = int((valid_nd > 0).sum().item())

    rung_logs: List[Dict[str, Any]] = []
    gram_audit_rungs = {0, 1, 10, 20, 28, 35, 39}

    # Helper to run attention + MLP + sorted fused stats over a context stream `[Bx, Tx, HC*D]`
    def _step_context_stream_and_stats(
        layer: Any,
        is_full: bool,
        h_buf: torch.Tensor,
        mask_buf: torch.Tensor,
        pe_buf: Tuple[torch.Tensor, torch.Tensor],
        valid_buf: torch.Tensor,
        sub_buf: Optional[torch.Tensor] = None,
        return_xy_sample: bool = False,
    ) -> Tuple[Dict[str, torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        Bx, Tx = mask_buf.shape
        # Step 1: Attention + shared MLP + router on GPU in microbatches; gather m_flat/se/rw/m_inj/hyper_m
        m_list, se_list, rw_list, sh_list, hm_list, minj_list = [], [], [], [], [], []
        for i0 in range(0, Bx, mb):
            i1 = min(i0 + mb, Bx)
            hx = h_buf[i0:i1].to(dev)
            pe_sub = (pe_buf[0][i0:i1].to(dev), pe_buf[1][i0:i1].to(dev))
            idx_sub, cm_sub = _make_mb_masks(mask_buf[i0:i1])
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
            if is_full:
                a_out, _ = layer.self_attn(a_in, pe_sub, attention_mask=idx_sub, cache=None)
            else:
                a_out = layer.linear_attn(a_in, cache=None, attention_mask=cm_sub)
            h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_post_a)
            m_flat = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            _, rw_c, se_c = layer.mlp.gate(m_flat)
            m_list.append(m_flat)
            se_list.append(se_c)
            rw_list.append(rw_c)
            sh_list.append(sh_o)
            hm_list.append(hyper_m.cpu())
            minj_list.append(m_inj.cpu())

        m_all = torch.cat(m_list, dim=0)
        se_all = torch.cat(se_list, dim=0)
        rw_all = torch.cat(rw_list, dim=0)
        sh_all = torch.cat(sh_list, dim=0)
        del m_list, se_list, rw_list, sh_list

        vm_gpu = (valid_buf.reshape(-1) > 0).to(dev)
        sm_gpu = sub_buf.reshape(-1).to(dev) if sub_buf is not None else None
        rt_all, st = _run_experts_sorted_fused(
            layer.mlp.experts, m_all, se_all, rw_all, alpha_child=None, collect_stats=True, valid_mask=vm_gpu, sub_mask=sm_gpu
        )
        assert st is not None

        # Update h_buf cleanly
        tot_o = (rt_all + sh_all).view(Bx, Tx, D).cpu()
        pos_b = 0
        for hm_c, minj_c in zip(hm_list, minj_list):
            bs_c = int(hm_c.shape[0])
            m_c = tot_o[pos_b : pos_b + bs_c]
            h_buf[pos_b : pos_b + bs_c] = hm_c + (m_c.unsqueeze(-2) * minj_c.unsqueeze(-1)).flatten(-2)
            pos_b += bs_c

        x_samp, y_samp = None, None
        if return_xy_sample:
            xv = m_all[vm_gpu]
            yv = rt_all[vm_gpu]
            n_s = min(2048, int(xv.shape[0]))
            x_samp = xv[:n_s].detach().clone()
            y_samp = yv[:n_s].detach().clone()

        del m_all, se_all, rw_all, sh_all, rt_all, tot_o, hm_list, minj_list
        return st, x_samp, y_samp

    # ------------------------------------------------------------------
    # MAIN 40-RUNG STREAMING LOOP
    # ------------------------------------------------------------------
    for L in range(R):
        tl = time.time()
        prefix = f"model.language_model.layers.{L}."
        sd_raw = load_tensors_by_prefix(cache_dir, wm, [prefix], device=str(dev))
        sd_local = {
            k[len(prefix) :]: (v if ("A_log" in k or "dt_bias" in k) else v.to(dtype=dtype))
            for k, v in sd_raw.items()
        }
        del sd_raw

        with torch.device("meta"):
            layer = q4m.Qwen4MoeTextDecoderLayer(text_cfg, layer_idx=L)
        if layer.ple is not None:
            layer.ple.ple_embedding = None
        layer.load_state_dict(sd_local, strict=False, assign=True)
        layer.eval()
        del sd_local

        # --- Layer 1 PLE (`20.5B` static N-gram table) ---
        if layer.ple is not None:
            ple_helper = object.__new__(q4m.Qwen4MoeTextNGramEmbedding)
            ple_helper.layer_idx = L
            ple_helper.ngram_size = text_cfg.ngram_size
            ple_helper.context_len = text_cfg.ngram_size - 1
            ple_helper.heads_per_ngram = text_cfg.heads_per_ngram
            ple_helper.ngram_heads = (text_cfg.ngram_size - 1) * text_cfg.heads_per_ngram
            ple_helper.ple_layer_index = text_cfg.ple_layer_ids.index(L + 1)
            ple_helper.unigram_vocab_size = text_cfg.vocab_size
            ple_helper.ngram_vocab_size_base = text_cfg.ngram_vocab_size_base
            ple_helper.seed = text_cfg.seed
            ple_helper.eos_token_id = text_cfg.eos_token_id[0] if isinstance(text_cfg.eos_token_id, list) else text_cfg.eos_token_id
            hv, ho, tot = [], [], 0
            for hi in range(ple_helper.ngram_heads):
                sz = q4m._find_nth_prime_after(ple_helper.ngram_vocab_size_base - 1, ple_helper.ple_layer_index * ple_helper.ngram_heads + hi + 1)
                hv.append(sz)
                ho.append(tot)
                tot += sz
            lm_key = f"{prefix}ple.ple_embedding.layer_multipliers"
            if lm_key in wm:
                ple_helper.layer_multipliers = load_tensors_by_prefix(cache_dir, wm, [lm_key], exclude_substrings=())[lm_key].cpu().long()
            else:
                ple_helper.layer_multipliers = q4m._build_layer_multipliers(
                    ple_helper.unigram_vocab_size, ple_helper.ngram_size, ple_helper.ple_layer_index, ple_helper.seed
                )
            ple_helper.ngram_heads_vocab_sizes = torch.tensor(hv, dtype=torch.long)
            ple_helper.ngram_heads_offsets = torch.tensor(ho, dtype=torch.long)
            ple_helper._shift_right_ignore_eos = q4m.Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos.__get__(ple_helper)
            n_parts = int(text_cfg.split_ngram_parts)
            shard_specs = [
                (cache_dir / wm[f"{prefix}ple.ple_embedding.ngram_embedding.shard_{sk}.weight"], f"{prefix}ple.ple_embedding.ngram_embedding.shard_{sk}.weight")
                for sk in range(n_parts)
            ]

            ng_ev = compute_qwen4_ngram_ids(ple_helper, ids_ev, conv_mask=mask_ev.bool(), eos_token_id=ple_helper.eos_token_id)
            ng_nat = compute_qwen4_ngram_ids(ple_helper, ids_nat, conv_mask=mask_nat.bool(), eos_token_id=ple_helper.eos_token_id)
            ng_rel = compute_qwen4_ngram_ids(ple_helper, ids_relab, conv_mask=mask_nat.bool(), eos_token_id=ple_helper.eos_token_id)
            ng_nd = compute_qwen4_ngram_ids(ple_helper, ids_nodig, conv_mask=mask_nodig.bool(), eos_token_id=ple_helper.eos_token_id)
            em_ev, em_nat, em_rel, em_nd = sharded_ngram_gather_multi(
                [ng_ev, ng_nat, ng_rel, ng_nd],
                [mask_ev.bool(), mask_nat.bool(), mask_nat.bool(), mask_nodig.bool()],
                shard_specs,
                dtype=dtype,
            )

            ple_m = layer.ple

            def _apply_ple_chunk(hx_c: torch.Tensor, ex_c: torch.Tensor, cm_c: Optional[torch.Tensor]) -> torch.Tensor:
                key_n = ple_m.norm_key(ple_m.key_proj(ex_c)).unflatten(-1, (HC, D))
                val = ple_m.value_proj(ex_c)
                q_n = ple_m.norm_query(hx_c).unflatten(-1, (HC, D))
                gate = (key_n * q_n).sum(dim=-1, keepdim=True) / math.sqrt(D)
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gv = torch.sigmoid(gate) * val.unsqueeze(-2)
                gv_n = ple_m.norm_conv(gv.flatten(-2))
                gv_f = gv.flatten(-2)
                if cm_c is not None:
                    gv_f = gv_f * cm_c.unsqueeze(-1).to(gv_f.dtype)
                    gv_n = gv_n * cm_c.unsqueeze(-1).to(gv_n.dtype)
                return gv_f + ple_m._short_conv(gv_n, None)

            for h_t, ex_t, mk_t in ((h_nat, em_nat, mask_nat), (h_relab, em_rel, mask_nat), (h_nodig, em_nd, mask_nodig)):
                Bx_t = int(h_t.shape[0])
                for i0 in range(0, Bx_t, mb):
                    i1 = min(i0 + mb, Bx_t)
                    hx = h_t[i0:i1].to(dev)
                    _, cm_sub = _make_mb_masks(mk_t[i0:i1])
                    h_t[i0:i1] = (hx + _apply_ple_chunk(hx, ex_t[i0:i1].to(dev), cm_sub)).cpu()

            for vn in variant_names:
                if vn in ple_off_variants:
                    continue
                h_buf = streams[vn]
                for i0 in range(0, Bev, mb):
                    i1 = min(i0 + mb, Bev)
                    hx = h_buf[i0:i1].to(dev)
                    _, cm_sub = _make_mb_masks(mask_ev[i0:i1])
                    d_ple = _apply_ple_chunk(hx, em_ev[i0:i1].to(dev), cm_sub)
                    if vn in autopsy_targets and i0 < n_b:
                        j1 = min(i1, n_b)
                        sub_last = last_ev[i0:j1].to(dev)
                        sub_ar = torch.arange(j1 - i0, device=dev)
                        autopsy_vecs[vn]["ple_l1"][i0:j1] = d_ple[: j1 - i0][sub_ar, sub_last].float().cpu()
                    h_buf[i0:i1] = (hx + d_ple).cpu()
            del em_ev, em_nat, em_rel, em_nd
            layer.ple = None

        is_full = layer.layer_type != "linear_attention"

        # ------------------------------------------------------------------
        # PASS 1: Full-Vocab Isolated `T=1` Sweep (`Bs_v` single tokens, fast fused!)
        # ------------------------------------------------------------------
        m_s_list, se_s_list, rw_s_list, sh_s_list, hm_s_list, minj_s_list = [], [], [], [], [], []
        ones_mb = torch.ones((mb_stat, 1), dtype=torch.long)
        for i0 in range(0, Bs_v, mb_stat):
            i1 = min(i0 + mb_stat, Bs_v)
            B_s = i1 - i0
            hx = h_stat[i0:i1].to(dev)
            pe_s = (pe_stat_1[0][:B_s].to(dev), pe_stat_1[1][:B_s].to(dev))
            idx_s, cm_s = _make_mb_masks(ones_mb[:B_s])
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
            if is_full:
                a_out, _ = layer.self_attn(a_in, pe_s, attention_mask=idx_s, cache=None)
            else:
                a_out = layer.linear_attn(a_in, cache=None, attention_mask=cm_s)
            h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_post_a)
            m_flat = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            _, rw_s, se_s = layer.mlp.gate(m_flat)
            m_s_list.append(m_flat)
            se_s_list.append(se_s)
            rw_s_list.append(rw_s)
            sh_s_list.append(sh_o)
            hm_s_list.append(hyper_m.cpu())
            minj_s_list.append(m_inj.cpu())

        m_s_all = torch.cat(m_s_list, dim=0)
        se_s_all = torch.cat(se_s_list, dim=0)
        rw_s_all = torch.cat(rw_s_list, dim=0)
        sh_s_all = torch.cat(sh_s_list, dim=0)
        del m_s_list, se_s_list, rw_s_list, sh_s_list

        rt_s_all, st_stat = _run_experts_sorted_fused(
            layer.mlp.experts,
            m_s_all,
            se_s_all,
            rw_s_all,
            alpha_child=None,
            collect_stats=True,
            valid_mask=None,
            sub_mask=z5_stat_sub_mask.to(dev),
        )
        assert st_stat is not None
        tot_s = (rt_s_all + sh_s_all).view(Bs_v, 1, D).cpu()
        pos_s = 0
        for hm_c, minj_c in zip(hm_s_list, minj_s_list):
            bs_c = int(hm_c.shape[0])
            m_c = tot_s[pos_s : pos_s + bs_c]
            h_stat[pos_s : pos_s + bs_c] = hm_c + (m_c.unsqueeze(-2) * minj_c.unsqueeze(-1)).flatten(-2)
            pos_s += bs_c
        del m_s_all, se_s_all, rw_s_all, sh_s_all, rt_s_all, tot_s, hm_s_list, minj_s_list

        # ------------------------------------------------------------------
        # PASS 2-4: Diverse Natural (`X_nat`), Symbol-Relabeled (`X_relab`), No-Digits (`X_nodig`)
        # ------------------------------------------------------------------
        st_nat, x_aud, y_aud_raw = _step_context_stream_and_stats(
            layer, is_full, h_nat, mask_nat, pe_nat, valid_nat, sub_buf=z5_ctx_sub, return_xy_sample=True
        )
        st_relab, _, _ = _step_context_stream_and_stats(
            layer, is_full, h_relab, mask_nat, pe_nat, valid_nat, sub_buf=None, return_xy_sample=False
        )
        st_nodig, _, _ = _step_context_stream_and_stats(
            layer, is_full, h_nodig, mask_nodig, pe_nd, valid_nd, sub_buf=None, return_xy_sample=False
        )
        assert x_aud is not None and y_aud_raw is not None

        # ------------------------------------------------------------------
        # COMPUTE ALL PURE ONE-LAW FILTERS FOR RUNG L (ZERO TRAINING, ZERO BUFFET!)
        # ------------------------------------------------------------------
        # Repro of Stage 12A Z5 (TinyStories slice, 4096 vocab slice, unseen=1.0, soft Wiener)
        f_z5_repro = build_full_vocab_t1_filter(
            ctx_sq_sum=st_nat["sub_sq_sum"],
            ctx_active_cnt=(st_nat["sub_sq_sum"] > 1e-9).double(),
            n_ctx_tokens=n_z5_ctx,
            stat_sq_sum=st_stat["sub_sq_sum"],
            stat_active_cnt=(st_stat["sub_sq_sum"] > 1e-9).double(),
            n_stat_tokens=n_z5_stat,
            mode="soft_mean",
            unseen_value=1.0,
        )
        # Pure Law A1/A2/A3 (Full-Vocab T=1 fixing all 3 bugs)
        f_a1 = build_full_vocab_t1_filter(
            st_nat["sq_sum"], st_nat["act_cnt"], n_nat_valid,
            st_stat["sq_sum"], st_stat["act_cnt"], Bs_v,
            mode="soft_mean", unseen_value=0.0,
        )
        f_a2 = build_full_vocab_t1_filter(
            st_nat["sq_sum"], st_nat["act_cnt"], n_nat_valid,
            st_stat["sq_sum"], st_stat["act_cnt"], Bs_v,
            mode="binary_mean", unseen_value=0.0,
        )
        f_a3 = build_full_vocab_t1_filter(
            st_nat["sq_sum"], st_nat["act_cnt"], n_nat_valid,
            st_stat["sq_sum"], st_stat["act_cnt"], Bs_v,
            mode="binary_active_cond", unseen_value=0.0,
        )
        # Pure Law B (Symbol-Relativity ONLY — ZERO T=1!)
        f_b = build_symbol_relativity_filter(
            st_relab["sq_sum"], st_relab["act_cnt"], n_nat_valid,
            st_nat["sq_sum"], n_nat_valid, binary=True,
        )
        # Pure Law C (Unified Symbol-Relabeled Context vs Full-Vocab T=1 — Binary 1.0/0.0!)
        f_c = build_unified_relab_vs_t1_filter(
            st_relab["sq_sum"], st_relab["act_cnt"], n_nat_valid,
            st_stat["sq_sum"], st_stat["act_cnt"], Bs_v, binary=True,
        )
        # Mental-Math Separability Ablation (Law C calibrated with digits stripped!)
        f_nd = build_unified_relab_vs_t1_filter(
            st_nodig["sq_sum"], st_nodig["act_cnt"], n_nd_valid,
            st_stat["sq_sum"], st_stat["act_cnt"], Bs_v, binary=True,
        )

        # Measure exact overlap between LawC (digits ON) and Ablation_NoDigits (digits OFF)
        c_on_mask = f_c.alpha_child > 0.5
        c_nd_mask = f_nd.alpha_child > 0.5
        digit_only_frac = round(float((c_on_mask & (~c_nd_mask)).float().mean().item()), 4)

        filters_by_variant: Dict[str, Optional[torch.Tensor]] = {
            "Ref_56B_PLE_ON": None,
            "Ref_56B_PLE_OFF": None,
            "Ref_Stage12A_Z5_Repro": f_z5_repro.alpha_child,
            "LawA1_FullVocab_T1_SoftWiener": f_a1.alpha_child,
            "LawA2_FullVocab_T1_BinaryHard": f_a2.alpha_child,
            "LawA3_FullVocab_T1_ActiveCond_Binary": f_a3.alpha_child,
            "LawB_SymbolRelativity_Only": f_b.alpha_child,
            "LawC1_Unified_RelabVsT1_Binary": f_c.alpha_child,
            "LawC2_Unified_RelabVsT1_PLE_OFF": f_c.alpha_child,
            "Ablation_MentalMath_NoDigits": f_nd.alpha_child,
        }

        # ------------------------------------------------------------------
        # INTRINSIC CORE SIZE & COMPLEXITY AUDIT ON CLEAN NATURAL PROBE
        # ------------------------------------------------------------------
        _, rw_aud, se_aud = layer.mlp.gate(x_aud)
        y_a2, _ = _run_experts_sorted_fused(layer.mlp.experts, x_aud, se_aud, rw_aud, alpha_child=f_a2.alpha_child)
        y_a3, _ = _run_experts_sorted_fused(layer.mlp.experts, x_aud, se_aud, rw_aud, alpha_child=f_a3.alpha_child)
        y_b, _ = _run_experts_sorted_fused(layer.mlp.experts, x_aud, se_aud, rw_aud, alpha_child=f_b.alpha_child)
        y_c, _ = _run_experts_sorted_fused(layer.mlp.experts, x_aud, se_aud, rw_aud, alpha_child=f_c.alpha_child)

        spec_entry: Dict[str, Any] = {
            "rung": L,
            "keep_frac": {
                "z5_repro": f_z5_repro.keep_frac,
                "law_a1_soft": f_a1.keep_frac,
                "law_a2_bin": f_a2.keep_frac,
                "law_a3_act": f_a3.keep_frac,
                "law_b_symrel": f_b.keep_frac,
                "law_c_unified": f_c.keep_frac,
                "ablation_nodigits": f_nd.keep_frac,
                "digit_only_diff_frac": digit_only_frac,
            },
            "mean_alpha": {
                "z5_repro": f_z5_repro.mean_alpha,
                "law_a1_soft": f_a1.mean_alpha,
                "law_a2_bin": f_a2.mean_alpha,
                "law_a3_act": f_a3.mean_alpha,
                "law_b_symrel": f_b.mean_alpha,
                "law_c_unified": f_c.mean_alpha,
                "ablation_nodigits": f_nd.mean_alpha,
            },
            "unseen_frac_nat": f_a2.unseen_frac,
            "unseen_frac_relab": f_c.unseen_frac,
            "law_b_scale_rn": f_b.scale_factor,
            "raw": compute_spectrum_ranks(y_aud_raw),
            "law_a2": compute_spectrum_ranks(y_a2),
            "law_a3": compute_spectrum_ranks(y_a3),
            "law_b": compute_spectrum_ranks(y_b),
            "law_c": compute_spectrum_ranks(y_c),
        }
        if L in gram_audit_rungs:
            x_g = x_aud[:160]
            spec_entry["func_parent_er"] = {
                "raw": _compute_parent_func_gram_er(layer.mlp.experts, x_g, None),
                "law_a2": _compute_parent_func_gram_er(layer.mlp.experts, x_g, f_a2.alpha_child),
                "law_a3": _compute_parent_func_gram_er(layer.mlp.experts, x_g, f_a3.alpha_child),
                "law_b": _compute_parent_func_gram_er(layer.mlp.experts, x_g, f_b.alpha_child),
                "law_c": _compute_parent_func_gram_er(layer.mlp.experts, x_g, f_c.alpha_child),
            }
        rung_logs.append(spec_entry)
        del x_aud, y_aud_raw, y_a2, y_a3, y_b, y_c, st_stat, st_nat, st_relab, st_nodig

        # ------------------------------------------------------------------
        # PASS 5: Sealed Half-B (`360`) + Hard-Reasoning-v1 (`60`) Eval + Autopsy
        # ------------------------------------------------------------------
        zone = "early" if L < 20 else "late"
        for vn in variant_names:
            h_buf = streams[vn]
            a_ch = filters_by_variant[vn]
            for i0 in range(0, Bev, mb):
                i1 = min(i0 + mb, Bev)
                B_sub = i1 - i0
                hx = h_buf[i0:i1].to(dev)
                pe_sub = (pe_ev[0][i0:i1].to(dev), pe_ev[1][i0:i1].to(dev))
                idx_sub, cm_sub = _make_mb_masks(mask_ev[i0:i1])

                a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
                if is_full:
                    a_out, _ = layer.self_attn(a_in, pe_sub, attention_mask=idx_sub, cache=None)
                else:
                    a_out = layer.linear_attn(a_in, cache=None, attention_mask=cm_sub)
                a_delta_hc = (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
                h_post_a = hyper_a + a_delta_hc

                m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_post_a)
                m_flat = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)

                act_m = (mask_ev[i0:i1].reshape(-1) > 0).to(dev)
                x_act = m_flat[act_m]
                _, rw_a, se_a = layer.mlp.gate(x_act)
                rt_a, _ = _run_experts_sorted_fused(layer.mlp.experts, x_act, se_a, rw_a, alpha_child=a_ch)
                rt_o = torch.zeros_like(m_flat)
                rt_o[act_m] = rt_a

                sh_delta_hc = (sh_o.view(B_sub, Tev, D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
                rt_delta_hc = (rt_o.view(B_sub, Tev, D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
                h_buf[i0:i1] = (hyper_m + sh_delta_hc + rt_delta_hc).cpu()

                if vn in autopsy_targets and i0 < n_b:
                    j1 = min(i1, n_b)
                    n_loc = j1 - i0
                    sub_last = last_ev[i0:j1].to(dev)
                    sub_ar = torch.arange(n_loc, device=dev)
                    autopsy_vecs[vn][f"attn_{zone}"][i0:j1] += a_delta_hc[:n_loc][sub_ar, sub_last].float().cpu()
                    autopsy_vecs[vn][f"shared_{zone}"][i0:j1] += sh_delta_hc[:n_loc][sub_ar, sub_last].float().cpu()
                    autopsy_vecs[vn][f"moe_{zone}"][i0:j1] += rt_delta_hc[:n_loc][sub_ar, sub_last].float().cpu()

        if L % 4 == 0 or L in (1, 19, 20, 39):
            kf = spec_entry["keep_frac"]
            f_er = spec_entry.get("func_parent_er", {})
            print(
                f"[L{L:02d}] {time.time()-tl:4.1f}s | keep%: A2={100*kf['law_a2_bin']:4.1f} "
                f"A3={100*kf['law_a3_act']:4.1f} B={100*kf['law_b_symrel']:4.1f} "
                f"C={100*kf['law_c_unified']:4.1f} ND={100*kf['ablation_nodigits']:4.1f} "
                f"(digDiff={100*kf['digit_only_diff_frac']:4.1f}%) | "
                f"ER: raw={spec_entry['raw']['eff_rank']:.0f} A3={spec_entry['law_a3']['eff_rank']:.0f} "
                f"B={spec_entry['law_b']['eff_rank']:.0f} C={spec_entry['law_c']['eff_rank']:.0f} | "
                f"func_er={f_er}",
                flush=True,
            )

        del layer, f_z5_repro, f_a1, f_a2, f_a3, f_b, f_c, f_nd, filters_by_variant
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # FINAL READOUT, SCORING (`Half-B` + `Hard-Reasoning-v1` + KL) & AUTOPSY
    # ------------------------------------------------------------------
    tail_sd = load_tensors_by_prefix(
        cache_dir,
        wm,
        ["model.language_model.hyper_connection_mixer.", "lm_head.weight"],
        device=str(dev),
    )
    mixer = q4m.Qwen4MoeTextGatedResidual(text_cfg, use_combine=False)
    mixer.load_state_dict(
        {
            k[len("model.language_model.hyper_connection_mixer.") :]: v
            for k, v in tail_sd.items()
            if k.startswith("model.language_model.hyper_connection_mixer.")
        },
        strict=True,
    )
    mixer = mixer.to(device=dev, dtype=dtype).eval()
    lm_w = tail_sd["lm_head.weight"].to(device=dev, dtype=dtype)
    del tail_sd

    variant_results: Dict[str, Any] = {}
    ref_logits_b: Optional[torch.Tensor] = None
    ref_logits_h: Optional[torch.Tensor] = None
    chosen_target_tok: Dict[str, List[int]] = {}

    with torch.no_grad():
        for vn in variant_names:
            h_last = streams[vn][b_ar_ev, last_ev].to(dev)
            h_mix = mixer(h_last.unsqueeze(1)).squeeze(1)
            logits_all = F.linear(h_mix, lm_w).float()
            logits_b = logits_all[:n_b]
            logits_h = logits_all[n_b:]

            if vn == "Ref_56B_PLE_ON":
                ref_logits_b = logits_b.clone()
                ref_logits_h = logits_h.clone()

            res = _score_logits_half_b(logits_b, prompts_b, ans_b, rings, tokenizer)
            res["non_markdown_diag"] = _score_non_markdown_extra(logits_b, prompts_b, ans_b, tokenizer)
            res["clean_subfamilies"] = _score_clean_subfamilies(logits_b, prompts_b, ans_b)
            assert ref_logits_b is not None and ref_logits_h is not None
            res["kl_to_56b_by_ring"] = _compute_kl_by_ring(logits_b, ref_logits_b, prompts_b)
            res["hard_reasoning_v1"] = _score_hard_reasoning_suite(
                logits_h, prompts_h, ans_h, tokenizer, ref_logits=ref_logits_h
            )
            variant_results[vn] = res

            if vn in autopsy_targets:
                V_sz = int(logits_b.shape[-1])
                t_best: List[int] = []
                for i in range(n_b):
                    t_raw, t_ls = ans_b[i]
                    l_r = float(logits_b[i, t_raw].item()) if 0 <= t_raw < V_sz else -1e9
                    l_l = float(logits_b[i, t_ls].item()) if 0 <= t_ls < V_sz else -1e9
                    t_best.append(int(t_ls if l_l > l_r else t_raw))
                chosen_target_tok[vn] = t_best

        # Exact Direct-Path Logit Autopsy on 56B + winning one-law variants
        autopsy_report: Dict[str, Any] = {}
        mixer_f32 = mixer.float()
        lm_w_f32 = lm_w.float()
        eps_fd = 1e-2
        groups = {
            "trivia_ring4": [i for i, p in enumerate(prompts_b) if p["ring"] == "ring4_encyclopedia"],
            "multilingual_trivia": [i for i, p in enumerate(prompts_b) if p["ring"] == "ring5_multilingual" and "trivia" in p.get("subfamily", "")],
            "openbook_ring1b": [i for i, p in enumerate(prompts_b) if p["ring"] == "ring1b_openbook"],
            "logic_ring1a": [i for i, p in enumerate(prompts_b) if p["ring"] == "ring1a_abstract"],
            "math_ring2a": [i for i, p in enumerate(prompts_b) if p["ring"] == "ring2a_math_cot"],
            "code_ring2b": [i for i, p in enumerate(prompts_b) if p["ring"] == "ring2b_code_trace"],
        }
        for t_vn in autopsy_targets:
            h_last_f = streams[t_vn][b_ar_b, last_ev[:n_b]].to(dev, dtype=torch.float32).unsqueeze(1)
            t_ids_v = chosen_target_tok[t_vn]
            comp_logits: Dict[str, torch.Tensor] = {}
            for ck in autopsy_comps:
                v_hc = autopsy_vecs[t_vn][ck].to(dev, dtype=torch.float32).unsqueeze(1)
                d_mix = (mixer_f32(h_last_f + eps_fd * v_hc) - mixer_f32(h_last_f - eps_fd * v_hc)).squeeze(1) / (2.0 * eps_fd)
                lg = F.linear(d_mix, lm_w_f32)
                lg_centered = lg - lg.mean(dim=-1, keepdim=True)
                tgt_push = torch.tensor(
                    [float(lg_centered[i, tid].item()) if 0 <= tid < lg.shape[-1] else 0.0 for i, tid in enumerate(t_ids_v)],
                    dtype=torch.float32,
                )
                comp_logits[ck] = tgt_push
            autopsy_report[t_vn] = {
                gname: {ck: round(float(comp_logits[ck][idxs].mean().item()), 3) for ck in autopsy_comps}
                for gname, idxs in groups.items()
                if idxs
            }
        del mixer_f32, lm_w_f32

    def _mean_fn(fn) -> float:
        return round(float(np.mean([fn(e) for e in rung_logs])), 4)

    complexity_summary = {
        "mean_keep_frac": {
            k: _mean_fn(lambda e, kk=k: e["keep_frac"][kk])
            for k in rung_logs[0]["keep_frac"].keys()
        },
        "mean_eff_rank": {
            k: _mean_fn(lambda e, kk=k: e[kk]["eff_rank"])
            for k in ("raw", "law_a2", "law_a3", "law_b", "law_c")
        },
        "mean_r80": {
            k: _mean_fn(lambda e, kk=k: e[kk]["r80"])
            for k in ("raw", "law_a2", "law_a3", "law_b", "law_c")
        },
        "mean_unseen_frac_nat": _mean_fn(lambda e: e["unseen_frac_nat"]),
        "mean_unseen_frac_relab": _mean_fn(lambda e: e["unseen_frac_relab"]),
        "mean_law_b_scale_rn": _mean_fn(lambda e: e["law_b_scale_rn"]),
        "func_parent_er_sampled_rungs": {
            str(e["rung"]): e["func_parent_er"] for e in rung_logs if "func_parent_er" in e
        },
    }

    report = {
        "status": "ok",
        "method": "stage12b_one_law_split_full_vocab_t1_vs_symbol_relativity_ZERO_SGD",
        "training_steps": 0,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "dtype": str(dtype),
        "tf32_disabled": True,
        "half_a_prompts_seen": 0,
        "holdout_touched": 0,
        "eval_counts": {"half_b": n_b, "hard_reasoning_v1": n_h, "max_len": int(args.max_len)},
        "static_vocab_n": Bs_v,
        "nat_corpus_meta": nat_meta,
        "relabel_stats": relab_stats,
        "nodigits_stats": nodig_stats,
        "relabel_preview": relabel_preview,
        "complexity_summary": complexity_summary,
        "surviving_trivia_autopsy": autopsy_report,
        "rung_logs": rung_logs,
        "variants": variant_results,
    }
    out_path = out_dir / "stage12b_one_law_split_half_b.json"
    _atomic_json_save(report, out_path)

    print(f"\n=== STAGE 12B COMPLETE ({report['elapsed_min']} min) -> {out_path} ===", flush=True)
    print("\n--- INTRINSIC CORE SIZE & COMPLEXITY SUMMARY ---", flush=True)
    print(json.dumps(complexity_summary, indent=2), flush=True)
    print("\n--- SURVIVING-TRIVIA DIRECT-PATH AUTOPSY ---", flush=True)
    print(json.dumps(autopsy_report, indent=2), flush=True)
    print("\n--- HALF-B (360) + HARD-REASONING-V1 (60) SCORECARD (0 HOLDOUT, 0 SGD) ---", flush=True)
    for vn, vd in variant_results.items():
        s = vd["summary"]
        cs = vd["clean_subfamilies"]
        b = vd["by_ring"]
        hr = vd["hard_reasoning_v1"]["overall"]
        kl_r = vd["kl_to_56b_by_ring"]["reasoning_5ring_kl"]
        print(
            f"  {vn:38s} | REAS={100*s['reasoning_5ring']['acc']:5.1f}% (m={s['reasoning_5ring']['mean_margin']:+4.1f} kl={kl_r:.2f}) "
            f"HARD={100*hr['acc']:5.1f}% (m={hr['mean_margin']:+4.1f}) "
            f"[L={100*b['ring1a_abstract']['acc']:3.0f} OB={100*b['ring1b_openbook']['acc']:3.0f} "
            f"T={100*b['ring1c_tools_json']['acc']:3.0f} M={100*b['ring2a_math_cot']['acc']:3.0f} "
            f"C={100*b['ring2b_code_trace']['acc']:3.0f}] | CF={100*s['twins_counterfactual_openbook']['acc']:5.1f}% | "
            f"TRIV={100*s['trivia_ring4']['acc']:5.1f}% (m={s['trivia_ring4']['mean_margin']:+5.1f} tw={100*s['twins_closed_book_trivia']['acc']:5.1f}%) | "
            f"ML={100*cs['multilingual_openbook']['acc']:3.0f}/{100*cs['multilingual_trivia']['acc']:3.0f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
