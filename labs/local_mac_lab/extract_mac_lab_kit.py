#!/usr/bin/env python3
"""One-Time Local Mac Lab Kit Extractor for `Qwen/Qwen4-35B-A3B` (`extract_mac_lab_kit.py`).

100% ZERO training, ZERO SGD, ZERO Half-A, ZERO Holdout, exact `TF32=False` determinism.
Runs ONCE on a warm GPU with cached `Qwen/Qwen4-35B-A3B` weights (~5-7 min on Colab L4,
< 8 GB peak VRAM, < 18 GB CPU RAM) and exports a permanent ~7-8 GB local kit so ALL
subsequent Reasoning Core invention runs 100% locally on Apple M5 (24 GB RAM) in seconds!

Exported files in `--out_dir`:
  1. `qwen4_backbone_1.81B_bf16.safetensors` (~3.6 GB) + `config.json` + `tokenizer/`:
       Complete frozen non-MoE, non-PLE-table text backbone (embed, 40x Attn/DeltaNet/
       Shared/HyperConnections/Router, hyper_connection_mixer, lm_head). ZERO MoE experts,
       ZERO 20.5B PLE lookup table, ZERO vision encoder!
  2. `gramians_32k_fp32.safetensors` (~2.68 GB):
       Exact fp32 sufficient Gramians (X^T X, X^T Y_smooth) across all 40 rungs over 32,768
       clean diverse tokens (16,384 natural [stories + code + chat + 5-lang] + 16,384
       Symbol-Relabeled entity-blind twins).
  3. `snapshots_4k_bf16.safetensors` (~2.15 GB):
       Stratified 4,096 non-BOS token snapshots (x_in, a_out [Attention Bookmarks],
       y_smooth [56B AnalyticalDoubleSmooth], router top-8 idx/w) across all 40 rungs +
       8,192 Layer-1 PLE 3-gram input/delta pairs for local Mac PLE-free absorption!
  4. `five_prompts_teacher_ref.pt` (~180 MB):
       Exact untouched 56B AND 56B Smooth (`HK_0.35 + NaturalMirror`) top-64 logits,
       logsumexp, per-rung mixed hidden states `L00..L39`, MoE outputs, and Layer-1 PLE
       deltas on our 5 rich, disjoint diagnostic prompts (`diagnostic_prompts_v1.py`).
  5. `kit_manifest.json`:
       Exact metadata, calibration hygiene previews, and 56B sanity scores on the 5 prompts.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
CANVAS_DIR = LAB_DIR / "geometry_canvas"
BOUNDARY_DIR = CANVAS_DIR / "boundary"
SEALED_DIR = CANVAS_DIR / "sealed_exam"
for _p in (str(THIS_DIR), str(CANVAS_DIR), str(BOUNDARY_DIR), str(SEALED_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from diagnostic_prompts_v1 import DIAGNOSTIC_PROMPTS_V1, format_qwen4_prompt  # noqa: E402
from stage_and_probe_qwen4 import (  # noqa: E402
    _atomic_json_save,
    compute_qwen4_ngram_ids,
    load_qwen4_tokenizer,
    load_tensors_by_prefix,
    resolve_device_and_dtype,
    set_exact_det,
    sharded_ngram_gather_multi,
)
from symbol_relativity_physics import apply_symbol_relabel, build_symbol_relabel_map  # noqa: E402
from unified_direct_calculus_core import (  # noqa: E402
    analytical_heat_kernel_child_act,
    compute_child_heat_kernel_scales,
)


# ---------------------------------------------------------------------------
# 1. Clean 4-Domain Diverse Natural Corpus (0 Exam Prompts, 0 Diagnostic Overlap!)
# ---------------------------------------------------------------------------

def _load_clean_stories(n_docs: int = 16) -> Tuple[List[str], str]:
    try:
        from huggingface_hub import hf_hub_download

        p = hf_hub_download(
            repo_id="roneneldan/TinyStories",
            filename="TinyStoriesV2-GPT4-valid.txt",
            repo_type="dataset",
        )
        raw = Path(p).read_text(encoding="utf-8", errors="ignore")
        stories = [s.strip() for s in raw.split("<|endoftext|>") if len(s.strip()) > 320]
        if len(stories) >= n_docs:
            return stories[:n_docs], "tinystories_val"
    except Exception as exc:
        print(f"[kit] TinyStories fetch skipped ({exc}); using procedural stories.", flush=True)

    names = ["Mina", "Theo", "Nora", "Owen", "Lila", "Caleb", "Sora", "Devon", "Tessa", "Jules", "Kira", "Milo"]
    places = ["a cedar workshop", "the corner bakery", "a stone garden", "the upstairs loft", "the boathouse", "the sunlit greenhouse"]
    objs = ["a brass compass", "a stitched notebook", "three glass jars", "a cedar box", "a folded map", "a copper lantern"]
    out: List[str] = []
    for i in range(n_docs):
        a, b = names[i % len(names)], names[(i * 5 + 3) % len(names)]
        pl, ob = places[(i * 3 + 1) % len(places)], objs[(i * 7 + 2) % len(objs)]
        out.append(
            f"Early one morning, {a} walked into {pl} carrying {ob}. {b} had left a short note on the table "
            f"explaining where the spare latches were kept. First, {a} checked the lower shelf because the hinge "
            f"had slipped the previous afternoon. When {b} arrived ten minutes later, they realized the upper crate "
            f"was empty, so they measured both wooden drawers carefully and swapped the mismatched paper tags so "
            f"every container matched the ledger entry on the bench. Afterward, they stepped outside to check the "
            f"rain gauge beside the fence and recorded the level before locking the workshop door."
        )
    return out, "procedural_stories"


def _load_clean_code(n_docs: int = 16) -> Tuple[List[str], str]:
    templates = [
        """def merge_intervals(spans):
    ordered = sorted(spans, key=lambda item: (item[0], item[1]))
    merged = []
    for start, finish in ordered:
        if not merged or start > merged[-1][1]:
            merged.append([start, finish])
        elif finish > merged[-1][1]:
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
    out: List[str] = []
    for i in range(n_docs):
        t = templates[i % len(templates)]
        vp = var_pools[(i // len(templates)) % len(var_pools)]
        t = t.replace("spans", vp[0]).replace("ordered", vp[1]).replace("merged", vp[2])
        t = t.replace("records", vp[3]).replace("buckets", vp[4])
        out.append(f"// module revision {i + 20}\n" + t + f"\n// seed = {(i * 17 + 9) % 97}\n")
    return out, "clean_multilang_code"


def _load_clean_chat_turns(tokenizer: Any, n_docs: int = 16) -> Tuple[List[str], str]:
    """Generic Qwen4 chat-formatted relational/formatting/code dialogue (ZERO exam/diagnostic overlap!)."""
    pairs = [
        (
            "Summarize these three warehouse rules in two bullet points: "
            "(1) Crates over 20 kg go on floor pallets. (2) Glassware requires foam dividers. "
            "(3) All outbound orders must be scanned before 4 PM.",
            "- Heavy crates (>20 kg) must stay on floor pallets, and glassware must use foam dividers.\n"
            "- Every outbound order has to be scanned before 4 PM.",
        ),
        (
            "Convert this comma-separated record into a JSON object with keys name, role, and active:\n"
            "Elena Marsh, archivist, yes",
            "```json\n{\"name\": \"Elena Marsh\", \"role\": \"archivist\", \"active\": true}\n```",
        ),
        (
            "Three trains depart in order: Red leaves before Green, and Blue leaves after Green. "
            "Which train departs first and which departs last?",
            "Red departs first, Green departs second, and Blue departs last.",
        ),
        (
            "Rewrite this sentence in clearer active voice: "
            "'The broken valve was replaced by the night crew before sunrise.'",
            "The night crew replaced the broken valve before sunrise.",
        ),
        (
            "Given items A=12, B=5, C=19, sort them from smallest to largest and give their total.",
            "Sorted from smallest to largest: B (5), A (12), C (19). Their total is 5 + 12 + 19 = 36.",
        ),
        (
            "Read the policy note: 'Visitors must sign the front ledger and wear a yellow badge inside "
            "Building B; laptops are permitted only in Room 204.' Can a visitor bring a laptop into Room 208?",
            "No. According to the policy note, laptops are permitted only in Room 204, not Room 208.",
        ),
        (
            "Explain in two sentences what `seen.add(item)` followed by `if item in seen:` does in Python.",
            "`seen.add(item)` inserts `item` into the set `seen` if it is not already present. "
            "Checking `if item in seen:` immediately afterward will always evaluate to `True` in O(1) average time.",
        ),
        (
            "A bakery has 3 trays with 8 rolls each. They sell 11 rolls in the morning. How many rolls remain?",
            "They start with 3 * 8 = 24 rolls. After selling 11 rolls, 24 - 11 = 13 rolls remain.",
        ),
    ]
    out: List[str] = []
    for i in range(n_docs):
        u1, a1 = pairs[i % len(pairs)]
        u2, a2 = pairs[(i + 3) % len(pairs)]
        msgs = [
            {"role": "user", "content": u1},
            {"role": "assistant", "content": a1},
            {"role": "user", "content": u2},
            {"role": "assistant", "content": a2},
        ]
        try:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, reasoning_effort="off")
        except TypeError:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        out.append(txt)
    return out, "clean_generic_chat"


def _load_clean_multilingual(n_docs: int = 16) -> Tuple[List[str], str]:
    base_docs = [
        "清晨的港口非常安静，木匠林明把三只工具箱依次摆在长桌上。如果蓝色箱子比绿色箱子更重，他就会把蓝色箱子放到最下层的木架上。助手检查了清单后发现，原本放在门边的铁锤已经被移到了窗台下面。于是两人核对了每一件工具的编号，确认所有标签与实物一致后才关上仓库的门。",
        "Cada mañana en el pequeño taller de carpintería, Mateo revisaba las cajas numeradas antes de abrir las ventanas. Si una caja contenía piezas de cobre, debía colocarse a la izquierda del banco principal; si contenía tornillos de acero, iba al estante superior. Al terminar el inventario, comparó sus notas con el cuaderno de Clara y corrigió dos etiquetas.",
        "Dans le petit atelier près de la rivière, Claire rangeait les carnets reliés selon leur couleur et leur taille. Chaque fois qu'un paquet arrivait avant midi, elle vérifiait d'abord l'étiquette extérieure puis notait le numéro dans le registre commun. Lorsque Julien est arrivé avec trois nouveaux dossiers, ils ont déplacé les boîtes légères vers le haut.",
        "Am frühen Morgen sortierte Lukas die Kisten im kleinen Lagerraum neben dem Garten. Jede Kiste mit Glasflaschen musste auf den unteren Tisch gestellt werden, während die leichten Körbe auf das obere Regal gehörten. Nachdem Hannah den Zettel an der Tür gelesen hatte, tauschten sie zwei vertauschte Schilder aus und prüften die Reihenfolge.",
        "Ранним утром в небольшой мастерской у реки Алексей разложил на длинном столе три деревянных ящика и проверил список деталей. Если в ящике лежали медные кольца, его следовало поставить на нижнюю полку, а лёгкие коробки с нитками перенести наверх. Когда пришла Марина, они сверили записи в тетради и исправили наклейки.",
        "朝早く、港の近くの小さな工房で健太は三つの木箱を机の上に並べて中身を確認した。青い箱が赤い箱より重い場合は、青い箱を下の棚に置く決まりになっている。手伝いに来た美咲がメモを読み直すと、入口のそばにあった道具袋が窓際の棚に移されていることに気づいた。",
        "في الصباح الباكر داخل الورشة الصغيرة قرب الحديقة، رتب سامي ثلاثة صناديق خشبية على الطاولة الطويلة وراجع قائمة الأدوات بعناية. إذا كان الصندوق الأزرق أثقل من الصندوق الأخضر، وجب وضعه على الرف السفلي بينما توضع السلال الخفيفة في الأعلى.",
        "在山谷边缘的小图书馆里，管理员每天都会按日期整理新到的书信和地图。凡是盖有红色印章的包裹都要先登记，再交给二楼的修复室。助理先比较了封面的编号，又翻阅了去年的目录，终于确认它们属于同一位航海家的日记。",
    ]
    out: List[str] = []
    for i in range(n_docs):
        out.append(f"{base_docs[i % len(base_docs)]}\n\n{base_docs[(i + 3) % len(base_docs)]}")
    return out, "clean_5script_multilingual"


def _pack_seqs(tokenizer: Any, texts: Sequence[str], n_seqs: int, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ids_rows: List[List[int]] = []
    mask_rows: List[List[int]] = []
    for i in range(n_seqs):
        toks = tokenizer.encode(texts[i % len(texts)], add_special_tokens=False)
        if not toks:
            toks = [int(bos_id)]
        if len(toks) > seq_len:
            toks = toks[:seq_len]
        m = [1] * len(toks)
        if len(toks) < seq_len:
            pad_n = seq_len - len(toks)
            toks = toks + [int(pad_id)] * pad_n
            m = m + [0] * pad_n
        ids_rows.append(toks)
        mask_rows.append(m)
    return torch.tensor(ids_rows, dtype=torch.long), torch.tensor(mask_rows, dtype=torch.long)


# ---------------------------------------------------------------------------
# 2. Export Frozen 1.81B Non-MoE, Non-PLE-Table Backbone
# ---------------------------------------------------------------------------

def export_backbone(cache_dir: Path, wm: Dict[str, str], out_dir: Path, dtype: torch.dtype) -> Dict[str, Any]:
    t0 = time.time()
    keep_keys: List[str] = []
    by_shard: Dict[str, List[str]] = {}
    for k, shard in wm.items():
        if k.startswith("model.visual.") or k.startswith("visual.") or k.startswith("mtp."):
            continue
        if ".mlp.experts." in k:
            continue
        if ".ple." in k:
            continue
        keep_keys.append(k)
        by_shard.setdefault(shard, []).append(k)

    backbone_sd: Dict[str, torch.Tensor] = {}
    n_params = 0
    for shard, keys in sorted(by_shard.items()):
        with safe_open(str(cache_dir / shard), framework="pt", device="cpu") as f:
            for k in keys:
                t = f.get_tensor(k)
                if "A_log" in k or "dt_bias" in k:
                    t = t.float().contiguous()
                else:
                    t = t.to(dtype=dtype).contiguous()
                backbone_sd[k] = t
                n_params += int(t.numel())

    bb_path = out_dir / "qwen4_backbone_1.81B_bf16.safetensors"
    save_safetensors(backbone_sd, str(bb_path))
    bb_gb = bb_path.stat().st_size / (1024 ** 3)

    # Copy config + tokenizer files
    tok_dir = out_dir / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    copied: List[str] = []
    for fname in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "tiktoken.model",
        "tokenization_qwen4.py",
        "encoding_qwen4.py",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "chat_template.jinja",
    ):
        src = cache_dir / fname
        if src.exists():
            dst = out_dir / fname if fname == "config.json" else tok_dir / fname
            shutil.copy2(src, dst)
            if fname == "config.json":
                shutil.copy2(src, tok_dir / fname)
            copied.append(fname)

    meta_tar = out_dir / "meta_and_tokenizer.tar.gz"
    with tarfile.open(meta_tar, "w:gz") as tf:
        if (out_dir / "config.json").exists():
            tf.add(out_dir / "config.json", arcname="config.json")
        for p in sorted(tok_dir.iterdir()):
            tf.add(p, arcname=f"tokenizer/{p.name}")

    info = {
        "file": bb_path.name,
        "n_tensors": len(backbone_sd),
        "params_B": round(n_params / 1e9, 4),
        "size_GB": round(bb_gb, 3),
        "copied_meta": copied,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[kit] Exported backbone: {info['params_B']}B params, {info['size_GB']} GB in {info['elapsed_s']}s", flush=True)
    del backbone_sd
    gc.collect()
    return info


# ---------------------------------------------------------------------------
# 3. Fast Sorted-Expert Smooth/Raw MoE Kernel
# ---------------------------------------------------------------------------

@torch.no_grad()
def _run_sorted_moe(
    experts: Any,
    x_flat: torch.Tensor,          # [N, D] bf16
    top_idx: torch.Tensor,         # [N, K] long
    top_w: torch.Tensor,           # [N, K] fp32/bf16
    smooth: bool,
    s_g: Optional[torch.Tensor] = None,   # [P, C] fp32
    c_gu: Optional[torch.Tensor] = None,  # [P, C] fp32
) -> torch.Tensor:
    N, D = x_flat.shape
    K = top_idx.shape[1]
    P = int(experts.gate_up_proj.shape[0])
    dt = x_flat.dtype

    flat_e = top_idx.reshape(-1)
    flat_w = top_w.reshape(-1).to(dt)
    flat_t = torch.arange(N, device=x_flat.device).unsqueeze(1).expand(N, K).reshape(-1)

    order = torch.argsort(flat_e)
    e_sorted = flat_e[order]
    t_sorted = flat_t[order]
    w_sorted = flat_w[order]

    counts = torch.bincount(e_sorted, minlength=P).tolist()
    out = torch.zeros((N, D), dtype=torch.float32, device=x_flat.device)
    cursor = 0
    for eid in range(P):
        cnt = int(counts[eid])
        if cnt == 0:
            continue
        sl = slice(cursor, cursor + cnt)
        cursor += cnt
        t_e = t_sorted[sl]
        w_e = w_sorted[sl].unsqueeze(-1)
        x_e = x_flat[t_e]
        g_e, u_e = F.linear(x_e, experts.gate_up_proj[eid]).chunk(2, dim=-1)
        if smooth:
            assert s_g is not None and c_gu is not None
            act_e = analytical_heat_kernel_child_act(
                g_e, u_e, s_g[eid], c_gu[eid], gate_mode="natural_mirror_tanh", include_stein_shift=True
            )
        else:
            act_e = F.silu(g_e) * u_e
        y_e = F.linear(act_e, experts.down_proj[eid]) * w_e
        out.index_add_(0, t_e, y_e.float())
    return out.to(dt)


# ---------------------------------------------------------------------------
# 4. Main Single-Pass 40-Rung Extractor
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, required=True)
    ap.add_argument("--suite_path", type=str, default="")  # unused; CLI parity with colab_qwen4
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--per_domain_seqs", type=int, default=16)  # 4 domains * 16 = 64 nat + 64 relab = 128 * 256 = 32,768 tok!
    ap.add_argument("--seq_len", type=int, default=256)
    ap.add_argument("--snap_per_seq", type=int, default=32)     # 128 * 32 = 4,096 snapshots
    ap.add_argument("--micro_batch", type=int, default=16)
    ap.add_argument("--hk_sigma", type=float, default=0.35)
    args = ap.parse_args()

    t_start = time.time()
    set_exact_det()
    torch.set_grad_enabled(False)
    dev, dtype, _ = resolve_device_and_dtype()
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_cfg = json.loads((cache_dir / "config.json").read_text(encoding="utf-8"))
    wm = json.loads((cache_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    text_cfg = Qwen4MoeTextConfig(**raw_cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    tokenizer = load_qwen4_tokenizer(cache_dir)

    R = int(text_cfg.num_hidden_layers)   # 40
    D = int(text_cfg.hidden_size)         # 2048
    HC = int(text_cfg.hc_count)           # 4
    V_sz = int(text_cfg.vocab_size)
    mb = int(args.micro_batch)

    print(
        f"[kit] START | dev={torch.cuda.get_device_name(0) if torch.cuda.is_available() else dev} "
        f"| R={R} D={D} HC={HC} V={V_sz} | hk_sigma={args.hk_sigma}",
        flush=True,
    )

    # 1. Export the frozen 1.81B non-MoE backbone first
    bb_info = export_backbone(cache_dir, wm, out_dir, dtype=dtype)

    # 2. Build clean 4-domain natural + Symbol-Relabeled entity-blind calibration stream (0 exam/diag!)
    pd = int(args.per_domain_seqs)
    T_cal = int(args.seq_len)
    s_docs, s_src = _load_clean_stories(pd)
    c_docs, c_src = _load_clean_code(pd)
    ch_docs, ch_src = _load_clean_chat_turns(tokenizer, pd)
    m_docs, m_src = _load_clean_multilingual(pd)

    nat_blocks = [
        (_pack_seqs(tokenizer, s_docs, pd, T_cal), 0),
        (_pack_seqs(tokenizer, c_docs, pd, T_cal), 1),
        (_pack_seqs(tokenizer, ch_docs, pd, T_cal), 2),
        (_pack_seqs(tokenizer, m_docs, pd, T_cal), 3),
    ]
    ids_nat = torch.cat([b[0][0] for b in nat_blocks], dim=0)     # [64, 256]
    mask_nat = torch.cat([b[0][1] for b in nat_blocks], dim=0)    # [64, 256]
    dom_nat = torch.cat([torch.full((pd,), b[1], dtype=torch.uint8) for b in nat_blocks], dim=0)

    pi_map, pi_stats = build_symbol_relabel_map(tokenizer, V_sz, structural_cutoff=1500, strip_digits=False, seed=2026)
    ids_relab = apply_symbol_relabel(ids_nat, pi_map)
    mask_relab = mask_nat.clone()
    dom_relab = dom_nat.clone()

    ids_cal = torch.cat([ids_nat, ids_relab], dim=0)              # [128, 256]
    mask_cal = torch.cat([mask_nat, mask_relab], dim=0)           # [128, 256]
    is_relab_seq = torch.cat([torch.zeros(ids_nat.shape[0], dtype=torch.uint8), torch.ones(ids_relab.shape[0], dtype=torch.uint8)], dim=0)
    dom_cal = torch.cat([dom_nat, dom_relab], dim=0)
    B_cal = int(ids_cal.shape[0])
    B_nat = int(ids_nat.shape[0])

    # Deterministic stratified snapshot coordinates: `snap_per_seq` valid non-BOS positions per seq
    snap_k = int(args.snap_per_seq)
    snap_seq_idx: List[int] = []
    snap_pos_idx: List[int] = []
    snap_is_relab: List[int] = []
    snap_dom: List[int] = []
    for si in range(B_cal):
        valid_pos = torch.where(mask_cal[si] > 0)[0].tolist()
        valid_pos = [p for p in valid_pos if p >= 1]  # exclude BOS sink
        if len(valid_pos) < snap_k:
            chosen = (valid_pos * ((snap_k // max(len(valid_pos), 1)) + 1))[:snap_k]
        else:
            lin = np.linspace(0, len(valid_pos) - 1, snap_k, dtype=np.int64)
            chosen = [valid_pos[int(j)] for j in lin]
        for p in chosen:
            snap_seq_idx.append(si)
            snap_pos_idx.append(p)
            snap_is_relab.append(int(is_relab_seq[si].item()))
            snap_dom.append(int(dom_cal[si].item()))
    n_snap = len(snap_seq_idx)
    snap_seq_t = torch.tensor(snap_seq_idx, dtype=torch.long)
    snap_pos_t = torch.tensor(snap_pos_idx, dtype=torch.long)

    # Hygiene snippets
    hygiene_snippets = [
        tokenizer.decode(ids_nat[0, :60].tolist(), skip_special_tokens=False),
        tokenizer.decode(ids_relab[0, :60].tolist(), skip_special_tokens=False),
        tokenizer.decode(ids_nat[2 * pd, :80].tolist(), skip_special_tokens=False),
    ]
    print(f"[kit] Calibration stream: B={B_cal}x{T_cal} ({B_nat} nat + {B_nat} relab) | snapshots={n_snap}", flush=True)
    for idx_sn, sn in enumerate(hygiene_snippets):
        print(f"  [cal_preview {idx_sn}] {sn[:160]!r}", flush=True)

    # 3. Tokenize the 5 disjoint rich diagnostic prompts (`prompt + reference_solution`)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    diag_ids_list: List[List[int]] = []
    diag_prompt_lens: List[int] = []
    diag_full_lens: List[int] = []
    for item in DIAGNOSTIC_PROMPTS_V1:
        p_txt = format_qwen4_prompt(tokenizer, item["user"])
        p_toks = tokenizer.encode(p_txt, add_special_tokens=False)
        r_toks = tokenizer.encode(item["reference_solution"], add_special_tokens=False)
        full = p_toks + r_toks
        diag_ids_list.append(full)
        diag_prompt_lens.append(len(p_toks))
        diag_full_lens.append(len(full))
    T_diag = max(diag_full_lens)
    B_diag = len(DIAGNOSTIC_PROMPTS_V1)
    ids_diag = torch.full((B_diag, T_diag), pad_id, dtype=torch.long)
    mask_diag = torch.zeros((B_diag, T_diag), dtype=torch.long)
    for i, toks in enumerate(diag_ids_list):
        ids_diag[i, : len(toks)] = torch.tensor(toks, dtype=torch.long)
        mask_diag[i, : len(toks)] = 1
    print(f"[kit] 5 diagnostic prompts: B={B_diag}x{T_diag} | prompt_lens={diag_prompt_lens} | full_lens={diag_full_lens}", flush=True)

    # 4. Embed all streams on CPU RAM (peak RAM < 10 GB!)
    with torch.no_grad():
        emb_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.embed_tokens.weight"], device=str(dev))
        w_emb = emb_sd["model.language_model.embed_tokens.weight"].to(device=dev, dtype=dtype)
        h_cal = F.embedding(ids_cal.to(dev), w_emb).repeat(1, 1, HC).cpu()           # [128, 256, 8192] bf16
        h_diag_raw = F.embedding(ids_diag.to(dev), w_emb).repeat(1, 1, HC).cpu()    # [5, T_diag, 8192] bf16
        h_diag_sm = h_diag_raw.clone()
        del w_emb, emb_sd
        torch.cuda.empty_cache()

        rotary = q4m.Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device=dev)

        def _make_pe(Bx: int, Tx: int) -> Tuple[torch.Tensor, torch.Tensor]:
            pos = torch.arange(Tx, device=dev).view(1, 1, -1).expand(3, Bx, -1)
            dx0 = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
            pe = rotary(dx0, pos)
            return (pe[0].cpu(), pe[1].cpu())

        pe_cal = _make_pe(B_cal, T_cal)
        pe_diag = _make_pe(B_diag, T_diag)
        del rotary

    def _make_mb_masks(mask_sub: torch.Tensor) -> Tuple[Any, Optional[torch.Tensor]]:
        Bx, Tx = mask_sub.shape
        dx = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
        mk = {"config": text_cfg, "inputs_embeds": dx, "attention_mask": mask_sub.to(dev), "cache": None}
        return create_compression_mask(**mk), create_recurrent_attention_mask(**mk)

    # Allocate CPU output containers
    xtx_nat_all = torch.zeros((R, D, D), dtype=torch.float32)
    xty_nat_all = torch.zeros((R, D, D), dtype=torch.float32)
    xtx_rel_all = torch.zeros((R, D, D), dtype=torch.float32)
    xty_rel_all = torch.zeros((R, D, D), dtype=torch.float32)
    y2_nat_all = torch.zeros((R,), dtype=torch.float32)
    y2_rel_all = torch.zeros((R,), dtype=torch.float32)
    n_tok_nat_total = 0
    n_tok_rel_total = 0

    snap_x_all = torch.empty((R, n_snap, D), dtype=torch.bfloat16)
    snap_a_all = torch.empty((R, n_snap, D), dtype=torch.bfloat16)
    snap_y_all = torch.empty((R, n_snap, D), dtype=torch.bfloat16)
    snap_ridx_all = torch.empty((R, n_snap, 8), dtype=torch.int16)
    snap_rw_all = torch.empty((R, n_snap, 8), dtype=torch.float16)

    diag_sm_h_mix = torch.empty((R, B_diag, T_diag, D), dtype=torch.bfloat16)
    diag_sm_moe = torch.empty((R, B_diag, T_diag, D), dtype=torch.bfloat16)

    ple_l1_trigram_ids: Optional[torch.Tensor] = None
    ple_l1_h_pre_mix: Optional[torch.Tensor] = None
    ple_l1_delta_snap: Optional[torch.Tensor] = None
    ple_l1_diag_delta = torch.zeros((B_diag, T_diag, HC * D), dtype=torch.bfloat16)

    # Load final mixer once at end (we also use it on CPU/GPU for h_mix logging? Even simpler:
    # mean over HC streams `h.unflatten(-1, (HC, D)).mean(-2)` matches the exact residual scale,
    # OR apply final mixer weights after loop; let's record post-layer stream mean `h_stream_mean`
    # AND at L39 apply exact hyper_connection_mixer + lm_head!)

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

        # --- Layer 1 PLE (`20.5B` N-gram table — single shard scan for cal + diag!) ---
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
            ple_helper.eos_token_id = (
                text_cfg.eos_token_id[0] if isinstance(text_cfg.eos_token_id, list) else text_cfg.eos_token_id
            )
            hv, ho, tot = [], [], 0
            for hi in range(ple_helper.ngram_heads):
                sz = q4m._find_nth_prime_after(
                    ple_helper.ngram_vocab_size_base - 1,
                    ple_helper.ple_layer_index * ple_helper.ngram_heads + hi + 1,
                )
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
                (
                    cache_dir / wm[f"{prefix}ple.ple_embedding.ngram_embedding.shard_{sk}.weight"],
                    f"{prefix}ple.ple_embedding.ngram_embedding.shard_{sk}.weight",
                )
                for sk in range(n_parts)
            ]

            ng_ids_cal = compute_qwen4_ngram_ids(ple_helper, ids_cal, conv_mask=mask_cal.bool(), eos_token_id=ple_helper.eos_token_id)
            ng_ids_diag = compute_qwen4_ngram_ids(ple_helper, ids_diag, conv_mask=mask_diag.bool(), eos_token_id=ple_helper.eos_token_id)
            t_ple = time.time()
            print(f"[kit] L{L:02d} gathering 20.5B PLE shards (one-time scan)...", flush=True)
            ng_emb_cal, ng_emb_diag = sharded_ngram_gather_multi(
                [ng_ids_cal, ng_ids_diag],
                [mask_cal.bool(), mask_diag.bool()],
                shard_specs,
                dtype=dtype,
            )
            print(f"[kit] L{L:02d} PLE shards gathered in {time.time() - t_ple:.1f}s", flush=True)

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

            # Save 8,192 (trigram_ids, h_pre_mix, delta_ple) pairs on natural stream for local PLE-free absorber!
            ple_tri_list: List[torch.Tensor] = []
            ple_hpre_list: List[torch.Tensor] = []
            ple_del_list: List[torch.Tensor] = []

            for i0 in range(0, B_cal, mb):
                i1 = min(i0 + mb, B_cal)
                hx = h_cal[i0:i1].to(dev)
                ex = ng_emb_cal[i0:i1].to(dev)
                _, cm_sub = _make_mb_masks(mask_cal[i0:i1])
                delta = _apply_ple_chunk(hx, ex, cm_sub)
                if i0 < B_nat:
                    end_nat = min(i1, B_nat) - i0
                    # Sample 128 evenly spaced positions per natural sequence (64 * 128 = 8,192!)
                    pos_s = torch.linspace(1, T_cal - 1, 128, dtype=torch.long)
                    sub_ids = ids_cal[i0 : i0 + end_nat]  # [b, T]
                    t0_id = sub_ids[:, pos_s]
                    tm1_id = sub_ids[:, (pos_s - 1).clamp_min(0)]
                    tm2_id = sub_ids[:, (pos_s - 2).clamp_min(0)]
                    tri = torch.stack([tm2_id, tm1_id, t0_id], dim=-1).reshape(-1, 3).to(torch.int32)
                    ple_tri_list.append(tri)
                    h_pre_m = hx[:end_nat, pos_s.to(dev)].unflatten(-1, (HC, D)).mean(dim=-2).reshape(-1, D).cpu()
                    ple_hpre_list.append(h_pre_m)
                    ple_del_list.append(delta[:end_nat, pos_s.to(dev)].reshape(-1, HC * D).cpu())
                h_cal[i0:i1] = (hx + delta).cpu()

            ple_l1_trigram_ids = torch.cat(ple_tri_list, dim=0)
            ple_l1_h_pre_mix = torch.cat(ple_hpre_list, dim=0)
            ple_l1_delta_snap = torch.cat(ple_del_list, dim=0)
            del ple_tri_list, ple_hpre_list, ple_del_list

            # Apply PLE to both diagnostic streams and save exact diagnostic PLE delta!
            _, cm_d = _make_mb_masks(mask_diag)
            ex_d = ng_emb_diag.to(dev)
            del_raw_d = _apply_ple_chunk(h_diag_raw.to(dev), ex_d, cm_d)
            del_sm_d = _apply_ple_chunk(h_diag_sm.to(dev), ex_d, cm_d)
            ple_l1_diag_delta = del_sm_d.cpu()
            h_diag_raw = (h_diag_raw.to(dev) + del_raw_d).cpu()
            h_diag_sm = (h_diag_sm.to(dev) + del_sm_d).cpu()

            del ng_emb_cal, ng_emb_diag, ex_d, del_raw_d, del_sm_d
            layer.ple = None

        is_full = layer.layer_type != "linear_attention"

        # --- Pass 1 on calibration stream: Attention Bookmarks + collect m_in + cov_in for exact HK_0.35 ---
        m_in_cal = torch.empty((B_cal, T_cal, D), dtype=dtype)
        a_out_cal = torch.empty((B_cal, T_cal, D), dtype=dtype)
        h_post_a_cal = torch.empty((B_cal, T_cal, HC * D), dtype=dtype)
        cov_in = torch.zeros((D, D), dtype=torch.float64, device=dev)
        n_cov_tok = 0

        for i0 in range(0, B_cal, mb):
            i1 = min(i0 + mb, B_cal)
            hx = h_cal[i0:i1].to(dev)
            pe_sub = (pe_cal[0][i0:i1].to(dev), pe_cal[1][i0:i1].to(dev))
            idx_sub, cm_sub = _make_mb_masks(mask_cal[i0:i1])
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
            if is_full:
                a_out, _ = layer.self_attn(a_in, pe_sub, attention_mask=idx_sub, cache=None)
            else:
                a_out = layer.linear_attn(a_in, cache=None, attention_mask=cm_sub)
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, _, _ = layer.mlp_hyper_connection(h_pa)

            a_out_cal[i0:i1] = a_out.cpu()
            m_in_cal[i0:i1] = m_in.cpu()
            h_post_a_cal[i0:i1] = h_pa.cpu()

            vm = mask_cal[i0:i1].clone()
            vm[:, 0] = 0
            vf = (vm.reshape(-1) > 0).to(dev)
            xv = m_in.reshape(-1, D)[vf].float()
            cov_in.add_((xv.T @ xv).double())
            n_cov_tok += int(xv.shape[0])

        cov_in = (cov_in / float(max(n_cov_tok, 1))).float()

        # Compute exact per-Child Heat-Kernel (sigma=0.35) scales `s_g`, `c_gu` on GPU in ~0.02s!
        g_w, u_w = layer.mlp.experts.gate_up_proj.chunk(2, dim=1)  # each [P, C, D]
        s_g_l, c_gu_l = compute_child_heat_kernel_scales(g_w, u_w, cov_in, sigma=float(args.hk_sigma))
        del g_w, u_w, cov_in

        # --- Pass 2 on calibration stream: Smooth MoE + Gramians + Snapshots ---
        xtx_n = torch.zeros((D, D), dtype=torch.float64, device=dev)
        xty_n = torch.zeros((D, D), dtype=torch.float64, device=dev)
        xtx_r = torch.zeros((D, D), dtype=torch.float64, device=dev)
        xty_r = torch.zeros((D, D), dtype=torch.float64, device=dev)
        y2_n = 0.0
        y2_r = 0.0
        n_n_l = 0
        n_r_l = 0

        y_sm_cal = torch.empty((B_cal, T_cal, D), dtype=dtype)
        ridx_cal = torch.empty((B_cal, T_cal, 8), dtype=torch.int16)
        rw_cal = torch.empty((B_cal, T_cal, 8), dtype=torch.float16)

        for i0 in range(0, B_cal, mb):
            i1 = min(i0 + mb, B_cal)
            h_pa = h_post_a_cal[i0:i1].to(dev)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            _, rw_c, se_c = layer.mlp.gate(m_flat)
            rt_sm = _run_sorted_moe(layer.mlp.experts, m_flat, se_c.long(), rw_c, smooth=True, s_g=s_g_l, c_gu=c_gu_l)
            m_out = (rt_sm + sh_o).view(i1 - i0, T_cal, D)
            h_cal[i0:i1] = (hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)).cpu()

            y_sm_cal[i0:i1] = rt_sm.view(i1 - i0, T_cal, D).cpu()
            ridx_cal[i0:i1] = se_c.view(i1 - i0, T_cal, -1).to(torch.int16).cpu()
            rw_cal[i0:i1] = rw_c.view(i1 - i0, T_cal, -1).to(torch.float16).cpu()

            vm = mask_cal[i0:i1].clone()
            vm[:, 0] = 0
            # Split natural vs relabeled inside micro-batch cleanly
            for bi_local in range(i1 - i0):
                bi = i0 + bi_local
                vf_b = (vm[bi_local] > 0).to(dev)
                xb = m_in[bi_local][vf_b].float()
                yb = rt_sm.view(i1 - i0, T_cal, D)[bi_local][vf_b].float()
                if bi < B_nat:
                    xtx_n.add_((xb.T @ xb).double())
                    xty_n.add_((xb.T @ yb).double())
                    y2_n += float(yb.pow(2).sum().item())
                    n_n_l += int(xb.shape[0])
                else:
                    xtx_r.add_((xb.T @ xb).double())
                    xty_r.add_((xb.T @ yb).double())
                    y2_r += float(yb.pow(2).sum().item())
                    n_r_l += int(xb.shape[0])

        xtx_nat_all[L] = xtx_n.float().cpu()
        xty_nat_all[L] = xty_n.float().cpu()
        xtx_rel_all[L] = xtx_r.float().cpu()
        xty_rel_all[L] = xty_r.float().cpu()
        y2_nat_all[L] = float(y2_n)
        y2_rel_all[L] = float(y2_r)
        if L == 0:
            n_tok_nat_total = n_n_l
            n_tok_rel_total = n_r_l

        snap_x_all[L] = m_in_cal[snap_seq_t, snap_pos_t]
        snap_a_all[L] = a_out_cal[snap_seq_t, snap_pos_t]
        snap_y_all[L] = y_sm_cal[snap_seq_t, snap_pos_t]
        snap_ridx_all[L] = ridx_cal[snap_seq_t, snap_pos_t]
        snap_rw_all[L] = rw_cal[snap_seq_t, snap_pos_t]
        del m_in_cal, a_out_cal, h_post_a_cal, y_sm_cal, ridx_cal, rw_cal

        # --- Pass 3 on 5 Rich Diagnostic Prompts (Untouched 56B + 56B Smooth!) ---
        pe_d = (pe_diag[0].to(dev), pe_diag[1].to(dev))
        idx_d, cm_d = _make_mb_masks(mask_diag)

        for tag_d, h_buf_d, use_sm in (("raw", h_diag_raw, False), ("smooth", h_diag_sm, True)):
            hx = h_buf_d.to(dev)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
            if is_full:
                a_out, _ = layer.self_attn(a_in, pe_d, attention_mask=idx_d, cache=None)
            else:
                a_out = layer.linear_attn(a_in, cache=None, attention_mask=cm_d)
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            _, rw_d, se_d = layer.mlp.gate(m_flat)
            rt_d = _run_sorted_moe(layer.mlp.experts, m_flat, se_d.long(), rw_d, smooth=use_sm, s_g=s_g_l, c_gu=c_gu_l)
            m_out = (rt_d + sh_o).view(B_diag, T_diag, D)
            h_next = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
            if use_sm:
                diag_sm_h_mix[L] = h_next.unflatten(-1, (HC, D)).mean(dim=-2).cpu()
                diag_sm_moe[L] = rt_d.view(B_diag, T_diag, D).cpu()
                h_diag_sm = h_next.cpu()
            else:
                h_diag_raw = h_next.cpu()

        del layer, s_g_l, c_gu_l
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"[kit] L{L:02d}/{R-1} done in {time.time() - tl:.1f}s "
            f"(total {(time.time()-t_start)/60.0:.2f}m | vram_peak={torch.cuda.max_memory_allocated()/1024**3:.2f}GB)",
            flush=True,
        )

    # 5. Final readout logits (top-64 + logsumexp) on the 5 rich diagnostic prompts!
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

    def _compute_topk_ref(h_final: torch.Tensor) -> Dict[str, Any]:
        with torch.no_grad():
            hm = mixer(h_final.to(dev))                        # [5, T_diag, D]
            logits = F.linear(hm, lm_w).float()                # [5, T_diag, V]
            lse = torch.logsumexp(logits, dim=-1)              # [5, T_diag]
            top_v, top_i = torch.topk(logits, 64, dim=-1)      # [5, T_diag, 64]
            # Compute teacher-forced reference solution accuracy & mean NLL per prompt
            per_p: List[Dict[str, Any]] = []
            for pi_idx, item in enumerate(DIAGNOSTIC_PROMPTS_V1):
                p_len = diag_prompt_lens[pi_idx]
                f_len = diag_full_lens[pi_idx]
                # Predict position t from logits at t-1 for t in [p_len, f_len)
                pred_pos = torch.arange(p_len - 1, f_len - 1, device=dev)
                tgt_ids = ids_diag[pi_idx, p_len:f_len].to(dev)
                lp_row = logits[pi_idx, pred_pos] - lse[pi_idx, pred_pos].unsqueeze(-1)
                nll = float(-lp_row[torch.arange(len(tgt_ids), device=dev), tgt_ids].mean().item())
                top1 = logits[pi_idx, pred_pos].argmax(dim=-1)
                top1_acc = float((top1 == tgt_ids).float().mean().item())
                first_pred_str = tokenizer.decode([int(top1[0].item())])
                first_prob = float(lp_row[0, tgt_ids[0]].exp().item())
                per_p.append({
                    "id": item["id"],
                    "ref_nll": round(nll, 4),
                    "ref_top1_match": round(top1_acc, 4),
                    "first_tok_pred": first_pred_str,
                    "first_ref_tok": tokenizer.decode([int(tgt_ids[0].item())]),
                    "first_ref_prob": round(first_prob, 5),
                })
            return {
                "topk_ids": top_i.to(torch.int32).cpu(),
                "topk_logits": top_v.to(torch.float16).cpu(),
                "logsumexp": lse.cpu(),
                "final_h_mix": hm.cpu(),
                "summary": per_p,
            }

    ref_raw = _compute_topk_ref(h_diag_raw)
    ref_sm = _compute_topk_ref(h_diag_sm)

    # 6. Save all 3 remaining kit files cleanly!
    gram_path = out_dir / "gramians_32k_fp32.safetensors"
    save_safetensors(
        {
            "xtx_nat": xtx_nat_all,
            "xty_smooth_nat": xty_nat_all,
            "xtx_relab": xtx_rel_all,
            "xty_smooth_relab": xty_rel_all,
            "y2_nat": y2_nat_all,
            "y2_relab": y2_rel_all,
            "n_tok_nat": torch.tensor([n_tok_nat_total], dtype=torch.int64),
            "n_tok_relab": torch.tensor([n_tok_rel_total], dtype=torch.int64),
        },
        str(gram_path),
    )

    snap_path = out_dir / "snapshots_4k_bf16.safetensors"
    assert ple_l1_trigram_ids is not None and ple_l1_h_pre_mix is not None and ple_l1_delta_snap is not None
    save_safetensors(
        {
            "x_in": snap_x_all,
            "a_out": snap_a_all,
            "y_smooth": snap_y_all,
            "router_idx": snap_ridx_all,
            "router_w": snap_rw_all,
            "is_relab": torch.tensor(snap_is_relab, dtype=torch.uint8),
            "domain_id": torch.tensor(snap_dom, dtype=torch.uint8),
            "ple_l1_trigram_ids": ple_l1_trigram_ids,
            "ple_l1_h_pre_mix": ple_l1_h_pre_mix,
            "ple_l1_delta": ple_l1_delta_snap,
        },
        str(snap_path),
    )

    diag_path = out_dir / "five_prompts_teacher_ref.pt"
    torch.save(
        {
            "prompts": DIAGNOSTIC_PROMPTS_V1,
            "ids_diag": ids_diag,
            "mask_diag": mask_diag,
            "prompt_lens": diag_prompt_lens,
            "full_lens": diag_full_lens,
            "raw_topk_ids": ref_raw["topk_ids"],
            "raw_topk_logits": ref_raw["topk_logits"],
            "raw_logsumexp": ref_raw["logsumexp"],
            "raw_final_h_mix": ref_raw["final_h_mix"],
            "smooth_topk_ids": ref_sm["topk_ids"],
            "smooth_topk_logits": ref_sm["topk_logits"],
            "smooth_logsumexp": ref_sm["logsumexp"],
            "smooth_final_h_mix": ref_sm["final_h_mix"],
            "smooth_rung_h_mix": diag_sm_h_mix,
            "smooth_rung_moe_out": diag_sm_moe,
            "ple_l1_diag_delta": ple_l1_diag_delta,
        },
        diag_path,
    )

    manifest = {
        "status": "ok",
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(dev),
        "dtype": str(dtype),
        "tf32_disabled": True,
        "training_steps": 0,
        "half_a_prompts_seen": 0,
        "holdout_touched": 0,
        "hk_sigma": float(args.hk_sigma),
        "backbone": bb_info,
        "calibration_sources": {"stories": s_src, "code": c_src, "chat": ch_src, "multilingual": m_src},
        "relabel_stats": pi_stats,
        "n_tok_nat": n_tok_nat_total,
        "n_tok_relab": n_tok_rel_total,
        "n_snapshots": n_snap,
        "hygiene_snippets": hygiene_snippets,
        "files_GB": {
            "backbone": round(bb_info["size_GB"], 3),
            "gramians": round(gram_path.stat().st_size / (1024 ** 3), 3),
            "snapshots": round(snap_path.stat().st_size / (1024 ** 3), 3),
            "five_prompts_ref": round(diag_path.stat().st_size / (1024 ** 3), 3),
        },
        "five_prompts_56B_raw_summary": ref_raw["summary"],
        "five_prompts_56B_smooth_summary": ref_sm["summary"],
    }
    _atomic_json_save(manifest, out_dir / "kit_manifest.json")
    print("\n=== LOCAL MAC LAB KIT EXTRACTION COMPLETE ===", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
