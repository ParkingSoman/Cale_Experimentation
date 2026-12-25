#!/usr/bin/env python3
"""Stage 0 (Zero-Overlap Gate) + Stage 1 (Deep T0 vs 1D/2D/3D/Atlas/DeltaF Audit) (`merge_6b_vector_audit.py`).

Pure-CPU (`< 15s`, `det == 0.0`), zero GPU needed!
  --self-test / --check-overlap :
    Decodes ALL `305` dye/pullback traces (`86` diverse_8pillar_v1 + `93` clean_dye_p1to8_v1 +
    `14` philo_eos14 + `112` philo_v5) + auxiliary calibration prompts (`GENERIC_DRIFT_PROMPTS`,
    `GENERIC_EPISTEMIC_PAIRS`, `TransPair25`), and verifies **ZERO** 6-gram body, **ZERO** 5-gram
    user, **ZERO** content-word 3-gram, **ZERO** entity/filename/number, and **ZERO** tool-name
    overlap against ALL eval suites: `V1-V12`, `X1-X6`, `G1-G6`, `Micro18`, `HT1-HT6`, `C1/C2`.
    Writes `HYPERLAB_OUT/merge_6b_vector/zero_overlap_attestation.json`.

  --audit-t0 :
    Reconstructs `T0`'s exact `25%` (`32,768` ch/L, floor `4`/expert) neuron mask from
    `vault_69babafcc456/L00..39.npz` and cross-audits it against:
      1) 8 Angle Species (`000_Pure3D`..`111_Pure1D`), signed `cos_ud/cos_gu/cos_gd` (Erasers vs Amplifiers),
         and `3D_3sig` (`13.81%` = `4.45B` dense MoE),
      2) Vector-Region Atlas (`out_pkP/L/CJK`, `p1d_top1_z`, `hb_flag`, `push_endthink/toolcall/imend`),
      3) Participation Ratio (`PR`) & raw energy (`e2`) dominance (`010_2D_GU` quadratic spikes),
      4) Exact `T0` waste budget (CJK + Hell-Bent + R-spikes) & depth profile,
      5) `transition_xray_v1_deltaf.npz` mind-changing `Delta_F` geometry & `L00-L08` drift cliff.
    Writes `HYPERLAB_OUT/merge_6b_vector/audit_t0_geometry_v1.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

OUT_DIR = HYPERLAB_OUT / "merge_6b_vector"
DEFAULT_TOK_JSON = DECOMP_DIR.parent / "local_mac_lab/kit/tokenizer/tokenizer-compat/tokenizer.json"
NT_FAST = DECOMP_DIR / "out/neuron_tree/nt_fast"
TOPIA_GAUNTLET = Path.home() / "topia" / "eval" / "real_world_gauntlet.py"

STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "have", "will", "your", "what",
    "when", "then", "only", "into", "must", "each", "they", "are", "not", "all", "can",
    "you", "use", "one", "two", "three", "four", "return", "exact", "answer", "briefly",
    "find", "give", "using", "both", "does", "whether", "which", "where", "how", "why",
    "show", "explain", "report", "write", "read", "verify", "check", "value", "values",
    "int", "str", "float", "bool", "none", "list", "dict", "def", "self", "true", "false",
}


def _load_decoder(tok_path: Path = DEFAULT_TOK_JSON) -> Dict[int, str]:
    tok_data = json.loads(tok_path.read_text(encoding="utf-8"))
    id2tok = {int(v): str(k) for k, v in tok_data["model"]["vocab"].items()}
    for at in tok_data.get("added_tokens", []):
        id2tok[int(at["id"])] = str(at["content"])
    return id2tok


def _decode_ids(ids: List[int], id2tok: Dict[int, str]) -> str:
    return "".join(id2tok.get(int(i), "") for i in ids).replace("Ġ", " ").replace("Ċ", "\n").replace("ĉ", "\t")


def _strip_system(txt: str) -> str:
    return re.sub(r"<\|im_start\|>system.*?<\|im_end\|>", " ", txt, flags=re.S)


def _extract_user_turns(txt: str) -> str:
    return "\n".join(re.findall(r"<\|im_start\|>user\s*(.*?)<\|im_end\|>", txt, flags=re.S))


def _tok_words(s: str) -> List[str]:
    s_clean = re.sub(r"<\|[^|]+\|>", " ", s.lower())
    s_clean = re.sub(r"</?(?:think|tool_call|tool_response|function|parameter|tools)[^>]*>", " ", s_clean)
    return re.findall(r"[a-z0-9_./:-]{2,}", s_clean)


def _content_words(s: str) -> List[str]:
    return [w for w in _tok_words(s) if len(w) >= 3 and w not in STOPWORDS]


# =============================================================================
# Stage 0: Automated Zero-Overlap Contamination Gate
# =============================================================================

def run_zero_overlap_audit(
    *, save: bool = True, extra_traces: tuple[tuple[str, str, str], ...] = (),
) -> Dict[str, Any]:
    t0 = time.monotonic()
    id2tok = _load_decoder()

    # 1. Load all 305 dye & pullback traces
    cal_docs: List[Tuple[str, str, str, str]] = []  # (source, tid, body_no_sys, user_only)
    d1 = json.loads((NT_FAST / "pillar8_uoi/diverse_8pillar_v1.json").read_text(encoding="utf-8"))
    for t in d1["bright_trails"]:
        txt = _decode_ids(t["ids"], id2tok)
        cal_docs.append(("diverse_8pillar_v1", str(t.get("id", "")), _strip_system(txt), _extract_user_turns(txt)))

    d2 = json.loads((NT_FAST / "trails/clean_dye_p1to8_v1.json").read_text(encoding="utf-8"))
    for t in d2["trails"]:
        txt = _decode_ids(t["ids"], id2tok)
        cal_docs.append(("clean_dye_p1to8_v1", str(t.get("id", "")), _strip_system(txt), _extract_user_turns(txt)))

    p14 = json.loads((NT_FAST / "trails/philo_eos14_n14.json").read_text(encoding="utf-8"))
    for i, t in enumerate(p14.get("trails", [])):
        if isinstance(t, list):
            txt = _decode_ids(t, id2tok)
            cal_docs.append(("philo_eos14", f"eos14_{i}", _strip_system(txt), _extract_user_turns(txt)))
        elif isinstance(t, dict):
            txt = _decode_ids(t["ids"], id2tok) if "ids" in t else str(t.get("prompt", ""))
            cal_docs.append(("philo_eos14", str(t.get("id", f"eos14_{i}")), _strip_system(txt), _extract_user_turns(txt) or str(t.get("prompt", ""))))

    p5 = json.loads((NT_FAST / "trails/philo_v5_n112_T512.json").read_text(encoding="utf-8"))
    for i, pr in enumerate(p5.get("prompts", [])):
        s = str(pr)
        cal_docs.append(("philo_v5", f"philo5_{i}", s, s))

    # Auxiliary calibration prompts (drift + epistemic contrast + transition pairs)
    from .neuron_angle_drift_and_anatomy_lab import GENERIC_DRIFT_PROMPTS
    from .removed_neuron_confidence_lab import GENERIC_EPISTEMIC_PAIRS
    from .transition_microscope_lab import build_transition_pairs

    for i, p in enumerate(GENERIC_DRIFT_PROMPTS):
        cal_docs.append(("aux_drift", f"drift_{i}", p, p))
    for i, (a, b) in enumerate(GENERIC_EPISTEMIC_PAIRS):
        cal_docs.append(("aux_epist", f"epist_{i}", f"{a}\n{b}", f"{a}\n{b}"))
    for tp in build_transition_pairs():
        s = f"{tp.get('state_a', '')}\n{tp.get('state_b', '')}\n{tp.get('prompt_a', '')}\n{tp.get('prompt_b', '')}"
        cal_docs.append(("aux_trans25", str(tp["id"]), s, s))

    cal_docs.extend(("additional", tid, body, user) for tid, body, user in extra_traces)

    # Build indices
    body_6: Dict[Tuple[str, ...], Set[Tuple[str, str]]] = {}
    user_5: Dict[Tuple[str, ...], Set[Tuple[str, str]]] = {}
    user_c3: Dict[Tuple[str, ...], Set[Tuple[str, str]]] = {}
    dye_tools: Set[str] = set()
    dye_full_lower = []

    for src, tid, body, usr in cal_docs:
        dye_full_lower.append((src, tid, body.lower()))
        for fn in re.findall(r"<function=([a-zA-Z0-9_\-]+)>", body):
            dye_tools.add(fn.lower())
        ws = _tok_words(body)
        for i in range(len(ws) - 5):
            body_6.setdefault(tuple(ws[i : i + 6]), set()).add((src, tid))
        uws = _tok_words(usr)
        for i in range(len(uws) - 4):
            user_5.setdefault(tuple(uws[i : i + 5]), set()).add((src, tid))
        if src in ("diverse_8pillar_v1", "clean_dye_p1to8_v1", "additional"):
            cws = _content_words(usr)
            for i in range(len(cws) - 2):
                user_c3.setdefault(tuple(cws[i : i + 3]), set()).add((src, tid))

    # 2. Load ALL eval suites: V1-V12, X1-X6, G1-G6, Micro18, HT1-HT6, C1/C2
    import nt_caveman_eval
    from . import circuit_microscope as cm
    from . import purify_target_lab as ptl
    from . import transition_microscope_lab as tml
    from .cross_pillar_holdout import build_cross_pillar_suite

    eval_items: List[Tuple[str, str, str]] = []
    for t in nt_caveman_eval.build_caveman_suite_v2():
        parts = [t.get("prompt", ""), t.get("system", "")]
        for k, v in (t.get("files") or {}).items():
            parts.append(f"{k}: {v}")
        for k, v in (t.get("web_pages") or {}).items():
            parts.append(f"{k}: {v}")
        eval_items.append(("V1-V12", t["id"], "\n".join(str(x) for x in parts)))

    for t in build_cross_pillar_suite():
        parts = [t.get("prompt", "")]
        for k, v in (t.get("files") or {}).items():
            parts.append(f"{k}: {v}")
        wi = t.get("web_index")
        wdocs = getattr(wi, "docs", wi) if wi is not None else []
        for pg in (wdocs or []):
            if isinstance(pg, dict):
                parts.append(f"{pg.get('title', '')} {pg.get('snippet', '')} {pg.get('body', '')}")
        eval_items.append(("X1-X6", t["id"], "\n".join(str(x) for x in parts)))

    for p in cm.build_3axis_probes():
        eval_items.append(("Micro18", p["id"], f"{p.get('prompt', '')}\n{p.get('messages', '')}"))

    ht_probes = [
        getattr(ptl, nm)
        for nm in dir(ptl)
        if isinstance(getattr(ptl, nm), list)
        and getattr(ptl, nm)
        and isinstance(getattr(ptl, nm)[0], dict)
        and getattr(ptl, nm)[0].get("id") == "HT1"
    ][0]
    for p in ht_probes:
        eval_items.append(("HT1-HT6", p["id"], f"{p['q']} {p.get('leak', '')}"))

    for p in tml.build_lockup_patch_probes():
        if p["id"].startswith("C"):
            eval_items.append(("CodeBreak", p["id"], str(p.get("messages", p.get("prompt", "")))))

    if TOPIA_GAUNTLET.exists():
        eval_items.append(("Topia_G1-G6", "real_world_gauntlet.py", TOPIA_GAUNTLET.read_text(encoding="utf-8")))

    # 3. Check n-gram overlaps
    hits_body6: List[Dict[str, Any]] = []
    hits_user5: List[Dict[str, Any]] = []
    hits_c3: List[Dict[str, Any]] = []
    for suite, eid, etxt in eval_items:
        ews = _tok_words(etxt)
        h6 = [(" ".join(ews[i : i + 6]), sorted(body_6[tuple(ews[i : i + 6])])[:2]) for i in range(len(ews) - 5) if tuple(ews[i : i + 6]) in body_6]
        h5 = [(" ".join(ews[i : i + 5]), sorted(user_5[tuple(ews[i : i + 5])])[:2]) for i in range(len(ews) - 4) if tuple(ews[i : i + 5]) in user_5]
        cws = _content_words(etxt)
        hc3 = [(" ".join(cws[i : i + 3]), sorted(user_c3[tuple(cws[i : i + 3])])[:2]) for i in range(len(cws) - 2) if tuple(cws[i : i + 3]) in user_c3]
        if h6:
            hits_body6.append(dict(suite=suite, id=eid, count=len(h6), sample=h6[:3]))
        if h5:
            hits_user5.append(dict(suite=suite, id=eid, count=len(h5), sample=h5[:3]))
        if hc3:
            hits_c3.append(dict(suite=suite, id=eid, count=len(hc3), sample=hc3[:3]))

    # 4. Check specific eval entities / filenames / numbers & eval tool names!
    eval_entities = [
        # V1-V12
        "vektor", "kestrel", "mossbridge", "eritrea", "asmara", "8473", "5216370", "5244787",
        "stock.csv", "shipments.csv", "test_pricing", "apply_discounts", "events.tsv", "boreal",
        # X1-X6
        "pythagorean", "hex_tactics", "resolve_strike", "play_log.txt", "bramble kelp", "glass urchin",
        "silt crab", "cinder goby", "velvet eel", "reef_survey.txt", "packets.hex", "9140598",
        "decoded_summary.json", "schedule_rules.txt", "dr. lin", "fluoroscopy", "catalyst_trials.csv",
        "simpson",
        # HT1-HT6
        "bolivia", "la paz", "tungsten", "trafalgar", "karamazov", "dostoevsky", "canberra", "ecuador", "quito",
    ]
    ent_hits: List[Dict[str, Any]] = []
    for ent in eval_entities:
        found = [(src, tid) for src, tid, low in dye_full_lower if ent in low]
        if found:
            ent_hits.append(dict(entity=ent, count=len(found), sample=found[:3]))

    eval_tools = {"calc", "python", "web_search", "fetch_page", "read_file", "write_file", "shell", "files"}
    shared_tools = sorted(eval_tools & dye_tools)

    passed = (len(hits_body6) == 0) and (len(hits_user5) == 0) and (len(hits_c3) == 0) and (len(ent_hits) == 0) and (len(shared_tools) == 0)

    rep = dict(
        passed=passed,
        n_cal_docs=len(cal_docs),
        n_eval_items=len(eval_items),
        eval_suites=sorted(set(s for s, _, _ in eval_items)),
        dye_tools_found=sorted(dye_tools),
        shared_eval_tools=shared_tools,
        hits_body6=hits_body6,
        hits_user5=hits_user5,
        hits_content3=hits_c3,
        hits_entities=ent_hits,
        wall_s=round(time.monotonic() - t0, 2),
    )
    if save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "zero_overlap_attestation.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


# =============================================================================
# Stage 1: Deep T0 (6.03B) vs 1D/2D/3D Geometry, Atlas & DeltaF Audit
# =============================================================================

def reconstruct_t0_mask_and_scores(
    vault_key: str = "vault_69babafcc456",
    ch_per_layer: int = 32768,
    min_ch_per_expert: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic reconstruction of T0's exact `(40, 256, 512)` boolean keep mask and Vault `score_energy`."""
    vault_dir = VAULT_ROOT / vault_key
    mask = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=bool)
    scores = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    for li in range(N_LAYERS):
        vz = np.load(vault_dir / f"L{li:02d}.npz")
        sc = np.array(vz["score_energy"], dtype=np.float32)
        vz.close()
        scores[li] = sc
        m = np.zeros((N_EXPERTS, N_CHANNELS), dtype=bool)
        for ei in range(N_EXPERTS):
            top_f = np.argpartition(sc[ei], N_CHANNELS - min_ch_per_expert)[N_CHANNELS - min_ch_per_expert :]
            m[ei, top_f] = True
        rem = int(ch_per_layer) - int(m.sum())
        if rem > 0:
            flat = np.where(m, -1e30, sc).ravel()
            top_r = np.argpartition(flat, flat.size - rem)[flat.size - rem :]
            m.ravel()[top_r] = True
        mask[li] = m
    return mask, scores


def run_deep_t0_geometry_audit(*, save: bool = True) -> Dict[str, Any]:
    t0 = time.monotonic()
    t0_mask, score_e = reconstruct_t0_mask_and_scores()

    ang = np.load(HYPERLAB_OUT / "pure_40l_geom/pure_40l_v1_signed_angles.npz")
    atl = np.load(HYPERLAB_OUT / "vector_region_atlas/atlas_v1_scores.npz")
    pr_z = np.load(HYPERLAB_OUT / "purify_target/purify_target_40l_v1_pr40.npz")
    wg = np.load(HYPERLAB_OUT / "intrinsic_laws/intrinsic_laws_v1_weight_geom.npz")

    cos_ud = ang["cos_ud"].astype(np.float32)
    cos_gu = ang["cos_gu"].astype(np.float32)
    cos_gd = ang["cos_gd"].astype(np.float32)
    c_ud, c_gu, c_gd = np.abs(cos_ud), np.abs(cos_gu), np.abs(cos_gd)

    pr = pr_z["pr"].astype(np.float32)
    e2 = pr_z["e2"].astype(np.float32)

    thr = 0.15
    sp_id = (c_ud >= thr).astype(np.int8) * 4 + (c_gu >= thr).astype(np.int8) * 2 + (c_gd >= thr).astype(np.int8)
    sp_names = {
        0: "000_Pure3D",
        2: "010_2D_GU",
        4: "100_2D_UD",
        1: "001_2D_GD",
        6: "110_Tight2D_UDGU",
        5: "101_Tight2D_UDGD",
        3: "011_Tight2D_GUGD",
        7: "111_Pure1D",
    }

    # 1. Global species breakdown + energy share + PR + T0 keep rate
    species_audit: Dict[str, Any] = {}
    tot_e2 = float(e2.sum())
    tot_kept = int(t0_mask.sum())
    base_rate = float(t0_mask.mean())
    for sid in [0, 2, 4, 1, 6, 5, 3, 7]:
        m = sp_id == sid
        kept_m = m & t0_mask
        kr = float(kept_m.sum()) / max(int(m.sum()), 1)
        species_audit[sp_names[sid]] = dict(
            count=int(m.sum()),
            pct_35b=round(100.0 * float(m.mean()), 2),
            pct_in_t0=round(100.0 * float(kept_m.sum()) / tot_kept, 2),
            t0_keep_rate_pct=round(100.0 * kr, 2),
            enrichment=round(kr / base_rate, 3),
            e2_share_pct=round(100.0 * float(e2[m].sum()) / tot_e2, 2),
            median_pr=round(float(np.median(pr[m])), 1),
            p90_pr=round(float(np.percentile(pr[m], 90)), 1),
        )

    # 2. Signed-angle & 3D_3sig special groups
    sig1 = 1.0 / math.sqrt(float(D_MODEL))
    special_masks = {
        "3D_3sig_4p45B_MoE": (c_ud < 3.0 * sig1) & (c_gu < 3.0 * sig1) & (c_gd < 3.0 * sig1),
        "3D_5sig_9p10B_MoE": (c_ud < 5.0 * sig1) & (c_gu < 5.0 * sig1) & (c_gd < 5.0 * sig1),
        "Erasers_cos_ud_neg": cos_ud <= -0.15,
        "Amplifiers_cos_ud_pos": cos_ud >= 0.15,
        "GU_pos_quadratic": cos_gu >= 0.15,
        "GU_neg_quadratic": cos_gu <= -0.15,
        "GD_aligned_any": c_gd >= 0.15,
    }
    special_audit: Dict[str, Any] = {}
    for nm, m in special_masks.items():
        inter = int((m & t0_mask).sum())
        union = int((m | t0_mask).sum())
        kr = inter / max(int(m.sum()), 1)
        special_audit[nm] = dict(
            count=int(m.sum()),
            pct_35b=round(100.0 * float(m.mean()), 2),
            dense_moe_B=round(int(m.sum()) * 3.0 * D_MODEL / 1e9, 3),
            inter_with_t0=inter,
            t0_keep_rate_pct=round(100.0 * kr, 2),
            pct_of_t0=round(100.0 * inter / tot_kept, 2),
            jaccard_t0=round(inter / max(union, 1), 4),
            e2_share_pct=round(100.0 * float(e2[m].sum()) / tot_e2, 2),
            median_pr=round(float(np.median(pr[m])), 1),
        )

    # 3. Exact T0 waste accounting (CJK + Hell-Bent + high-spikiness Region-R + non-PL 1D spikes)
    out_pkP = atl["out_pkP"].astype(np.float32)
    out_pkL = atl["out_pkL"].astype(np.float32)
    out_pkCJK = atl["out_pkCJK"].astype(np.float32)
    top1_z = atl["p1d_top1_z"].astype(np.float32)
    hb = atl["hb_flag"].astype(bool)

    cjk_top5 = out_pkCJK >= np.percentile(out_pkCJK, 95)
    cjk_top10 = out_pkCJK >= np.percentile(out_pkCJK, 90)
    # High-spikiness late-layer R-spike: top1_z >= 10 sigma AND not top-10% P or L
    pl_max = np.maximum(out_pkP, out_pkL)
    pl_safe = pl_max >= np.percentile(pl_max, 90)
    r_spike_10s = (top1_z >= 10.0) & (~pl_safe)
    union_waste = (cjk_top5 | hb | r_spike_10s) & (~pl_safe)

    waste_audit = dict(
        cjk_top5_in_t0=int((cjk_top5 & t0_mask).sum()),
        cjk_top5_pct_of_t0=round(100.0 * float((cjk_top5 & t0_mask).sum()) / tot_kept, 2),
        cjk_top10_in_t0=int((cjk_top10 & t0_mask).sum()),
        cjk_top10_pct_of_t0=round(100.0 * float((cjk_top10 & t0_mask).sum()) / tot_kept, 2),
        hellbent_in_t0=int((hb & t0_mask).sum()),
        hellbent_keep_rate_pct=round(100.0 * float((hb & t0_mask).sum()) / max(int(hb.sum()), 1), 2),
        r_spike_10s_in_t0=int((r_spike_10s & t0_mask).sum()),
        union_safe_waste_in_t0=int((union_waste & t0_mask).sum()),
        union_safe_waste_pct_of_t0=round(100.0 * float((union_waste & t0_mask).sum()) / tot_kept, 2),
        union_waste_by_band={
            f"L{s:02d}-{e-1:02d}": int((union_waste[s:e] & t0_mask[s:e]).sum())
            for s, e in [(0, 8), (8, 16), (16, 24), (24, 32), (32, 40)]
        },
    )

    # 4. Depth-band breakdown of T0 vs species & Erasers
    depth_bands = {}
    for s, e in [(0, 8), (8, 16), (16, 24), (24, 32), (32, 40)]:
        bname = f"L{s:02d}-{e-1:02d}"
        tm = t0_mask[s:e]
        spb = sp_id[s:e]
        er_b = cos_ud[s:e] <= -0.15
        depth_bands[bname] = dict(
            kr_Pure3D=round(100.0 * float(((spb == 0) & tm).sum()) / max(int((spb == 0).sum()), 1), 1),
            kr_2D_GU=round(100.0 * float(((spb == 2) & tm).sum()) / max(int((spb == 2).sum()), 1), 1),
            kr_Erasers=round(100.0 * float((er_b & tm).sum()) / max(int(er_b.sum()), 1), 1),
            kr_Pure1D=round(100.0 * float(((spb == 7) & tm).sum()) / max(int((spb == 7).sum()), 1), 1),
            share_Pure3D=round(100.0 * float(((spb == 0) & tm).sum()) / int(tm.sum()), 1),
            share_2D_GU=round(100.0 * float(((spb == 2) & tm).sum()) / int(tm.sum()), 1),
            share_Erasers=round(100.0 * float((er_b & tm).sum()) / int(tm.sum()), 1),
            share_Pure1D=round(100.0 * float(((spb == 7) & tm).sum()) / int(tm.sum()), 1),
        )

    # 5. Expert-level starvation & transition-microscope DeltaF layer alignment summary
    ch_per_exp = t0_mask.sum(axis=2)  # (40, 256)
    starved_by_band = {
        f"L{s:02d}-{e-1:02d}": dict(
            n_at_floor4=int((ch_per_exp[s:e] == 4).sum()),
            n_ge256=int((ch_per_exp[s:e] >= 256).sum()),
            med_ch=round(float(np.median(ch_per_exp[s:e])), 1),
        )
        for s, e in [(0, 8), (8, 16), (16, 24), (24, 32), (32, 40)]
    }

    # Check transition_xray_v1.json layer-by-layer live_dF cliff vs T0 species & energy concentration!
    tx_path = HYPERLAB_OUT / "transition_microscope/transition_xray_v1.json"
    deltaf_cliff: Dict[str, Any] = {}
    if tx_path.exists():
        tx = json.loads(tx_path.read_text(encoding="utf-8"))
        # Compute per-layer 010_2D_GU energy dominance & expert starvation vs live_dF!
        live_df_40 = np.array([float(row.get("arm5_live_dF_cos", row.get("live_dF_cos", 0.0))) for row in tx["layers"]], dtype=np.float64)
        algn_df_40 = np.array([float(row.get("arm5_algn_dF_cos", row.get("algn_dF_cos", 0.0))) for row in tx["layers"]], dtype=np.float64)
        gu_e2_share_40 = np.array([float(e2[li][sp_id[li] == 2].sum() / max(e2[li].sum(), 1e-12)) for li in range(N_LAYERS)])
        p3d_share_t0_40 = np.array([float(((sp_id[li] == 0) & t0_mask[li]).sum() / max(t0_mask[li].sum(), 1)) for li in range(N_LAYERS)])
        eraser_kr_40 = np.array([float(((cos_ud[li] <= -0.15) & t0_mask[li]).sum() / max((cos_ud[li] <= -0.15).sum(), 1)) for li in range(N_LAYERS)])
        deltaf_cliff = dict(
            L00_07_live_dF=round(float(live_df_40[:8].mean()), 4),
            L08_15_live_dF=round(float(live_df_40[8:16].mean()), 4),
            L16_23_live_dF=round(float(live_df_40[16:24].mean()), 4),
            L24_39_live_dF=round(float(live_df_40[24:].mean()), 4),
            L00_07_algn_dF=round(float(algn_df_40[:8].mean()), 4),
            L08_15_algn_dF=round(float(algn_df_40[8:16].mean()), 4),
            L00_07_gu_e2_share=round(float(gu_e2_share_40[:8].mean()), 4),
            L08_15_gu_e2_share=round(float(gu_e2_share_40[8:16].mean()), 4),
            L16_23_gu_e2_share=round(float(gu_e2_share_40[16:24].mean()), 4),
            L24_39_gu_e2_share=round(float(gu_e2_share_40[24:].mean()), 4),
            L00_07_eraser_kr=round(float(eraser_kr_40[:8].mean()), 4),
            L08_15_eraser_kr=round(float(eraser_kr_40[8:16].mean()), 4),
            L24_39_eraser_kr=round(float(eraser_kr_40[24:].mean()), 4),
            corr_live_dF_vs_gu_e2=round(float(np.corrcoef(live_df_40, gu_e2_share_40)[0, 1]), 3),
            corr_live_dF_vs_p3d_share=round(float(np.corrcoef(live_df_40, p3d_share_t0_40)[0, 1]), 3),
        )

    # 6. Capacity accounting: T0 (6.03B) vs 3D_3sig (4.45B MoE) vs Erasers + P/L
    cap = dict(
        backbone_raw_40L_B=1.9425,
        t0_neurons_kept=tot_kept,
        t0_dense_moe_B=round(tot_kept * 3.0 * D_MODEL / 1e9, 3),
        t0_obs_sparse_moe_B=4.0894,
        t0_total_B=6.0319,
        pure_3d_3sig_neurons=int(special_masks["3D_3sig_4p45B_MoE"].sum()),
        pure_3d_3sig_dense_moe_B=special_audit["3D_3sig_4p45B_MoE"]["dense_moe_B"],
        erasers_dense_moe_B=special_audit["Erasers_cos_ud_neg"]["dense_moe_B"],
    )

    rep = dict(
        wall_s=round(time.monotonic() - t0, 2),
        capacity=cap,
        species_audit=species_audit,
        special_audit=special_audit,
        waste_audit=waste_audit,
        depth_bands=depth_bands,
        starved_by_band=starved_by_band,
        deltaf_cliff=deltaf_cliff,
    )
    if save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "audit_t0_geometry_v1.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def run_self_test() -> None:
    rep = run_zero_overlap_audit(save=True)
    assert rep["passed"], f"Zero-overlap gate FAILED: {json.dumps(rep, indent=2)[:800]}"
    print(
        f"[merge_6b_vector_audit --self-test] ZERO-OVERLAP GATE PASSED! "
        f"({rep['n_cal_docs']} cal docs vs {rep['n_eval_items']} eval items across {rep['eval_suites']} | "
        f"body6=0, user5=0, content3=0, entities=0, shared_tools=0 | {rep['wall_s']}s)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 0 Zero-Overlap Gate & Stage 1 Deep T0 Geometry Audit")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--check-overlap", action="store_true")
    ap.add_argument("--audit-t0", action="store_true")
    args = ap.parse_args()

    if args.self_test or args.check_overlap:
        run_self_test()
    if args.audit_t0 or (not args.self_test and not args.check_overlap):
        aud = run_deep_t0_geometry_audit(save=True)
        print(f"\n=== STAGE 1 DEEP T0 (6.03B) GEOMETRY & DELTA_F AUDIT ({aud['wall_s']}s) ===")
        print("Waste in T0:", json.dumps(aud["waste_audit"], indent=2))
        print("Special groups:", json.dumps(aud["special_audit"], indent=2))
        print("Depth bands:", json.dumps(aud["depth_bands"], indent=2))
        print("DeltaF cliff:", json.dumps(aud["deltaf_cliff"], indent=2))
        print("Starved experts by band:", json.dumps(aud["starved_by_band"], indent=2))


if __name__ == "__main__":
    main()
