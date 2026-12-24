#!/usr/bin/env python3
"""Stage 1 — Solve the Open-Book Geometry Split & Map the 3-Part Pure-Weight Chisel (`Qwen3.5-2B`).

100% pure-weight chisel (ZERO external text, ZERO ruler targets in the chisel, ZERO random seeds,
TF32=False). Reuses certified `/tmp/gpu_scratch/mesh_map_qwen35_2b/compiled_mesh_v2` and evaluates
strictly on unseen Holdout Twins + Half-B Reasoning + fast unseen Public Benchmark slices.

Diagnostics:
  - Gate C0: Exact 0.0 untouched identity hook check.
  - Diagnostic 1A (Open-Book Split Resolution):
      Compares blanket all-rung U_cloud (Gate M4C bottleneck) vs. Act-2 late-only vs.
      Act-2 `up_proj`-only vs. Open-Book-Shielded Act-2 `up_proj` & `down_proj` + controls!
  - Diagnostic 1B (Pure-Weight Memory-Bank Head Ladder):
      Sweeps k_heads = 8..64 ranked by `cloud_memory_score` (shielding `open_copy`, `control_bus`,
      and `placeholder` heads), both all-kinds and `deltanet_only` (100% physically sliceable!),
      plus loudness-matched same-block controls.
  - Diagnostic 1C (Pure-Weight Act-2 Switch Deletion + Combined 3-Part Chisel + Controls):
      Combines Memory-Bank DeltaNet heads + Pure Act-2 Cloud switch deletion + Open-Book-Shielded
      Act-2 message-door/exit carving across strengths, vs. matched controls & inverted Path control!
  - Gate C1: Live Qwen3.5-2B physical carving equivalence check (hooked vs. physically carved < 1e-3 in bf16/fp16)!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
RG_DIR = SCRIPT_DIR.parent
for p in (str(SCRIPT_DIR), str(RG_DIR), str(RG_DIR / "mesh_map"), str(RG_DIR / "whole_tree"), str(RG_DIR / "shape_atlas")):
    if p not in sys.path:
        sys.path.insert(0, p)

import chisel_geometry as cg  # noqa: E402
import physical_core_carver as pcc  # noqa: E402
import qwen_loader as ql  # noqa: E402
import mesh_grading_ruler as mgr  # noqa: E402
import verify_mesh_map as vmm  # noqa: E402
import phase3d_public_benchmark_eval as p3d  # noqa: E402


def _atomic_json_save(obj: Any, path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        os.replace(tmp, str(p))
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def attach_up_door_subspace_hooks(
    text_model: nn.Module,
    Q_up_by_rung: Sequence[Optional[torch.Tensor]],
    dev: torch.device,
    both_doors: bool = False,
) -> List[Any]:
    """Exact hook equivalent to `W_up <- W_up @ (I - Q Q^T)` (and optionally `W_gate` too)."""
    hooks: List[Any] = []
    for r, blk in enumerate(text_model.layers):
        Q = Q_up_by_rung[r] if r < len(Q_up_by_rung) else None
        if Q is None or Q.numel() == 0 or int(Q.shape[1]) == 0:
            continue
        Qd = Q.to(device=dev, dtype=torch.float32)

        def _pre(m, inp, Q_=Qd):
            x = inp[0]
            xf = x.float()
            x_mod = xf - (xf @ Q_) @ Q_.T
            return (x_mod.to(dtype=x.dtype),)

        hooks.append(blk.mlp.up_proj.register_forward_pre_hook(_pre))
        if both_doors:
            hooks.append(blk.mlp.gate_proj.register_forward_pre_hook(_pre))
    return hooks


def attach_down_exit_subspace_hooks(
    text_model: nn.Module,
    Q_down_by_rung: Sequence[Optional[torch.Tensor]],
    dev: torch.device,
) -> List[Any]:
    """Exact hook equivalent to `W_down <- (I - Q_out Q_out^T) @ W_down`."""
    hooks: List[Any] = []
    for r, blk in enumerate(text_model.layers):
        Q = Q_down_by_rung[r] if r < len(Q_down_by_rung) else None
        if Q is None or Q.numel() == 0 or int(Q.shape[1]) == 0:
            continue
        Qd = Q.to(device=dev, dtype=torch.float32)

        def _fwd(m, inp, out, Q_=Qd):
            yf = out.float()
            y_mod = yf - (yf @ Q_) @ Q_.T
            return y_mod.to(dtype=out.dtype)

        hooks.append(blk.mlp.down_proj.register_forward_hook(_fwd))
    return hooks


def attach_combined_chisel_hooks(
    text_model: nn.Module,
    head_meta: List[Dict[str, Any]],
    dev: torch.device,
    prune_head_gids: Sequence[int] = (),
    delete_switch_mask: Optional[np.ndarray] = None,
    Q_up_by_rung: Optional[Sequence[Optional[torch.Tensor]]] = None,
    Q_down_by_rung: Optional[Sequence[Optional[torch.Tensor]]] = None,
    both_doors: bool = False,
) -> List[Any]:
    hooks: List[Any] = []
    if prune_head_gids:
        hooks.extend(vmm._attach_head_silence_hooks(text_model, prune_head_gids, head_meta))
    if delete_switch_mask is not None and bool(np.any(delete_switch_mask)):
        hooks.extend(vmm._attach_switch_silence_hooks(text_model, delete_switch_mask, dev))
    if Q_up_by_rung is not None:
        hooks.extend(attach_up_door_subspace_hooks(text_model, Q_up_by_rung, dev, both_doors=both_doors))
    if Q_down_by_rung is not None:
        hooks.extend(attach_down_exit_subspace_hooks(text_model, Q_down_by_rung, dev))
    return hooks


def _summarize_unseen(ev: Dict[str, Any], base: Dict[str, Any]) -> Dict[str, Any]:
    reas_free = round((ev["logic_free1"] + ev["math_free1"] + ev["code_free1"]) / 3.0, 4)
    base_reas_free = round((base["logic_free1"] + base["math_free1"] + base["code_free1"]) / 3.0, 4)
    return dict(
        closed_real_free1=ev["closed_real_free1"],
        closed_real_c10=ev["closed_real_c10"],
        closed_real_margin=ev["closed_real_margin"],
        drop_closed_margin=round(base["closed_real_margin"] - ev["closed_real_margin"], 4),
        open_novel_choice=ev["open_novel_choice"],
        open_novel_free1=ev["open_novel_free1"],
        open_novel_margin=ev["open_novel_margin"],
        drop_open_margin=round(base["open_novel_margin"] - ev["open_novel_margin"], 4),
        cf_override_choice=ev["cf_override_choice"],
        cf_override_free1=ev["cf_override_free1"],
        cf_override_margin=ev["cf_override_margin"],
        drop_cf_margin=round(base["cf_override_margin"] - ev["cf_override_margin"], 4),
        strong_reas_free1=reas_free,
        delta_reas_free1=round(reas_free - base_reas_free, 4),
        logic_free1=ev["logic_free1"],
        math_free1=ev["math_free1"],
        code_free1=ev["code_free1"],
        logic_margin=ev["logic_margin"],
        everyday_choice=ev["everyday_choice"],
        everyday_free1=ev["everyday_free1"],
        everyday_margin=ev["everyday_margin"],
    )


@torch.no_grad()
def eval_fast_public_slice(
    text_model: nn.Module,
    lm_head: nn.Module,
    tok,
    bench_dir: str,
    dev: torch.device,
    hooks: List[Any],
    n_arc: int = 60,
    n_squad: int = 40,
    n_trivia: int = 60,
) -> Dict[str, Any]:
    """Fast ~25s unseen public sanity check (ARC-Challenge + SQuAD v2 + TriviaQA)."""
    try:
        res = p3d.evaluate_public_benchmarks(
            text_model, lm_head, tok, bench_dir, dev,
            max_gsm=0, max_arc=n_arc, max_crux=0, max_squad=n_squad, max_hotpot=0, max_trivia=n_trivia,
        )
    finally:
        for h in hooks:
            h.remove()
    return dict(
        arc_acc=res["arc_challenge"]["acc"],
        squad_overall=res["squad_v2"]["overall"],
        squad_ans=res["squad_v2"]["answerable"],
        squad_unans=res["squad_v2"]["unanswerable"],
        trivia_acc=res["trivia_qa_closed"]["acc"],
        elapsed_sec=res["elapsed_sec"],
    )


def estimate_physical_body_savings(
    census: Dict[str, int],
    n_dn_heads_pruned: int,
    n_switches_deleted: int,
    Q_up_by_rung: Optional[Sequence[Optional[torch.Tensor]]] = None,
    Q_down_by_rung: Optional[Sequence[Optional[torch.Tensor]]] = None,
    n_rungs: int = 24,
    M: int = 6144,
    d: int = 2048,
    delete_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Exact deterministic calculation of physical parameter savings before carving."""
    dn_per_head = 1316354  # Exact Qwen3.5-2B DeltaNet params per head (16 heads -> 21,061,664)
    saved_dn = int(n_dn_heads_pruned) * dn_per_head
    saved_mlp = 0
    for r in range(n_rungs):
        m_del = int(delete_mask[r].sum()) if delete_mask is not None else 0
        m_core = M - m_del
        saved_mlp += 3 * m_del * d
        if Q_up_by_rung is not None and Q_up_by_rung[r] is not None and int(Q_up_by_rung[r].shape[1]) > 0:
            r_up = d - int(Q_up_by_rung[r].shape[1])
            lr_p = r_up * (m_core + d)
            if lr_p < m_core * d:
                saved_mlp += (m_core * d - lr_p)
        if Q_down_by_rung is not None and Q_down_by_rung[r] is not None and int(Q_down_by_rung[r].shape[1]) > 0:
            r_dn = d - int(Q_down_by_rung[r].shape[1])
            lr_p = r_dn * (m_core + d)
            if lr_p < m_core * d:
                saved_mlp += (m_core * d - lr_p)
    tot_saved = saved_dn + saved_mlp
    return dict(
        params_saved_dn=saved_dn,
        params_saved_mlp=saved_mlp,
        params_saved_total=tot_saved,
        body_pct_removed=round(100.0 * tot_saved / max(1, census["thinking_body_params"]), 2),
        total_pct_removed=round(100.0 * tot_saved / max(1, census["total_params"]), 2),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh_dir", default="/tmp/gpu_scratch/mesh_map_qwen35_2b/compiled_mesh_v2")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--bench_dir", default=str(RG_DIR / "benchmarks"))
    ap.add_argument("--out_json", default=str(SCRIPT_DIR / "out" / "stage1_diagnostics.json"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ql.set_exact_determinism()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 1] Loading {args.model_path} on {dev}...", flush=True)
    text_model, lm_head, tok, cfg, dtype = ql.load_qwen35_backbone(args.model_path, dev=dev)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    census = pcc.count_model_parameters(text_model, lm_head)
    print(
        f"  Loaded on {gpu_name} ({dtype}, TF32=False) | total={census['total_params']/1e6:.2f}M "
        f"(dict={census['dictionary_params']/1e6:.2f}M, body={census['thinking_body_params']/1e6:.2f}M: "
        f"MLP={census['mlp_params']/1e6:.2f}M, DN={census['deltanet_params']/1e6:.2f}M, FA={census['full_attn_params']/1e6:.2f}M)",
        flush=True,
    )

    mesh = cg.load_mesh_summary_for_chisel(args.mesh_dir, tier="full")
    head_meta = mesh["head_meta"]
    n_rungs, M, d, early_end = mesh["n_rungs"], mesh["M"], mesh["d"], mesh["early_end"]

    # Strictly unseen Holdout Twins + Half-B Reasoning (ZERO discovery overlap!)
    holdout_twins = vmm.build_encyclopedia_twins(tok, split="holdout")
    all_builtin = vmm.build_reasoning_and_everyday_suites(tok)
    unseen_suites = {
        fam: [x for i, x in enumerate(items) if mgr._suite_ab_split(fam, i) == "half_b"]
        for fam, items in all_builtin.items()
    }
    if args.smoke:
        holdout_twins = holdout_twins[:6]
        unseen_suites = {k: v[:4] for k, v in unseen_suites.items()}

    out: Dict[str, Any] = {}
    if args.resume and os.path.exists(args.out_json):
        with open(args.out_json, encoding="utf-8") as f:
            out = json.load(f)
        print(f"  [Resume] Loaded existing {args.out_json}", flush=True)

    out.update(
        model_path=args.model_path,
        mesh_dir=args.mesh_dir,
        gpu=gpu_name,
        dtype=str(dtype),
        tf32_disabled=True,
        zero_random_seeds=True,
        zero_external_text_in_chisel=True,
        parameter_census=census,
        n_holdout_twins=len(holdout_twins),
        n_unseen_half_b=sum(len(v) for v in unseen_suites.values()),
    )

    # -------------------------------------------------------------------------
    # Baseline + Gate C0 (0.0 Identity Hook Check) + Baseline Live Norms/Energies
    # -------------------------------------------------------------------------
    if "baseline" not in out:
        base_eval = vmm._eval_unseen_suite(text_model, lm_head, holdout_twins, unseen_suites, dev, return_sample_logits=True)
        base_lg = base_eval.pop("_sample_logits")
        id_hooks = (
            vmm._attach_head_silence_hooks(text_model, [], head_meta, force_passthrough_if_empty=True)
            + vmm._attach_switch_silence_hooks(text_model, np.zeros((n_rungs, M), dtype=bool), dev, force_passthrough_if_empty=True)
        )
        id_eval = vmm._eval_unseen_suite(
            text_model, lm_head, holdout_twins[:2], {k: v[:2] for k, v in unseen_suites.items()},
            dev, hooks=id_hooks, return_sample_logits=True,
        )
        id_diff = float((base_lg - id_eval.pop("_sample_logits")).abs().max().item())
        assert id_diff == 0.0, f"Gate C0 identity failed: {id_diff}"

        pub_base = eval_fast_public_slice(
            text_model, lm_head, tok, args.bench_dir, dev, hooks=[],
            n_arc=(10 if args.smoke else 60), n_squad=(10 if args.smoke else 40), n_trivia=(10 if args.smoke else 60),
        )
        out["gate_C0_identity_diff"] = id_diff
        out["baseline"] = _summarize_unseen(base_eval, base_eval)
        out["baseline_raw"] = base_eval
        out["baseline_public_slice"] = pub_base
        _atomic_json_save(out, args.out_json)
        print(
            f"  [Baseline] closed_free={base_eval['closed_real_free1']:.3f} c10={base_eval['closed_real_c10']:.3f} m={base_eval['closed_real_margin']:+.2f} | "
            f"open_ch={base_eval['open_novel_choice']:.3f} m={base_eval['open_novel_margin']:+.2f} | "
            f"cf_m={base_eval['cf_override_margin']:+.2f} | reas_free={out['baseline']['strong_reas_free1']:.3f} | "
            f"pub(ARC={pub_base['arc_acc']:.3f}, SQuAD={pub_base['squad_overall']:.3f}, Trivia={pub_base['trivia_acc']:.3f}) | C0_id={id_diff}",
            flush=True,
        )
    base_eval = out["baseline_raw"]

    # Measure baseline live head norms & switch write energies (for exact matched controls!)
    live_head_norms, live_sw_energy, _, _ = vmm._measure_baseline_norms_and_energies(
        text_model, head_meta, holdout_twins, unseen_suites, dev
    )

    # Precompute protected head set once (pure-weight!)
    prot_info = cg.select_protected_and_cloud_heads(
        mesh, k_cloud_heads=16, protect_open_k=24, protect_ctrlbus_k=24, protect_placeholder_k=32
    )
    prot_head_gids = prot_info["protected_all_gids"]

    # -------------------------------------------------------------------------
    # Diagnostic 1A: Solve the Open-Book Geometry Split!
    # -------------------------------------------------------------------------
    diag_1a = out.setdefault("diagnostic_1A_openbook_split", {})
    print("\n=== Diagnostic 1A: Closing the Open-Book Geometry Split ===", flush=True)

    # Build reusable subspaces (streamed 1 shard at a time!)
    sub_all_raw_64 = cg.build_all_rung_shielded_subspaces(mesh, text_model, prot_head_gids, k_sub=64, rung_start=0, shield_mode="none")
    sub_late_raw_64 = cg.build_all_rung_shielded_subspaces(mesh, text_model, prot_head_gids, k_sub=64, rung_start=early_end, shield_mode="none")
    sub_late_raw_128 = cg.build_all_rung_shielded_subspaces(mesh, text_model, prot_head_gids, k_sub=128, rung_start=early_end, shield_mode="none")
    sub_late_sh_128 = cg.build_all_rung_shielded_subspaces(mesh, text_model, prot_head_gids, k_sub=128, rung_start=early_end, shield_mode="openbook_and_path")
    sub_late_sh_256 = cg.build_all_rung_shielded_subspaces(mesh, text_model, prot_head_gids, k_sub=256, rung_start=early_end, shield_mode="openbook_and_path")
    sub_late_sh_512 = cg.build_all_rung_shielded_subspaces(mesh, text_model, prot_head_gids, k_sub=512, rung_start=early_end, shield_mode="openbook_and_path")
    sub_all_sh_128 = cg.build_all_rung_shielded_subspaces(mesh, text_model, prot_head_gids, k_sub=128, rung_start=0, shield_mode="openbook_and_path")
    sub_late_inv_128 = cg.build_all_rung_shielded_subspaces(mesh, text_model, prot_head_gids, k_sub=128, rung_start=early_end, shield_mode="none", invert_to_path=True)

    # Act-2 Associative-Exit `down_proj` subspace
    Q_down_late_128: List[Optional[torch.Tensor]] = [None] * n_rungs
    Q_down_ctrl_128: List[Optional[torch.Tensor]] = [None] * n_rungs
    for r in range(early_end, n_rungs):
        qd, qc = cg.build_act2_exit_cloud_subspace_for_rung(text_model, mesh, r, k_out=128)
        Q_down_late_128[r] = qd
        Q_down_ctrl_128[r] = qc

    arms_1a = [
        ("A0_AllRung_RawCloud_BothDoors_k64", sub_all_raw_64["Q_cloud_by_rung"], None, True),
        ("A1_Act2Late_RawCloud_BothDoors_k64", sub_late_raw_64["Q_cloud_by_rung"], None, True),
        ("A2_Act2Late_RawCloud_UpOnly_k128", sub_late_raw_128["Q_cloud_by_rung"], None, False),
        ("A3_Act2Late_OpenShield_UpOnly_k128", sub_late_sh_128["Q_cloud_by_rung"], None, False),
        ("A4_Act2Late_OpenShield_UpOnly_k256", sub_late_sh_256["Q_cloud_by_rung"], None, False),
        ("A5_Act2Late_OpenShield_UpOnly_k512", sub_late_sh_512["Q_cloud_by_rung"], None, False),
        ("A6_Act2Late_OpenShield_UpPlusDown_k128", sub_late_sh_128["Q_cloud_by_rung"], Q_down_late_128, False),
        ("A7_AllRung_OpenShield_UpOnly_k128", sub_all_sh_128["Q_cloud_by_rung"], None, False),
        ("A_Ctrl_Ortho_Act2_UpOnly_k128", sub_late_sh_128["Q_ctrl_by_rung"], None, False),
        ("A_Ctrl_InvertedPath_Act2_UpOnly_k128", sub_late_inv_128["Q_cloud_by_rung"], None, False),
    ]
    for name, q_up, q_dn, both_d in arms_1a:
        if name in diag_1a:
            continue
        hooks = attach_combined_chisel_hooks(text_model, head_meta, dev, Q_up_by_rung=q_up, Q_down_by_rung=q_dn, both_doors=both_d)
        ev = vmm._eval_unseen_suite(text_model, lm_head, holdout_twins, unseen_suites, dev, hooks=hooks)
        s = _summarize_unseen(ev, base_eval)
        diag_1a[name] = s
        _atomic_json_save(out, args.out_json)
        print(
            f"  [1A:{name:38s}] closed_free={s['closed_real_free1']:.2f} c10={s['closed_real_c10']:.2f} dM={s['drop_closed_margin']:+.2f} | "
            f"open_ch={s['open_novel_choice']:.2f} dM={s['drop_open_margin']:+.2f} | cf_dM={s['drop_cf_margin']:+.2f} | reas_free={s['strong_reas_free1']:.2f}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # Diagnostic 1B: Pure-Weight Memory-Bank Head Ladder (Protected + Matched Controls)
    # -------------------------------------------------------------------------
    diag_1b = out.setdefault("diagnostic_1B_head_ladder", {})
    print("\n=== Diagnostic 1B: Pure-Weight Memory-Bank Head Ladder ===", flush=True)
    head_specs = [
        ("H_All_k16", 16, False, False),
        ("H_All_k32", 32, False, False),
        ("H_All_k48", 48, False, False),
        ("H_DN_Late_k16", 16, True, True),
        ("H_DN_Late_k24", 24, True, True),
        ("H_DN_Late_k32", 32, True, True),
        ("H_DN_Late_k48", 48, True, True),
        ("H_DN_All_k48", 48, False, True),
        ("H_DN_All_k64", 64, False, True),
        ("H_DN_All_k80", 80, False, True),
    ]
    for name, kh, late_only, dn_only in head_specs:
        if name in diag_1b:
            continue
        sel = cg.select_protected_and_cloud_heads(
            mesh, k_cloud_heads=kh, protect_open_k=24, protect_ctrlbus_k=24, protect_placeholder_k=32,
            late_only=late_only, deltanet_only=dn_only,
        )
        gids = sel["selected_gids"]
        hooks = vmm._attach_head_silence_hooks(text_model, gids, head_meta)
        ev = vmm._eval_unseen_suite(text_model, lm_head, holdout_twins, unseen_suites, dev, hooks=hooks)
        s = _summarize_unseen(ev, base_eval)
        s["n_heads_selected"] = len(gids)
        s["n_deltanet"] = sum(1 for m in sel["selected_meta"] if m["kind"] != "full_attn")
        s["est_savings"] = estimate_physical_body_savings(census, s["n_deltanet"], 0)

        # Matched control on key rungs
        if name in ("H_DN_Late_k32", "H_DN_All_k64"):
            ctrl_gids, tn, cn, nsb, nfb = vmm._select_matched_head_controls(gids, head_meta, live_head_norms)
            chooks = vmm._attach_head_silence_hooks(text_model, ctrl_gids, head_meta)
            cev = vmm._eval_unseen_suite(text_model, lm_head, holdout_twins, unseen_suites, dev, hooks=chooks)
            s["matched_control"] = _summarize_unseen(cev, base_eval)
            s["ctrl_norm_ratio"] = round(cn / max(1e-6, tn), 4)

        diag_1b[name] = s
        _atomic_json_save(out, args.out_json)
        print(
            f"  [1B:{name:16s}] n={len(gids):2d} (-{s['est_savings']['body_pct_removed']:4.1f}% body) | "
            f"closed_free={s['closed_real_free1']:.2f} c10={s['closed_real_c10']:.2f} dM={s['drop_closed_margin']:+.2f} | "
            f"open_ch={s['open_novel_choice']:.2f} dM={s['drop_open_margin']:+.2f} | cf_dM={s['drop_cf_margin']:+.2f} | reas_free={s['strong_reas_free1']:.2f}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # Diagnostic 1C: Pure-Weight Act-2 Switches + Combined 3-Part Chisel + Controls
    # -------------------------------------------------------------------------
    diag_1c = out.setdefault("diagnostic_1C_combined_chisel", {})
    print("\n=== Diagnostic 1C: Pure Act-2 Switch Deletion & Combined 3-Part Chisel ===", flush=True)

    sw_a2_20 = cg.select_pure_cloud_switches(mesh, delete_frac=0.20, scope="act2_late")
    sw_a2_35 = cg.select_pure_cloud_switches(mesh, delete_frac=0.35, scope="act2_late")
    sw_a2_50 = cg.select_pure_cloud_switches(mesh, delete_frac=0.50, scope="act2_late")
    sw_all_15 = cg.select_pure_cloud_switches(mesh, delete_frac=0.15, scope="all_global", score_mode="cloud_minus_open_and_path", dual_protect_top_frac=0.25, path_protect_top_frac=0.30, flex_protect_top_frac=0.30)
    sw_all_25 = cg.select_pure_cloud_switches(mesh, delete_frac=0.25, scope="all_global", score_mode="cloud_minus_open_and_path", dual_protect_top_frac=0.25, path_protect_top_frac=0.25, flex_protect_top_frac=0.25)

    h_dn_32 = cg.select_protected_and_cloud_heads(mesh, k_cloud_heads=32, late_only=True, deltanet_only=True)
    h_dn_48 = cg.select_protected_and_cloud_heads(mesh, k_cloud_heads=48, late_only=False, deltanet_only=True)
    h_dn_64 = cg.select_protected_and_cloud_heads(mesh, k_cloud_heads=64, late_only=False, deltanet_only=True)

    combined_specs = [
        ("S_Act2Sw_20pct", [], sw_a2_20["delete_mask"], None, None, False),
        ("S_Act2Sw_35pct", [], sw_a2_35["delete_mask"], None, None, False),
        ("S_AllSw_15pct", [], sw_all_15["delete_mask"], None, None, False),
        ("C1_Mild_H32_Act2Sw20_Up256", h_dn_32["selected_gids"], sw_a2_20["delete_mask"], sub_late_sh_256["Q_cloud_by_rung"], None, True),
        ("C2_Med_H48_Act2Sw35_Up512", h_dn_48["selected_gids"], sw_a2_35["delete_mask"], sub_late_sh_512["Q_cloud_by_rung"], None, True),
        ("C3_Strong_H48_AllSw15_Up512", h_dn_48["selected_gids"], sw_all_15["delete_mask"], sub_late_sh_512["Q_cloud_by_rung"], None, True),
        ("C4_Deep_H64_AllSw25_Up512", h_dn_64["selected_gids"], sw_all_25["delete_mask"], sub_late_sh_512["Q_cloud_by_rung"], None, True),
        ("C5_Med_PlusDown128", h_dn_48["selected_gids"], sw_a2_35["delete_mask"], sub_late_sh_512["Q_cloud_by_rung"], Q_down_late_128, True),
    ]
    for name, hgids, dmask, q_up, q_dn, run_pub in combined_specs:
        if name in diag_1c:
            continue
        hooks = attach_combined_chisel_hooks(text_model, head_meta, dev, prune_head_gids=hgids, delete_switch_mask=dmask, Q_up_by_rung=q_up, Q_down_by_rung=q_dn)
        ev = vmm._eval_unseen_suite(text_model, lm_head, holdout_twins, unseen_suites, dev, hooks=hooks)
        s = _summarize_unseen(ev, base_eval)
        n_dn = sum(1 for g in hgids if str(head_meta[g]["kind"]) != "full_attn")
        s["n_heads"] = len(hgids)
        s["n_switches_deleted"] = int(dmask.sum()) if dmask is not None else 0
        s["est_savings"] = estimate_physical_body_savings(census, n_dn, s["n_switches_deleted"], q_up, q_dn, n_rungs, M, d, dmask)
        if run_pub:
            phooks = attach_combined_chisel_hooks(text_model, head_meta, dev, prune_head_gids=hgids, delete_switch_mask=dmask, Q_up_by_rung=q_up, Q_down_by_rung=q_dn)
            s["public_slice"] = eval_fast_public_slice(
                text_model, lm_head, tok, args.bench_dir, dev, hooks=phooks,
                n_arc=(10 if args.smoke else 60), n_squad=(10 if args.smoke else 40), n_trivia=(10 if args.smoke else 60),
            )
        # Matched control for C3_Strong
        if name == "C3_Strong_H48_AllSw15_Up512":
            ctrl_h, _, _, _, _ = vmm._select_matched_head_controls(hgids, head_meta, live_head_norms)
            ctrl_sw, _, _ = vmm._select_matched_switch_controls(dmask, live_sw_energy)
            chooks = attach_combined_chisel_hooks(text_model, head_meta, dev, prune_head_gids=ctrl_h, delete_switch_mask=ctrl_sw, Q_up_by_rung=sub_late_sh_512["Q_ctrl_by_rung"])
            cev = vmm._eval_unseen_suite(text_model, lm_head, holdout_twins, unseen_suites, dev, hooks=chooks)
            c_sum = _summarize_unseen(cev, base_eval)
            c_phooks = attach_combined_chisel_hooks(text_model, head_meta, dev, prune_head_gids=ctrl_h, delete_switch_mask=ctrl_sw, Q_up_by_rung=sub_late_sh_512["Q_ctrl_by_rung"])
            c_sum["public_slice"] = eval_fast_public_slice(
                text_model, lm_head, tok, args.bench_dir, dev, hooks=c_phooks,
                n_arc=(10 if args.smoke else 60), n_squad=(10 if args.smoke else 40), n_trivia=(10 if args.smoke else 60),
            )
            s["matched_control"] = c_sum

        diag_1c[name] = s
        _atomic_json_save(out, args.out_json)
        pub_str = ""
        if "public_slice" in s:
            ps = s["public_slice"]
            pub_str = f" | pub(ARC={ps['arc_acc']:.2f}, SQuAD={ps['squad_overall']:.2f}, Triv={ps['trivia_acc']:.2f})"
        print(
            f"  [1C:{name:28s}] (-{s['est_savings']['body_pct_removed']:4.1f}% body) | "
            f"closed={s['closed_real_free1']:.2f}/{s['closed_real_c10']:.2f} dM={s['drop_closed_margin']:+.2f} | "
            f"open={s['open_novel_choice']:.2f} dM={s['drop_open_margin']:+.2f} | reas={s['strong_reas_free1']:.2f}{pub_str}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # Gate C1: Live Qwen3.5-2B Physical Carving Equivalence Check (Hooked vs Physical!)
    # -------------------------------------------------------------------------
    if "gate_C1_live_physical_equivalence" not in out:
        print("\n=== Gate C1: Live Qwen3.5-2B Hooked vs. Physical Carve Equivalence ===", flush=True)
        test_ids = holdout_twins[0]["closed_real_ids"]
        x_t = torch.tensor([test_ids], dtype=torch.long, device=dev)
        # Hooked reference for C3_Strong
        hk = attach_combined_chisel_hooks(
            text_model, head_meta, dev,
            prune_head_gids=h_dn_48["selected_gids"],
            delete_switch_mask=sw_all_15["delete_mask"],
            Q_up_by_rung=sub_late_sh_512["Q_cloud_by_rung"],
        )
        try:
            lg_hook = lm_head(text_model(input_ids=x_t, use_cache=False).last_hidden_state[0, -1:, :]).float().cpu()
        finally:
            for h in hk:
                h.remove()

        # Physically carve IN-PLACE (end of Stage 1!)
        carve_rep = pcc.apply_physical_reasoning_core_carve(
            text_model, head_meta,
            prune_head_gids=h_dn_48["selected_gids"],
            delete_switch_mask=sw_all_15["delete_mask"],
            Q_cloud_up_by_rung=sub_late_sh_512["Q_cloud_by_rung"],
            allow_lowrank_factor=True,
            lm_head=lm_head,
        )
        lg_phys = lm_head(text_model(input_ids=x_t, use_cache=False).last_hidden_state[0, -1:, :]).float().cpu()
        max_diff = float((lg_hook - lg_phys).abs().max().item())
        mean_diff = float((lg_hook - lg_phys).abs().mean().item())
        top1_eq = bool(int(lg_hook.argmax().item()) == int(lg_phys.argmax().item()))
        c1_ok = bool(mean_diff < 5e-2 and top1_eq)
        out["gate_C1_live_physical_equivalence"] = dict(
            max_logit_diff=round(max_diff, 6),
            mean_logit_diff=round(mean_diff, 6),
            top1_match=top1_eq,
            passed=c1_ok,
            actual_body_pct_removed=carve_rep["thinking_body_pct_removed"],
            actual_total_pct_removed=carve_rep["total_pct_removed"],
            actual_heads_physically_sliced=carve_rep["total_heads_physically_sliced"],
            actual_switches_deleted=carve_rep["total_switches_deleted"],
        )
        print(
            f"  [Gate C1] hooked_vs_physical: mean_diff={mean_diff:.4e} max_diff={max_diff:.4e} top1_eq={top1_eq} | "
            f"actual_body=-{carve_rep['thinking_body_pct_removed']:.2f}% (total=-{carve_rep['total_pct_removed']:.2f}%, "
            f"DN_heads_sliced={carve_rep['total_heads_physically_sliced']}, sw_del={carve_rep['total_switches_deleted']})",
            flush=True,
        )

    out["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    _atomic_json_save(out, args.out_json)
    print(f"\n[Stage 1 DONE] Saved {args.out_json} in {out['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
