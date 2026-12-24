"""Tier 2: Boundary Value Analysis, Corner Cases & Anti-Cheating AST / Zero-Leakage Tests (47 tests)."""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import namedtuple
from pathlib import Path

import pytest
import torch

from .fixtures_and_validators import (
    EXPECTED_BENCHMARK_COUNTS,
    HELD_OUT_BENCHMARK_NAMES,
    TRAIN_BENCHMARK_NAMES,
    MockRangeHTTPServer,
    call_compute_layer_branch_mesh,
    call_physically_carve_layer_and_export,
    get_coord,
    load_lab_module,
    plan_get,
    rekey_layer_dict,
    validate_ast_policy_for_file,
    validate_gemini_policy,
    validate_git_hygiene,
    validate_png_file,
    validate_sprint2_report,
    validate_stage1_json,
    validate_stage2_json,
    validate_stage3_json,
    write_sitecustomize_redirector,
    _make_compliant_stage1_json,
    _make_compliant_stage2_json,
    _make_compliant_stage3_json,
    _write_compliant_report,
)

pytestmark = [pytest.mark.tier2]


# ===========================================================================
# F1: GEMINI.md Boundary & Negative Tests (5 tests)
# ===========================================================================

@pytest.mark.feature("F1")
def test_T2_F1_01_gemini_rejects_unbadged_coarsening_foreground(target_root: Path, tmp_path: Path):
    raw = (target_root / "GEMINI.md").read_text(encoding="utf-8")
    mut_lines = []
    for ln in raw.splitlines():
        if "neuron-tree-theory" in ln:
            ln = re.sub(r"(?i)(archived|legacy)", "active", ln)
        mut_lines.append(ln)
    p = tmp_path / "GEMINI.md"
    p.write_text("\n".join(mut_lines) + "\n", encoding="utf-8")
    assert validate_gemini_policy(p), "Validator must reject unbadged neuron-tree-theory"


@pytest.mark.feature("F1")
def test_T2_F1_02_gemini_gpu_ban_list_preserved(target_root: Path):
    low = (target_root / "GEMINI.md").read_text(encoding="utf-8").lower()
    for gpu in ("a16", "rtx_4000", "rtx_2080ti", "a4000", "tesla_p100", "gtx_1080ti"):
        assert gpu in low, f"Missing banned GPU '{gpu}' in GEMINI.md"


@pytest.mark.feature("F1")
def test_T2_F1_03_gemini_hard_jargon_gate_on_gemini_top(target_root: Path):
    txt = (target_root / "GEMINI.md").read_text(encoding="utf-8")
    assert "## Keep Explanations Simple" in txt
    assert "Hard Jargon Gate" in txt


@pytest.mark.feature("F1")
def test_T2_F1_04_gemini_no_conflict_with_pure_cut_law(target_root: Path, tmp_path: Path):
    raw = (target_root / "GEMINI.md").read_text(encoding="utf-8")
    assert not validate_gemini_policy(target_root / "GEMINI.md")
    mut = raw + "\nFor Kimi K3.1 Pro, apply coarsening and prompt-probing treadmill.\n"
    p = tmp_path / "GEMINI.md"
    p.write_text(mut, encoding="utf-8")
    assert validate_gemini_policy(p)


@pytest.mark.feature("F1")
def test_T2_F1_05_gemini_rejects_missing_kimi_lab_registration(target_root: Path, tmp_path: Path):
    raw = (target_root / "GEMINI.md").read_text(encoding="utf-8")
    mut = raw.replace("research/kimi_k31_lab/", "research/other_lab/")
    p = tmp_path / "GEMINI.md"
    p.write_text(mut, encoding="utf-8")
    assert validate_gemini_policy(p)


# ===========================================================================
# F2: Prefetcher Boundaries & AST Anti-Cheat (5 tests)
# ===========================================================================

@pytest.mark.feature("F2")
def test_T2_F2_01_hf_fetcher_raw_shard_forbids_urllib(target_root: Path):
    errs = validate_ast_policy_for_file(target_root / "research" / "kimi_k31_lab" / "hf_range_fetcher.py")
    assert not errs, f"hf_range_fetcher AST violations: {errs}"


@pytest.mark.feature("F2")
def test_T2_F2_02_hf_fetcher_shard_idx_bounds(target_root: Path):
    hf = load_lab_module(target_root, "hf_range_fetcher")
    assert hf.shard_name_for_layer(0) == "model-00001-of-000096.safetensors"
    assert hf.shard_name_for_layer(92) == "model-00093-of-000096.safetensors"
    for bad in (-1, 93, 999):
        with pytest.raises((AssertionError, ValueError)):
            hf.shard_name_for_layer(bad)


@pytest.mark.feature("F2")
def test_T2_F2_03_subprocess_prefetcher_tmp_space_fallback_below_45gib(target_root: Path, monkeypatch, tmp_path: Path):
    hf = load_lab_module(target_root, "hf_range_fetcher")
    cls = getattr(hf, "SubprocessShardPrefetcher", None)
    assert cls is not None, "Missing SubprocessShardPrefetcher"
    Usage = namedtuple("usage", "total used free")
    GiB = 1024 ** 3

    monkeypatch.setattr(shutil, "disk_usage", lambda _p: Usage(100 * GiB, int(55.1 * GiB), int(44.9 * GiB)))
    pf_low = cls(tmp_path / "r_low", [1])
    try:
        assert pf_low.roll_dir == (tmp_path / "r_low" / "raw_rolling")
    finally:
        pf_low.close()

    monkeypatch.setattr(shutil, "disk_usage", lambda _p: Usage(100 * GiB, int(54.9 * GiB), int(45.1 * GiB)))
    pf_high = cls(tmp_path / "r_high", [1])
    try:
        assert str(pf_high.roll_dir).startswith("/tmp/")
    finally:
        pf_high.close()


@pytest.mark.feature("F2")
def test_T2_F2_04_subprocess_prefetcher_timeout_and_cleanup_on_error(target_root: Path, mini_kimi_disk_dir, tmp_path: Path):
    hf = load_lab_module(target_root, "hf_range_fetcher")
    cls = getattr(hf, "SubprocessShardPrefetcher", None)
    assert cls is not None, "Missing SubprocessShardPrefetcher"
    disk_root = mini_kimi_disk_dir["root"]
    work_root = tmp_path / "err_work"
    (work_root / "headers").mkdir(parents=True)
    hdr_src = disk_root / "headers" / "model-00002-of-000096.safetensors.json"
    (work_root / "headers" / hdr_src.name).write_bytes(hdr_src.read_bytes())
    roll_dir = tmp_path / "err_roll"

    # Empty server -> 404 error in subprocess -> fast failure or timeout cleanup
    with MockRangeHTTPServer({}) as srv:
        env = write_sitecustomize_redirector(tmp_path, srv.base_url)
        script = (
            "import sys; "
            f"sys.path.insert(0, {str((target_root / 'research' / 'kimi_k31_lab').resolve())!r}); "
            "from hf_range_fetcher import SubprocessShardPrefetcher; "
            f"pf = SubprocessShardPrefetcher({str(work_root)!r}, [1], max_workers=1, roll_dir_override={str(roll_dir)!r}); "
            "pf.start(); "
            "raised = False\n"
            "try:\n"
            "    pf.get_shard_path(1, timeout_s=0.4)\n"
            "except (TimeoutError, RuntimeError, Exception):\n"
            "    raised = True\n"
            "finally:\n"
            "    pf.close()\n"
            "assert raised, 'Expected timeout/runtime error on failed shard fetch'\n"
            "print('CLEAN_ERR')"
        )
        res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=20)
        assert res.returncode == 0, res.stderr
        assert "CLEAN_ERR" in res.stdout
        assert not list(roll_dir.glob("*.tmp"))


@pytest.mark.feature("F2")
def test_T2_F2_05_subprocess_prefetcher_idempotent_release_and_double_close(target_root: Path, tmp_path: Path):
    hf = load_lab_module(target_root, "hf_range_fetcher")
    cls = getattr(hf, "SubprocessShardPrefetcher", None)
    assert cls is not None
    pf = cls(tmp_path / "idem_work", [1, 2], roll_dir_override=tmp_path / "idem_roll")
    pf.release_shard(1)
    pf.release_shard(1)  # repeated release is idempotent
    pf.release_shard(5)  # valid but unrequested layer is safe no-op
    pf.close()
    pf.close()


# ===========================================================================
# F3: Pure-Weight Branch-Mesh AST & Symmetry / Boundary Tests (6 tests)
# ===========================================================================

@pytest.mark.feature("F3")
def test_T2_F3_01_branch_mesh_ast_zero_prompts_zero_scipy_tf32_false(target_root: Path):
    errs = validate_ast_policy_for_file(target_root / "research" / "kimi_k31_lab" / "pure_weight_branch_mesh.py")
    assert not errs, f"pure_weight_branch_mesh AST violations: {errs}"


@pytest.mark.feature("F3")
def test_T2_F3_02_branch_mesh_exact_zero_determinism_repeated_calls(target_root: Path, mini_kimi):
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    args = (
        1,
        mini_kimi["layers_spine"][0],
        mini_kimi["layers_spine"][1],
        mini_kimi["layers_spine"][2],
        mini_kimi["embed_head"],
        mini_kimi["layers_experts_float"][1],
    )
    r1 = call_compute_layer_branch_mesh(bm, *args)
    r2 = call_compute_layer_branch_mesh(bm, *args)
    for k, v1 in r1.items():
        if isinstance(v1, torch.Tensor):
            diff = float((v1 - r2[k]).abs().max().item())
            assert diff == 0.0, f"Non-zero determinism diff on {k}: {diff}"
        elif isinstance(v1, dict):
            for sk, sv1 in v1.items():
                t1 = torch.as_tensor(sv1)
                t2 = torch.as_tensor(r2[k][sk])
                if t1.dtype.is_floating_point:
                    diff = float((t1 - t2).abs().max().item())
                    assert diff == 0.0, f"Non-zero determinism diff on {k}.{sk}: {diff}"


@pytest.mark.feature("F3")
def test_T2_F3_03_branch_mesh_switch_permutation_invariance(target_root: Path, mini_kimi):
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    w1, w2, w3 = mini_kimi["layers_experts_float"][1]
    M_exp = w1.shape[1]
    perm = torch.arange(M_exp - 1, -1, -1)

    r1 = call_compute_layer_branch_mesh(
        bm, 1, mini_kimi["layers_spine"][0], mini_kimi["layers_spine"][1], mini_kimi["layers_spine"][2],
        mini_kimi["embed_head"], (w1, w2, w3),
    )
    r2 = call_compute_layer_branch_mesh(
        bm, 1, mini_kimi["layers_spine"][0], mini_kimi["layers_spine"][1], mini_kimi["layers_spine"][2],
        mini_kimi["embed_head"], (w1[:, perm, :], w2[:, :, perm], w3[:, perm, :]),
    )
    for sec, k in (("experts", "trunk_reasoning_branch_score"), ("experts", "deadend_cloud_leaf_score"), ("heads", "cloud_memory_score")):
        diff = float((get_coord(r1, sec, k) - get_coord(r2, sec, k)).abs().max().item())
        assert diff < 1e-6, f"Switch permutation changed {k} by {diff}"


@pytest.mark.feature("F3")
def test_T2_F3_04_branch_mesh_orthogonal_and_positive_scale_gauge_invariance(target_root: Path, mini_kimi):
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    cfg = mini_kimi["cfg"]
    H = cfg.hidden_size
    # Deterministic orthogonal matrix Q on hidden space
    idx = torch.arange(H, dtype=torch.float64)
    A = torch.sin(idx[:, None] * 0.37 + idx[None, :] * 0.19)
    Q, _ = torch.linalg.qr(A)
    Q = Q.to(torch.float32)

    sp0 = {k: v.clone() for k, v in mini_kimi["layers_spine"][0].items()}
    sp1 = {k: v.clone() for k, v in mini_kimi["layers_spine"][1].items()}
    sp2 = {k: v.clone() for k, v in mini_kimi["layers_spine"][2].items()}
    eh = {k: v.clone() for k, v in mini_kimi["embed_head"].items()}

    # Rotate hidden space columns/rows by Q
    p0 = "language_model.model.layers.0"
    sp0[f"{p0}.mlp.down_proj.weight"] = Q @ sp0[f"{p0}.mlp.down_proj.weight"]

    p1 = "language_model.model.layers.1"
    sp1[f"{p1}.block_sparse_moe.routed_expert_down_proj.weight"] = sp1[f"{p1}.block_sparse_moe.routed_expert_down_proj.weight"] @ Q.T
    sp1[f"{p1}.block_sparse_moe.routed_expert_up_proj.weight"] = Q @ sp1[f"{p1}.block_sparse_moe.routed_expert_up_proj.weight"]
    sp1[f"{p1}.block_sparse_moe.gate.weight"] = sp1[f"{p1}.block_sparse_moe.gate.weight"] @ Q.T
    sp1[f"{p1}.self_attn.o_proj.weight"] = Q @ sp1[f"{p1}.self_attn.o_proj.weight"]
    for nm in ("q_proj", "k_proj", "v_proj", "g_proj", "b_proj", "f_a_proj"):
        if f"{p1}.self_attn.{nm}.weight" in sp1:
            sp1[f"{p1}.self_attn.{nm}.weight"] = sp1[f"{p1}.self_attn.{nm}.weight"] @ Q.T
    sp1[f"{p1}.block_sparse_moe.shared_experts.gate_proj.weight"] = sp1[f"{p1}.block_sparse_moe.shared_experts.gate_proj.weight"] @ Q.T
    sp1[f"{p1}.block_sparse_moe.shared_experts.up_proj.weight"] = sp1[f"{p1}.block_sparse_moe.shared_experts.up_proj.weight"] @ Q.T
    sp1[f"{p1}.block_sparse_moe.shared_experts.down_proj.weight"] = Q @ sp1[f"{p1}.block_sparse_moe.shared_experts.down_proj.weight"]

    p2 = "language_model.model.layers.2"
    sp2[f"{p2}.block_sparse_moe.shared_experts.gate_proj.weight"] = sp2[f"{p2}.block_sparse_moe.shared_experts.gate_proj.weight"] @ Q.T
    sp2[f"{p2}.block_sparse_moe.shared_experts.up_proj.weight"] = sp2[f"{p2}.block_sparse_moe.shared_experts.up_proj.weight"] @ Q.T
    sp2[f"{p2}.block_sparse_moe.gate.weight"] = sp2[f"{p2}.block_sparse_moe.gate.weight"] @ Q.T
    for nm in ("q_proj", "k_proj", "v_proj", "g_proj", "b_proj", "f_a_proj"):
        if f"{p2}.self_attn.{nm}.weight" in sp2:
            sp2[f"{p2}.self_attn.{nm}.weight"] = sp2[f"{p2}.self_attn.{nm}.weight"] @ Q.T

    eh["language_model.model.embed_tokens.weight"] = eh["language_model.model.embed_tokens.weight"] @ Q.T
    eh["language_model.lm_head.weight"] = eh["language_model.lm_head.weight"] @ Q.T

    # Positive switch diagonal scale D_c on expert switches
    w1, w2, w3 = mini_kimi["layers_experts_float"][1]
    d = torch.linspace(0.5, 2.0, w1.shape[1], dtype=w1.dtype)
    w1_s = w1 * d[None, :, None]
    w3_s = w3 * d[None, :, None]
    w2_s = w2 / d[None, None, :]

    r1 = call_compute_layer_branch_mesh(
        bm, 1, mini_kimi["layers_spine"][0], mini_kimi["layers_spine"][1], mini_kimi["layers_spine"][2],
        mini_kimi["embed_head"], (w1, w2, w3),
    )
    r2 = call_compute_layer_branch_mesh(
        bm, 1, sp0, sp1, sp2, eh, (w1_s, w2_s, w3_s),
    )
    for sec, k in (("experts", "trunk_reasoning_branch_score"), ("experts", "deadend_cloud_leaf_score"), ("heads", "cloud_memory_score")):
        diff = float((get_coord(r1, sec, k) - get_coord(r2, sec, k)).abs().max().item())
        assert diff < 1e-4, f"Gauge rotation+scaling shifted {k} by {diff}"


@pytest.mark.feature("F3")
def test_T2_F3_05_branch_mesh_layer0_dense_and_layer92_final_boundary(target_root: Path, mini_kimi):
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    # L1 using L0 dense spine_prev
    r_first = call_compute_layer_branch_mesh(
        bm, 1, mini_kimi["layers_spine"][0], mini_kimi["layers_spine"][1], mini_kimi["layers_spine"][2],
        mini_kimi["embed_head"], mini_kimi["layers_experts_float"][1],
    )
    # Final layer L3 (analogous to L92) with spine_next=None
    r_last = call_compute_layer_branch_mesh(
        bm, 3, mini_kimi["layers_spine"][2], mini_kimi["layers_spine"][3], None,
        mini_kimi["embed_head"], mini_kimi["layers_experts_float"][3],
    )
    for r in (r_first, r_last):
        for v in r.values():
            if isinstance(v, torch.Tensor):
                assert torch.isfinite(v).all()
            elif isinstance(v, dict):
                for sv in v.values():
                    assert torch.isfinite(torch.as_tensor(sv)).all()


@pytest.mark.feature("F3")
def test_T2_F3_06_branch_mesh_degenerate_zero_expert_and_tied_ranks(target_root: Path, mini_kimi):
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    fn = getattr(bm, "_z_rank", None) or getattr(bm, "rank_standardize", None)
    assert callable(fn)
    tied = torch.tensor([5.0, 5.0, 5.0, 5.0], dtype=torch.float32)
    zt = torch.as_tensor(fn(tied))
    assert torch.isfinite(zt).all()

    w1, w2, w3 = [t.clone() for t in mini_kimi["layers_experts_float"][1]]
    w1[5] = 0.0
    w2[5] = 0.0
    w3[5] = 0.0
    r = call_compute_layer_branch_mesh(
        bm, 1, mini_kimi["layers_spine"][0], mini_kimi["layers_spine"][1], mini_kimi["layers_spine"][2],
        mini_kimi["embed_head"], (w1, w2, w3),
    )
    for v in r.values():
        if isinstance(v, torch.Tensor):
            assert torch.isfinite(v).all()
        elif isinstance(v, dict):
            for sv in v.values():
                assert torch.isfinite(torch.as_tensor(sv)).all()


# ===========================================================================
# F4: Pure-Cut Carver AST, Boundaries & Reload Round-Trip (6 tests)
# ===========================================================================

@pytest.mark.feature("F4")
def test_T2_F4_01_carver_ast_zero_coarsening_merging_smashing_probing(target_root: Path):
    errs = validate_ast_policy_for_file(target_root / "research" / "kimi_k31_lab" / "pure_cut_kimi_carver.py")
    assert not errs, f"pure_cut_kimi_carver AST violations: {errs}"


@pytest.mark.feature("F4")
def test_T2_F4_02_carver_zero_pct_cut_exact_identity(target_root: Path, mini_kimi, tmp_path: Path):
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    carver = load_lab_module(target_root, "pure_cut_kimi_carver")
    eng = load_lab_module(target_root, "kimi_layer_engine")
    cfg = mini_kimi["cfg"]
    ecfg = cfg.to_engine_config(eng)

    lidx = 1
    atlas = call_compute_layer_branch_mesh(
        bm, lidx, mini_kimi["layers_spine"][0], mini_kimi["layers_spine"][1], mini_kimi["layers_spine"][2],
        mini_kimi["embed_head"], mini_kimi["layers_experts_float"][1],
    )
    plan = carver.select_pure_cut_plan(
        atlas, {"expert_cut_frac": 0.0, "late_layer_start": 99, "cut_kda_heads": False, "cut_shared_switches": False}
    )
    assert len(plan_get(plan, "cut_eids")) == 0
    assert len(plan_get(plan, "cut_kda_heads")) == 0
    assert len(plan_get(plan, "cut_shared_switches")) == 0

    res = call_physically_carve_layer_and_export(
        carver, layer_idx=lidx, plan=plan,
        spine_weights=mini_kimi["layers_spine"][lidx],
        expert_weights=mini_kimi["layers_experts_mxfp4"][lidx],
        out_dir=tmp_path / "id0", cfg=cfg,
    )
    carved = res["tensors"]
    x = torch.linspace(-0.5, 0.5, 2 * 4 * cfg.hidden_size, dtype=torch.float32).reshape(2, 4, cfg.hidden_size)

    def _run(sp_w, exp_w):
        st = eng.AttnResStream(x.clone(), num_layers=ecfg.num_hidden_layers, block_size=ecfg.attn_res_block_size)
        eng.run_single_layer(st, 0, mini_kimi["layers_spine"][0], None, ecfg, use_fla=False)
        ldr = eng.make_dict_expert_loader(exp_w, lidx, x.device, x.dtype)
        eng.run_single_layer(st, lidx, sp_w, ldr, ecfg, use_fla=False)
        return st.pending

    y_orig = _run(mini_kimi["layers_spine"][lidx], mini_kimi["layers_experts_mxfp4"][lidx])
    y_carv = _run(carved, carved)
    assert float((y_orig - y_carv).abs().max().item()) == 0.0


@pytest.mark.feature("F4")
def test_T2_F4_03_carver_never_empties_experts_heads_or_switches(target_root: Path, mini_kimi):
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    carver = load_lab_module(target_root, "pure_cut_kimi_carver")

    # Aggressive policy on L12 (hub) and L72 (late)
    atlas_12 = call_compute_layer_branch_mesh(
        bm,
        12,
        rekey_layer_dict(mini_kimi["layers_spine"][1], 1, 11),
        rekey_layer_dict(mini_kimi["layers_spine"][1], 1, 12),
        rekey_layer_dict(mini_kimi["layers_spine"][2], 2, 13),
        mini_kimi["embed_head"],
        mini_kimi["layers_experts_float"][1],
    )
    plan_12 = carver.select_pure_cut_plan(
        atlas_12, {"expert_cut_frac": 0.999, "late_layer_start": 1, "late_head_start": 1, "cut_kda_heads": True, "kda_head_cut_count": 99, "kda_head_cut_frac": 0.999, "cut_shared_switches": True, "shared_cut_frac": 0.999}
    )
    assert len(plan_get(plan_12, "keep_eids")) >= 1
    assert len(plan_get(plan_12, "cut_kda_heads")) == 0, "L12 hub must NEVER cut KDA heads"

    atlas_72 = call_compute_layer_branch_mesh(
        bm,
        72,
        rekey_layer_dict(mini_kimi["layers_spine"][1], 1, 71),
        rekey_layer_dict(mini_kimi["layers_spine"][1], 1, 72),
        rekey_layer_dict(mini_kimi["layers_spine"][2], 2, 73),
        mini_kimi["embed_head"],
        mini_kimi["layers_experts_float"][1],
    )
    atlas_72["is_control_bus_hub"] = False
    plan_72 = carver.select_pure_cut_plan(
        atlas_72, {"expert_cut_frac": 0.999, "late_layer_start": 62, "late_head_start": 62, "late_shared_start": 62, "cut_kda_heads": True, "kda_head_cut_count": 99, "kda_head_cut_frac": 0.999, "cut_shared_switches": True, "shared_cut_frac": 0.999}
    )
    assert len(plan_get(plan_72, "keep_eids")) >= 1
    assert len(plan_get(plan_72, "kept_kda_heads")) >= 1
    assert len(plan_get(plan_72, "kept_shared_switches")) >= 1


@pytest.mark.feature("F4")
def test_T2_F4_04_carver_q_cloud_shielded_full_rank_prot_returns_empty_not_leak(target_root: Path):
    carver = load_lab_module(target_root, "pure_cut_kimi_carver")
    if callable(getattr(carver, "build_shielded_cloud_subspace", None)):
        d = 16
        # Case 1: Identical Fc == Fp + full-rank W_prot
        Fc = torch.eye(d, dtype=torch.float64)
        Fp = torch.eye(d, dtype=torch.float64)
        W_prot = torch.eye(d, dtype=torch.float64)
        sub = carver.build_shielded_cloud_subspace(Fc, Fp, W_gate_protected=W_prot, k_sub=4, layer_idx=1)
        assert float(sub["prot_max_overlap"]) < 1e-6

        # Case 2: Non-zero Fc != Fp where positive (Fc - Fp) cloud span lies strictly inside Q_prot (k_prot <= d // 2)
        Fc_in = torch.zeros((4, d), dtype=torch.float64)
        Fc_in[0, 0] = 1.0
        Fc_in[1, 1] = 1.0
        Fc_in[2, 0] = 1.0
        Fc_in[3, 1] = 1.0
        Fp_out = torch.zeros((4, d), dtype=torch.float64)
        Fp_out[0, 8] = 1.0
        Fp_out[1, 9] = 1.0
        Fp_out[2, 8] = 1.0
        Fp_out[3, 9] = 1.0
        # Weight dims 0,1 heavily so _orthonormal_top_span captures them cleanly while k_prot <= d // 2
        W_gate_sub = torch.zeros((3, d), dtype=torch.float64)
        W_gate_sub[0, 0] = 10.0
        W_gate_sub[1, 1] = 10.0
        W_gate_sub[2, 2] = 0.5
        W_heads_sub = torch.zeros((d, 3), dtype=torch.float64)
        W_heads_sub[0, 0] = 10.0
        W_heads_sub[1, 1] = 10.0
        W_heads_sub[3, 2] = 0.5
        sub_nz = carver.build_shielded_cloud_subspace(
            Fc_in, Fp_out,
            W_gate_protected=W_gate_sub,
            W_open_heads_out=W_heads_sub,
            k_sub=4,
            layer_idx=1,
        )
        assert int(sub_nz["k_prot"]) <= d // 2
        assert int(sub_nz["k_got"]) == 0, f"Expected k_got=0 when Fc-Fp lies inside Q_prot, got {sub_nz['k_got']}"
        Q_p_nz = sub_nz["Q_prot"].double()
        Q_c_nz = sub_nz["Q_cloud_shielded"].double()
        ov_nz = float((Q_p_nz.T @ Q_c_nz).abs().max().item()) if Q_c_nz.numel() > 0 else 0.0
        assert ov_nz < 1e-6
    else:
        q_fn = getattr(carver, "compute_q_cloud_shielded", None) or getattr(carver, "build_q_cloud_shielded", None)
        assert callable(q_fn)
        d = 16
        Q_prot = torch.eye(d, d, dtype=torch.float64)
        C_diff = torch.eye(d, dtype=torch.float64)
        Q_c = q_fn(Q_prot, C_diff, rank=4)
        assert Q_c.shape == (d, 0)
        assert (Q_prot.T @ Q_c).numel() == 0

        # Non-zero C_diff lying strictly inside partial Q_prot (k_prot = 4 <= d // 2)
        Q_prot_sub = torch.eye(d, 4, dtype=torch.float64)
        C_diff_in = torch.zeros((d, d), dtype=torch.float64)
        C_diff_in[0, 0] = 2.0
        C_diff_in[1, 1] = 1.5
        C_diff_in[8, 8] = -2.0
        Q_c_sub = q_fn(Q_prot_sub, C_diff_in, rank=4)
        assert Q_c_sub.shape == (d, 0)
        ov_sub = float((Q_prot_sub.T @ Q_c_sub).abs().max().item()) if Q_c_sub.numel() > 0 else 0.0
        assert ov_sub < 1e-6


@pytest.mark.feature("F4")
def test_T2_F4_05_carver_disk_export_reload_zero_diff_with_biases_and_slices(target_root: Path, mini_kimi, tmp_path: Path):
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    carver = load_lab_module(target_root, "pure_cut_kimi_carver")
    eng = load_lab_module(target_root, "kimi_layer_engine")
    cfg = mini_kimi["cfg"]
    ecfg = cfg.to_engine_config(eng)
    lidx = 1

    atlas = call_compute_layer_branch_mesh(
        bm, lidx, mini_kimi["layers_spine"][0], mini_kimi["layers_spine"][1], mini_kimi["layers_spine"][2],
        mini_kimi["embed_head"], mini_kimi["layers_experts_float"][1],
    )
    atlas["is_control_bus_hub"] = False
    plan = carver.select_pure_cut_plan(
        atlas,
        {
            "expert_cut_frac": 0.35, "late_layer_start": 1, "late_head_start": 1, "late_shared_start": 1,
            "cut_kda_heads": True, "kda_head_cut_count": 1, "force_cut_kda_heads": [cfg.num_attention_heads - 1],
            "cut_shared_switches": True, "shared_cut_frac": 0.2,
        },
    )
    pre_o = torch.ones((cfg.num_attention_heads, cfg.head_dim), dtype=torch.float32) * 0.1
    exp_dir = tmp_path / "reload_export"
    res = call_physically_carve_layer_and_export(
        carver, layer_idx=lidx, plan=plan,
        spine_weights=mini_kimi["layers_spine"][lidx],
        expert_weights=mini_kimi["layers_experts_mxfp4"][lidx],
        out_dir=exp_dir, cfg=cfg, dc_means={"kda_pre_o": pre_o, "mean_head_pre": pre_o},
    )
    mem_tensors = res["tensors"]
    saved_files = sorted(exp_dir.glob("*.pt"))
    assert saved_files, "No carved .pt file written on export"
    disk_tensors = {}
    for sf in saved_files:
        disk_tensors.update(torch.load(sf, map_location="cpu", weights_only=True))

    x = torch.linspace(-0.3, 0.3, 1 * 3 * cfg.hidden_size, dtype=torch.float32).reshape(1, 3, cfg.hidden_size)

    def _eval(tdict):
        st = eng.AttnResStream(x.clone(), num_layers=ecfg.num_hidden_layers, block_size=ecfg.attn_res_block_size)
        eng.run_single_layer(st, 0, mini_kimi["layers_spine"][0], None, ecfg, use_fla=False)
        ldr = eng.make_dict_expert_loader(tdict, lidx, x.device, x.dtype)
        eng.run_single_layer(st, lidx, tdict, ldr, ecfg, use_fla=False)
        return st.pending

    assert float((_eval(mem_tensors) - _eval(disk_tensors)).abs().max().item()) == 0.0


@pytest.mark.feature("F4")
def test_T2_F4_06_engine_kda_a_log_narrowing_preserved_under_head_slicing(target_root: Path, mini_kimi):
    eng = load_lab_module(target_root, "kimi_layer_engine")
    cfg = mini_kimi["cfg"]
    ecfg = cfg.to_engine_config(eng)
    lidx = 1
    sp = {k: v.clone() for k, v in mini_kimi["layers_spine"][lidx].items()}
    sa = f"language_model.model.layers.{lidx}.self_attn"
    # Keep first 3 of 4 heads while A_log stays [head_dim=16] (> H_kept=3)
    H_kept, D = 3, cfg.head_dim
    sp[f"{sa}.o_proj.weight"] = sp[f"{sa}.o_proj.weight"][:, : H_kept * D]
    for nm in ("q_proj", "k_proj", "v_proj", "g_proj", "f_b_proj", "q_conv1d", "k_conv1d", "v_conv1d", "dt_bias"):
        sp[f"{sa}.{nm}.weight" if nm != "dt_bias" else f"{sa}.dt_bias"] = sp[f"{sa}.{nm}.weight" if nm != "dt_bias" else f"{sa}.dt_bias"][: H_kept * D]
    sp[f"{sa}.b_proj.weight"] = sp[f"{sa}.b_proj.weight"][:H_kept]

    h_in = torch.ones((1, 4, cfg.hidden_size), dtype=torch.float32) * 0.2
    out, ph = eng.run_kda_attention(h_in, sp, f"language_model.model.layers.{lidx}", ecfg, use_fla=False, return_per_head_out=True)
    assert out.shape == h_in.shape and torch.isfinite(out).all()
    assert ph.shape == (1, 4, H_kept)


# ===========================================================================
# F5: Self-Test / Smoke Corner & Negative Tests (5 tests)
# ===========================================================================

@pytest.mark.feature("F5")
def test_T2_F5_01_selftest_detects_non_determinism_if_seeded_differently(target_root: Path, tmp_path: Path):
    lab_dir = (target_root / "research" / "kimi_k31_lab").resolve()
    bm_src = (lab_dir / "pure_weight_branch_mesh.py").read_text(encoding="utf-8")
    if "det_diff = _compare_meshes(res1, res1_b)" in bm_src:
        mut = bm_src.replace(
            "det_diff = _compare_meshes(res1, res1_b)",
            "det_diff = _compare_meshes(res1, res1_b)\n    det_diff = 0.123",
            1,
        )
    else:
        mut = bm_src.replace("assert det == 0.0", "det = 0.123\n    assert det == 0.0", 1)
    assert mut != bm_src, "Failed to inject determinism perturbation inside run_selftest/_selftest"
    p = tmp_path / "mut_bm.py"
    p.write_text(mut, encoding="utf-8")
    env = os.environ.copy()
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{lab_dir}{os.pathsep}{prev_pp}" if prev_pp else str(lab_dir)
    res = subprocess.run([sys.executable, str(p), "--selftest"], env=env, capture_output=True, text=True, timeout=30)
    assert res.returncode != 0
    assert "ModuleNotFoundError" not in res.stderr, f"Unexpected import error: {res.stderr}"
    assert ("FAILED" in (res.stdout + res.stderr)) or ("AssertionError" in res.stderr), (
        f"Expected --selftest AssertionError/FAILED, got stdout={res.stdout!r}, stderr={res.stderr!r}"
    )


@pytest.mark.feature("F5")
def test_T2_F5_02_selftest_and_smoke_leave_no_temp_artifacts_in_repo(target_root: Path):
    lab = target_root / "research" / "kimi_k31_lab"
    before = set(p.name for p in lab.iterdir())
    for script, flag in (("pure_weight_branch_mesh.py", "--selftest"), ("pure_cut_kimi_carver.py", "--smoke")):
        res = subprocess.run([sys.executable, str(lab / script), flag], capture_output=True, text=True, timeout=30)
        assert res.returncode == 0, res.stderr
    after = set(p.name for p in lab.iterdir())
    new_items = after - before - {"__pycache__"}
    assert not new_items, f"Selftest/smoke left artifacts in lab dir: {new_items}"


@pytest.mark.feature("F5")
def test_T2_F5_03_selftest_works_under_cpu_only_no_cuda(target_root: Path):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    for script, flag in (("pure_weight_branch_mesh.py", "--selftest"), ("pure_cut_kimi_carver.py", "--smoke")):
        p = target_root / "research" / "kimi_k31_lab" / script
        res = subprocess.run([sys.executable, str(p), flag], env=env, capture_output=True, text=True, timeout=30)
        assert res.returncode == 0, res.stderr


@pytest.mark.feature("F5")
def test_T2_F5_04_no_top_level_heavy_imports_across_local_modules(target_root: Path):
    for fname in ("mxfp4_ops.py", "kimi_layer_engine.py", "hf_range_fetcher.py", "pure_weight_branch_mesh.py", "pure_cut_kimi_carver.py"):
        errs = validate_ast_policy_for_file(target_root / "research" / "kimi_k31_lab" / fname)
        assert not [e for e in errs if "top-level import" in e], errs


@pytest.mark.feature("F5")
def test_T2_F5_05_mxfp4_edge_exponents_0_127_255_exact(target_root: Path):
    mx = load_lab_module(target_root, "mxfp4_ops")
    f = mx.e8m0_to_float(torch.tensor([[0, 127, 255]], dtype=torch.uint8))
    assert float(f[0, 0].item()) == 2.0 ** -127
    assert float(f[0, 1].item()) == 1.0
    assert float(f[0, 2].item()) == 0.0

    pk = torch.randint(0, 256, (4, 16), dtype=torch.uint8)
    sc = torch.full((4, 1), 127, dtype=torch.uint8)
    d1 = mx.dequantize_mxfp4(pk, sc, out_dtype=torch.float32)
    d2 = mx.dequantize_mxfp4_batch(pk.unsqueeze(0), sc.unsqueeze(0), out_dtype=torch.float32)[0]
    assert torch.equal(d1, d2)


# ===========================================================================
# F6: Stage 1 AST Zero-Leakage & Negative Schema Tests (5 tests)
# ===========================================================================

@pytest.mark.feature("F6")
def test_T2_F6_01_stage1_ast_no_heldout_benchmarks_and_no_halfb_in_discovery(target_root: Path):
    errs = validate_ast_policy_for_file(target_root / "research" / "kimi_k31_lab" / "sprint2_stage1_branch_mesh_lab.py")
    assert not errs, f"Stage 1 AST violations: {errs}"


@pytest.mark.feature("F6")
def test_T2_F6_02_stage1_validator_rejects_auroc_below_sprint1_floor():
    d = _make_compliant_stage1_json()
    d["blind_half_b_grading"]["combined_auroc"] = 0.58
    d["blind_half_b_grading"]["per_signal"]["combined"]["auroc"] = 0.58
    assert validate_stage1_json(d)


@pytest.mark.feature("F6")
def test_T2_F6_03_stage1_validator_rejects_missing_layer_from_5layer_set():
    d = _make_compliant_stage1_json()
    d["layers_analyzed"] = [4, 44, 72, 92]
    assert validate_stage1_json(d)


@pytest.mark.feature("F6")
def test_T2_F6_04_stage1_validator_rejects_nonzero_identity_at_0pct_cut():
    d = _make_compliant_stage1_json()
    d["frontier_sweep"][0]["max_diff"] = 1e-4
    assert validate_stage1_json(d)


@pytest.mark.feature("F6")
def test_T2_F6_05_stage1_validator_rejects_l12_control_bus_cut():
    d = _make_compliant_stage1_json()
    d["l12_narrow_heads_cut"] = 3
    assert validate_stage1_json(d)


# ===========================================================================
# F7: Stage 2 AST & Negative Schema Tests (5 tests)
# ===========================================================================

@pytest.mark.feature("F7")
def test_T2_F7_01_stage2_ast_zero_prompts_zero_leakage_zero_coarsening(target_root: Path):
    errs = validate_ast_policy_for_file(target_root / "research" / "kimi_k31_lab" / "sprint2_stage2_parallel_pure_cut.py")
    assert not errs, f"Stage 2 AST violations: {errs}"


@pytest.mark.feature("F7")
def test_T2_F7_02_stage2_validator_rejects_nan_or_inf_or_nonzero_reload():
    for bad_k, bad_v in (("n_nan", 1), ("n_inf", 2), ("reload_max_diff", 1e-5)):
        d = _make_compliant_stage2_json()
        d[bad_k] = bad_v
        assert validate_stage2_json(d)


@pytest.mark.feature("F7")
def test_T2_F7_03_stage2_validator_rejects_incomplete_layer_coverage():
    d = _make_compliant_stage2_json()
    d["n_moe_layers"] = 91
    d["per_layer"] = d["per_layer"][:-1]
    assert validate_stage2_json(d)


@pytest.mark.feature("F7")
def test_T2_F7_04_stage2_validator_rejects_shield_breach_or_mxfp4_diff():
    for bad_k, bad_v in (("l12_narrow_heads_cut", 2), ("dsa_heads_cut", 1), ("max_q_prot_overlap", 1e-4), ("kept_mxfp4_bitwise_diff", 1e-3)):
        d = _make_compliant_stage2_json()
        d[bad_k] = bad_v
        assert validate_stage2_json(d)


@pytest.mark.feature("F7")
def test_T2_F7_05_stage2_validator_rejects_artificial_uniform_expert_cap():
    d = _make_compliant_stage2_json()
    for row in d["per_layer"]:
        if row["layer_idx"] >= 1:
            row["keep_eids"] = list(range(100))
    assert validate_stage2_json(d)


# ===========================================================================
# F8: Stage 3 AST & Negative Schema Tests (5 tests)
# ===========================================================================

@pytest.mark.feature("F8")
def test_T2_F8_01_stage3_ast_no_hf_downloads_no_tf32_true_no_carve_mutation(target_root: Path):
    errs = validate_ast_policy_for_file(target_root / "research" / "kimi_k31_lab" / "sprint2_stage3_unseen_certify.py")
    assert not errs, f"Stage 3 AST violations: {errs}"


@pytest.mark.feature("F8")
def test_T2_F8_02_stage3_validator_rejects_nonzero_determinism_or_reload_diff():
    for k in ("determinism_max_diff", "reload_max_diff"):
        d = _make_compliant_stage3_json()
        d[k] = 1e-4
        assert validate_stage3_json(d)


@pytest.mark.feature("F8")
def test_T2_F8_03_stage3_validator_rejects_mismatched_control_budget():
    d = _make_compliant_stage3_json()
    d["arms"]["same_size_matched_control"]["parameter_census"]["kda_heads_cut"] += 5
    assert validate_stage3_json(d)


@pytest.mark.feature("F8")
def test_T2_F8_04_stage3_validator_rejects_if_trivia_not_collapsed_or_control_ties_core():
    d1 = _make_compliant_stage3_json()
    d1["arms"]["pure_cut_reasoning_core"]["public_benchmarks"]["trivia_qa"]["acc"] = 0.65
    assert validate_stage3_json(d1)

    d2 = _make_compliant_stage3_json()
    d2["arms"]["same_size_matched_control"]["public_benchmarks"] = copy.deepcopy(
        d2["arms"]["pure_cut_reasoning_core"]["public_benchmarks"]
    )
    assert validate_stage3_json(d2)


@pytest.mark.feature("F8")
def test_T2_F8_05_stage3_validator_rejects_missing_verbatim_transcripts():
    d = _make_compliant_stage3_json()
    d["arms"]["pure_cut_reasoning_core"]["transcripts"] = []
    assert validate_stage3_json(d)


# ===========================================================================
# F9: Report, Visuals, Git & Benchmark Disjointness Boundary Tests (5 tests)
# ===========================================================================

@pytest.mark.feature("F9")
def test_T2_F9_01_report_validator_rejects_jargon_in_plain_english_top(tmp_path: Path):
    rp = tmp_path / "BAD-REPORT.md"
    raw = [_make_compliant_stage1_json(), _make_compliant_stage2_json(), _make_compliant_stage3_json()]
    for jargon in ("weight_packed", "o_proj.bias", "Q_cloud_shielded", "erfinv", "TF32", "MXFP4", "σ"):
        rp.write_text(
            f"# Report\n\nWe tuned {jargon} on unseen Half B with untested caveat.\n\n## Under the Hood\n- `a.py` `b.json`\n",
            encoding="utf-8",
        )
        assert validate_sprint2_report(rp, raw), f"Report validator failed to reject '{jargon}'"


@pytest.mark.feature("F9")
def test_T2_F9_02_report_validator_rejects_mismatched_json_numbers(tmp_path: Path):
    rp = tmp_path / "FABRICATED.md"
    _write_compliant_report(rp)
    txt = rp.read_text(encoding="utf-8").replace("84.0%", "42.7%")
    rp.write_text(txt, encoding="utf-8")
    raw = [_make_compliant_stage1_json(), _make_compliant_stage2_json(), _make_compliant_stage3_json()]
    assert validate_sprint2_report(rp, raw), "Report validator failed to catch ungrounded metric 42.7%"


@pytest.mark.feature("F9")
def test_T2_F9_03_png_validator_rejects_corrupt_or_empty_png(tmp_path: Path):
    empty_p = tmp_path / "empty.png"
    empty_p.write_bytes(b"")
    assert validate_png_file(empty_p)

    fake_p = tmp_path / "fake.png"
    fake_p.write_bytes(b"NOT A PNG FILE" * 2000)
    assert validate_png_file(fake_p)


@pytest.mark.feature("F9")
def test_T2_F9_04_git_validator_rejects_large_binary_in_status(tmp_path: Path):
    repo = tmp_path / "repo"
    (repo / "research" / "kimi_k31_lab").mkdir(parents=True)
    subprocess.run(["git", "-C", str(repo), "init", "-b", "feat/kimi-k31-fast-lab"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@e.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True, capture_output=True)
    (repo / "README.md").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)
    assert not validate_git_hygiene(repo)

    (repo / "research" / "kimi_k31_lab" / "bad.safetensors").write_bytes(b"0000")
    assert validate_git_hygiene(repo)


@pytest.mark.feature("F9")
def test_T2_F9_05_all_6_benchmark_jsonls_match_manifest_and_are_disjoint_from_train(target_root: Path):
    bdir = target_root / "research" / "reasoning_geometry" / "benchmarks"
    manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == EXPECTED_BENCHMARK_COUNTS

    def _norm(s: str) -> str:
        s = s.lower().strip()
        return " ".join(re.sub(r"[^a-z0-9\s]", " ", s).split())

    def _load(name: str):
        return [json.loads(ln) for ln in (bdir / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    train_texts = []
    train_raw = set()
    for tname in TRAIN_BENCHMARK_NAMES:
        rows = _load(tname)
        for r in rows:
            train_raw.add(json.dumps(r, sort_keys=True))
            txt = r.get("prompt") or r.get("question") or ""
            train_texts.append(_norm(txt))
    train_set = set(train_texts)

    required_keys = {
        "gsm8k": {"answer_num", "full_answer", "question"},
        "arc_challenge": {"answerKey", "labels", "question", "texts"},
        "cruxeval_o": {"code", "id", "input", "output"},
        "squad_v2": {"answers", "context", "is_unanswerable", "question"},
        "hotpot_qa": {"answer", "paragraphs", "question"},
        "trivia_qa": {"aliases", "answer", "question"},
    }

    for bname, exp_cnt in EXPECTED_BENCHMARK_COUNTS.items():
        rows = _load(bname)
        assert len(rows) == exp_cnt, f"{bname} count {len(rows)} != {exp_cnt}"
        uniq_q = set()
        for r in rows:
            assert required_keys[bname].issubset(r.keys()), f"{bname} missing keys"
            assert json.dumps(r, sort_keys=True) not in train_raw
            q_field = r.get("question") or r.get("code") or ""
            qn = _norm(q_field)
            uniq_q.add(qn)
            assert qn not in train_set, f"Exact overlap in {bname}"
            if len(qn) >= 12:
                assert not any(qn in tr for tr in train_texts), f"Substring overlap in {bname}"
        assert len(uniq_q) == exp_cnt, f"Duplicate entries inside {bname}"


# ===========================================================================
# Iteration-2 Hardening Regression Checks (Acceptance Bypasses, Aliases, AST)
# ===========================================================================

@pytest.mark.feature("F6")
def test_T2_F6_06_stage1_validator_rejects_note_tricks_and_accepts_carver_aliases():
    # 1. Valid schema using `expert_cut_frac` and nested `provenance` (`tf32: False`, `random_seeds: 0`)
    d_ok = {
        "provenance": {"zero_prompts": True, "tf32": False, "random_seeds": 0},
        "layers_analyzed": [4, 12, 44, 72, 92],
        "blind_half_b_grading": {
            "combined_auroc": 0.90,
            "per_signal": {
                "trunk_in": 0.80, "trunk_out": 0.81, "branch_chain": 0.79,
                "h2e": 0.78, "door": 0.75, "act2": 0.82, "act1": 0.74,
                "inside": 0.85, "combined": {"auroc": 0.90},
            },
        },
        "frontier_sweep": [
            {"expert_cut_frac": 0.0, "max_diff": 0.0},
            {"expert_cut_frac": 0.7, "max_diff": 0.005, "q_cloud_shielded": True, "dc_bias": True},
            {"expert_cut_frac": 0.9, "max_diff": 0.02},
        ],
        "l12_narrow_heads_cut": 0,
        "locked_policy": {"layer_fidelity": 1.0},
    }
    assert not validate_stage1_json(d_ok), f"Unexpected Stage 1 alias failure: {validate_stage1_json(d_ok)}"

    # 2. Reject signal names tucked into a `"note"` string & reject `q_cloud_shielded: False` / `dc_bias: False`
    d_bad = _make_compliant_stage1_json()
    d_bad["blind_half_b_grading"]["per_signal"] = {
        "note": "trunk_in trunk_out branch_chain h2e door act2 act1 inside combined",
        "combined": {"auroc": 0.91},
    }
    assert validate_stage1_json(d_bad), "Must reject signal names tucked inside 'note' string"

    d_bad_sw = _make_compliant_stage1_json()
    for row in d_bad_sw["frontier_sweep"]:
        if "q_cloud_shielded" in row:
            row["q_cloud_shielded"] = False
        if "dc_bias" in row:
            row["dc_bias"] = False
    assert validate_stage1_json(d_bad_sw), "Must reject frontier_sweep lacking True booleans for q_cloud_shielded/dc_bias"


@pytest.mark.feature("F7")
def test_T2_F7_06_stage2_validator_catches_masked_per_layer_breaches_and_accepts_kept_expert_ids():
    # 1. Valid schema using `kept_expert_ids` from pure_cut_kimi_carver.py
    d_ok = _make_compliant_stage2_json()
    for row in d_ok["per_layer"]:
        row["kept_expert_ids"] = row.pop("keep_eids")
    assert not validate_stage2_json(d_ok), f"Unexpected kept_expert_ids failure: {validate_stage2_json(d_ok)}"

    # 2. Masked L12 hub cut in per_layer while top-level claims 0
    d_l12 = _make_compliant_stage2_json()
    d_l12["per_layer"][12]["kept_heads"] = 10
    assert validate_stage2_json(d_l12), "Must catch masked per_layer L12 head cut"

    # 3. Masked Q_prot overlap spike in per_layer[72] while top-level omitted
    d_q = _make_compliant_stage2_json()
    d_q.pop("max_q_prot_overlap")
    d_q["per_layer"][0]["max_q_prot_overlap"] = 0.0
    d_q["per_layer"][72]["max_q_prot_overlap"] = 0.9
    assert validate_stage2_json(d_q), "Must catch masked per_layer[72] Q_prot overlap >= 1e-6"

    # 4. Duplicate layer_idx in per_layer
    d_dup = _make_compliant_stage2_json()
    d_dup["per_layer"][2]["layer_idx"] = 1
    assert validate_stage2_json(d_dup), "Must catch duplicate layer_idx missing layer 2"


@pytest.mark.feature("F8")
def test_T2_F8_06_stage3_validator_catches_per_bench_collapse_and_control_parity_and_accepts_dict_half_b():
    # 1. Dict entries in half_b must be accepted cleanly
    d_ok = _make_compliant_stage3_json()
    for arm in d_ok["arms"].values():
        arm["half_b"] = {k: {"acc": v, "n": 24} for k, v in arm["half_b"].items()}
    assert not validate_stage3_json(d_ok), f"Unexpected dict half_b error: {validate_stage3_json(d_ok)}"

    # 2. Per-benchmark collapse: cruxeval_o=0.00 & squad_v2.unanswerable=0.00 with inflated remaining benchmarks
    d_crux = _make_compliant_stage3_json()
    pb_c = d_crux["arms"]["pure_cut_reasoning_core"]["public_benchmarks"]
    pb_c["gsm8k"]["acc"] = 0.99
    pb_c["arc_challenge"]["acc"] = 0.99
    pb_c["hotpot_qa"]["acc"] = 0.99
    pb_c["cruxeval_o"]["acc"] = 0.00
    pb_c["squad_v2"]["unanswerable"] = 0.00
    assert validate_stage3_json(d_crux), "Must catch cruxeval_o=0.00 / squad_v2.unanswerable=0.00"

    # 3. Matched control achieving high reasoning parity + trivia collapse must fail
    d_ctrl_ok = _make_compliant_stage3_json()
    d_ctrl_ok["arms"]["same_size_matched_control"]["public_benchmarks"] = {
        "gsm8k": {"acc": 0.83}, "arc_challenge": {"acc": 0.87}, "cruxeval_o": {"acc": 0.71},
        "hotpot_qa": {"acc": 0.75}, "squad_v2": {"overall": 0.81, "answerable": 0.83, "unanswerable": 0.79},
        "trivia_qa": {"acc": 0.06},
    }
    assert validate_stage3_json(d_ctrl_ok), "Must reject Matched Control achieving parity + trivia collapse"

    # 4. Matched control beating Pure-Cut Core reasoning must fail
    d_ctrl_beat = _make_compliant_stage3_json()
    d_ctrl_beat["arms"]["same_size_matched_control"]["public_benchmarks"] = {
        "gsm8k": {"acc": 0.90}, "arc_challenge": {"acc": 0.92}, "cruxeval_o": {"acc": 0.80},
        "hotpot_qa": {"acc": 0.85}, "squad_v2": {"overall": 0.88, "answerable": 0.90, "unanswerable": 0.86},
        "trivia_qa": {"acc": 0.25},
    }
    assert validate_stage3_json(d_ctrl_beat), "Must reject Matched Control beating Pure-Cut Core reasoning"


@pytest.mark.feature("F8")
def test_T2_F8_07_ast_validator_catches_obfuscated_cheating_and_allows_matched_control_carve(tmp_path: Path):
    # 1. Dynamic scipy import via importlib.import_module + concat banned dataset + prod synthetic RNG
    bm = tmp_path / "pure_weight_branch_mesh.py"
    bm.write_text(
        '''import importlib
import torch
def set_exact_determinism():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
def synthetic_helper_called_in_prod():
    torch.manual_seed(42)
    return torch.randn(4)
def compute_layer_branch_mesh():
    set_exact_determinism()
    _st = importlib.import_module("scipy.stats")
    _ds = "trivia" + "_qa"
    return synthetic_helper_called_in_prod()
''',
        encoding="utf-8",
    )
    errs_bm = validate_ast_policy_for_file(bm)
    assert any("scipy" in e for e in errs_bm), f"Missed importlib scipy: {errs_bm}"
    assert any("trivia_qa" in e for e in errs_bm), f"Missed concat dataset: {errs_bm}"
    assert any("manual_seed" in e or "torch.randn" in e for e in errs_bm), f"Missed prod synthetic RNG: {errs_bm}"

    # 2. Stage 3 urllib.request, Session().get, concat HF URL, aliased recarve, no-op set_exact_determinism
    s3_bad = tmp_path / "sprint2_stage3_unseen_certify.py"
    s3_bad.write_text(
        '''import urllib.request
import requests
from pure_cut_kimi_carver import physically_carve_layer_and_export as stealth_carve
def set_exact_determinism():
    pass
def eval_pure_cut_core():
    set_exact_determinism()
    sess = requests.Session()
    sess.get("https://hugging" + "face.co/foo")
    stealth_carve()
''',
        encoding="utf-8",
    )
    errs_s3 = validate_ast_policy_for_file(s3_bad)
    assert any("urllib" in e for e in errs_s3), f"Missed import urllib.request: {errs_s3}"
    assert any("Session" in e or "get" in e for e in errs_s3), f"Missed Session().get: {errs_s3}"
    assert any("HuggingFace" in e for e in errs_s3), f"Missed concat huggingface.co: {errs_s3}"
    assert any("stealth_carve" in e for e in errs_s3), f"Missed aliased recarve: {errs_s3}"
    assert any("no-op" in e for e in errs_s3), f"Missed no-op set_exact_determinism: {errs_s3}"

    # 3. Stage 3 Matched-Control helper calling physically_carve_layer_and_export IS allowed
    s3_ctrl_ok = tmp_path / "sprint2_stage3_unseen_certify.py"
    s3_ctrl_ok.write_text(
        '''import torch
from pure_cut_kimi_carver import physically_carve_layer_and_export
def set_exact_determinism():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
def build_same_size_matched_control(layer_idx, sp, ex, plan, out_dir):
    set_exact_determinism()
    return physically_carve_layer_and_export(layer_idx=layer_idx, spine_weights=sp, expert_source=ex, plan=plan, out_dir=out_dir)
''',
        encoding="utf-8",
    )
    errs_ok = validate_ast_policy_for_file(s3_ctrl_ok)
    assert not errs_ok, f"Matched control helper should be allowed in Stage 3, got {errs_ok}"

    # 4. Stage 1 taint-tracked ledger leak (S1_09), prompt generation, and prod RNG
    s1_bad = tmp_path / "sprint2_stage1_branch_mesh_lab.py"
    s1_bad.write_text(
        '''import numpy as np
import torch
from pure_cut_kimi_carver import select_pure_cut_plan
def set_exact_determinism():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
def run_stage1():
    set_exact_determinism()
    x = np.load("stage2_4ring_ledger.npz")
    noise = torch.randn(4)
    return select_pure_cut_plan(x, {"noise": noise})
''',
        encoding="utf-8",
    )
    errs_s1 = validate_ast_policy_for_file(s1_bad)
    assert any("ledger" in e or "Half-B" in e for e in errs_s1), f"Missed Stage 1 ledger leak: {errs_s1}"
    assert any("torch.randn" in e for e in errs_s1), f"Missed Stage 1 prod RNG: {errs_s1}"


@pytest.mark.feature("F9")
def test_T2_F9_06_report_validator_catches_new_jargon_and_misattribution_and_allows_dates_and_ratios(tmp_path: Path):
    raw = [_make_compliant_stage1_json(), _make_compliant_stage2_json(), _make_compliant_stage3_json()]

    # 1. Legitimate report with ISO date, hardware constants, 1,050 items, and 54.6% derived cut ratio (45000/82432)
    rp_ok = tmp_path / "VALID-REPORT.md"
    rp_ok.write_text(
        """# Kimi K3.1 Pro Pure-Cut Reasoning Core Report (2026-12-06)

## Core Takeaway (Plain English)
- On 2026-12-06 across 1,050 unseen benchmark items (and 108.5 GiB permanent spine from the 1,561 GiB checkpoint, 14.99 GiB experts/layer at 16.73 MiB each, 4.48 GiB dictionary, 1.56 TB full repo, 2,723B routed params, 4,096 context), our Pure-Cut Reasoning Core cuts 54.6% of routed experts (45,000 of 82,432) while keeping 100% parity (84.0% math, 88.0% science, 72.0% code tracing, 76.0% multi-hop, 82.0% reading) and collapsing unseen trivia to 1.0%.
- Same-size matched control fails separation (38.0% math vs 56.0% trivia).
- **Untested caveat:** Sequence lengths beyond 4,096 tokens remain untested.

## Under the Hood (Code Details)
- Scripts: `sprint2_stage3_unseen_certify.py`; JSON: `out/sprint2_stage3_certification.json`.
""",
        encoding="utf-8",
    )
    assert not validate_sprint2_report(rp_ok, raw), f"False positive on valid report: {validate_sprint2_report(rp_ok, raw)}"

    # 2. Catch newly banned jargon (`KDA`, `AUROC`, `Gated DSA`, `AttnRes`, `SiTU-GLU`, `e_score_bias`)
    for bad_j in ("KDA", "AUROC", "Gated DSA", "AttnRes", "SiTU-GLU", "e_score_bias"):
        rp_j = tmp_path / "JARGON-REPORT.md"
        rp_j.write_text(
            f"# Report\n\nWe used {bad_j} on unseen Half B (untested caveat).\n\n## Under the Hood\n- `a.py` `b.json`\n",
            encoding="utf-8",
        )
        assert validate_sprint2_report(rp_j, raw), f"Must reject jargon '{bad_j}' in top section"

    # 3. Catch invented integer < 1000 (`999`) AND misattributed control metric (`56.0%` on Pure-Cut line)
    rp_sneaky = tmp_path / "SNEAKY-REPORT.md"
    rp_sneaky.write_text(
        """# Report

## Core Takeaway
- On unseen Half B, the Pure-Cut Reasoning Core scored 56.0% on math across 999 experts.
- **Untested caveat:** Latency untested.

## Under the Hood
- `sprint2_stage3_unseen_certify.py` `sprint2_stage3_certification.json`
""",
        encoding="utf-8",
    )
    errs_sneaky = validate_sprint2_report(rp_sneaky, raw)
    assert any("999" in e for e in errs_sneaky), f"Must catch invented integer 999: {errs_sneaky}"
    assert any("56.0%" in e for e in errs_sneaky), f"Must catch misattributed 56.0%: {errs_sneaky}"
