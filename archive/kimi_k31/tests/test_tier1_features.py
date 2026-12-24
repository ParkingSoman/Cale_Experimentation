"""Tier 1: Feature Functional Verification (47 tests across F1..F9)."""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from .fixtures_and_validators import (
    MockRangeHTTPServer,
    call_compute_layer_branch_mesh,
    call_physically_carve_layer_and_export,
    get_coord,
    load_lab_module,
    plan_get,
    read_safetensors_pure,
    rekey_layer_dict,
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
    _make_valid_png_bytes,
    _write_compliant_report,
)

pytestmark = [pytest.mark.tier1]


# ===========================================================================
# F1: GEMINI.md Pure-Cut + Branch-Mesh Policy Lock (5 tests)
# ===========================================================================

@pytest.mark.feature("F1")
def test_T1_F1_01_gemini_registers_kimi_k31_lab(target_root: Path):
    txt = (target_root / "GEMINI.md").read_text(encoding="utf-8")
    assert "Where active work lives" in txt
    assert "research/kimi_k31_lab/" in txt


@pytest.mark.feature("F1")
def test_T1_F1_02_gemini_locks_pure_cut_branch_mesh_law(target_root: Path):
    txt = (target_root / "GEMINI.md").read_text(encoding="utf-8").lower()
    assert "pure-cut" in txt
    assert "branch-mesh" in txt
    assert "shared experts" in txt
    assert "routed experts" in txt
    assert "bit-for-bit" in txt
    assert "dc" in txt or "steady-state" in txt


@pytest.mark.feature("F1")
def test_T1_F1_03_gemini_bans_prohibited_methods(target_root: Path):
    txt = (target_root / "GEMINI.md").read_text(encoding="utf-8").lower().replace("-", " ")
    for ban in ("prompt probing", "trace harvesting", "coarsening", "merging", "weight smashing"):
        assert ban in txt, f"GEMINI.md must explicitly ban '{ban}'"


@pytest.mark.feature("F1")
def test_T1_F1_04_gemini_badges_neuron_tree_theory_legacy(target_root: Path):
    txt = (target_root / "GEMINI.md").read_text(encoding="utf-8")
    lines = [ln for ln in txt.splitlines() if "neuron-tree-theory" in ln]
    assert lines, "neuron-tree-theory entry missing from GEMINI.md"
    for ln in lines:
        low = ln.lower()
        assert "legacy" in low or "archived" in low, f"Unbadged neuron-tree-theory line: {ln}"


@pytest.mark.feature("F1")
def test_T1_F1_05_gemini_preserves_standing_hygiene_rules(target_root: Path):
    errs = validate_gemini_policy(target_root / "GEMINI.md")
    assert not errs, f"GEMINI.md policy errors: {errs}"


# ===========================================================================
# F2: Subprocess Raw-Shard Prefetcher (5 tests)
# ===========================================================================

@pytest.mark.feature("F2")
def test_T1_F2_01_hf_fetcher_cli_has_raw_shard_and_roll_dir(target_root: Path):
    fetcher_py = target_root / "research" / "kimi_k31_lab" / "hf_range_fetcher.py"
    res = subprocess.run([sys.executable, str(fetcher_py), "--help"], capture_output=True, text=True, timeout=20)
    assert res.returncode == 0, res.stderr
    assert "raw_shard" in res.stdout
    assert "--roll_dir" in res.stdout


@pytest.mark.feature("F2")
def test_T1_F2_02_hf_fetcher_shard_naming_contract(target_root: Path):
    hf = load_lab_module(target_root, "hf_range_fetcher")
    assert hf.shard_name_for_layer(0) == "model-00001-of-000096.safetensors"
    assert hf.shard_name_for_layer(1) == "model-00002-of-000096.safetensors"
    assert hf.shard_name_for_layer(92) == "model-00093-of-000096.safetensors"
    assert hf.shard_name_embed_head() == "model-00094-of-000096.safetensors"


@pytest.mark.feature("F2")
def test_T1_F2_03_subprocess_prefetcher_public_api_and_lifecycle(target_root: Path):
    hf = load_lab_module(target_root, "hf_range_fetcher")
    cls = getattr(hf, "SubprocessShardPrefetcher", None)
    assert cls is not None, "Missing SubprocessShardPrefetcher in hf_range_fetcher.py"
    sig = inspect.signature(cls.__init__)
    params = list(sig.parameters.keys())
    for req in ("root_dir", "layer_indices", "max_workers", "roll_dir_override", "prefetch_ahead"):
        assert req in params, f"SubprocessShardPrefetcher.__init__ missing param '{req}'"
    for meth in ("start", "get_shard_path", "release_shard", "close"):
        assert callable(getattr(cls, meth, None)), f"Missing method {meth}"


@pytest.mark.feature("F2")
def test_T1_F2_04_subprocess_prefetcher_local_http_206_range_stream(target_root: Path, mini_kimi_disk_dir, tmp_path: Path):
    hf = load_lab_module(target_root, "hf_range_fetcher")
    assert hasattr(hf, "SubprocessShardPrefetcher"), "SubprocessShardPrefetcher not implemented"
    disk_root = mini_kimi_disk_dir["root"]
    shard_1 = (disk_root / "remote_shards" / "model-00002-of-000096.safetensors").read_bytes()
    expected_sha = hashlib.sha256(shard_1).hexdigest()

    roll_dir = tmp_path / "custom_roll"
    work_root = tmp_path / "prefetch_work"
    work_root.mkdir(parents=True, exist_ok=True)
    # Copy cached headers into work_root so no HF metadata hit is needed
    (work_root / "headers").mkdir()
    hdr_src = disk_root / "headers" / "model-00002-of-000096.safetensors.json"
    (work_root / "headers" / hdr_src.name).write_bytes(hdr_src.read_bytes())

    with MockRangeHTTPServer({"model-00002-of-000096.safetensors": shard_1}) as srv:
        env = write_sitecustomize_redirector(tmp_path, srv.base_url)
        script = (
            "import hashlib, sys; "
            f"sys.path.insert(0, {str((target_root / 'research' / 'kimi_k31_lab').resolve())!r}); "
            "from hf_range_fetcher import SubprocessShardPrefetcher; "
            f"pf = SubprocessShardPrefetcher({str(work_root)!r}, [1], max_workers=2, roll_dir_override={str(roll_dir)!r}, prefetch_ahead=1); "
            "pf.start(); "
            "p = pf.get_shard_path(1, timeout_s=30); "
            "print(hashlib.sha256(p.read_bytes()).hexdigest()); "
            "pf.close()"
        )
        res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=45)
        assert res.returncode == 0, f"Prefetcher failed: {res.stderr}"
        assert res.stdout.strip().splitlines()[-1] == expected_sha
        assert any(r["status"] == 206 for r in srv.request_log), f"Expected HTTP 206 Range request, got {srv.request_log}"
        assert not list(roll_dir.glob("*.tmp")), "Leftover .tmp file after download"


@pytest.mark.feature("F2")
def test_T1_F2_05_subprocess_prefetcher_release_deletes_shard(target_root: Path, mini_kimi_disk_dir, tmp_path: Path):
    hf = load_lab_module(target_root, "hf_range_fetcher")
    assert hasattr(hf, "SubprocessShardPrefetcher"), "SubprocessShardPrefetcher not implemented"
    disk_root = mini_kimi_disk_dir["root"]
    shard_1 = (disk_root / "remote_shards" / "model-00002-of-000096.safetensors").read_bytes()
    roll_dir = tmp_path / "custom_roll"
    work_root = tmp_path / "prefetch_work"
    (work_root / "headers").mkdir(parents=True)
    hdr_src = disk_root / "headers" / "model-00002-of-000096.safetensors.json"
    (work_root / "headers" / hdr_src.name).write_bytes(hdr_src.read_bytes())

    with MockRangeHTTPServer({"model-00002-of-000096.safetensors": shard_1}) as srv:
        env = write_sitecustomize_redirector(tmp_path, srv.base_url)
        script = (
            "import sys; "
            f"sys.path.insert(0, {str((target_root / 'research' / 'kimi_k31_lab').resolve())!r}); "
            "from hf_range_fetcher import SubprocessShardPrefetcher; "
            f"pf = SubprocessShardPrefetcher({str(work_root)!r}, [1], max_workers=2, roll_dir_override={str(roll_dir)!r}); "
            "pf.start(); "
            "p = pf.get_shard_path(1, timeout_s=30); "
            "assert p.exists(); "
            "pf.release_shard(1); "
            "assert not p.exists(), f'Shard still exists after release_shard: {p}'; "
            "pf.close(); "
            "print('RELEASE_OK')"
        )
        res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=45)
        assert res.returncode == 0, res.stderr
        assert "RELEASE_OK" in res.stdout


# ===========================================================================
# F3: Pure-Weight Branch-Mesh Operators & Coords (6 tests)
# ===========================================================================

@pytest.mark.feature("F3")
def test_T1_F3_01_branch_mesh_exports_required_symbols(target_root: Path):
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    assert callable(getattr(bm, "set_exact_determinism", None))
    fn = getattr(bm, "compute_layer_branch_mesh", None)
    assert callable(fn)
    params = list(inspect.signature(fn).parameters.keys())
    for req in ("layer_idx", "spine_prev", "spine_curr", "spine_next", "embed_head_weights", "expert_weights"):
        assert req in params, f"compute_layer_branch_mesh missing param '{req}'"


@pytest.mark.feature("F3")
def test_T1_F3_02_branch_mesh_returns_all_required_coord_keys_and_shapes(target_root: Path, mini_kimi):
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    cfg = mini_kimi["cfg"]
    res = call_compute_layer_branch_mesh(
        bm,
        1,
        mini_kimi["layers_spine"][0],
        mini_kimi["layers_spine"][1],
        mini_kimi["layers_spine"][2],
        mini_kimi["embed_head"],
        mini_kimi["layers_experts_float"][1],
    )
    expert_keys = (
        "trunk_in_score",
        "trunk_out_score",
        "branch_chain_score",
        "h2e_reasoning_vs_memory_score",
        "act2_deadend_exit_score",
        "act1_input_pin_score",
        "door_w1_vs_w3_score",
        "inside_expert_purity_ratio",
        "trunk_reasoning_branch_score",
        "deadend_cloud_leaf_score",
    )
    for k in expert_keys:
        t = get_coord(res, "experts", k)
        assert t.shape == (cfg.num_experts,), f"{k} shape {t.shape} != ({cfg.num_experts},)"
        assert torch.isfinite(t).all(), f"Non-finite values in {k}"

    head_keys = ("cloud_memory_score", "open_copy_score", "placeholder_score", "control_bus_score")
    for k in head_keys:
        t = get_coord(res, "heads", k)
        assert t.shape == (cfg.num_attention_heads,), f"{k} shape {t.shape} != ({cfg.num_attention_heads},)"
        assert torch.isfinite(t).all(), f"Non-finite values in {k}"

    # Shared switch score key (top-level or nested under shared_switches)
    sh_map = res.get("shared_switches", res) if isinstance(res.get("shared_switches"), dict) else res
    sh_candidates = [k for k in sh_map if "shared" in k or "cloud_unified_score" in k]
    assert sh_candidates, "Missing shared-switch score tensor in compute_layer_branch_mesh output"
    sh_t = torch.as_tensor(sh_map[sh_candidates[0]])
    assert sh_t.shape == (cfg.num_shared_experts * cfg.moe_intermediate_size,)
    assert torch.isfinite(sh_t).all()


@pytest.mark.feature("F3")
def test_T1_F3_03_branch_mesh_rank_standardization_distribution(target_root: Path):
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    fn = getattr(bm, "_z_rank", None) or getattr(bm, "rank_standardize", None)
    assert callable(fn), "Expected _z_rank or rank_standardize in pure_weight_branch_mesh"
    x = torch.tensor([1.0, 4.0, 2.0, 10.0, -3.0, 7.0, 0.5, 8.0], dtype=torch.float32)
    z = torch.as_tensor(fn(x))
    assert torch.isfinite(z).all()
    assert abs(float(z.mean().item())) < 1e-4
    # Strict monotonic ordering preserved
    order_x = torch.argsort(x).tolist()
    order_z = torch.argsort(z).tolist()
    assert order_x == order_z


@pytest.mark.feature("F3")
def test_T1_F3_04_branch_mesh_distinguishes_planted_trunk_vs_cloud_expert(target_root: Path, mini_kimi):
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    res = call_compute_layer_branch_mesh(
        bm,
        1,
        mini_kimi["layers_spine"][0],
        mini_kimi["layers_spine"][1],
        mini_kimi["layers_spine"][2],
        mini_kimi["embed_head"],
        mini_kimi["layers_experts_float"][1],
    )
    tr_sc = get_coord(res, "experts", "trunk_reasoning_branch_score")
    cl_sc = get_coord(res, "experts", "deadend_cloud_leaf_score")
    # Planted experts 0..3 are Trunk-Reasoning; 8..11 are Dead-End Cloud
    assert float(tr_sc[:4].mean()) > float(tr_sc[-4:].mean())
    assert float(cl_sc[-4:].mean()) > float(cl_sc[:4].mean())


@pytest.mark.feature("F3")
def test_T1_F3_05_branch_mesh_inside_expert_purity_census_distinguishes_pure_vs_mixed(target_root: Path, mini_kimi):
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    res = call_compute_layer_branch_mesh(
        bm,
        1,
        mini_kimi["layers_spine"][0],
        mini_kimi["layers_spine"][1],
        mini_kimi["layers_spine"][2],
        mini_kimi["embed_head"],
        mini_kimi["layers_experts_float"][1],
    )
    purity = get_coord(res, "experts", "inside_expert_purity_ratio")
    assert torch.isfinite(purity).all()
    assert float(purity[:4].mean()) > float(purity[-4:].mean())


@pytest.mark.feature("F3")
def test_T1_F3_06_branch_mesh_set_exact_determinism_disables_tf32(target_root: Path):
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    bm.set_exact_determinism()
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False


# ===========================================================================
# F4: Pure-Cut Physical MXFP4 & Spine Carver + Engine (6 tests)
# ===========================================================================

@pytest.mark.feature("F4")
def test_T1_F4_01_carver_exports_required_symbols(target_root: Path):
    carver = load_lab_module(target_root, "pure_cut_kimi_carver")
    assert callable(getattr(carver, "select_pure_cut_plan", None))
    assert callable(getattr(carver, "physically_carve_layer_and_export", None))


@pytest.mark.feature("F4")
def test_T1_F4_02_carver_bit_exact_mxfp4_copy_for_kept_experts(target_root: Path, mini_kimi, tmp_path: Path):
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    carver = load_lab_module(target_root, "pure_cut_kimi_carver")
    lidx = 1
    atlas = call_compute_layer_branch_mesh(
        bm,
        lidx,
        mini_kimi["layers_spine"][0],
        mini_kimi["layers_spine"][1],
        mini_kimi["layers_spine"][2],
        mini_kimi["embed_head"],
        mini_kimi["layers_experts_float"][1],
    )
    plan = carver.select_pure_cut_plan(atlas, {"expert_cut_frac": 0.35, "late_layer_start": 62})
    keep_eids = list(plan_get(plan, "keep_eids"))
    cut_eids = list(plan_get(plan, "cut_eids"))
    assert len(keep_eids) > 0 and len(cut_eids) > 0

    src_sp = mini_kimi["layers_spine"][lidx]
    src_ex = mini_kimi["layers_experts_mxfp4"][lidx]
    res = call_physically_carve_layer_and_export(
        carver,
        layer_idx=lidx,
        plan=plan,
        spine_weights=src_sp,
        expert_weights=src_ex,
        out_dir=tmp_path / "carved",
        cfg=mini_kimi["cfg"],
    )
    tensors = res["tensors"] if "tensors" in res else torch.load(next((tmp_path / "carved").glob("*.pt")), map_location="cpu")
    moe = f"language_model.model.layers.{lidx}.block_sparse_moe"

    for new_e, old_e in enumerate(keep_eids):
        for proj in ("w1", "w2", "w3"):
            for suf in ("weight_packed", "weight_scale"):
                src_t = src_ex[f"{moe}.experts.{old_e}.{proj}.{suf}"]
                dst_t = tensors[f"{moe}.experts.{new_e}.{proj}.{suf}"]
                assert torch.equal(src_t, dst_t), f"MXFP4 kept expert {old_e}->{new_e} {proj}.{suf} is NOT bit-exact!"

    idx_t = torch.tensor(keep_eids, dtype=torch.long)
    assert torch.equal(tensors[f"{moe}.gate.weight"], src_sp[f"{moe}.gate.weight"].index_select(0, idx_t))
    assert torch.equal(
        tensors[f"{moe}.gate.e_score_correction_bias"],
        src_sp[f"{moe}.gate.e_score_correction_bias"].index_select(0, idx_t),
    )


@pytest.mark.feature("F4")
def test_T1_F4_03_carver_kda_head_slicing_and_dc_bias_exact(target_root: Path, mini_kimi, tmp_path: Path):
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    carver = load_lab_module(target_root, "pure_cut_kimi_carver")

    lidx = 1
    atlas = call_compute_layer_branch_mesh(
        bm, lidx,
        mini_kimi["layers_spine"][0], mini_kimi["layers_spine"][1], mini_kimi["layers_spine"][2],
        mini_kimi["embed_head"], mini_kimi["layers_experts_float"][1],
    )
    # Mark non-hub so late-style KDA head slicing mechanic can run on this synthetic KDA layer
    atlas["is_control_bus_hub"] = False
    plan = carver.select_pure_cut_plan(
        atlas,
        {
            "expert_cut_frac": 0.0,
            "late_layer_start": 1,
            "late_head_start": 1,
            "cut_kda_heads": True,
            "kda_head_cut_count": 1,
            "force_cut_kda_heads": [mini_kimi["cfg"].num_attention_heads - 1],
            "cut_shared_switches": False,
        },
    )
    cut_heads = list(plan_get(plan, "cut_kda_heads"))
    kept_heads = list(plan_get(plan, "kept_kda_heads"))
    assert len(cut_heads) == 1 and len(kept_heads) == mini_kimi["cfg"].num_attention_heads - 1

    # Construct constant pre-o_proj tensor & check DC bias preserves exact mean on zeroed cut head
    cfg_m = mini_kimi["cfg"]
    nH, D = cfg_m.num_attention_heads, cfg_m.head_dim
    sp = mini_kimi["layers_spine"][lidx]
    sa = f"language_model.model.layers.{lidx}.self_attn"
    pre_o = torch.ones((1, 2, nH, D), dtype=torch.float32) * 0.25
    dc_means = {"kda_pre_o": pre_o[0, 0].clone(), "mean_head_pre": pre_o[0, 0].clone()}
    res = call_physically_carve_layer_and_export(
        carver, layer_idx=lidx, plan=plan, spine_weights=sp,
        expert_weights=mini_kimi["layers_experts_mxfp4"][lidx],
        out_dir=tmp_path / "kda_carve", cfg=cfg_m, dc_means=dc_means,
    )
    tensors = res["tensors"]
    H_kept = len(kept_heads)
    assert tensors[f"{sa}.o_proj.weight"].shape == (cfg_m.hidden_size, H_kept * D)
    assert tensors[f"{sa}.q_proj.weight"].shape == (H_kept * D, cfg_m.hidden_size)
    assert tensors[f"{sa}.b_proj.weight"].shape == (H_kept, cfg_m.hidden_size)
    assert tensors[f"{sa}.A_log"].shape == (H_kept,)
    assert f"{sa}.o_proj.bias" in tensors and tensors[f"{sa}.o_proj.bias"].shape == (cfg_m.hidden_size,)

    # Reference full o_proj on pre_o == carved o_proj on kept pre_o + o_proj.bias
    ref_out = torch.nn.functional.linear(pre_o.reshape(1, 2, nH * D), sp[f"{sa}.o_proj.weight"])
    kept_pre = pre_o[:, :, torch.tensor(kept_heads), :].reshape(1, 2, H_kept * D)
    carved_out = torch.nn.functional.linear(kept_pre, tensors[f"{sa}.o_proj.weight"], bias=tensors[f"{sa}.o_proj.bias"])
    assert float((ref_out - carved_out).abs().max().item()) < 1e-5


@pytest.mark.feature("F4")
def test_T1_F4_04_carver_q_cloud_shielded_orthogonality(target_root: Path, mini_kimi, tmp_path: Path):
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    carver = load_lab_module(target_root, "pure_cut_kimi_carver")

    H = mini_kimi["cfg"].hidden_size
    if callable(getattr(carver, "build_shielded_cloud_subspace", None)):
        Fc = torch.zeros(12, H, dtype=torch.float64)
        Fp = torch.zeros(12, H, dtype=torch.float64)
        for i in range(12):
            Fc[i, 32 + (i % 8)] = 2.0
            Fp[i, i % 16] = 2.0
        W_gate_prot = torch.eye(16, H, dtype=torch.float64)
        sub = carver.build_shielded_cloud_subspace(Fc, Fp, W_gate_protected=W_gate_prot, k_sub=4, layer_idx=1)
        Q_c = sub["Q_cloud_shielded"]
        Q_prot = sub["Q_prot"]
        assert Q_c.shape[1] >= 1
        ov = float((Q_prot.T @ Q_c).abs().max().item())
        assert ov < 1e-6, f"||Q_prot^T Q_cloud_shielded|| = {ov} >= 1e-6"
    else:
        Q_prot = torch.eye(H, 16, dtype=torch.float64)
        C_diff = torch.zeros(H, H, dtype=torch.float64)
        for idx in range(32, 40):
            C_diff[idx, idx] = 3.0
        q_fn = getattr(carver, "compute_q_cloud_shielded", None) or getattr(carver, "build_q_cloud_shielded", None)
        assert callable(q_fn), "Missing Q_cloud_shielded builder in pure_cut_kimi_carver"
        Q_c = q_fn(Q_prot, C_diff, rank=4)
        assert Q_c.shape[1] == 4
        ov = float((Q_prot.T @ Q_c).abs().max().item())
        assert ov < 1e-6, f"||Q_prot^T Q_cloud_shielded|| = {ov} >= 1e-6"

    atlas = call_compute_layer_branch_mesh(
        bm, 1, mini_kimi["layers_spine"][0], mini_kimi["layers_spine"][1], mini_kimi["layers_spine"][2],
        mini_kimi["embed_head"], mini_kimi["layers_experts_float"][1],
    )
    plan = carver.select_pure_cut_plan(atlas, {"expert_cut_frac": 0.0, "late_layer_start": 62})
    res = call_physically_carve_layer_and_export(
        carver, layer_idx=1, plan=plan,
        spine_weights=mini_kimi["layers_spine"][1],
        expert_weights=mini_kimi["layers_experts_mxfp4"][1],
        out_dir=tmp_path / "qcloud", cfg=mini_kimi["cfg"], q_cloud_shielded=Q_c,
    )
    W_up = res["tensors"]["language_model.model.layers.1.block_sparse_moe.routed_expert_up_proj.weight"].double()
    W_orig = mini_kimi["layers_spine"][1]["language_model.model.layers.1.block_sparse_moe.routed_expert_up_proj.weight"].double()
    assert float((Q_c.double().T @ W_up).abs().max().item()) < 1e-5
    assert float((Q_prot.double().T @ (W_up - W_orig)).abs().max().item()) < 1e-6


@pytest.mark.feature("F4")
def test_T1_F4_05_engine_supports_optional_biases_and_sliced_dims(target_root: Path, mini_kimi, tmp_path: Path):
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    carver = load_lab_module(target_root, "pure_cut_kimi_carver")
    eng = load_lab_module(target_root, "kimi_layer_engine")

    lidx = 1
    atlas = call_compute_layer_branch_mesh(
        bm, lidx, mini_kimi["layers_spine"][0], mini_kimi["layers_spine"][1], mini_kimi["layers_spine"][2],
        mini_kimi["embed_head"], mini_kimi["layers_experts_float"][1],
    )
    atlas["is_control_bus_hub"] = False
    plan = carver.select_pure_cut_plan(
        atlas,
        {
            "expert_cut_frac": 0.25,
            "late_layer_start": 1,
            "late_head_start": 1,
            "late_shared_start": 1,
            "cut_kda_heads": True,
            "kda_head_cut_count": 1,
            "force_cut_kda_heads": [mini_kimi["cfg"].num_attention_heads - 1],
            "cut_shared_switches": True,
            "shared_cut_frac": 0.25,
        },
    )
    res = call_physically_carve_layer_and_export(
        carver, layer_idx=lidx, plan=plan,
        spine_weights=mini_kimi["layers_spine"][lidx],
        expert_weights=mini_kimi["layers_experts_mxfp4"][lidx],
        out_dir=tmp_path / "sliced", cfg=mini_kimi["cfg"],
    )
    carved = dict(res["tensors"])
    H = mini_kimi["cfg"].hidden_size
    p = f"language_model.model.layers.{lidx}"
    carved[f"{p}.self_attn.o_proj.bias"] = torch.full((H,), 0.05)
    carved[f"{p}.block_sparse_moe.shared_experts.down_proj.bias"] = torch.full((H,), -0.02)
    carved[f"{p}.block_sparse_moe.routed_expert_up_proj.bias"] = torch.full((H,), 0.03)

    ecfg = mini_kimi["cfg"].to_engine_config(eng)
    x = torch.ones((1, 4, H), dtype=torch.float32) * 0.1
    st = eng.AttnResStream(x, num_layers=ecfg.num_hidden_layers, block_size=ecfg.attn_res_block_size)
    # Run L0 first so AttnRes block exists
    eng.run_single_layer(st, 0, mini_kimi["layers_spine"][0], None, ecfg, use_fla=False)
    loader = eng.make_dict_expert_loader(carved, lidx, x.device, x.dtype)
    telem = eng.run_single_layer(st, lidx, carved, loader, ecfg, use_fla=False, record_telemetry=True)
    assert torch.isfinite(st.pending).all()
    assert telem["per_head_norm"].shape[-1] == len(plan_get(plan, "kept_kda_heads"))


@pytest.mark.feature("F4")
def test_T1_F4_06_carver_shared_switch_slicing_late_only(target_root: Path, mini_kimi):
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    carver = load_lab_module(target_root, "pure_cut_kimi_carver")

    atlas_early = call_compute_layer_branch_mesh(
        bm,
        12,
        rekey_layer_dict(mini_kimi["layers_spine"][1], 1, 11),
        rekey_layer_dict(mini_kimi["layers_spine"][1], 1, 12),
        rekey_layer_dict(mini_kimi["layers_spine"][2], 2, 13),
        mini_kimi["embed_head"],
        mini_kimi["layers_experts_float"][1],
    )
    plan_early = carver.select_pure_cut_plan(
        atlas_early, {"late_layer_start": 62, "late_shared_start": 62, "cut_shared_switches": True, "shared_cut_frac": 0.3}
    )
    assert len(plan_get(plan_early, "cut_shared_switches")) == 0, "Early layer L12 must NOT cut shared switches!"

    atlas_late = call_compute_layer_branch_mesh(
        bm,
        72,
        rekey_layer_dict(mini_kimi["layers_spine"][1], 1, 71),
        rekey_layer_dict(mini_kimi["layers_spine"][1], 1, 72),
        rekey_layer_dict(mini_kimi["layers_spine"][2], 2, 73),
        mini_kimi["embed_head"],
        mini_kimi["layers_experts_float"][1],
    )
    plan_late = carver.select_pure_cut_plan(
        atlas_late,
        {"late_layer_start": 62, "late_shared_start": 62, "cut_shared_switches": True, "shared_cut_frac": 0.3, "dual_protect_top_frac": 0.0, "path_protect_top_frac": 0.0, "flex_protect_top_frac": 0.0},
    )
    assert len(plan_get(plan_late, "cut_shared_switches")) > 0, "Late layer L72 should slice Act-2 cloud shared switches"


# ===========================================================================
# F5: Local Self-Tests & Smoke Invariants (5 tests)
# ===========================================================================

@pytest.mark.feature("F5")
def test_T1_F5_01_branch_mesh_selftest_cli_passes(target_root: Path):
    p = target_root / "research" / "kimi_k31_lab" / "pure_weight_branch_mesh.py"
    assert p.exists(), f"Missing {p}"
    res = subprocess.run([sys.executable, str(p), "--selftest"], capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, f"--selftest failed: {res.stderr}\n{res.stdout}"
    assert "PASS" in res.stdout


@pytest.mark.feature("F5")
def test_T1_F5_02_carver_smoke_cli_passes(target_root: Path):
    p = target_root / "research" / "kimi_k31_lab" / "pure_cut_kimi_carver.py"
    assert p.exists(), f"Missing {p}"
    res = subprocess.run([sys.executable, str(p), "--smoke"], capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, f"--smoke failed: {res.stderr}\n{res.stdout}"
    assert "PASS" in res.stdout


@pytest.mark.feature("F5")
def test_T1_F5_03_mxfp4_and_engine_selftests_still_pass(target_root: Path):
    for fname in ("mxfp4_ops.py", "kimi_layer_engine.py"):
        p = target_root / "research" / "kimi_k31_lab" / fname
        res = subprocess.run([sys.executable, str(p), "--selftest"], capture_output=True, text=True, timeout=30)
        assert res.returncode == 0, f"{fname} --selftest failed: {res.stderr}"
        assert "PASS" in res.stdout


@pytest.mark.feature("F5")
def test_T1_F5_04_selftest_and_smoke_require_no_safetensors_or_transformers(target_root: Path, tmp_path: Path):
    # Inject a MetaPathFinder blocker in tmp_path that blocks importing safetensors or transformers without polluting sys.modules
    hook = tmp_path / "_blocker"
    hook.mkdir()
    (hook / "sitecustomize.py").write_text(
        '''
import importlib.abc, sys
class _BlockHeavy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in ("safetensors", "transformers"):
            raise ImportError(f"Blocked heavy import: {fullname}")
        return None
sys.meta_path.insert(0, _BlockHeavy())
'''.lstrip(),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{hook}{os.pathsep}{env.get('PYTHONPATH', '')}"
    for script, flag in (("pure_weight_branch_mesh.py", "--selftest"), ("pure_cut_kimi_carver.py", "--smoke")):
        p = target_root / "research" / "kimi_k31_lab" / script
        assert p.exists(), f"Missing {p}"
        res = subprocess.run([sys.executable, str(p), flag], env=env, capture_output=True, text=True, timeout=30)
        assert res.returncode == 0, f"{script} {flag} failed when safetensors/transformers blocked: {res.stderr}"


def _parse_cli_report_metrics(stdout: str) -> dict:
    start = stdout.find("{")
    end = stdout.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(stdout[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    import re
    parsed: dict = {}
    for k, v in re.findall(r"([A-Za-z0-9_%-]+)=([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", stdout):
        try:
            parsed[k] = float(v)
        except ValueError:
            pass
    return parsed


@pytest.mark.feature("F5")
def test_T1_F5_05_selftest_and_smoke_report_exact_numeric_invariants(target_root: Path):
    bm_p = target_root / "research" / "kimi_k31_lab" / "pure_weight_branch_mesh.py"
    cv_p = target_root / "research" / "kimi_k31_lab" / "pure_cut_kimi_carver.py"
    r1 = subprocess.run([sys.executable, str(bm_p), "--selftest"], capture_output=True, text=True, timeout=30)
    r2 = subprocess.run([sys.executable, str(cv_p), "--smoke"], capture_output=True, text=True, timeout=30)
    assert r1.returncode == 0, f"--selftest failed: {r1.stderr}\n{r1.stdout}"
    assert r2.returncode == 0, f"--smoke failed: {r2.stderr}\n{r2.stdout}"

    m1 = _parse_cli_report_metrics(r1.stdout)
    det_val = m1.get("det_diff", m1.get("det"))
    perm_val = m1.get("perm_diff", m1.get("switch_perm"))
    gauge_val = m1.get("q_diff", m1.get("dc_diff", m1.get("gauge")))
    assert det_val is not None and float(det_val) == 0.0, f"Unexpected selftest det={det_val} in {m1}"
    assert perm_val is not None and float(perm_val) == 0.0, f"Unexpected selftest perm={perm_val} in {m1}"
    assert gauge_val is not None and float(gauge_val) < 1e-5, f"Unexpected selftest gauge={gauge_val} in {m1}"
    if "u_diff" in m1:
        assert float(m1["u_diff"]) < 1e-5, f"Unexpected selftest u_diff={m1['u_diff']}"

    m2 = _parse_cli_report_metrics(r2.stdout)
    zcut_val = m2.get("zero_cut_diff", m2.get("0%-cut"))
    reload_val = m2.get("reload_diff", m2.get("reload"))
    qprot_val = m2.get("q_prot_max_overlap", m2.get("q_prot"))
    assert zcut_val is not None and float(zcut_val) == 0.0, f"Unexpected smoke 0%-cut={zcut_val} in {m2}"
    assert reload_val is not None and float(reload_val) == 0.0, f"Unexpected smoke reload={reload_val} in {m2}"
    assert qprot_val is not None and float(qprot_val) < 1e-6, f"Unexpected smoke q_prot={qprot_val} in {m2}"
    if "mxfp4_bit_exact" in m2:
        assert m2["mxfp4_bit_exact"] is True
    else:
        assert float(m2["mxfp4"]) == 0.0


# ===========================================================================
# F6: Stage 1 5-Layer Microscope Schema & Gate (5 tests)
# ===========================================================================

@pytest.mark.feature("F6")
def test_T1_F6_01_stage1_script_cli_and_schema_builder(target_root: Path):
    p = target_root / "research" / "kimi_k31_lab" / "sprint2_stage1_branch_mesh_lab.py"
    assert p.exists(), f"Missing {p}"
    res = subprocess.run([sys.executable, str(p), "--help"], capture_output=True, text=True, timeout=20)
    assert res.returncode == 0, res.stderr


@pytest.mark.feature("F6")
def test_T1_F6_02_stage1_json_schema_validator_accepts_valid_payload():
    errs = validate_stage1_json(_make_compliant_stage1_json())
    assert not errs, errs


@pytest.mark.feature("F6")
def test_T1_F6_03_stage1_schema_requires_individual_signal_breakout():
    d = _make_compliant_stage1_json()
    d["blind_half_b_grading"]["per_signal"].pop("trunk_out_score")
    errs = validate_stage1_json(d)
    assert errs, "Validator must catch missing trunk_out signal breakout"


@pytest.mark.feature("F6")
def test_T1_F6_04_stage1_schema_requires_full_frontier_sweep():
    d = _make_compliant_stage1_json()
    d["frontier_sweep"] = [row for row in d["frontier_sweep"] if row["cut_pct"] != 90]
    errs = validate_stage1_json(d)
    assert errs, "Validator must catch incomplete frontier sweep missing 90%"


@pytest.mark.feature("F6")
def test_T1_F6_05_stage1_gate_verifies_auroc_jump_and_100pct_fidelity():
    d = _make_compliant_stage1_json()
    assert not validate_stage1_json(d)
    d["locked_policy"]["layer_fidelity"] = 0.85
    assert validate_stage1_json(d), "Validator must fail when locked policy misses 100% fidelity gate"


# ===========================================================================
# F7: Stage 2 93-Layer Atlas & Core Export Contract (5 tests)
# ===========================================================================

@pytest.mark.feature("F7")
def test_T1_F7_01_stage2_script_cli_supports_parallel_ranges_and_resume(target_root: Path):
    p = target_root / "research" / "kimi_k31_lab" / "sprint2_stage2_parallel_pure_cut.py"
    assert p.exists(), f"Missing {p}"
    res = subprocess.run([sys.executable, str(p), "--help"], capture_output=True, text=True, timeout=20)
    assert res.returncode == 0, res.stderr
    for flag in ("--layer_start", "--layer_end", "--resume"):
        assert flag in res.stdout, f"Stage 2 CLI missing {flag}"


@pytest.mark.feature("F7")
def test_T1_F7_02_stage2_atlas_census_counts_validator():
    d = _make_compliant_stage2_json()
    assert not validate_stage2_json(d)
    d["total_routed_experts"] = 80000
    assert validate_stage2_json(d)


@pytest.mark.feature("F7")
def test_T1_F7_03_stage2_export_manifest_schema_and_finite_check():
    d = _make_compliant_stage2_json()
    assert not validate_stage2_json(d)
    d["n_inf"] = 1
    assert validate_stage2_json(d)


@pytest.mark.feature("F7")
def test_T1_F7_04_stage2_export_enforces_l12_openbook_placeholder_act1_shields():
    d = _make_compliant_stage2_json()
    assert not validate_stage2_json(d)
    for shield_key in ("l12_narrow_heads_cut", "dsa_heads_cut", "placeholder_heads_cut", "early_act1_switches_cut"):
        bad = json.loads(json.dumps(d))
        bad[shield_key] = 1
        assert validate_stage2_json(bad), f"Validator missed shield breach {shield_key}"


@pytest.mark.feature("F7")
def test_T1_F7_05_stage2_export_geometry_determined_size_no_uniform_cap():
    d = _make_compliant_stage2_json()
    assert len({len(x["keep_eids"]) for x in d["per_layer"] if x["layer_idx"] >= 1}) > 1
    assert not validate_stage2_json(d)


# ===========================================================================
# F8: Stage 3 3-Arm Unseen Certification Contract (5 tests)
# ===========================================================================

@pytest.mark.feature("F8")
def test_T1_F8_01_stage3_script_cli_supports_3arm_and_resume(target_root: Path):
    p = target_root / "research" / "kimi_k31_lab" / "sprint2_stage3_unseen_certify.py"
    assert p.exists(), f"Missing {p}"
    res = subprocess.run([sys.executable, str(p), "--help"], capture_output=True, text=True, timeout=20)
    assert res.returncode == 0, res.stderr
    assert "--resume" in res.stdout


@pytest.mark.feature("F8")
def test_T1_F8_02_stage3_scorecard_contains_all_3_arms_and_provenance():
    d = _make_compliant_stage3_json()
    assert not validate_stage3_json(d)


@pytest.mark.feature("F8")
def test_T1_F8_03_stage3_scorecard_contains_all_6_benchmarks_and_halfb():
    d = _make_compliant_stage3_json()
    d["arms"]["pure_cut_reasoning_core"]["public_benchmarks"].pop("cruxeval_o")
    assert validate_stage3_json(d)


@pytest.mark.feature("F8")
def test_T1_F8_04_stage3_scorecard_requires_verbatim_transcripts_and_matched_control_parity():
    d = _make_compliant_stage3_json()
    assert not validate_stage3_json(d)
    d["arms"]["same_size_matched_control"]["parameter_census"]["experts_cut"] -= 10
    assert validate_stage3_json(d)


@pytest.mark.feature("F8")
def test_T1_F8_05_stage3_parity_and_trivia_collapse_gate_logic():
    d = _make_compliant_stage3_json()
    assert not validate_stage3_json(d)
    d["arms"]["pure_cut_reasoning_core"]["public_benchmarks"]["gsm8k"]["acc"] = 0.50
    assert validate_stage3_json(d)


# ===========================================================================
# F9: Visuals, Report & Git Deliverables Contract (5 tests)
# ===========================================================================

@pytest.mark.feature("F9")
def test_T1_F9_01_render_sprint2_visuals_cli_help(target_root: Path):
    p = target_root / "research" / "kimi_k31_lab" / "render_sprint2_visuals.py"
    assert p.exists(), f"Missing {p}"
    res = subprocess.run([sys.executable, str(p), "--help"], capture_output=True, text=True, timeout=20)
    assert res.returncode == 0, res.stderr


@pytest.mark.feature("F9")
def test_T1_F9_02_png_validator_checks_magic_bytes_and_min_size(tmp_path: Path):
    p = tmp_path / "valid.png"
    p.write_bytes(_make_valid_png_bytes())
    assert not validate_png_file(p)


@pytest.mark.feature("F9")
def test_T1_F9_03_report_structure_plain_english_top_and_under_the_hood(tmp_path: Path):
    rp = tmp_path / "SPRINT-2-PURE-CUT-REPORT.md"
    _write_compliant_report(rp)
    errs = validate_sprint2_report(rp, [_make_compliant_stage1_json(), _make_compliant_stage2_json(), _make_compliant_stage3_json()])
    assert not errs, errs


@pytest.mark.feature("F9")
def test_T1_F9_04_report_3check_claim_gate_consistency(tmp_path: Path):
    rp = tmp_path / "SPRINT-2-PURE-CUT-REPORT.md"
    _write_compliant_report(rp)
    raw = [_make_compliant_stage1_json(), _make_compliant_stage2_json(), _make_compliant_stage3_json()]
    assert not validate_sprint2_report(rp, raw)


@pytest.mark.feature("F9")
def test_T1_F9_05_git_hygiene_validator_checks_branch_and_no_large_binaries(target_root: Path):
    errs = validate_git_hygiene(target_root)
    assert not errs, f"Git hygiene errors: {errs}"
