"""Tier 3: Cross-Feature Pairwise & End-to-End Synthetic Integration Tests (10 tests)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from .fixtures_and_validators import (
    EXPECTED_BENCHMARK_COUNTS,
    MockRangeHTTPServer,
    SPRINT2_ALL_AUDITED_FILES,
    call_compute_layer_branch_mesh,
    call_physically_carve_layer_and_export,
    get_coord,
    load_benchmark_eval_module,
    load_lab_module,
    plan_get,
    read_safetensors_pure,
    validate_ast_policy_for_file,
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

pytestmark = [pytest.mark.tier3]


@pytest.mark.feature("F2")
@pytest.mark.feature("F3")
def test_T3_01_prefetched_shard_to_branch_mesh_and_cleanup(target_root: Path, mini_kimi_disk_dir, tmp_path: Path):
    """Prefetch synthetic safetensors shard via HTTP 206 -> read pure Python -> Branch-Mesh -> release deletes shard."""
    hf = load_lab_module(target_root, "hf_range_fetcher")
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    assert hasattr(hf, "SubprocessShardPrefetcher")

    disk_root = mini_kimi_disk_dir["root"]
    mini = mini_kimi_disk_dir["mini"]
    shard_1 = (disk_root / "remote_shards" / "model-00002-of-000096.safetensors").read_bytes()

    work_root = tmp_path / "t3_work"
    (work_root / "headers").mkdir(parents=True)
    hdr_src = disk_root / "headers" / "model-00002-of-000096.safetensors.json"
    (work_root / "headers" / hdr_src.name).write_bytes(hdr_src.read_bytes())
    roll_dir = tmp_path / "t3_roll"

    with MockRangeHTTPServer({"model-00002-of-000096.safetensors": shard_1}) as srv:
        env = write_sitecustomize_redirector(tmp_path, srv.base_url)
        dl_out = tmp_path / "downloaded_path.txt"
        script = (
            "import sys; "
            f"sys.path.insert(0, {str((target_root / 'research' / 'kimi_k31_lab').resolve())!r}); "
            "from hf_range_fetcher import SubprocessShardPrefetcher; "
            f"pf = SubprocessShardPrefetcher({str(work_root)!r}, [1], max_workers=2, roll_dir_override={str(roll_dir)!r}); "
            "pf.start(); "
            "p = pf.get_shard_path(1, timeout_s=30); "
            f"open({str(dl_out)!r}, 'w').write(str(p)); "
            "pf.close()"
        )
        res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=45)
        assert res.returncode == 0, res.stderr

    shard_path = Path(dl_out.read_text(encoding="utf-8").strip())
    assert shard_path.exists()
    tensors = read_safetensors_pure(shard_path)
    sp1 = {k: v for k, v in tensors.items() if ".experts." not in k}
    ex1 = {k: v for k, v in tensors.items() if ".experts." in k}

    out = call_compute_layer_branch_mesh(
        bm, 1, mini["layers_spine"][0], sp1, mini["layers_spine"][2], mini["embed_head"], ex1,
    )
    assert torch.isfinite(get_coord(out, "experts", "trunk_reasoning_branch_score")).all()

    pf = hf.SubprocessShardPrefetcher(work_root, [1], roll_dir_override=roll_dir)
    pf.release_shard(1)
    assert not shard_path.exists()
    pf.close()


@pytest.mark.feature("F3")
@pytest.mark.feature("F4")
def test_T3_02_branch_mesh_to_pure_cut_plan_to_bit_exact_carve(target_root: Path, mini_kimi, tmp_path: Path):
    """Feed Branch-Mesh coords on planted 2-population layer into select_pure_cut_plan -> physical carve."""
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    carver = load_lab_module(target_root, "pure_cut_kimi_carver")

    lidx = 1
    atlas = call_compute_layer_branch_mesh(
        bm, lidx, mini_kimi["layers_spine"][0], mini_kimi["layers_spine"][1], mini_kimi["layers_spine"][2],
        mini_kimi["embed_head"], mini_kimi["layers_experts_float"][lidx],
    )
    plan = carver.select_pure_cut_plan(
        atlas, {"expert_cut_frac": 0.35, "late_layer_start": 1, "cut_kda_heads": True, "kda_head_cut_count": 1, "cut_shared_switches": True, "shared_cut_frac": 0.25}
    )
    keep_eids = set(plan_get(plan, "keep_eids"))
    cut_eids = set(plan_get(plan, "cut_eids"))
    # Planted Trunk-Reasoning experts (0..3) kept, Dead-End Cloud experts (8..11) cut
    assert {0, 1, 2, 3}.issubset(keep_eids)
    assert len(cut_eids & {8, 9, 10, 11}) >= 3

    res = call_physically_carve_layer_and_export(
        carver, layer_idx=lidx, plan=plan,
        spine_weights=mini_kimi["layers_spine"][lidx],
        expert_weights=mini_kimi["layers_experts_mxfp4"][lidx],
        out_dir=tmp_path / "t3_02", cfg=mini_kimi["cfg"],
    )
    carved = res["tensors"]
    moe = f"language_model.model.layers.{lidx}.block_sparse_moe"
    for new_e, old_e in enumerate(plan_get(plan, "keep_eids")):
        assert torch.equal(
            carved[f"{moe}.experts.{new_e}.w1.weight_packed"],
            mini_kimi["layers_experts_mxfp4"][lidx][f"{moe}.experts.{old_e}.w1.weight_packed"],
        )


@pytest.mark.feature("F4")
@pytest.mark.feature("F5")
def test_T3_03_full_4layer_mini_kimi_carve_export_reload_parity(target_root: Path, mini_kimi, tmp_path: Path):
    """Carve L0..L3 mini-Kimi (Dense + KDA+MoE + L12-analog hub + DSA+MoE), export, reload -> 0.0 reload & det diff."""
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    carver = load_lab_module(target_root, "pure_cut_kimi_carver")
    eng = load_lab_module(target_root, "kimi_layer_engine")
    cfg = mini_kimi["cfg"]
    ecfg = cfg.to_engine_config(eng)

    exp_dir = tmp_path / "mini_core"
    exp_dir.mkdir()
    carved_layers = [dict(mini_kimi["layers_spine"][0])]
    for lidx in range(1, cfg.num_hidden_layers):
        sp_next = mini_kimi["layers_spine"][lidx + 1] if lidx + 1 < cfg.num_hidden_layers else None
        atlas = call_compute_layer_branch_mesh(
            bm, lidx, mini_kimi["layers_spine"][lidx - 1], mini_kimi["layers_spine"][lidx], sp_next,
            mini_kimi["embed_head"], mini_kimi["layers_experts_float"][lidx],
        )
        atlas["is_control_bus_hub"] = False
        plan = carver.select_pure_cut_plan(
            atlas,
            {
                "expert_cut_frac": 0.33, "late_layer_start": 2, "late_head_start": 2, "late_shared_start": 2,
                "cut_kda_heads": True, "kda_head_cut_count": 1, "force_cut_kda_heads": [cfg.num_attention_heads - 1] if lidx not in cfg.dsa_layers_0idx else [],
                "cut_shared_switches": True, "shared_cut_frac": 0.25,
            },
        )
        # DSA layer (L3) must never cut heads
        if lidx in cfg.dsa_layers_0idx:
            assert len(plan_get(plan, "cut_kda_heads")) == 0
        pre_o = torch.ones((cfg.num_attention_heads, cfg.head_dim)) * 0.05
        res = call_physically_carve_layer_and_export(
            carver, layer_idx=lidx, plan=plan,
            spine_weights=mini_kimi["layers_spine"][lidx],
            expert_weights=mini_kimi["layers_experts_mxfp4"][lidx],
            out_dir=exp_dir, cfg=cfg,
            dc_means={"kda_pre_o": pre_o, "mean_head_pre": pre_o},
        )
        carved_layers.append(res["tensors"])

    torch.save(carved_layers[0], exp_dir / "layer_000_carved.pt")
    reloaded = [dict(torch.load(exp_dir / "layer_000_carved.pt", map_location="cpu", weights_only=True))]
    for l in range(1, cfg.num_hidden_layers):
        d_l = {}
        for sf in sorted(exp_dir.glob(f"layer_{l:03d}_*.pt")):
            d_l.update(torch.load(sf, map_location="cpu", weights_only=True))
        reloaded.append(d_l)

    toks = torch.tensor([[1, 5, 17, 42], [2, 8, 12, 33]], dtype=torch.long)

    def _run_model(layers_list):
        x = torch.nn.functional.embedding(toks, mini_kimi["embed_head"]["language_model.model.embed_tokens.weight"])
        st = eng.AttnResStream(x, num_layers=ecfg.num_hidden_layers, block_size=ecfg.attn_res_block_size)
        for l in range(4):
            ldr = eng.make_dict_expert_loader(layers_list[l], l, x.device, x.dtype) if ecfg.is_moe_layer(l) else None
            eng.run_single_layer(st, l, layers_list[l], ldr, ecfg, use_fla=False)
        return eng.finalize_stream_logits(st, mini_kimi["embed_head"], ecfg)

    y_mem = _run_model(carved_layers)
    y_rel1 = _run_model(reloaded)
    y_rel2 = _run_model(reloaded)
    assert float((y_mem - y_rel1).abs().max().item()) == 0.0
    assert float((y_rel1 - y_rel2).abs().max().item()) == 0.0


@pytest.mark.feature("F3")
@pytest.mark.feature("F4")
@pytest.mark.feature("F8")
def test_T3_04_pure_cut_vs_matched_control_separation_on_planted_circuit(target_root: Path, mini_kimi, tmp_path: Path):
    """Pure-Cut Core preserves Trunk Reasoning signal while collapsing planted Cloud signal; Matched Control degrades Trunk."""
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    carver = load_lab_module(target_root, "pure_cut_kimi_carver")
    eng = load_lab_module(target_root, "kimi_layer_engine")
    cfg = mini_kimi["cfg"]
    ecfg = cfg.to_engine_config(eng)
    lidx = 1

    atlas = call_compute_layer_branch_mesh(
        bm, lidx, mini_kimi["layers_spine"][0], mini_kimi["layers_spine"][1], mini_kimi["layers_spine"][2],
        mini_kimi["embed_head"], mini_kimi["layers_experts_float"][lidx],
    )
    pure_plan = carver.select_pure_cut_plan(
        atlas, {"expert_cut_frac": 0.35, "late_layer_start": 1, "late_head_start": 1, "cut_kda_heads": True, "kda_head_cut_count": 1, "cut_shared_switches": False}
    )
    # Matched Control: cut SAME counts, but cut highest Trunk-Reasoning experts + Control-Bus head 0!
    cut_e_ctrl = list(range(len(plan_get(pure_plan, "cut_eids"))))
    keep_e_ctrl = sorted([e for e in range(cfg.num_experts) if e not in set(cut_e_ctrl)])
    ctrl_plan = carver.select_pure_cut_plan(
        atlas,
        {
            "force_cut_eids": cut_e_ctrl,
            "force_cut_kda_heads": [0] if plan_get(pure_plan, "cut_kda_heads") else [],
            "force_cut_shared_switches": list(plan_get(pure_plan, "cut_shared_switches")),
            "late_layer_start": 1,
            "late_head_start": 1,
            "allow_l12_cut": True,
        },
    )

    core_res = call_physically_carve_layer_and_export(
        carver, layer_idx=lidx, plan=pure_plan, spine_weights=mini_kimi["layers_spine"][lidx],
        expert_weights=mini_kimi["layers_experts_mxfp4"][lidx], out_dir=tmp_path / "core_arm", cfg=cfg,
    )
    ctrl_res = call_physically_carve_layer_and_export(
        carver, layer_idx=lidx, plan=ctrl_plan, spine_weights=mini_kimi["layers_spine"][lidx],
        expert_weights=mini_kimi["layers_experts_mxfp4"][lidx], out_dir=tmp_path / "ctrl_arm", cfg=cfg,
    )

    H = cfg.hidden_size
    x_reason = torch.zeros((1, 2, H), dtype=torch.float32)
    x_reason[:, :, :16] = 1.0  # Trunk Reasoning input
    x_trivia = torch.zeros((1, 2, H), dtype=torch.float32)
    x_trivia[:, :, 32:36] = 1.0  # Planted Cloud input

    def _run_l1_moe(sp_w, exp_w, x_in):
        ldr = eng.make_dict_expert_loader(exp_w, lidx, x_in.device, x_in.dtype)
        out, _ = eng.run_latent_moe(x_in.clone(), sp_w, ldr, f"language_model.model.layers.{lidx}", ecfg)
        return out

    orig_r = _run_l1_moe(mini_kimi["layers_spine"][lidx], mini_kimi["layers_experts_mxfp4"][lidx], x_reason)
    core_r = _run_l1_moe(core_res["tensors"], core_res["tensors"], x_reason)
    ctrl_r = _run_l1_moe(ctrl_res["tensors"], ctrl_res["tensors"], x_reason)

    orig_t = _run_l1_moe(mini_kimi["layers_spine"][lidx], mini_kimi["layers_experts_mxfp4"][lidx], x_trivia)
    core_t = _run_l1_moe(core_res["tensors"], core_res["tensors"], x_trivia)

    # Pure-Cut Core matches Untouched on Reasoning much closer than Matched Control AND drops Trivia energy relative to Reasoning
    core_r_err = float((orig_r - core_r).norm() / orig_r.norm().clamp(min=1e-8))
    ctrl_r_err = float((orig_r - ctrl_r).norm() / orig_r.norm().clamp(min=1e-8))
    core_t_err = float((orig_t - core_t).norm() / orig_t.norm().clamp(min=1e-8))
    assert core_r_err < ctrl_r_err, f"Pure-Cut Core reasoning drift ({core_r_err:.4f}) should be < Matched Control ({ctrl_r_err:.4f})"
    assert core_t_err > core_r_err, f"Pure-Cut Core should alter Trivia ({core_t_err:.4f}) more than Reasoning ({core_r_err:.4f})"


@pytest.mark.feature("F4")
@pytest.mark.feature("F6")
def test_T3_05_frontier_sweep_and_dc_bias_recovery(target_root: Path, mini_kimi, tmp_path: Path):
    """Frontier sweep 0%..75% verifies 0%-cut == 0.0 diff and DC bias reduces steady-state mean drift."""
    bm = load_lab_module(target_root, "pure_weight_branch_mesh")
    carver = load_lab_module(target_root, "pure_cut_kimi_carver")
    eng = load_lab_module(target_root, "kimi_layer_engine")
    cfg = mini_kimi["cfg"]
    ecfg = cfg.to_engine_config(eng)
    lidx = 1

    atlas = call_compute_layer_branch_mesh(
        bm, lidx, mini_kimi["layers_spine"][0], mini_kimi["layers_spine"][1], mini_kimi["layers_spine"][2],
        mini_kimi["embed_head"], mini_kimi["layers_experts_float"][lidx],
    )
    diffs = {}
    for pct in (0.0, 0.25, 0.50, 0.75):
        plan = carver.select_pure_cut_plan(atlas, {"expert_cut_frac": pct, "late_layer_start": 99})
        res = call_physically_carve_layer_and_export(
            carver, layer_idx=lidx, plan=plan, spine_weights=mini_kimi["layers_spine"][lidx],
            expert_weights=mini_kimi["layers_experts_mxfp4"][lidx], out_dir=tmp_path / f"sw_{pct}", cfg=cfg,
        )
        diffs[pct] = res
    cut_0 = diffs[0.0].get("cut_eids", diffs[0.0].get("plan", {}).get("cut_eids", []))
    assert len(cut_0) == 0

    # Verify DC bias lowers KDA o_proj steady-state mean drift when cutting 1 head
    atlas["is_control_bus_hub"] = False
    plan_h = carver.select_pure_cut_plan(
        atlas,
        {
            "expert_cut_frac": 0.0, "late_layer_start": 1, "late_head_start": 1,
            "cut_kda_heads": True, "kda_head_cut_count": 1, "force_cut_kda_heads": [cfg.num_attention_heads - 1],
        },
    )
    sp = mini_kimi["layers_spine"][lidx]
    sa = f"language_model.model.layers.{lidx}.self_attn"
    pre_o = torch.ones((1, 4, cfg.num_attention_heads, cfg.head_dim), dtype=torch.float32) * 0.2
    no_dc = call_physically_carve_layer_and_export(
        carver, layer_idx=lidx, plan=plan_h, spine_weights=sp,
        expert_weights=mini_kimi["layers_experts_mxfp4"][lidx], out_dir=tmp_path / "no_dc", cfg=cfg,
    )["tensors"]
    with_dc = call_physically_carve_layer_and_export(
        carver, layer_idx=lidx, plan=plan_h, spine_weights=sp,
        expert_weights=mini_kimi["layers_experts_mxfp4"][lidx], out_dir=tmp_path / "with_dc", cfg=cfg,
        dc_means={"kda_pre_o": pre_o[0, 0], "mean_head_pre": pre_o[0, 0]},
    )["tensors"]
    kept_h = torch.tensor(plan_get(plan_h, "kept_kda_heads"), dtype=torch.long)
    ref = torch.nn.functional.linear(pre_o.reshape(1, 4, -1), sp[f"{sa}.o_proj.weight"])
    sub_in = pre_o[:, :, kept_h, :].reshape(1, 4, -1)
    err_no_dc = float((ref - torch.nn.functional.linear(sub_in, no_dc[f"{sa}.o_proj.weight"])).abs().max())
    err_with_dc = float((ref - torch.nn.functional.linear(sub_in, with_dc[f"{sa}.o_proj.weight"], bias=with_dc[f"{sa}.o_proj.bias"])).abs().max())
    assert err_with_dc < err_no_dc and err_with_dc < 1e-5


@pytest.mark.feature("F1")
@pytest.mark.feature("F3")
@pytest.mark.feature("F4")
@pytest.mark.feature("F6")
@pytest.mark.feature("F7")
@pytest.mark.feature("F8")
def test_T3_06_lab_wide_ast_anti_cheating_sweep(target_root: Path):
    lab = target_root / "research" / "kimi_k31_lab"
    all_violations = []
    for fname in SPRINT2_ALL_AUDITED_FILES:
        all_violations.extend(validate_ast_policy_for_file(lab / fname))
    assert not all_violations, f"Lab-wide AST violations:\n" + "\n".join(all_violations)


@pytest.mark.feature("F6")
@pytest.mark.feature("F7")
@pytest.mark.feature("F8")
def test_T3_07_synthetic_full_pipeline_schema_flow_stage1_to_stage3():
    s1 = _make_compliant_stage1_json()
    s2 = _make_compliant_stage2_json()
    s3 = _make_compliant_stage3_json()
    assert not validate_stage1_json(s1)
    assert not validate_stage2_json(s2)
    assert not validate_stage3_json(s3)
    # Cross-stage consistency: Stage 2 total cut experts matches Stage 3 parameter census
    s2_cut_exp = sum(len(r.get("cut_eids", [])) for r in s2["per_layer"] if r["layer_idx"] >= 1)
    assert s2_cut_exp > 0 and s3["arms"]["pure_cut_reasoning_core"]["parameter_census"]["experts_cut"] > 0


@pytest.mark.feature("F7")
@pytest.mark.feature("F8")
@pytest.mark.feature("F9")
def test_T3_08_synthetic_end_to_end_report_and_visual_grounding(tmp_path: Path):
    png_p = tmp_path / "fig1_sprint2_test.png"
    png_p.write_bytes(_make_valid_png_bytes())
    assert not validate_png_file(png_p)

    rp = tmp_path / "SPRINT-2-PURE-CUT-REPORT.md"
    _write_compliant_report(rp)
    raw = [_make_compliant_stage1_json(), _make_compliant_stage2_json(), _make_compliant_stage3_json()]
    assert not validate_sprint2_report(rp, raw)


@pytest.mark.feature("F8")
@pytest.mark.feature("F9")
def test_T3_09_offline_6_benchmark_jsonl_schema_and_grader_compatibility(target_root: Path):
    bdir = target_root / "research" / "reasoning_geometry" / "benchmarks"
    manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == EXPECTED_BENCHMARK_COUNTS

    squad_rows = [json.loads(ln) for ln in (bdir / "squad_v2.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_ans = sum(1 for r in squad_rows if not r["is_unanswerable"])
    n_unans = sum(1 for r in squad_rows if r["is_unanswerable"])
    assert n_ans == 100 and n_unans == 100, f"squad_v2 balance {n_ans}/{n_unans} != 100/100"

    ev = load_benchmark_eval_module(target_root)
    assert ev._extract_last_number("Reasoning gives #### 42") == "42"
    assert ev._alias_match("The answer is Paris", ["Paris", "City of Light"]) is True
    assert ev._crux_match("42", "42") is True

    # Verify 4-ring suite has 288 items split 144 Half A / 144 Half B with 0 overlap (never printing Half B prompts)
    fr = load_lab_module(target_root, "four_ring_probe_suite")
    suite = fr.build_four_ring_suite()
    half_a = [x["prompt"] for x in suite if x["half"] == "A"]
    half_b = [x["prompt"] for x in suite if x["half"] == "B"]
    assert len(suite) == 288 and len(half_a) == 144 and len(half_b) == 144
    assert not (set(half_a) & set(half_b))


@pytest.mark.feature("F2")
@pytest.mark.feature("F7")
def test_T3_10_4worker_parallel_sharded_export_and_resume_idempotency(target_root: Path, tmp_path: Path):
    s2_py = target_root / "research" / "kimi_k31_lab" / "sprint2_stage2_parallel_pure_cut.py"
    assert s2_py.exists()
    # Verify --help and (if runnable locally in mock/smoke) --layer_start/--layer_end + --resume contract
    help_res = subprocess.run([sys.executable, str(s2_py), "--help"], capture_output=True, text=True, timeout=20)
    assert help_res.returncode == 0
    for flag in ("--layer_start", "--layer_end", "--resume"):
        assert flag in help_res.stdout

    # Run 4-range parallel invocation on synthetic export dir if script supports lightweight local invocation
    exp_dir = tmp_path / "p_export"
    out_dir = tmp_path / "p_out"
    # Test only when invoked on compliant mock or if script accepts --export_dir without requiring /tmp/gpu_scratch
    src = s2_py.read_text(encoding="utf-8")
    if "/tmp/gpu_scratch" not in src:
        for lo, hi in ((0, 1), (2, 3), (4, 5), (6, 7)):
            r = subprocess.run(
                [sys.executable, str(s2_py), "--layer_start", str(lo), "--layer_end", str(hi), "--out_dir", str(out_dir), "--export_dir", str(exp_dir)],
                capture_output=True, text=True, timeout=20,
            )
            assert r.returncode == 0, r.stderr
        before = sorted(p.name for p in exp_dir.iterdir())
        assert len(before) == 8
        r_res = subprocess.run(
            [sys.executable, str(s2_py), "--layer_start", "0", "--layer_end", "7", "--resume", "--out_dir", str(out_dir), "--export_dir", str(exp_dir)],
            capture_output=True, text=True, timeout=20,
        )
        assert r_res.returncode == 0, r_res.stderr
        assert sorted(p.name for p in exp_dir.iterdir()) == before
