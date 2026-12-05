"""Offline executable tests encoding Cale & research invariants previously in prose."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cale import choose, goals
from cale.brand import tokens
from tools import gpu_policy, repo_lint


class _DummyPredictor:
    def decode_tps(self, level, prompt_tokens, answer_tokens=None):
        # Faster on smaller pct
        return 100.0 / max(level["pct"], 10) * 10.0

    def first_token_s(self, level, prompt_tokens, disk_s=0.0):
        return 0.01 * level["pct"] + disk_s


def _make_synthetic_ladder(n_sizes: int, n_layers: int):
    """Build an arbitrary-size, arbitrary-layer ladder to verify Rule 13 (no hardcoded 16 or 35)."""
    levels = []
    for idx in range(n_sizes):
        pct = round(40 + 60 * idx / max(1, n_sizes - 1))
        levels.append({
            "id": f"synth-{idx}",
            "pct": pct,
            "mmlu_pt": 50.0 + 0.3 * pct,
            "eff_params_b": 2.0 + 0.02 * pct,
            "blocks": [2] * n_layers,
            "skip": [],
        })
    m = {
        "base_bytes": 500_000_000,
        "layer_bytes": [[0, 10_000_000, 20_000_000] for _ in range(n_layers)],
        "layer_read": [20_000_000] * n_layers,
        "disk_bps": 1_000_000_000,
        "scratch_bytes": 100_000_000,
    }
    resident = [2] * n_layers
    return levels, m, resident


class TestCaleGoalsAndChooseInvariants(unittest.TestCase):
    def test_rule6_deadline_s_rejected(self):
        with self.assertRaises(goals.GoalError) as ctx:
            goals.parse({"cale_deadline_s": 5}, prefix="cale_")
        self.assertEqual(ctx.exception.code, "unsupported_parameter")
        self.assertEqual(ctx.exception.param, "cale_deadline_s")

    def test_rule8_invalid_values_raise_clear_goal_error(self):
        for bad in (
            {"min_tokens_per_s": -1},
            {"min_tokens_per_s": True},
            {"memory_pct": 101},
            {"min_quality": 1.5},
            {"power": "turbo"},
            {"on_miss": "ignore"},
            {"priority": ["speed", "speed"]},
            {"priority": ["unknown_goal"]},
            {"allow_disk": "yes"},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(goals.GoalError):
                    goals.parse(bad)

    def test_on_miss_legacy_alias(self):
        parsed = goals.parse({"on_miss": "smallest"})
        self.assertEqual(parsed["on_miss"], "best_effort")

    def test_rule13_size_and_layer_count_agnostic(self):
        pred = _DummyPredictor()
        g = goals.parse({"min_tokens_per_s": 10.0})
        for n_sizes, n_layers in ((2, 6), (5, 12), (24, 48)):
            with self.subTest(n_sizes=n_sizes, n_layers=n_layers):
                lvls, m, res = _make_synthetic_ladder(n_sizes, n_layers)
                ctx = {
                    "prompt_tokens": 128,
                    "answer_tokens": 64,
                    "waited_s": 0.0,
                    "total_ram": 32_000_000_000,
                    "available_ram": 24_000_000_000,
                }
                out = choose.for_goals(lvls, pred, m, g, ctx, res)
                self.assertFalse(out["unsafe"])
                self.assertIsNotNone(out["row"])

    def test_rule14_safety_limit_refuses_crash_even_with_try_and_allow_disk(self):
        pred = _DummyPredictor()
        lvls, m, res = _make_synthetic_ladder(4, 20)
        g = goals.parse({"on_miss": "try", "allow_disk": True})
        # Tiny total RAM -> even smallest size exceeds SAFE_FRACTION (0.85)
        ctx = {
            "prompt_tokens": 256,
            "answer_tokens": 128,
            "waited_s": 0.0,
            "total_ram": 500_000_000,
            "available_ram": 200_000_000,
        }
        out = choose.for_goals(lvls, pred, m, g, ctx, res, allow_disk=True)
        self.assertTrue(out["unsafe"])
        self.assertIsNone(out["row"])


class TestBrandTokens(unittest.TestCase):
    def test_brand_token_invariants(self):
        self.assertEqual(tokens.CARROT, "#f58a1f")
        self.assertEqual(tokens.OUTLINE_BROWN, "#3b2314")
        self.assertEqual(tokens.ON_CARROT_TEXT, tokens.OUTLINE_BROWN)
        self.assertNotIn(tokens.LEAF, tokens.THEME_COLORS)
        raw = json.loads(tokens.TOKENS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(raw["palette"], tokens.PALETTE)


class TestGpuPolicy(unittest.TestCase):
    def test_recommended_constraints_pass_validation(self):
        primary = gpu_policy.validate_gpu_constraint(gpu_policy.recommended_gpu_constraint(widen=False))
        widened = gpu_policy.validate_gpu_constraint(gpu_policy.recommended_gpu_constraint(widen=True))
        self.assertIn("h100_94gb", primary)
        self.assertIn("rtx_4000_ada", widened)

    def test_banned_gpus_rejected_including_rtx_4000_vs_ada(self):
        for banned in ("a16", "rtx_4000", "rtx_2080ti", "a4000", "tesla_p100", "gtx_1080ti"):
            with self.subTest(banned=banned):
                with self.assertRaises(ValueError):
                    gpu_policy.validate_gpu_constraint(f"a100_80gb|{banned}")
        # rtx_4000_ada is explicitly allowed
        self.assertEqual(gpu_policy.validate_gpu_constraint("rtx_4000_ada"), ["rtx_4000_ada"])

    def test_safe_topk_sorted_indices(self):
        ranked = [9, 2, 7, 1, 5]
        # Top-3 are [9, 2, 7] -> sorted [2, 7, 9], NOT sorted(ranked)[:3] = [1, 2, 5]
        self.assertEqual(gpu_policy.safe_topk_sorted_indices(ranked, 3), [2, 7, 9])

    def test_sync_qwen_layer_idx(self):
        class _Sub:
            layer_idx = 0
        class _Blk:
            layer_idx = 0
            self_attn = _Sub()
            linear_attn = _Sub()
        blk = _Blk()
        gpu_policy.sync_qwen_layer_idx(blk, 17)
        self.assertEqual((blk.layer_idx, blk.self_attn.layer_idx, blk.linear_attn.layer_idx), (17, 17, 17))

    def test_assert_half_symmetry(self):
        gpu_policy.assert_half_symmetry([0.6, 0.8], [0.8, 0.6])
        with self.assertRaises(ValueError):
            gpu_policy.assert_half_symmetry([0.6, 0.6], [0.75, 0.75])

    def test_clone_for_shard_save_avoids_parent_storage_leak(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in this Python")
        big = torch.zeros((2000, 128), dtype=torch.float32)
        view_slice = big[:16]
        with tempfile.TemporaryDirectory() as td:
            bad_path = Path(td) / "view.pt"
            good_path = Path(td) / "cloned.pt"
            torch.save(view_slice.contiguous(), bad_path)
            torch.save(gpu_policy.clone_for_shard_save(view_slice), good_path)
            # Cloned shard must be >20x smaller than view_slice.contiguous() which keeps full parent storage
            self.assertLess(good_path.stat().st_size * 20, bad_path.stat().st_size)


class TestRepoLintCatchesViolations(unittest.TestCase):
    def test_real_repo_passes_lint(self):
        issues = repo_lint.run_repo_lint(ROOT)
        self.assertEqual(issues, [], msg="\n".join(i.format() for i in issues))

    def test_catches_python_violations(self):
        bad_py = "\n".join([
            "import torch",
            "import scipy.special",
            "from research.clean.neurons.m1_llm import fast_lab_utils",
            "torch.set_grad_enabled(False)",
            "GPU_SPEC = 'a100_80gb|rtx_4000|a16'",
            "def f(x, ranked):",
            "    ok = torch.cuda.is_bf16_supported()",
            "    u = torch.svd_lowrank(x, q=4)",
            "    top = sorted(ranked)[:5]",
            "    return ok, u, top",
        ])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad_script.py"
            p.write_text(bad_py, encoding="utf-8")
            issues = repo_lint.lint_python_file(p, Path(td), check_isolation=True, check_uva=True)
            rules = {i.rule for i in issues}
            self.assertIn("geometry-isolation", rules)
            self.assertIn("no-scipy-on-uva", rules)
            self.assertIn("determinism-and-grad", rules)
            self.assertIn("gpu-safety", rules)
            self.assertIn("topk-slice-order", rules)
            self.assertIn("gpu-mac-floor", rules)

    def test_catches_ui_jargon_and_contrast_violations(self):
        bad_jsx = (
            'export default function Bad() {\n'
            '  return (\n'
            '    <button className="bg-[#f58a1f] text-white" title="Runs at 20 tokens/sec on localhost">\n'
            '      Switch model size\n'
            '    </button>\n'
            '  );\n'
            '}\n'
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jsx_dir = root / "cale" / "anythingllm"
            jsx_dir.mkdir(parents=True)
            (jsx_dir / "Bad.jsx").write_text(bad_jsx, encoding="utf-8")
            issues = repo_lint.lint_cale_brand_and_ui(root)
            rules = {i.rule for i in issues}
            self.assertIn("cale-brand-contrast", rules)
            self.assertIn("cale-consumer-jargon", rules)

    def test_catches_discord_violations(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "post.md"
            p.write_text("Hello \u2014 world\n(For ML folks): math\n" + "x" * 1950, encoding="utf-8")
            issues = repo_lint.lint_discord_post(p)
            rules = {i.rule for i in issues}
            self.assertIn("discord-limit", rules)
            self.assertIn("discord-style", rules)

    def test_catches_unchecked_jsx_fetch_json_and_allows_cream_with_carrot(self):
        bad_jsx = (
            'export default function Bad() {\n'
            '  fetch("/cale-power").then((r) => r.json());\n'
            '  return <button className={x ? "bg-[#fff1d6]" : "bg-[#f58a1f] text-[#3b2314]"}>Save battery</button>;\n'
            '}\n'
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jsx_dir = root / "cale" / "anythingllm"
            jsx_dir.mkdir(parents=True)
            (jsx_dir / "Bad.jsx").write_text(bad_jsx, encoding="utf-8")
            issues = repo_lint.lint_cale_brand_and_ui(root)
            rules = {i.rule for i in issues}
            self.assertIn("cale-jsx-fetch-ok", rules)
            self.assertNotIn("cale-brand-contrast", rules)


class TestAblationFailureModeRegressions(unittest.TestCase):
    def test_server_number_rejects_float_when_integer_required(self):
        from cale import server
        with self.assertRaises(server.ApiError) as ctx:
            server.number({"max_tokens": 12.5}, "max_tokens", 1, 1000, 100, integer=True)
        self.assertEqual(ctx.exception.code, "invalid_max_tokens")
        self.assertEqual(server.number({"max_tokens": 12}, "max_tokens", 1, 1000, 100, integer=True), 12)

    def test_canonical_convert_messages_rejects_bad_role_and_nonlist(self):
        from cale import server, tools as cale_tools
        with self.assertRaises(server.ApiError):
            cale_tools.convert_messages([], server.ApiError)
        with self.assertRaises(server.ApiError):
            cale_tools.convert_messages([{"role": "alien", "content": "hi"}], server.ApiError)

    def test_validate_memory_gb_rejects_nan_inf_bool_nonpositive(self):
        for bad in (float("nan"), float("inf"), float("-inf"), True, False, 0, -4, "16"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    gpu_policy.validate_memory_gb(bad)
        self.assertEqual(gpu_policy.validate_memory_gb(16), 16.0)

    def test_deterministic_top_subspace_enforces_rank_bound_and_exact_svd(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in this Python")
        g = torch.Generator().manual_seed(7)
        X = torch.randn(10, 16, generator=g, dtype=torch.float32)
        with self.assertRaises(ValueError):
            gpu_policy.deterministic_top_subspace(X, 11)  # k > min(10, 16)
        b1 = gpu_policy.deterministic_top_subspace(X, 4)
        b2 = gpu_policy.deterministic_top_subspace(X, 4)
        self.assertTrue(torch.equal(b1, b2))
        _, _, vh = torch.linalg.svd(X.to(torch.float64), full_matrices=False)
        vref = vh[:4].T.to(torch.float32)
        proj_err = (b1 @ b1.T - vref @ vref.T).abs().max().item()
        self.assertLess(proj_err, 1e-5)


if __name__ == "__main__":
    unittest.main()
