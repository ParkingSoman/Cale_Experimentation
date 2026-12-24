"""Cost guard and regression tests on synthetic receipts only."""

import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import subprocess
import budget
import numpy as np
import torch
from cohorts import factors
from test_campaign import purify
from grade_stream import score


class Controls(unittest.TestCase):
    def test_telemetry(self):
        output = "Current balance: 240.32 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n"
        with patch("subprocess.check_output", return_value=output):
            self.assertEqual(budget.read(), [240.32, 0, 0])

    def test_limits(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(budget, "OUT", Path(tmp)),
            patch.object(budget, "stop") as stop,
            patch("time.sleep") as sleep,
        ):
            for phase, limit in [
                ("restore", 15),
                ("atlas", 40),
                ("trials", 95),
                ("confirm", 120),
            ]:
                (Path(tmp) / "phase").write_text(phase)
                with patch.object(
                    budget, "read", return_value=(240.32 - limit + 0.1, 10, 1)
                ):
                    budget.monitor()
                stop.assert_called_once()
                stop.reset_mock()
                sleep.assert_not_called()
            with patch.object(
                budget, "read", side_effect=subprocess.TimeoutExpired("colab", 20)
            ) as read:
                budget.monitor()
                self.assertEqual(read.call_count, 3)
                stop.assert_called_once()

    def test_elapsed_limit_with_stale_balance(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(budget, "OUT", Path(tmp)),
            patch.object(budget, "stop") as stop,
            patch.object(budget, "read", return_value=(240.32, 15, 1)),
            patch("time.monotonic", side_effect=[0, 3500]),
        ):
            budget.monitor()
            stop.assert_called_once()

    def test_calibration_parity(self):
        x = np.random.default_rng(515).standard_normal((24, 72))
        d, p = factors(x)
        td, tp = purify.contrast(torch.tensor(x), "joint")
        np.testing.assert_allclose(d, td.numpy(), atol=1e-5)
        np.testing.assert_allclose(p, tp.numpy(), atol=1e-5)

    def test_diagnostic_only(self):
        with self.assertRaisesRegex(ValueError, "probe"):
            score({"options": {"cap": 1, "end": 40}}, None)


if __name__ == "__main__":
    unittest.main()
