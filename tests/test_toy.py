import subprocess
import sys
import tempfile
import unittest

from closure_judge.contract import ROOT
from tests.test_judge import score_toy


class Toy(unittest.TestCase):
    def test_planted_entry_scores_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            status, res = score_toy(tmp, "Planted")
        case = res["cases"][0]
        self.assertEqual(status, 0)
        self.assertTrue(res["passed"])
        self.assertEqual(list(case["by_time"].values()), [0.125] * 3)
        self.assertEqual(case["error"], 0.125)
        self.assertAlmostEqual(res["overall"] / 0.125, 1.0, delta=1e-15)
        self.assertEqual(res["checks"]["gain_positive"]["state"], "ok")
        self.assertEqual(res["checks"]["grid_doubling"]["state"], "not run")
        self.assertTrue(0 < res["cost"]["ratio"] < float("inf"))

    def test_grid_check_runs_on_the_toy(self):
        with tempfile.TemporaryDirectory() as tmp:
            status, res = score_toy(tmp, "Planted", "--grid-check")
        self.assertEqual(status, 0)
        self.assertEqual(res["checks"]["grid_doubling"]["state"], "ok")

    def test_negative_gain_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            status, res = score_toy(tmp, "Negative")
        self.assertEqual(status, 1)
        self.assertEqual(res["checks"]["gain_positive"]["state"], "failed")

    def test_importing_the_judge_loads_no_family(self):
        code = ("import sys, closure_judge.judge; print(sorted(m for m in sys.modules "
                "if m.startswith('closure_judge.families.') or m in ('moments3','harness','closures','vlb')))")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(out.stdout.strip(), "[]", out.stderr)


if __name__ == "__main__":
    unittest.main()
