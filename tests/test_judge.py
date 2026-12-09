import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from closure_judge import judge
from closure_judge.families import toy


def score_toy(tmp, entry, *extra):
    """Run the score command on a toy case in tmp; returns (exit status, result file's content)."""
    toy.make_case(Path(tmp) / "fixture")
    env = {"CLOSURE_JUDGE_OUT": str(tmp)}
    with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()):
        os.environ.pop("CLOSURE_JUDGE_STORE", None)
        status = judge.main([f"tests/toy_entries.py:{entry}", "--case", "toy_ring", "--data", str(tmp), *extra])
    result = Path(tmp) / "results" / f"toy_entries-{entry}" / f"score_toy_ring{'_gridcheck' if extra else ''}.json"
    return status, json.loads(result.read_text())


class Arithmetic(unittest.TestCase):
    def test_identical_arrays_give_the_floor(self):
        ref = np.array([1.0, 2.0, 4.0])
        self.assertEqual(judge.case_error([judge.time_error(ref, ref, 0.05)] * 3, 0.005), 0.005)

    def test_reference_mean_gives_one_when_the_spread_divides(self):
        ref = np.array([-1.0, 1.0, -1.0, 1.0])
        self.assertEqual(judge.time_error(np.full(4, ref.mean()), ref, 0.05), 1.0)

    def test_guard_twice_the_spread_gives_one_half(self):
        ref = np.array([-1.0, 1.0, -1.0, 1.0])
        self.assertEqual(judge.time_error(np.full(4, ref.mean()), ref, 2.0), 0.5)

    def test_overall_is_a_geometric_mean(self):
        self.assertAlmostEqual(judge.overall([0.005, 1.0]) / 0.005 ** 0.5, 1.0, delta=1e-15)


class EarlyStop(unittest.TestCase):
    def test_a_run_that_stops_early_fails_the_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            status, res = score_toy(tmp, "Stops")
        self.assertEqual(status, 1)
        self.assertFalse(res["passed"])
        self.assertEqual(res["cases"][0]["error"], 1.0)
        self.assertTrue(res["cases"][0]["status"].startswith("failed at t=2"))


if __name__ == "__main__":
    unittest.main()
