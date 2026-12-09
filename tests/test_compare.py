import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from closure_judge import compare, judge
from closure_judge.families import toy
from tests.test_tools import TOY, run


def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def pair(errs, groups):
    """(a-like dict, groups dict) from lists of (group, error): case names c0, c1, ..."""
    names = [f"c{i}" for i in range(len(errs))]
    return dict(zip(names, errs)), dict(zip(names, groups))


class Routine(unittest.TestCase):
    def test_interval_equals_an_own_loop_over_the_same_resamples(self):
        groups = ["g1", "g2", "g2", "g3", "g3", "g4", "g4", "g4"]
        ea = [0.03, 0.11, 0.52, 0.27, 0.8, 0.045, 0.31, 0.19]
        eb = [0.07, 0.02, 0.35, 0.6, 0.15, 0.09, 0.012, 0.44]
        a, g = pair(ea, groups)
        b, _ = pair(eb, groups)
        res, seed, G = compare.paired_difference(a, b, g, resamples=2000, seed=5), 5, 4
        idx = np.random.default_rng(seed).integers(0, G, size=(2000, G))
        members = {k: [i for i, x in enumerate(groups) if x == f"g{k + 1}"] for k in range(G)}
        d = []
        for row in idx:
            cases = [i for k in row for i in members[k]]
            d.append(gmean([ea[i] for i in cases]) - gmean([eb[i] for i in cases]))
        lo, hi = np.percentile(d, 2.5), np.percentile(d, 97.5)
        self.assertAlmostEqual(res["interval"][0], lo, delta=1e-12)
        self.assertAlmostEqual(res["interval"][1], hi, delta=1e-12)
        self.assertGreater(hi - lo, 0)
        self.assertAlmostEqual(res["difference"], gmean(ea) - gmean(eb), delta=1e-12)
        self.assertEqual((res["groups"], res["cases"], res["resamples"], res["seed"]), (4, 8, 2000, 5))

    def test_two_groups_interval_ends_are_the_extreme_outcomes(self):
        a, g = pair([0.1, 0.4, 0.2], ["x", "x", "y"])
        b, _ = pair([0.2, 0.1, 0.5], ["x", "x", "y"])
        both_x = gmean([0.1, 0.4]) - gmean([0.2, 0.1])
        both_y = 0.2 - 0.5
        one_each = gmean([0.1, 0.4, 0.2]) - gmean([0.2, 0.1, 0.5])
        res = compare.paired_difference(a, b, g)
        vals = [both_x, both_y, one_each]
        self.assertAlmostEqual(res["interval"][0], min(vals), delta=1e-12)
        self.assertAlmostEqual(res["interval"][1], max(vals), delta=1e-12)

    def test_identical_inputs(self):
        a, g = pair([0.1, 0.3, 0.2, 0.5], ["x", "x", "y", "z"])
        res = compare.paired_difference(a, dict(a), g)
        self.assertEqual(res["difference"], 0.0)
        self.assertEqual(res["interval"], [0.0, 0.0])
        self.assertIs(res["tie"], True)

    def test_a_group_drawn_three_times_over_gives_an_exact_zero_lower_end(self):
        a, g = pair([0.125, 0.125, 0.25, 0.25, 0.375, 0.375], ["x", "x", "y", "y", "z", "z"])
        b, _ = pair([0.125] * 6, ["x", "x", "y", "y", "z", "z"])
        res = compare.paired_difference(a, b, g, resamples=10000, seed=0)
        idx = np.random.default_rng(0).integers(0, 3, size=(10000, 3))
        self.assertEqual(int((idx == 0).all(axis=1).sum()), 373)
        self.assertEqual(res["interval"][0], 0.0)
        self.assertIs(res["tie"], True)

    def test_one_group_has_no_interval(self):
        a, g = pair([0.1, 0.2], ["x", "x"])
        b, _ = pair([0.2, 0.4], ["x", "x"])
        res = compare.paired_difference(a, b, g)
        self.assertIsNone(res["interval"])
        self.assertIsNone(res["tie"])
        self.assertAlmostEqual(res["difference"], gmean([0.1, 0.2]) - gmean([0.2, 0.4]), delta=1e-12)

    def test_bad_inputs_raise(self):
        ok, g = pair([0.1, 0.2], ["x", "y"])
        for bad in ({"c0": 0.0, "c1": 0.2}, {"c0": float("nan"), "c1": 0.2}, {"c0": 0.1}):
            with self.assertRaises(ValueError):
                compare.paired_difference(bad, ok, g)
            with self.assertRaises(ValueError):
                compare.paired_difference(ok, bad, g)
        with self.assertRaises(ValueError):
            compare.paired_difference({}, {}, {})


def result(rows, solver=None):
    """A result file's content with rows (name, group, error, record, reference); record None leaves it out."""
    cases = []
    for name, group, error, record, reference in rows:
        row = dict(name=name, group=group, error=error, reference=reference)
        if record is not None:
            row["record"] = record
        cases.append(row)
    return dict(entry="e.py:E", time_utc="2026-12-06T00:00:00Z", set="fixture", label="public score, not a ranking",
                entry_files={"e.py": "ab" * 32}, solver_files=solver or {"moments3.py": "11"}, cases=cases)


ROWS = [("k1", "g", 0.2, "r1", "f1"), ("k2", "g", 0.3, "r2", "f2")]


class Comparable(unittest.TestCase):
    def test_identical_files_are_comparable(self):
        self.assertEqual(compare.comparable(result(ROWS), result(ROWS)), [])

    def test_a_different_reference_is_one_reason_naming_the_case(self):
        other = [ROWS[0], ("k2", "g", 0.3, "r2", "OTHER")]
        reasons = compare.comparable(result(ROWS), result(other))
        self.assertEqual(reasons, ["k2: reference differs"])

    def test_a_missing_record_is_a_reason(self):
        other = [ROWS[0], ("k2", "g", 0.3, None, "f2")]
        reasons = compare.comparable(result(ROWS), result(other))
        self.assertEqual(len(reasons), 1)
        self.assertIn("k2", reasons[0])
        self.assertIn("record", reasons[0])

    def test_different_solver_files(self):
        reasons = compare.comparable(result(ROWS), result(ROWS, solver={"moments3.py": "22"}))
        self.assertEqual(len(reasons), 1)
        self.assertIn("solver_files", reasons[0])

    def test_a_case_in_one_file_only_is_named(self):
        reasons = compare.comparable(result(ROWS), result(ROWS[:1]))
        self.assertEqual(reasons, ["k2: only in the first file"])
        self.assertEqual(compare.comparable(result(ROWS[:1]), result(ROWS)), ["k2: only in the second file"])


class Command(unittest.TestCase):
    def run_main(self, ra, rb, *extra):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name, res in (("a.json", ra), ("b.json", rb)):
                (Path(tmp) / name).write_text(json.dumps(res))
                paths.append(str(Path(tmp) / name))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                status = compare.main([*paths, *extra])
        return status, out.getvalue()

    def test_a_comparable_pair_in_one_group(self):
        other = [("k1", "g", 0.1, "r1", "f1"), ("k2", "g", 0.6, "r2", "f2")]
        status, out = self.run_main(result(ROWS), result(other))
        self.assertEqual(status, 0)
        self.assertIn("no interval: one group", out)
        self.assertIn("overall A", out)
        self.assertIn("cases, by A - B:", out)

    def test_a_pair_with_a_different_record_is_refused(self):
        other = [ROWS[0], ("k2", "g", 0.3, "CHANGED", "f2")]
        status, out = self.run_main(result(ROWS), result(other))
        self.assertEqual(status, 2)
        self.assertIn("not comparable", out)
        self.assertIn("k2", out)
        self.assertIn("record", out)
        self.assertNotIn("A - B", out)

    def test_an_unreadable_file_returns_2(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            status = compare.main(["/nonexistent/a.json", "/nonexistent/b.json"])
        self.assertEqual(status, 2)
        self.assertIn("error:", out.getvalue())


class Scored(unittest.TestCase):
    """Through `score` and `compare`: the toy with half-life 4, six cases in three groups."""
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for g, times in enumerate([(1.0, 2.0, 3.0), (2.0, 4.0, 6.0), (4.0, 8.0)], 1):
            for k in "ab":
                toy.make_case(self.tmp / "fixture", f"g{g}{k}", half_life=4.0, times=times, group=f"g{g}")

    def score(self, cls):
        """Scores a toy entry on the six cases; returns (the scoring's kept copy, the latest result file)."""
        folder = self.tmp / "results" / ("toy-Unit" if cls == "Unit" else f"toy_entries-{cls}")
        before = set((folder / "history").glob("*.json"))
        run(judge.main, [f"{toy.__file__}:Unit" if cls == "Unit" else TOY + cls, "--set", "fixture", "--data", self.tmp], self.tmp)
        new, = set((folder / "history").glob("*.json")) - before
        return new, folder / "score_fixture.json"

    def test_a_worse_entry_against_the_reference_excludes_zero(self):
        drift, unit = self.score("Drift")[1], self.score("Unit")[1]
        status, text = run(compare.main, [drift, unit], self.tmp)
        hand = compare.paired_difference(*(dict(zip("abcdef", e)) for e in ([0.125, 0.125, 0.25, 0.25, 0.375, 0.375], [0.005]*6, "xxyyzz")))
        self.assertAlmostEqual(hand["difference"], (0.125*0.25*0.375)**(1/3) - 0.005, delta=1e-12)
        self.assertGreater(hand["interval"][0], 0.125 - 0.005 - 1e-12)          # no resample brings Drift below 0.125
        overalls = [json.loads(f.read_text())["overall"] for f in (drift, unit)]
        self.assertAlmostEqual(overalls[0] - overalls[1], hand["difference"], delta=1e-12)
        self.assertEqual(status, 0)
        self.assertIn(f"overall A {overalls[0]:.4f}   overall B {overalls[1]:.4f}   A - B {hand['difference']:+.4f}", text)
        self.assertIn("95% interval of A - B: [{:+.4f}, {:+.4f}]  (3 groups, 6 cases, 10000 resamples of whole groups, seed 0): excludes zero".format(*hand["interval"]), text)
        self.assertIn("with so few independent groups the 95% of this interval is itself uncertain", text)

    def test_against_an_entry_equal_on_one_group_the_interval_reaches_zero(self):
        files = self.score("Drift")[1], self.score("Planted")[1]
        status, text = run(compare.main, files, self.tmp)
        rows = [json.loads(f.read_text())["cases"] for f in files]
        r = compare.paired_difference(*({c["name"]: c["error"] for c in x} for x in rows), {c["name"]: c["group"] for c in rows[0]})
        self.assertAlmostEqual(r["interval"][0], 0.0, delta=1e-12)
        self.assertRegex(text, r"95% interval of A - B: \[[+-]0\.0000, \+0\.2\d+\].*: contains zero")

    def test_every_scoring_is_kept_and_two_of_one_entry_tie(self):
        first, _ = self.score("Drift")
        second, latest = self.score("Drift")
        self.assertEqual(len(list(first.parent.glob("*.json"))), 2)
        self.assertEqual(latest.read_text(), second.read_text())
        self.assertNotEqual(first.read_text(), second.read_text())                # two scorings, each with its own run times
        status, text = run(compare.main, [first, second], self.tmp)
        self.assertEqual(status, 0)
        self.assertIn("A - B +0.0000", text)
        self.assertIn("[+0.0000, +0.0000]  (3 groups, 6 cases, 10000 resamples of whole groups, seed 0): contains zero", text)

    def test_a_changed_case_record_is_refused(self):
        old, _ = self.score("Drift")
        record = self.tmp / "fixture/g2a.json"
        record.write_text(record.read_text().replace('"regime": "toy"', '"regime": "other"'))     # the reference bytes are untouched
        new, _ = self.score("Drift")
        status, text = run(compare.main, [new, old], self.tmp)
        self.assertEqual(status, 2)
        self.assertIn("not comparable:\n  g2a: record differs\n", text)
        self.assertNotIn("A - B", text)


BUNDLED = Path(__file__).resolve().parents[1] / "results" / "testing"


@unittest.skipUnless((BUNDLED / "relaxing_flux.json").exists(), "the bundled testing-set result files ship with the public repository")
class Bundled(unittest.TestCase):
    def test_two_bundled_result_files_compare(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = compare.main([str(BUNDLED / "relaxing_flux.json"), str(BUNDLED / "closures-Fourier.json"), "--resamples", "200"])
        self.assertEqual(code, 0, out.getvalue())
        self.assertIn("95% interval of A - B", out.getvalue())
        self.assertIn("entry files n/a", out.getvalue())
