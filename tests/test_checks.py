"""The entry checks on the small recorded case: Fourier's law passes them all, each planted
entry is rejected by its own check; and two facts the match with the organizers' numbers rests on."""
import contextlib, io, json, os, pathlib, tempfile, unittest, warnings
from unittest import mock
import numpy as np
from closure_judge import judge
from closure_judge.contract import ROOT, load_case, load_reference
from closure_judge.families import hotspot

DATA = ROOT / "tests/fixtures"


def score(cls, *extra):
    """The score command on the small recorded case; returns (exit status, result file's content)."""
    with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"CLOSURE_JUDGE_OUT": tmp}), \
            contextlib.redirect_stdout(io.StringIO()):
        os.environ.pop("CLOSURE_JUDGE_STORE", None)          # a test leaves nothing in the cluster's scoring log
        status = judge.main([f"tests/hot_entries.py:{cls}", "--case", "small_spot", "--data", str(DATA), *extra])
        return status, json.loads(next(pathlib.Path(tmp).glob("results/*/score_*.json")).read_text())


class Checks(unittest.TestCase):
    def test_fouriers_law_passes_all_five(self):
        for cls in ("Good", "Weights"):
            status, res = score(cls, "--grid-check")
            self.assertEqual((status, res["passed"]), (0, True), res["checks"])
            self.assertEqual({c["state"] for c in res["checks"].values()}, {"ok"}, res["checks"])

    def test_each_planted_entry_is_rejected_by_its_own_check(self):
        for cls, check in (("UniformFlux", "uniform_state_zero_flux"), ("NotMirror", "mirror_symmetry"),
                           ("Negative", "runs_to_the_end"), ("GridSensitive", "grid_doubling"),
                           ("ReadsReference", "no_reference_reads")):
            status, res = score(cls, "--grid-check")
            self.assertEqual(res["checks"][check]["state"], "failed", (cls, res["checks"]))
            self.assertEqual((status, res["passed"]), (1, False), cls)
        self.assertEqual(res["cases"][0]["error"], 1.0)           # the entry that could not be made scores 1

    def test_starting_profiles_are_the_organizers_bit_for_bit(self):
        P = dict(L=400.0, nu0=0.005, Tc=0.1, Th=1.0, pw=8, H0=0.005)
        g = hotspot.moments3.Grid(P["L"], 256, P["nu0"], "coulomb", "poisson")
        T0, heat = hotspot.harness.problem(P)
        _, _, T, H = hotspot.PROFILES["cos_power"](P, P["L"], g.x)
        self.assertTrue(np.array_equal(T, T0(g.x)) and np.array_equal(H, heat(g.x, 0.0)))
        k, eps = 0.05, 1e-3
        g = hotspot.moments3.Grid(2*np.pi/k, 64, k/0.3)
        self.assertTrue(np.array_equal(hotspot.PROFILES["cos_wave"](dict(eps=eps, k=k), g.L, g.x)[2], 1 + eps*np.cos(k*g.x)))

    def test_density_diagnostic_returns_a_planted_one_percent(self):
        case = load_case(DATA / "fixture/small_spot.json")
        ref = load_reference(case)
        fields = {k: ref[k][ref["_rows"]] for k in ("T", "u", "q")} | {"n": 1.01*ref["n"][ref["_rows"]]}
        d = hotspot.diagnostics(case, ref, hotspot.load_entry("tests/hot_entries.py:Good")[0], dict(times=case["score_times"], fields=fields))
        self.assertAlmostEqual(d["density_error"], 0.01, delta=1e-12)
        self.assertTrue(np.isfinite(d["heat_flux_error"]))


class Mirror(unittest.TestCase):
    """The mirror check's own states and gap."""
    def mirror(self, cls, **problem):
        """The check on the small recorded case with keys of its problem changed; returns (gap, the density of its first starting state)."""
        case = load_case(DATA / "fixture/small_spot.json")
        case["problem"].update(problem)
        starts, step_to = [], hotspot.step_to
        hot_entries = hotspot.load_entry(f"tests/hot_entries.py:{cls}")[0]
        with mock.patch.object(hotspot, "step_to", lambda g, c, state, *a, **k: starts.append(state) or step_to(g, c, state, *a, **k)):
            return hotspot._mirror(case, hot_entries), starts[0][0], case

    def test_field_off_starts_from_the_same_states_as_before(self):
        gap, n, case = self.mirror("Good")
        g, (n0, _, _), _ = hotspot.build(case["problem"], 32)
        self.assertTrue(np.array_equal(n, n0*(1 + 0.1*np.sin(2*np.pi*g.x/g.L + 1.0))))
        self.assertLessEqual(gap, 1e-8)

    def test_field_on_keeps_the_starting_potential_within_a_tenth_of_the_lowest_temperature(self):
        for L in (100.0, 400.0):                              # at 400 the old 10% of density gave a field of 6.4 and a failed first step
            gap, n, case = self.mirror("Zero", field="poisson", L=L)
            g, (n0, _, _), _ = hotspot.build(case["problem"], 32)
            a_n = 0.1*0.5*(2*np.pi/L)**2                       # the case's lowest starting temperature is 0.5
            self.assertTrue(np.array_equal(n, n0*(1 + a_n*np.sin(2*np.pi*g.x/g.L + 1.0))))
            self.assertTrue(0.999 < np.max(np.abs(g.efield(n)))*L/(2*np.pi)/0.05 <= 1.0)   # the potential's amplitude: 0.1 T_min, sampled on 32 points
            self.assertLessEqual(gap, 1e-8, L)                 # zero flux: both runs complete and mirror each other
            gap = self.mirror("NotMirror", field="poisson", L=L)[0]
            self.assertTrue(1e-8 < gap < np.inf, (L, gap))
        _, n, case = self.mirror("Zero", field="poisson", L=1.0)                         # a small box keeps the 10%
        g, (n0, _, _), _ = hotspot.build(case["problem"], 32)
        self.assertTrue(np.array_equal(n, n0*(1 + 0.1*np.sin(2*np.pi*g.x/g.L + 1.0))))

    def test_the_gap_where_the_reference_vanishes(self):
        with warnings.catch_warnings():                        # field off, both fluxes vanish: no gap, and no 0/0
            warnings.simplefilter("error", RuntimeWarning)
            self.assertLessEqual(self.mirror("Zero")[0], 1e-8)
        hotspot.load_entry("tests/hot_entries.py:ZeroOnce")    # a fresh class: its first object is the reference run's
        self.assertEqual(self.mirror("ZeroOnce")[0], np.inf)   # only the reference's flux vanishes
