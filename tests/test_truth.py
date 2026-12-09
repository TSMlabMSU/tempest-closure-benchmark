"""Unit tests for family-agnostic truth runner, guards, whole-group replacement, solver checks, and pilot freeze."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from typing import Callable
from unittest import mock

import numpy as np

from closure_judge.scenarios import (
    assign_cells,
    cell_interior_bounds,
    compare_manifests,
    stratified_group_plan,
)
from closure_judge.truth import (
    QualityReport,
    TruthAdapter,
    draw_set,
    freeze_pilot_numbers,
    run_truth_case,
    validate_case_record,
    verify_solvers,
)
from tests.test_scenarios import ToyTankFamily


class ToyTankAdapter:
    """Velocity-free analytical tank truth adapter (zero plasma/VLB logic)."""

    family = "toy_tank"

    def __init__(self, fail_hook: Callable[[dict, int], bool] | None = None, refine_once_for: set[str] | None = None) -> None:
        self.fail_hook = fail_hook
        self.refine_once_for = set(refine_once_for or ())
        self.calls: dict[str, int] = {}

    def code_version(self) -> dict[str, str]:
        return {"toy_tank_adapter.py": "0" * 64}

    def run(self, case: dict, family: ToyTankFamily, *, save_flux_history: bool = False):
        name = case["name"]
        self.calls[name] = self.calls.get(name, 0) + 1
        level = int(case["problem"].get("refinement_level", 0))
        if self.fail_hook is not None and self.fail_hook(case, self.calls[name]):
            return {}, QualityReport(False, ["forced_failure"], {"mass_drift": 1.0}), None
        if name in self.refine_once_for and level < 1:
            return {}, QualityReport(False, ["coarse_mesh"], {"mass_drift": 1e-4}), None

        fields = family.initial_fields(case)
        x = fields["x"]
        h0 = fields["h0"]
        t = np.asarray([0.0, *case["score_times"]], dtype=float)
        decay = 0.25 if case["problem"]["discrete"].get("drain") == "slow" else 0.55
        mean0 = float(np.mean(h0))
        h = mean0 + np.exp(-decay * t[:, None]) * (h0[None, :] - mean0)
        arrays = {"x": x, "t": t, "h": h}
        q = QualityReport(True, [], {"mass_drift": 1e-12, "spatial_cells": float(len(x))})
        flux = {"q_drain": -decay * (h - mean0)} if save_flux_history else None
        return arrays, q, flux

    def refine(self, case: dict, report: QualityReport, level: int) -> dict:
        refined = copy.deepcopy(case)
        refined["problem"]["nx"] = int(refined["problem"].get("nx", 16)) * 2
        refined["grid"]["shape"] = [refined["problem"]["nx"]]
        refined["problem"]["refinement_level"] = level
        return refined


def _make_protocol(fam: ToyTankFamily, d_min: float = 0.08) -> tuple[dict, dict[tuple[int, ...], str]]:
    counts = {"train": 6, "check": 4, "practice": 2, "heldout": 4}
    assign = assign_cells(fam.separation_axes, fam.reserved_train_cells, fam.excluded_points, d_min, counts, 0.5, seed=7)
    proto = {
        "protocol_version": "toy-v1",
        "d_min": d_min,
        "floor": 0.005,
        "cell_assignments": assign,
        "max_refinements": 2,
    }
    return proto, assign


class TestTruth(unittest.TestCase):
    def test_truth_is_domain_free_and_validates_exact_contract(self) -> None:
        src = Path(__file__).resolve().parents[1].joinpath("closure_judge/truth.py").read_text(encoding="utf-8").lower()
        for forbidden in ("vlb", "plasma", "hotspot", "hot_spot", "moments3", "debye", "knudsen"):
            self.assertNotIn(forbidden, src)
        self.assertIsInstance(ToyTankAdapter(), TruthAdapter)

        fam = ToyTankFamily()
        proto, _ = _make_protocol(fam)
        case = fam.build_group_cases((0, 0), (0.1, 0.0), {"pressure": 50.0, "baffle_angle": 20.0}, {"material": "steel", "lid": "sealed"}, np.random.default_rng(1), "train", "train_g000", proto)[0]
        validate_case_record(case)

        with self.assertRaises(ValueError):
            validate_case_record({**case, "extra_key": 1})
        with self.assertRaises(ValueError):
            validate_case_record({**case, "set": "rehearsal"})

    def test_run_truth_case_guards_refusals_logging_and_refinement(self) -> None:
        fam = ToyTankFamily()
        d_min = 0.08
        proto, assign = _make_protocol(fam, d_min=d_min)
        train_cells = [c for c, s in assign.items() if s == "train"]
        check_cells = [c for c, s in assign.items() if s == "check"]
        self.assertTrue(train_cells and check_cells)

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            shared_dir = tmp_path / "shared"
            log_dir = tmp_path / "logs" / "truth_runs"
            ref_dir = tmp_path / "refs"
            rec_dir = tmp_path / "records"

            def make_case(name: str, u_norm: tuple[float, float], discrete: dict, ratios_extra: dict, set_name: str = "train") -> dict:
                aspect = 0.5 * ((8.0 / 0.5) ** u_norm[0])
                return {
                    "name": name,
                    "set": set_name,
                    "group": "g0",
                    "grid": {"shape": [16]},
                    "score_times": [0.5, 1.0, 2.0],
                    "scored": {"quantity": "h", "scale": {"guard_fraction": 0.05, "excursion": 1.0}, "floor": 0.005, "cost_reference": "toy_ref:LinearDrain"},
                    "checksums": {"reference": "", "code": {}},
                    "problem": {"family": fam.name, "ratios": {"aspect": aspect, "inflow": u_norm[1], **ratios_extra}, "discrete": discrete, "nx": 16},
                }

            adapter = ToyTankAdapter(refine_once_for={"ok_refined"})
            with mock.patch.dict(os.environ, {"CLOSURE_JUDGE_STORE": str(shared_dir)}):
                ck_bounds = cell_interior_bounds(fam.separation_axes, check_cells[0], d_min)
                ck_mid = (0.5 * (ck_bounds[0][0] + ck_bounds[0][1]), 0.5 * (ck_bounds[1][0] + ck_bounds[1][1]))
                r1 = run_truth_case(make_case("refuse_cell", ck_mid, {"material": "steel", "lid": "sealed", "drain": "slow"}, {"pressure": 100.0, "baffle_angle": 20.0}), fam, adapter, proto, ref_dir, log_dir=log_dir)
                self.assertEqual(r1.status, "refused")
                self.assertTrue(any("non_train_cell" in g for g in r1.quality.failed_gates))

                m = 0.03
                self.assertLess(m * math.sqrt(2.0), d_min)
                diag_pt = (0.75 + m, 0.733333333333 + m)
                r2 = run_truth_case(make_case("refuse_diag", diag_pt, {"material": "steel", "lid": "sealed", "drain": "slow"}, {"pressure": 100.0, "baffle_angle": 20.0}), fam, adapter, proto, ref_dir, log_dir=log_dir)
                self.assertEqual(r2.status, "refused")
                self.assertTrue(any("margin_encroachment" in g for g in r2.quality.failed_gates))

                tr_b = cell_interior_bounds(fam.separation_axes, (3, 3), d_min)
                tr_mid = (0.5 * (tr_b[0][0] + tr_b[0][1]), 0.5 * (tr_b[1][0] + tr_b[1][1]))
                r3 = run_truth_case(make_case("refuse_disc", tr_mid, {"material": "glass", "lid": "sealed", "drain": "slow"}, {"baffle_angle": 20.0}), fam, adapter, proto, ref_dir, log_dir=log_dir)
                self.assertEqual(r3.status, "refused")
                self.assertIn("invalid_group_discrete", r3.quality.failed_gates)

                r4 = run_truth_case(make_case("refuse_cond", tr_mid, {"material": "steel", "lid": "sealed", "drain": "slow"}, {"pressure": 5000.0, "baffle_angle": 20.0}), fam, adapter, proto, ref_dir, log_dir=log_dir)
                self.assertEqual(r4.status, "refused")
                self.assertIn("conditional_out_of_bounds:pressure", r4.quality.failed_gates)

                r5 = run_truth_case(make_case("ok_refined", tr_mid, {"material": "steel", "lid": "sealed", "drain": "slow"}, {"pressure": 100.0, "baffle_angle": 20.0}), fam, adapter, proto, ref_dir, log_dir=log_dir, record_dir=rec_dir, save_flux_history=True)
                self.assertEqual(r5.status, "ok")
                self.assertEqual(r5.refinement_level, 1)
                self.assertIsNotNone(r5.ref_path)
                self.assertTrue(Path(r5.ref_path).exists())
                self.assertTrue((ref_dir / "ok_refined.flux.npz").exists())
                self.assertTrue((rec_dir / "ok_refined.json").exists())
                self.assertEqual(r5.case["checksums"]["reference"], hashlib.sha256(Path(r5.ref_path).read_bytes()).hexdigest())
                self.assertGreater(r5.case["scored"]["scale"]["excursion"], 0.0)

            logs = sorted(log_dir.glob("*.json"))
            shared_logs = sorted((shared_dir / "truth_runs").glob("*.json"))
            self.assertEqual(len(logs), 5)
            self.assertEqual(len(shared_logs), 5)
            statuses = [json.loads(p.read_text(encoding="utf-8"))["status"] for p in logs]
            self.assertEqual(statuses.count("refused"), 4)
            self.assertEqual(statuses.count("ok"), 1)

    def test_draw_set_forced_failure_whole_group_replacement_preserves_both_strata(self) -> None:
        fam = ToyTankFamily()
        proto, assign = _make_protocol(fam, d_min=0.08)
        train_cells = sorted(c for c, s in assign.items() if s == "train")
        plan = stratified_group_plan(fam, train_cells, "train", seed=123)
        target_entry = next(e for e in plan if set(e["strata_map"].keys()) == {"pressure", "baffle_angle"})
        target_group = target_entry["group_id"]
        target_fast = f"{target_group}_fast"

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            self.enterContext(mock.patch.dict(os.environ, {"CLOSURE_JUDGE_STORE": str(tmp_path / "shared")}))   # run logs stay in the test's folder

            def run_once(sub: str) -> dict:
                adapter = ToyTankAdapter(fail_hook=lambda case, ncall: case["name"] == target_fast and ncall <= 3)
                return draw_set(
                    fam, adapter, "train", 123, train_cells, proto,
                    tmp_path / sub / "records", tmp_path / sub / "refs",
                    allow_non_train=False, log_dir=tmp_path / sub / "logs",
                )

            m1 = run_once("run1")
            m2 = run_once("run2")
            self.assertEqual(m1["cases"], m2["cases"])
            self.assertEqual(m1["replacements"], m2["replacements"])
            self.assertEqual(len(m1["replacements"]), 1)
            rep = m1["replacements"][0]
            self.assertEqual(rep["group"], target_group)
            self.assertEqual(rep["failed_case"], target_fast)
            self.assertEqual(rep["strata_map"], target_entry["strata_map"])
            self.assertEqual(rep["group_discrete"], target_entry["group_discrete"])

            pair = [c for c in m1["cases"] if c["group"] == target_group]
            self.assertEqual(len(pair), 2)
            self.assertEqual({c["discrete"]["drain"] for c in pair}, {"slow", "fast"})
            self.assertEqual(pair[0]["u_norm"], pair[1]["u_norm"])
            self.assertEqual(pair[0]["cell"], list(target_entry["cell"]))
            for c in pair:
                self.assertEqual(c["discrete"]["material"], target_entry["group_discrete"]["material"])
                self.assertEqual(c["discrete"]["lid"], target_entry["group_discrete"]["lid"])
                u_p = math.log10(c["ratios"]["pressure"] / 10.0) / math.log10(1000.0 / 10.0)
                self.assertEqual(int(u_p * 3), target_entry["strata_map"]["pressure"])
                u_b = (c["ratios"]["baffle_angle"] - 5.0) / (45.0 - 5.0)
                self.assertEqual(int(u_b * 4), target_entry["strata_map"]["baffle_angle"])

            check_cells = sorted(c for c, s in assign.items() if s == "check")
            m_ck = draw_set(
                fam, ToyTankAdapter(), "check", 456, check_cells, proto,
                tmp_path / "ck" / "records", tmp_path / "ck" / "refs",
                allow_non_train=True, log_dir=tmp_path / "ck" / "logs", max_workers=2,
            )
            audit = compare_manifests({"train": m1, "check": m_ck}, d_min=0.08)
            self.assertTrue(audit["passed"])
            self.assertGreaterEqual(audit["min_distance"], 0.08)

    def test_verify_solvers_on_toy_tank_family(self) -> None:
        fam = ToyTankFamily()
        adapter = ToyTankAdapter()

        def fluid_runner(case: dict, entry: str) -> dict:
            arrays, _, _ = adapter.run(case, fam)
            return {"h": arrays["h"] + 1e-9, "entry": entry}

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            ok_report = verify_solvers(fam, adapter, fluid_runner, {"solver_check_tol": 1e-6}, tmp_path / "ok")
            self.assertTrue(ok_report.passed)
            self.assertTrue(ok_report.checks["linear_decay"]["passed"])
            self.assertTrue((tmp_path / "ok" / "solver_checks.json").exists())

            bad_report = verify_solvers(fam, adapter, lambda c, e: {"h": np.zeros((3, 32))}, {"solver_check_tol": 1e-6}, tmp_path / "bad")
            self.assertFalse(bad_report.passed)

    def test_verify_solvers_never_writes_excluded_cell_ref_to_out_dir(self) -> None:
        fam = ToyTankFamily()
        adapter = ToyTankAdapter()

        class _ExclCheckFamily(ToyTankFamily):
            def solver_check_specs(self, protocol: dict) -> list[dict]:
                specs = super().solver_check_specs(protocol)
                specs[0]["name"] = "excl_check"
                specs[0]["save_ref"] = True
                specs[0]["case"]["set"] = "train"
                specs[0]["case"]["problem"]["cell"] = [0, 1]
                return specs

        def fluid_runner(case: dict, entry: str) -> dict:
            arrays, _, _ = adapter.run(case, fam)
            return {"h": arrays["h"], "entry": entry}

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            out_dir = tmp_path / "known_answers"
            shared_dir = tmp_path / "shared"
            old_shared = os.environ.get("CLOSURE_JUDGE_STORE")
            os.environ["CLOSURE_JUDGE_STORE"] = str(shared_dir)
            try:
                rep = verify_solvers(
                    _ExclCheckFamily(),
                    adapter,
                    fluid_runner,
                    {"solver_check_tol": 1e-6, "excluded_cells": [[0, 1]]},
                    out_dir,
                )
            finally:
                if old_shared is None:
                    os.environ.pop("CLOSURE_JUDGE_STORE", None)
                else:
                    os.environ["CLOSURE_JUDGE_STORE"] = old_shared
            self.assertTrue(rep.passed)
            self.assertFalse((out_dir / "excl_check.ref.npz").exists())
            self.assertTrue((shared_dir / "refs" / "train" / "excl_check.ref.npz").exists())

    def test_freeze_pilot_numbers_pass_headroom_pair_rule_and_hard_floor(self) -> None:
        rules = {
            "d_min": 0.08,
            "floor_base": 0.005,
            "floor_max": 0.01,
            "floor_headroom": 1.25,
            "floor_round_step": 0.001,
            "cadence_floor_fraction": 0.1,
            "pair_threshold_multiplier": 2.0,
            "min_pairs": 2,
            "gate_headroom": 1.25,
            "starting_limits": {"mass_drift": 1e-6, "energy_resid": 1e-3},
            "upper_ceilings": {"mass_drift": 1e-5, "energy_resid": 2e-3},
            "hard_floors": {"spatial_cells": 8.0},
            "min_evolution": 0.15,
            "min_spread_ratio": 0.10,
        }
        base_stats = {
            "replay_errors": [0.002, 0.004],
            "cadence_diff": 0.0002,
            "conv_diffs": {"E1": 0.001, "E2": 0.003},
            "box_diffs": {"E1": 0.0005, "E2": 0.002},
            "pair_diffs": {"u0": 0.025, "u1": 0.018},
            "gate_metrics": {"mass_drift": [1e-8, 5e-7], "energy_resid": [2e-4, 8e-4], "spatial_cells": [8.0, 16.0]},
            "evolution_stats": [{"case": "E1", "evolution": 0.30, "spread_ratio": 0.25}],
        }

        res_ok = freeze_pilot_numbers(base_stats, rules)
        self.assertTrue(res_ok.passed)
        self.assertAlmostEqual(res_ok.frozen["floor"], 0.005, places=12)
        self.assertAlmostEqual(res_ok.frozen["d_min"], 0.08, places=12)
        self.assertAlmostEqual(res_ok.frozen["gates"]["mass_drift"], 1e-6, places=12)
        self.assertAlmostEqual(res_ok.frozen["gates"]["spatial_cells"], 8.0, places=12)

        stats_head = copy.deepcopy(base_stats)
        stats_head["replay_errors"] = [0.006]
        stats_head["gate_metrics"]["mass_drift"] = [4e-6]
        stats_head["gate_metrics"]["energy_resid"] = [1.8e-3]
        stats_head["pair_diffs"] = {"u0": 0.025, "u1": 0.020}
        res_head = freeze_pilot_numbers(stats_head, rules)
        self.assertTrue(res_head.passed)
        self.assertAlmostEqual(res_head.frozen["floor"], 0.008, places=12)
        self.assertAlmostEqual(res_head.frozen["gates"]["mass_drift"], 5e-6, places=12)
        self.assertAlmostEqual(res_head.frozen["gates"]["energy_resid"], 2e-3, places=12)

        for bad_pair in (0.0075, 0.010):
            stats_pair = copy.deepcopy(base_stats)
            stats_pair["pair_diffs"] = {"u0": 0.025, "u1": bad_pair}
            res_pair = freeze_pilot_numbers(stats_pair, rules)
            self.assertFalse(res_pair.passed)
            self.assertTrue(any("pair_diff" in r for r in res_pair.blocked_reasons))

        stats_low = copy.deepcopy(base_stats)
        stats_low["gate_metrics"]["spatial_cells"] = [7.99, 16.0]
        res_low = freeze_pilot_numbers(stats_low, rules)
        self.assertFalse(res_low.passed)
        self.assertTrue(any("below_hard_floor" in r for r in res_low.blocked_reasons))
        self.assertNotIn("spatial_cells", res_low.frozen["gates"])

        # Fixed floor: replay <= 0.01 keeps floor at 0.005, conv/box still < 0.005
        rules_fixed = dict(rules, fixed_floor=True)
        stats_fx = copy.deepcopy(base_stats)
        stats_fx["replay_errors"] = [0.0085]
        stats_fx["conv_diffs"] = {"E1": 0.004}
        res_fx = freeze_pilot_numbers(stats_fx, rules_fixed)
        self.assertTrue(res_fx.passed)
        self.assertAlmostEqual(res_fx.frozen["floor"], 0.005, places=12)
        stats_fx_bad = copy.deepcopy(stats_fx)
        stats_fx_bad["conv_diffs"] = {"E1": 0.0051}
        self.assertFalse(freeze_pilot_numbers(stats_fx_bad, rules_fixed).passed)


if __name__ == "__main__":
    unittest.main()
