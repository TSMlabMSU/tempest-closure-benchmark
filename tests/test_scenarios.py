"""Unit tests for family-agnostic scenario partitioning, sampling, and manifest audits."""
from __future__ import annotations

import ast
import math
import unittest
from pathlib import Path

import numpy as np

from closure_judge.scenarios import (
    AxisSpec,
    ConditionalParamSpec,
    ScenarioFamily,
    assign_cells,
    build_manifest,
    cell_interior_bounds,
    compare_manifests,
    compute_coverage,
    feasible_volume_fraction,
    find_cell_for_point,
    group_candidate_stream,
    point_in_cell_interior,
    stratified_group_plan,
)


class ToyTankFamily:
    """Velocity-free 2D tank family with 2 conditional parameters (zero plasma/VLB logic)."""

    name = "toy_tank"
    separation_axes = (
        AxisSpec("aspect", "log10", (0.5, 8.0), ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))),
        AxisSpec(
            "inflow",
            "linear",
            (0.0, 1.0),
            ((0.0, 0.0), (0.2, 0.466666666667), (0.466666666667, 0.733333333333), (0.733333333333, 1.0)),
        ),
    )
    conditional_params = (
        ConditionalParamSpec("pressure", "log10", (10.0, 1000.0), 3, lambda m: m.get("material") == "steel"),
        ConditionalParamSpec("baffle_angle", "linear", (5.0, 45.0), 4, lambda m: True),
    )
    group_discrete_factors = {
        "material": ("steel", "glass"),
        "lid": ("sealed", "vented"),
    }
    reserved_train_cells = ((0, 0), (3, 3))
    excluded_points = (
        ("hist_center", (0.375, 0.333333333333)),  # sits inside cell (1, 1)
    )

    def valid_group_discrete(self, combo: dict[str, str]) -> bool:
        mat, lid = combo.get("material"), combo.get("lid")
        if mat not in ("steel", "glass") or lid not in ("sealed", "vented"):
            return False
        return not (mat == "glass" and lid == "sealed")

    def canonicalize(self, case: dict) -> tuple[float, ...]:
        r = case["problem"]["ratios"]
        u0 = math.log10(float(r["aspect"]) / 0.5) / math.log10(8.0 / 0.5)
        u1 = float(r["inflow"])
        return (u0, u1)

    def build_group_cases(
        self,
        cell: tuple[int, ...],
        u_norm: tuple[float, ...],
        cond_vals: dict[str, float],
        group_discrete: dict[str, str],
        rng: np.random.Generator,
        set_name: str,
        group_id: str,
        protocol: dict,
    ) -> list[dict]:
        aspect = 0.5 * ((8.0 / 0.5) ** u_norm[0])
        inflow = u_norm[1]
        cases = []
        for drain in ("slow", "fast"):
            ratios = {"aspect": aspect, "inflow": inflow, **cond_vals}
            disc = {**group_discrete, "drain": drain}
            cases.append(
                {
                    "name": f"{group_id}_{drain}",
                    "set": set_name,
                    "group": group_id,
                    "grid": {"shape": [16]},
                    "score_times": [0.5, 1.0, 2.0],
                    "scored": {
                        "quantity": "h",
                        "scale": {"guard_fraction": 0.05, "excursion": 1.0},
                        "floor": float(protocol.get("floor", 0.005)),
                        "cost_reference": "toy_ref:LinearDrain",
                    },
                    "checksums": {"reference": "", "code": {}},
                    "problem": {
                        "family": self.name,
                        "cell": list(cell),
                        "u_norm": list(u_norm),
                        "ratios": ratios,
                        "discrete": disc,
                        "nx": 16,
                    },
                }
            )
        return cases

    def initial_fields(self, case: dict) -> dict:
        nx = int(case["problem"].get("nx", case["grid"]["shape"][0]))
        x = np.linspace(0.0, 1.0, nx, endpoint=False)
        aspect = float(case["problem"]["ratios"]["aspect"])
        return {"x": x, "h0": 1.0 + 0.25 * (1.0 + 0.1 * aspect) * np.cos(2.0 * np.pi * x)}

    def solver_check_specs(self, protocol: dict) -> list[dict]:
        case = {
            "name": "toy_check_linear",
            "set": "fixture",
            "group": "solver_check",
            "grid": {"shape": [32]},
            "score_times": [0.5, 1.0],
            "scored": {
                "quantity": "h",
                "scale": {"guard_fraction": 0.05, "excursion": 0.5},
                "floor": 0.005,
                "cost_reference": "toy_ref:LinearDrain",
            },
            "checksums": {"reference": "", "code": {}},
            "problem": {
                "family": self.name,
                "cell": [1, 0],
                "u_norm": [0.35, 0.0],
                "ratios": {"aspect": 0.5 * (16.0**0.35), "inflow": 0.0, "baffle_angle": 20.0},
                "discrete": {"material": "glass", "lid": "vented", "drain": "slow"},
                "nx": 32,
            },
        }
        return [{"name": "linear_decay", "kind": "truth_and_fluid", "case": case, "fluid_entry": "toy_ref:LinearDrain"}]

    def evaluate_solver_checks(self, check_results: list[dict], protocol: dict) -> dict:
        checks = {}
        all_ok = True
        tol = float(protocol.get("solver_check_tol", 1e-6))
        for res in check_results:
            h_ref = res["ref_arrays"]["h"]
            h_fl = res["fluid_output"]["h"]
            err = float(np.max(np.abs(h_ref - h_fl)))
            ok = bool(res["quality"].passed and err <= tol)
            checks[res["name"]] = {"passed": ok, "max_abs_err": err}
            all_ok = all_ok and ok
        return {"passed": all_ok, "checks": checks, "detail": "toy tank solver parity"}

    def qualify_entry(self, entry_errors: dict[str, float], ref_errors: dict[str, float], protocol: dict) -> tuple[bool, dict]:
        tol = float(protocol.get("qual_tol", 0.01))
        ok = all(entry_errors[k] <= ref_errors[k] + tol for k in ref_errors)
        return ok, {"checked": sorted(ref_errors.keys())}


class TestScenarios(unittest.TestCase):
    def test_scenarios_is_pure_and_domain_free(self) -> None:
        src = Path(__file__).resolve().parents[1].joinpath("closure_judge/scenarios.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
        self.assertFalse(any("truth" in m for m in imports))
        lower = src.lower()
        for forbidden in ("vlb", "plasma", "hotspot", "hot_spot", "moments3", "debye", "knudsen"):
            self.assertNotIn(forbidden, lower)
        self.assertIsInstance(ToyTankFamily(), ScenarioFamily)

    def test_cell_interior_bounds_unconditional_d_min_including_diagonal_corners(self) -> None:
        fam = ToyTankFamily()
        d_min = 0.08
        b_point = cell_interior_bounds(fam.separation_axes, (0, 0), d_min)
        self.assertAlmostEqual(b_point[0][0], 0.0, places=12)
        self.assertAlmostEqual(b_point[0][1], 0.21, places=12)
        self.assertAlmostEqual(b_point[1][0], 0.0, places=12)
        self.assertAlmostEqual(b_point[1][1], 0.0, places=12)
        b_heated0 = cell_interior_bounds(fam.separation_axes, (0, 1), d_min)
        self.assertAlmostEqual(b_heated0[1][0], 0.2, places=12)

        cells = [(i, j) for i in range(4) for j in range(4)]
        bounds_map = {c: cell_interior_bounds(fam.separation_axes, c, d_min) for c in cells}
        for idx, c1 in enumerate(cells):
            for c2 in cells[idx + 1 :]:
                b1, b2 = bounds_map[c1], bounds_map[c2]
                axis_gaps = [max(0.0, b2[k][0] - b1[k][1], b1[k][0] - b2[k][1]) for k in range(2)]
                min_euclid = math.hypot(*axis_gaps)
                self.assertGreaterEqual(min_euclid, d_min - 1e-12)
                if c1[0] != c2[0] and c1[1] != c2[1]:
                    self.assertGreaterEqual(min_euclid, d_min * math.sqrt(2) - 1e-12)

        self.assertEqual(find_cell_for_point(fam.separation_axes, (0.1, 0.0)), (0, 0))
        self.assertIsNone(find_cell_for_point(fam.separation_axes, (0.1, 0.1)))
        self.assertIsNone(find_cell_for_point(fam.separation_axes, (1.1, 0.3)))
        self.assertTrue(point_in_cell_interior(fam.separation_axes, (1, 1), (0.35, 0.30), d_min))
        self.assertFalse(point_in_cell_interior(fam.separation_axes, (1, 1), (0.26, 0.30), d_min))

    def test_assign_cells_reserved_heldout_edges_and_exclusion_volume(self) -> None:
        fam = ToyTankFamily()
        d_min = 0.08
        b22 = cell_interior_bounds(fam.separation_axes, (2, 2), d_min)
        cx = 0.5 * (b22[0][0] + b22[0][1])
        cy = 0.5 * (b22[1][0] + b22[1][1])
        dense_excl = list(fam.excluded_points) + [
            ("block_a", (cx - 0.04, cy - 0.04)),
            ("block_b", (cx + 0.04, cy + 0.04)),
            ("block_c", (cx - 0.04, cy + 0.04)),
            ("block_d", (cx + 0.04, cy - 0.04)),
        ]
        self.assertLess(feasible_volume_fraction(fam.separation_axes, (2, 2), dense_excl, d_min), 0.5)

        counts = {"train": 6, "check": 3, "practice": 2, "heldout": 5}
        a1 = assign_cells(fam.separation_axes, fam.reserved_train_cells, dense_excl, d_min, counts, edge_fraction=0.6, seed=42)
        a2 = assign_cells(fam.separation_axes, fam.reserved_train_cells, dense_excl, d_min, counts, edge_fraction=0.6, seed=42)
        self.assertEqual(a1, a2)

        for rc in fam.reserved_train_cells:
            self.assertEqual(a1[rc], "train")
        self.assertEqual(a1[(2, 2)], "train")

        for cell, split in a1.items():
            if split != "train":
                self.assertGreaterEqual(feasible_volume_fraction(fam.separation_axes, cell, dense_excl, d_min), 0.5)

        held_cells = [c for c, s in a1.items() if s == "heldout"]
        self.assertEqual(len(held_cells), 5)
        held_edges = [c for c in held_cells if c[0] in (0, 3) or c[1] in (0, 3)]
        held_ints = [c for c in held_cells if c[0] in (1, 2) and c[1] in (1, 2)]
        self.assertGreaterEqual(len(held_edges), 1)
        self.assertGreaterEqual(len(held_ints), 1)
        self.assertLessEqual(abs(len(held_edges) / len(held_cells) - 0.6), 0.25)

        # Excluded cells are omitted from every set and rejected if reserved
        excl_counts = {"train": 6, "check": 3, "practice": 2, "heldout": 4}
        a_ex = assign_cells(fam.separation_axes, fam.reserved_train_cells, dense_excl, d_min, excl_counts, edge_fraction=0.5, seed=42, excluded_cells=[(0, 3)])
        self.assertEqual(len(a_ex), 15)
        self.assertNotIn((0, 3), a_ex)
        with self.assertRaises(ValueError):
            assign_cells(fam.separation_axes, fam.reserved_train_cells, dense_excl, d_min, excl_counts, edge_fraction=0.5, seed=42, excluded_cells=[(3, 3)])

        # min_bin_counts guarantees per-set minimum cells in a specified (axis_idx, bin_idx)
        a_mb = assign_cells(
            fam.separation_axes, fam.reserved_train_cells, dense_excl, d_min, counts,
            edge_fraction=0.6, seed=42,
            min_bin_counts={"train": {(1, 0): 1}, "check": {(1, 0): 1}, "heldout": {(1, 0): 2}},
        )
        self.assertGreaterEqual(sum(1 for c, s in a_mb.items() if s == "train" and c[1] == 0), 1)
        self.assertGreaterEqual(sum(1 for c, s in a_mb.items() if s == "check" and c[1] == 0), 1)
        self.assertGreaterEqual(sum(1 for c, s in a_mb.items() if s == "heldout" and c[1] == 0), 2)

    def test_compare_manifests_shared_cells_groups_and_min_distance(self) -> None:
        fam = ToyTankFamily()
        d_min = 0.08
        protocol = {"d_min": d_min, "floor": 0.005}
        plan_tr = stratified_group_plan(fam, [(0, 0), (1, 1)], "train", seed=11)
        plan_ck = stratified_group_plan(fam, [(2, 2), (3, 3)], "check", seed=12)

        tr_cases = [c for e in plan_tr for c in next(group_candidate_stream(fam, e["cell"], e["strata_map"], e["group_discrete"], e["seed"], "train", e["group_id"], protocol, d_min))]
        ck_cases = [c for e in plan_ck for c in next(group_candidate_stream(fam, e["cell"], e["strata_map"], e["group_discrete"], e["seed"], "check", e["group_id"], protocol, d_min))]
        m_tr = build_manifest("v1", 11, fam, {"toy.py": "abc"}, {}, tr_cases, [], d_min)
        m_ck = build_manifest("v1", 12, fam, {"toy.py": "abc"}, {}, ck_cases, [], d_min)

        cov = compute_coverage(tr_cases, fam)
        self.assertEqual(cov["n_groups"], 2)
        self.assertEqual(cov["n_cases"], 4)
        self.assertEqual(cov["discrete"]["drain"], {"slow": 2, "fast": 2})

        ok_audit = compare_manifests({"train": m_tr, "check": m_ck}, d_min)
        self.assertTrue(ok_audit["passed"])
        self.assertEqual(ok_audit["shared_cells"], [])
        self.assertEqual(ok_audit["shared_groups"], [])
        self.assertGreaterEqual(ok_audit["min_distance"], d_min)

        bad_ck = build_manifest("v1", 12, fam, {"toy.py": "abc"}, {}, ck_cases, [], d_min)
        bad_ck["cases"][0]["cell"] = list(m_tr["cases"][0]["cell"])
        bad_ck["cases"][0]["group"] = m_tr["cases"][0]["group"]
        bad_ck["cases"][0]["u_norm"] = list(m_tr["cases"][0]["u_norm"])
        bad_audit = compare_manifests({"train": m_tr, "check": bad_ck}, d_min)
        self.assertFalse(bad_audit["passed"])
        self.assertIn(tuple(m_tr["cases"][0]["cell"]), bad_audit["shared_cells"])
        self.assertIn(m_tr["cases"][0]["group"], bad_audit["shared_groups"])
        self.assertLess(bad_audit["min_distance"], d_min)


if __name__ == "__main__":
    unittest.main()
