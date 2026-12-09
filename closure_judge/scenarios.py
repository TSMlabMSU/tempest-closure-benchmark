"""Family-agnostic scenario sampling, cell partitioning, and manifest audits."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math
from typing import Any, Callable, Iterator, Protocol, Sequence, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class AxisSpec:
    name: str
    transform: str  # "linear" or "log10"
    bounds: tuple[float, float]
    bins: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class ConditionalParamSpec:
    name: str
    transform: str  # "linear" or "log10"
    bounds: tuple[float, float]
    n_strata: int
    predicate: Callable[[dict], bool]


@runtime_checkable
class ScenarioFamily(Protocol):
    name: str
    separation_axes: tuple[AxisSpec, ...]
    conditional_params: tuple[ConditionalParamSpec, ...]
    group_discrete_factors: dict[str, tuple[str, ...]]
    reserved_train_cells: tuple[tuple[int, ...], ...]
    excluded_points: tuple[tuple[str, tuple[float, ...]], ...]

    def valid_group_discrete(self, combo: dict[str, str]) -> bool: ...
    def canonicalize(self, case: dict) -> tuple[float, ...]: ...
    def build_group_cases(self, cell: tuple[int, ...], u_norm: tuple[float, ...], cond_vals: dict[str, float], group_discrete: dict[str, str], rng: np.random.Generator, set_name: str, group_id: str, protocol: dict) -> list[dict]: ...
    def initial_fields(self, case: dict) -> dict: ...
    def solver_check_specs(self, protocol: dict) -> list[dict]: ...
    def evaluate_solver_checks(self, check_results: list[dict], protocol: dict) -> dict: ...
    def qualify_entry(self, entry_errors: dict[str, float], ref_errors: dict[str, float], protocol: dict) -> tuple[bool, dict]: ...


def _scale(transform: str, bounds: tuple[float, float], val: float, *, inverse: bool = False) -> float:
    lo, hi = float(bounds[0]), float(bounds[1])
    if transform == "linear":
        return (0.0 if hi == lo else (val - lo) / (hi - lo)) if inverse else lo + val * (hi - lo)
    if transform == "log10":
        return (math.log10(val / lo) / math.log10(hi / lo)) if inverse else lo * ((hi / lo) ** val)
    raise ValueError(f"Unsupported transform: {transform!r}")


def cell_interior_bounds(axes: Sequence[AxisSpec], cell: tuple[int, ...], d_min: float) -> list[tuple[float, float]]:
    if len(cell) != len(axes) or d_min < 0.0:
        raise ValueError(f"Invalid cell {cell!r} or d_min={d_min}")
    out: list[tuple[float, float]] = []
    for ax, idx in zip(axes, cell):
        if not 0 <= idx < len(ax.bins):
            raise ValueError(f"Bin index {idx} out of range for axis {ax.name!r}")
        lo, hi = float(ax.bins[idx][0]), float(ax.bins[idx][1])
        if idx > 0:
            lo += max(0.0, (d_min - (lo - float(ax.bins[idx - 1][1]))) / 2.0)
        if idx < len(ax.bins) - 1:
            hi -= max(0.0, (d_min - (float(ax.bins[idx + 1][0]) - hi)) / 2.0)
        if lo > hi + 1e-12:
            raise ValueError(f"Empty interior on axis {ax.name!r} bin {idx} with d_min={d_min}")
        out.append((0.5 * (lo + hi), 0.5 * (lo + hi)) if lo > hi else (lo, hi))
    return out


def point_in_cell_interior(axes: Sequence[AxisSpec], cell: tuple[int, ...], u_norm: Sequence[float], d_min: float, tol: float = 1e-12) -> bool:
    if len(u_norm) != len(axes) or len(cell) != len(axes):
        return False
    return all(lo - tol <= float(u) <= hi + tol for u, (lo, hi) in zip(u_norm, cell_interior_bounds(axes, cell, d_min)))


def find_cell_for_point(axes: Sequence[AxisSpec], u_norm: Sequence[float], tol: float = 1e-12) -> tuple[int, ...] | None:
    if len(u_norm) != len(axes):
        return None
    indices: list[int] = []
    for ax, raw_u in zip(axes, u_norm):
        u = float(raw_u)
        if not math.isfinite(u):
            return None
        match = next(
            (i for i, (lo, hi) in enumerate(ax.bins)
             if (lo == hi and abs(u - lo) <= tol)
             or (i < len(ax.bins) - 1 and abs(ax.bins[i + 1][0] - hi) <= tol and lo - tol <= u < hi)
             or (not (i < len(ax.bins) - 1 and abs(ax.bins[i + 1][0] - hi) <= tol) and lo - tol <= u <= hi + tol)),
            None,
        )
        if match is None:
            return None
        indices.append(match)
    return tuple(indices)


def feasible_volume_fraction(axes: Sequence[AxisSpec], cell: tuple[int, ...], excluded_points: Sequence[tuple[str, Sequence[float]]], d_min: float, grid_n: int = 5) -> float:
    bounds = cell_interior_bounds(axes, cell, d_min)
    if not excluded_points:
        return 1.0
    grids = [np.array([lo], float) if hi == lo else lo + (np.arange(grid_n, dtype=float) + 0.5) / grid_n * (hi - lo) for lo, hi in bounds]
    pts = np.stack([m.ravel() for m in np.meshgrid(*grids, indexing="ij")], axis=-1)
    excl = np.asarray([pt for _, pt in excluded_points], dtype=float)
    return float(np.mean(np.all(np.linalg.norm(pts[:, None, :] - excl[None, :, :], axis=-1) >= d_min - 1e-12, axis=1)))


def _is_edge(axes: Sequence[AxisSpec], cell: tuple[int, ...]) -> bool:
    return any(idx == 0 or idx == len(ax.bins) - 1 for ax, idx in zip(axes, cell))


def assign_cells(
    axes: Sequence[AxisSpec], reserved_train: Sequence[tuple[int, ...]],
    excluded_points: Sequence[tuple[str, Sequence[float]]], d_min: float,
    counts: dict[str, int], edge_fraction: float, seed: int,
    excluded_cells: Sequence[tuple[int, ...]] = (),
    min_bin_counts: dict[str, dict[tuple[int, int], int]] | None = None,
) -> dict[tuple[int, ...], str]:
    full_cells = set(product(*(range(len(ax.bins)) for ax in axes)))
    removed = {tuple(int(x) for x in c) for c in excluded_cells}
    if not removed.issubset(full_cells):
        raise ValueError("excluded_cells contains invalid cell indices")
    all_cells = [c for c in product(*(range(len(ax.bins)) for ax in axes)) if c not in removed]
    if sum(counts.values()) != len(all_cells):
        raise ValueError(f"Sum of counts ({sum(counts.values())}) != available cells ({len(all_cells)})")
    reserved = {tuple(int(x) for x in c) for c in reserved_train}
    if not reserved.issubset(set(all_cells)):
        raise ValueError("reserved_train contains invalid or excluded cell indices")
    forced_train = reserved | {c for c in all_cells if feasible_volume_fraction(axes, c, excluded_points, d_min) < 0.5}
    if len(forced_train) > counts.get("train", 0):
        raise ValueError(f"Forced train cells ({len(forced_train)}) exceed train quota ({counts.get('train', 0)})")

    rng = np.random.default_rng(seed)
    order = {c: float(rng.random()) for c in all_cells}
    assign: dict[tuple[int, ...], str] = {c: "train" for c in forced_train}
    pool = [c for c in all_cells if c not in assign]
    bc = {s: [[0] * len(ax.bins) for ax in axes] for s in counts}
    ideals = {s: [counts[s] / len(ax.bins) for ax in axes] for s in counts}
    req_bins = {str(s): {(int(k), int(b)): int(v) for (k, b), v in m.items()} for s, m in (min_bin_counts or {}).items() if str(s) in counts}

    def bump(s: str, c: tuple[int, ...], d: int = 1) -> None:
        for k, b in enumerate(c):
            bc[s][k][b] += d

    for c in forced_train:
        bump("train", c)

    def pick(s: str, cands: list[tuple[int, ...]], n: int) -> None:
        for _ in range(n):
            best = min(cands, key=lambda c: (sum(2.0 * (bc[s][k][b] - ideals[s][k]) + 1.0 for k, b in enumerate(c)), order[c]))
            assign[best] = s
            pool.remove(best)
            cands.remove(best)
            bump(s, best)

    # Reserve any explicit per-set minimum axis-bin counts before general fill
    taken = {s: (len(forced_train) if s == "train" else 0) for s in counts}
    held = "heldout" if "heldout" in counts else ("held_out" if "held_out" in counts else None)
    for s in [x for x in (held, *[k for k in counts if k not in ("train", held)], "train") if x and x in req_bins]:
        for (ax_k, bin_b), min_n in sorted(req_bins[s].items()):
            need = max(0, min_n - bc[s][ax_k][bin_b])
            if need > 0:
                cands = [c for c in pool if c[ax_k] == bin_b]
                if len(cands) < need or taken[s] + need > counts[s]:
                    raise ValueError(f"Cannot satisfy min_bin_counts for {s!r} axis {ax_k} bin {bin_b}: need {need}, avail {len(cands)}")
                pick(s, cands, need)
                taken[s] += need

    if held and counts[held] > taken[held]:
        nh = counts[held]
        cur_edg = sum(1 for c, sv in assign.items() if sv == held and _is_edge(axes, c))
        cur_int = taken[held] - cur_edg
        a_int = [c for c in pool if not _is_edge(axes, c)]
        a_edg = [c for c in pool if _is_edge(axes, c)]
        n_edg = int(round(nh * edge_fraction))
        if 0.0 < edge_fraction < 1.0 and nh >= 2 and (a_edg or cur_edg) and (a_int or cur_int):
            n_edg = max(1, min(nh - 1, n_edg))
        n_edg = max(cur_edg, nh - cur_int - len(a_int), min(n_edg, cur_edg + len(a_edg)))
        add_edg, add_int = n_edg - cur_edg, (nh - n_edg) - cur_int
        if not (0 <= add_edg <= len(a_edg) and 0 <= add_int <= len(a_int)):
            raise ValueError(f"Cannot satisfy heldout split of {nh} cells")
        pick(held, a_int, add_int)
        pick(held, a_edg, add_edg)
        taken[held] = nh
    for s, q in counts.items():
        if s not in ("train", held) and q > taken[s]:
            pick(s, list(pool), q - taken[s])
            taken[s] = q
    for c in list(pool):
        assign[c] = "train"
        bump("train", c)

    movable = sorted(c for c in all_cells if c not in forced_train)

    def _mins_ok() -> bool:
        return all(bc[s][k][b] >= v for s, m in req_bins.items() for (k, b), v in m.items())

    def imb() -> float:
        return sum((bc[s][k][b] - ideals[s][k]) ** 2 for s in counts for k, ax in enumerate(axes) for b in range(len(ax.bins)))

    cur = imb()
    for _ in range(50):
        moved = False
        for i, c1 in enumerate(movable):
            for c2 in movable[i + 1 :]:
                s1, s2 = assign[c1], assign[c2]
                if s1 == s2 or (held in (s1, s2) and _is_edge(axes, c1) != _is_edge(axes, c2)):
                    continue
                for s_arg, c_arg, d_arg in ((s1, c1, -1), (s1, c2, 1), (s2, c2, -1), (s2, c1, 1)):
                    bump(s_arg, c_arg, d_arg)
                nxt = imb()
                if _mins_ok() and nxt < cur - 1e-12:
                    assign[c1], assign[c2], cur, moved = s2, s1, nxt, True
                else:
                    for s_arg, c_arg, d_arg in ((s1, c1, 1), (s1, c2, -1), (s2, c2, 1), (s2, c1, -1)):
                        bump(s_arg, c_arg, d_arg)
        if not moved:
            break
    if not _mins_ok():
        raise ValueError("min_bin_counts could not be satisfied")
    return assign


def _balanced_cycle(items: list[Any], n: int, rng: np.random.Generator) -> list[Any]:
    out: list[Any] = []
    while len(out) < n:
        batch = list(items)
        rng.shuffle(batch)
        out.extend(batch)
    return out[:n]


def stratified_group_plan(family: ScenarioFamily, cells: Sequence[tuple[int, ...]], set_name: str, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    keys = list(family.group_discrete_factors.keys())
    valid = [dict(zip(keys, v)) for v in product(*(family.group_discrete_factors[k] for k in keys)) if family.valid_group_discrete(dict(zip(keys, v)))] if keys else [{}]
    if not valid:
        raise ValueError(f"Family {family.name!r} has no valid group_discrete combinations")
    combos = _balanced_cycle(valid, len(cells), rng)
    strata_maps: list[dict[str, int]] = [{} for _ in cells]
    for p in family.conditional_params:
        active = [i for i, combo in enumerate(combos) if p.predicate(combo)]
        for idx, s_idx in zip(active, _balanced_cycle(list(range(p.n_strata)), len(active), rng)):
            strata_maps[idx][p.name] = int(s_idx)
    return [{"cell": tuple(int(x) for x in c), "group_id": f"{set_name}_g{i:03d}", "group_discrete": dict(combos[i]),
             "strata_map": dict(strata_maps[i]), "seed": int(rng.integers(0, 2**31 - 1))} for i, c in enumerate(cells)]


def group_candidate_stream(
    family: ScenarioFamily, cell: tuple[int, ...], strata_map: dict[str, int], group_discrete: dict[str, str],
    seed: int, set_name: str, group_id: str, protocol: dict, d_min: float, max_attempts: int = 200,
) -> Iterator[list[dict]]:
    if not family.valid_group_discrete(group_discrete):
        raise ValueError(f"Invalid group_discrete for {family.name!r}: {group_discrete}")
    bounds = cell_interior_bounds(family.separation_axes, cell, d_min)
    rng, cell_t = np.random.default_rng(seed), tuple(int(x) for x in cell)
    excl = np.asarray([pt for _, pt in family.excluded_points], dtype=float) if (set_name != "train" and family.excluded_points) else None
    for _ in range(max_attempts):
        u_norm = tuple(lo if lo == hi else float(rng.uniform(lo, hi)) for lo, hi in bounds)
        if excl is not None and float(np.min(np.linalg.norm(excl - np.asarray(u_norm, dtype=float), axis=1))) < d_min:
            continue
        cond_vals: dict[str, float] = {}
        for p in family.conditional_params:
            if p.predicate(group_discrete):
                if p.name not in strata_map or not 0 <= int(strata_map[p.name]) < p.n_strata:
                    raise ValueError(f"Missing or invalid stratum for {p.name!r}")
                s = int(strata_map[p.name])
                cond_vals[p.name] = _scale(p.transform, p.bounds, float(rng.uniform(s / p.n_strata, (s + 1) / p.n_strata)))
        yield family.build_group_cases(cell_t, u_norm, cond_vals, dict(group_discrete), rng, set_name, group_id, protocol)


def compute_coverage(cases: list[dict], family: ScenarioFamily) -> dict:
    discrete: dict[str, dict[str, int]] = {}
    axis_bins = {ax.name: [0] * len(ax.bins) for ax in family.separation_axes}
    cond_strata = {p.name: [0] * p.n_strata for p in family.conditional_params}
    for case in cases:
        prob = case.get("problem", {})
        disc, ratios = prob.get("discrete", {}), prob.get("ratios", {})
        for k, v in disc.items():
            bkt = discrete.setdefault(str(k), {})
            bkt[str(v)] = bkt.get(str(v), 0) + 1
        cell = prob.get("cell") if prob.get("cell") is not None else find_cell_for_point(family.separation_axes, family.canonicalize(case))
        if cell is not None:
            for ax, b in zip(family.separation_axes, cell):
                axis_bins[ax.name][int(b)] += 1
        for p in family.conditional_params:
            if p.predicate(disc) and ratios.get(p.name) is not None:
                cond_strata[p.name][min(p.n_strata - 1, max(0, int(_scale(p.transform, p.bounds, float(ratios[p.name]), inverse=True) * p.n_strata)))] += 1
    return {"n_cases": len(cases), "n_groups": len({c["group"] for c in cases}), "discrete": discrete, "axis_bins": axis_bins, "conditional_strata": cond_strata}


def build_manifest(
    protocol_version: str, seed: int, family: ScenarioFamily, code_versions: dict[str, str],
    remake_commands: dict[str, str], cases: list[dict], replacements: list[dict], d_min: float,
) -> dict:
    entries, min_excl = [], math.inf
    excl = np.asarray([pt for _, pt in family.excluded_points], dtype=float) if family.excluded_points else None
    for case in cases:
        prob, u_norm = case["problem"], tuple(float(v) for v in family.canonicalize(case))
        cell = prob.get("cell") if prob.get("cell") is not None else find_cell_for_point(family.separation_axes, u_norm)
        if excl is not None:
            min_excl = min(min_excl, float(np.min(np.linalg.norm(excl - np.asarray(u_norm), axis=1))))
        entries.append({"name": case["name"], "set": case["set"], "group": case["group"],
                        "cell": [int(x) for x in cell] if cell is not None else None, "u_norm": list(u_norm),
                        "ratios": dict(prob.get("ratios", {})), "discrete": dict(prob.get("discrete", {})),
                        "record_path": f"{case['set']}/{case['name']}.json", "reference_sha256": case.get("checksums", {}).get("reference")})
    return {"protocol_version": str(protocol_version), "seed": int(seed), "family": family.name, "d_min": float(d_min),
            "code_versions": dict(code_versions), "remake_commands": dict(remake_commands), "cases": entries,
            "replacements": list(replacements), "coverage_table": compute_coverage(cases, family),
            "min_exclusion_distance": None if math.isinf(min_excl) else float(min_excl)}


def compare_manifests(manifests: dict[str, dict], d_min: float) -> dict:
    names, shared_cells, shared_groups, pair_distances, min_dist = list(manifests.keys()), set(), set(), {}, math.inf
    for i, n1 in enumerate(names):
        c1 = manifests[n1].get("cases", [])
        cells1 = {tuple(int(x) for x in x_["cell"]) for x_ in c1 if x_.get("cell") is not None}
        groups1 = {str(x_["group"]) for x_ in c1}
        pts1 = np.asarray([x_["u_norm"] for x_ in c1], dtype=float) if c1 else None
        for n2 in names[i + 1 :]:
            c2 = manifests[n2].get("cases", [])
            shared_cells |= cells1 & {tuple(int(x) for x in x_["cell"]) for x_ in c2 if x_.get("cell") is not None}
            shared_groups |= groups1 & {str(x_["group"]) for x_ in c2}
            pts2 = np.asarray([x_["u_norm"] for x_ in c2], dtype=float) if c2 else None
            if pts1 is not None and pts2 is not None and len(pts1) and len(pts2):
                d = float(np.min(np.linalg.norm(pts1[:, None, :] - pts2[None, :, :], axis=-1)))
                pair_distances[f"{n1}:{n2}"] = d
                min_dist = min(min_dist, d)
    return {"passed": bool((not shared_cells) and (not shared_groups) and (min_dist >= d_min - 1e-12)),
            "min_distance": float(min_dist), "d_min": float(d_min),
            "shared_cells": sorted(shared_cells), "shared_groups": sorted(shared_groups), "pair_distances": pair_distances}
