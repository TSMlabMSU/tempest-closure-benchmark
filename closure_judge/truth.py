"""Family-agnostic truth runner, guarded execution, set drawing, and pilot freeze."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy, hashlib, itertools, json, math, os, re, shutil, sys, tempfile, threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

import numpy as np

from closure_judge.scenarios import (
    ScenarioFamily, build_manifest, compute_coverage, find_cell_for_point,
    group_candidate_stream, point_in_cell_interior, stratified_group_plan,
)

EXACT_CASE_KEYS = frozenset({"name", "set", "group", "grid", "score_times", "scored", "checksums", "problem"})
VALID_SETS = frozenset({"train", "check", "heldout", "practice", "public", "fixture"})
_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_LOG_SEQ, _LOG_LOCK = itertools.count(1), threading.Lock()


@dataclass
class QualityReport:
    passed: bool
    failed_gates: list[str]
    metrics: dict[str, float]
    non_finite: bool = False


@dataclass
class TruthResult:
    case: dict
    ref_path: str | None
    quality: QualityReport
    refinement_level: int
    status: str  # "ok" | "truth_failed" | "refused"
    log_path: str


@dataclass
class SolverCheckReport:
    passed: bool
    checks: dict[str, dict]
    detail: str


@dataclass
class FreezeResult:
    passed: bool
    frozen: dict
    blocked_reasons: list[str]


@runtime_checkable
class TruthAdapter(Protocol):
    family: str
    def code_version(self) -> dict[str, str]: ...
    def run(self, case: dict, family: ScenarioFamily, *, save_flux_history: bool = False) -> tuple[dict[str, np.ndarray], QualityReport, dict | None]: ...
    def refine(self, case: dict, report: QualityReport, level: int) -> dict: ...


def validate_case_record(case: dict) -> None:
    if not isinstance(case, dict) or set(case.keys()) != EXACT_CASE_KEYS:
        got = set(case.keys()) if isinstance(case, dict) else set()
        raise ValueError(f"Case keys must equal {sorted(EXACT_CASE_KEYS)}; missing={sorted(EXACT_CASE_KEYS - got)}, extra={sorted(got - EXACT_CASE_KEYS)}")
    if not isinstance(case["name"], str) or not _NAME_RE.match(case["name"]) or case["set"] not in VALID_SETS or not isinstance(case["group"], str) or not case["group"]:
        raise ValueError(f"Invalid case header: name={case['name']!r}, set={case['set']!r}, group={case['group']!r}")
    shape = case["grid"].get("shape") if isinstance(case["grid"], dict) else None
    if not isinstance(shape, (list, tuple)) or not shape or any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in shape):
        raise ValueError(f"Invalid grid.shape: {shape!r}")
    times = case["score_times"]
    if not isinstance(times, (list, tuple)) or not times or any(not math.isfinite(float(t)) for t in times) or any(float(b) <= float(a) for a, b in zip(times, times[1:])):
        raise ValueError("score_times must be finite and strictly increasing")
    sc = case["scored"]
    scale = sc.get("scale") if isinstance(sc, dict) else None
    if not isinstance(sc, dict) or not isinstance(sc.get("quantity"), str) or not sc["quantity"] or not isinstance(scale, dict) or "guard_fraction" not in scale or "excursion" not in scale:
        raise ValueError("Invalid scored block")
    if scale["excursion"] is not None and (not math.isfinite(float(scale["excursion"])) or float(scale["excursion"]) <= 0.0):
        raise ValueError(f"scored.scale.excursion must be positive, got {scale['excursion']!r}")
    if not math.isfinite(float(sc.get("floor", -1.0))) or float(sc["floor"]) <= 0.0 or not isinstance(sc.get("cost_reference"), str) or not sc["cost_reference"]:
        raise ValueError("scored.floor must be positive and scored.cost_reference non-empty")
    cs = case["checksums"]
    if not isinstance(cs, dict) or "reference" not in cs or (cs["reference"] is not None and not isinstance(cs["reference"], str)) or not isinstance(cs.get("code"), dict):
        raise ValueError("Invalid checksums block")
    if not isinstance(case["problem"], dict) or not isinstance(case["problem"].get("family"), str) or not case["problem"]["family"]:
        raise ValueError("problem.family must be a non-empty string")


def write_ref_npz(path: Path, arrays: dict[str, np.ndarray]) -> str:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.{next(_LOG_SEQ)}.tmp")
    try:
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return hashlib.sha256(out.read_bytes()).hexdigest()


def _parse_cell(key: Any) -> tuple[int, ...]:
    if isinstance(key, (tuple, list)):
        return tuple(int(x) for x in key)
    if isinstance(key, str):
        return tuple(int(p.strip()) for p in key.strip().strip("()[]").split(",") if p.strip())
    raise ValueError(f"Unsupported cell key: {key!r}")


def _train_cells(protocol: dict) -> set[tuple[int, ...]]:
    mapping = protocol.get("cell_assignments") or protocol.get("cells")
    if isinstance(mapping, dict):
        return {_parse_cell(k) for k, v in mapping.items() if v == "train"}
    return {_parse_cell(c) for c in protocol.get("train_cells", ())}


def _write_truth_log(log_dir: Path, case_name: str, payload: dict) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", case_name)
    ts, text = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"), json.dumps(payload, indent=2) + "\n"
    with _LOG_LOCK:
        path = log_dir / f"{ts}_{os.getpid()}_{safe}.json"
        if path.exists():
            path = log_dir / f"{ts}_{os.getpid()}_{next(_LOG_SEQ)}_{safe}.json"
        with open(path, "x", encoding="utf-8") as fh:
            fh.write(text)
    shared = os.environ.get("CLOSURE_JUDGE_STORE", "").strip()
    if shared:
        sdir = Path(shared) / "truth_runs"
        sdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, sdir / path.name)
    return path


def _excursion(ref_arrays: dict[str, np.ndarray], quantity: str) -> float:
    raw = ref_arrays.get(quantity)
    if raw is None:
        return math.nan
    arr = np.asarray(raw, dtype=float)
    if arr.ndim < 2 or arr.shape[0] == 0 or not np.all(np.isfinite(arr)):
        return math.nan
    flat = arr.reshape(arr.shape[0], -1)
    return float(np.max(np.max(flat, axis=1) - np.min(flat, axis=1)))


def run_truth_case(
    case: dict, family: ScenarioFamily, adapter: TruthAdapter, protocol: dict, ref_dir: Path,
    *, allow_non_train: bool = False, max_refinements: int = 2, log_dir: Path | None = None,
    save_flux_history: bool = False, record_dir: Path | None = None,
) -> TruthResult:
    work = copy.deepcopy(case)
    validate_case_record(work)
    u_norm = tuple(float(v) for v in family.canonicalize(work))
    cell, d_min = find_cell_for_point(family.separation_axes, u_norm), float(protocol["d_min"])
    eff_log = Path(log_dir) if log_dir is not None else Path("logs/truth_runs")

    def finish(cur: dict, rpath: Path | None, rsha: str | None, q: QualityReport, lvl: int, st: str) -> TruthResult:
        lp = _write_truth_log(eff_log, cur["name"], {
            "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "pid": os.getpid(),
            "argv": list(sys.argv), "commit": os.environ.get("CLOSURE_JUDGE_COMMIT", ""), "case": cur["name"],
            "set": cur["set"], "group": cur["group"], "family": family.name, "cell": list(cell) if cell is not None else None,
            "u_norm": list(u_norm), "refinement_level": lvl, "status": st, "allow_non_train": bool(allow_non_train),
            "ref_path": str(rpath) if rpath else None, "reference_sha256": rsha,
            "quality": {"passed": bool(q.passed), "failed_gates": list(q.failed_gates),
                        "metrics": {str(k): float(v) for k, v in q.metrics.items()}, "non_finite": bool(q.non_finite)},
        })
        return TruthResult(cur, str(rpath) if rpath else None, q, lvl, st, str(lp))

    if not allow_non_train:
        reasons: list[str] = []
        if work["set"] != "train":
            reasons.append(f"non_train_set:{work['set']}")
        if cell is None or cell not in _train_cells(protocol):
            reasons.append(f"non_train_cell:{cell}")
        elif not point_in_cell_interior(family.separation_axes, cell, u_norm, d_min):
            reasons.append(f"margin_encroachment:{cell}")
        prob = work["problem"]
        disc = {**prob.get("group_discrete", {}), **prob.get("discrete", {})}
        if not family.valid_group_discrete(disc):
            reasons.append("invalid_group_discrete")
        for p in family.conditional_params:
            if p.predicate(disc):
                val = prob.get("ratios", {}).get(p.name, prob.get(p.name))
                if val is None or not math.isfinite(float(val)):
                    reasons.append(f"missing_conditional:{p.name}")
                elif not (p.bounds[0] - 1e-12 <= float(val) <= p.bounds[1] + 1e-12):
                    reasons.append(f"conditional_out_of_bounds:{p.name}")
        if reasons:
            return finish(work, None, None, QualityReport(False, reasons, {}), 0, "refused")

    cur, ref_arrays, flux_hist, level, quality = work, {}, None, 0, QualityReport(False, ["not_run"], {})
    for level in range(max_refinements + 1):
        ref_arrays, quality, flux_hist = adapter.run(cur, family, save_flux_history=save_flux_history)
        if quality.passed and not quality.non_finite:
            break
        if level < max_refinements:
            cur = copy.deepcopy(adapter.refine(cur, quality, level + 1))
    if not (quality.passed and not quality.non_finite):
        return finish(cur, None, None, quality, level, "truth_failed")

    exc = _excursion(ref_arrays, cur["scored"]["quantity"])
    if not (math.isfinite(exc) and exc > 0.0):
        return finish(cur, None, None, QualityReport(False, list(quality.failed_gates) + ["invalid_excursion"], dict(quality.metrics), not math.isfinite(exc)), level, "truth_failed")
    cur["scored"]["scale"]["excursion"] = exc
    ref_path = Path(ref_dir) / f"{cur['name']}.ref.npz"
    ref_sha = write_ref_npz(ref_path, ref_arrays)
    if save_flux_history and isinstance(flux_hist, dict) and flux_hist:
        write_ref_npz(Path(ref_dir) / f"{cur['name']}.flux.npz", flux_hist)
    cur["checksums"]["reference"], cur["checksums"]["code"] = ref_sha, dict(adapter.code_version())
    validate_case_record(cur)
    if record_dir is not None:
        Path(record_dir).mkdir(parents=True, exist_ok=True)
        (Path(record_dir) / f"{cur['name']}.json").write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
    return finish(cur, ref_path, ref_sha, quality, level, "ok")


def draw_set(
    family: ScenarioFamily, adapter: TruthAdapter, set_name: str, seed: int,
    cells: Sequence[tuple[int, ...]], protocol: dict, record_dir: Path, ref_dir: Path,
    *, allow_non_train: bool = False, log_dir: Path | None = None, max_workers: int = 1,
) -> dict:
    plan = stratified_group_plan(family, cells, set_name, seed)
    d_min, max_ref, max_att = float(protocol["d_min"]), int(protocol.get("max_refinements", 2)), int(protocol.get("max_candidate_attempts", 200))
    rec_dir = Path(record_dir)
    rec_dir.mkdir(parents=True, exist_ok=True)

    def run_group(entry: dict) -> tuple[list[dict], list[dict]]:
        reps: list[dict] = []
        stream = group_candidate_stream(family, entry["cell"], entry["strata_map"], entry["group_discrete"], entry["seed"], set_name, entry["group_id"], protocol, d_min, max_attempts=max_att)
        for attempt, cand_cases in enumerate(stream):
            results, failed = [], None
            for cand in cand_cases:
                res = run_truth_case(cand, family, adapter, protocol, ref_dir, allow_non_train=allow_non_train, max_refinements=max_ref, log_dir=log_dir, record_dir=None)
                if res.status == "refused":
                    for prev in results:
                        if prev.ref_path:
                            Path(prev.ref_path).unlink(missing_ok=True)
                    raise PermissionError(f"Truth run refused for {res.case['name']}: {res.quality.failed_gates}")
                if res.status != "ok":
                    failed = res
                    break
                results.append(res)
            if failed is None:
                finals = [r.case for r in results]
                for c in finals:
                    (rec_dir / f"{c['name']}.json").write_text(json.dumps(c, indent=2) + "\n", encoding="utf-8")
                return finals, reps
            for prev in results:
                if prev.ref_path:
                    Path(prev.ref_path).unlink(missing_ok=True)
            reps.append({"group": entry["group_id"], "cell": list(entry["cell"]), "attempt": attempt, "failed_case": failed.case["name"],
                         "status": failed.status, "failed_gates": list(failed.quality.failed_gates),
                         "group_discrete": dict(entry["group_discrete"]), "strata_map": dict(entry["strata_map"])})
        raise RuntimeError(f"Exhausted candidates for group {entry['group_id']} in {entry['cell']}")

    if max_workers > 1 and len(plan) > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            outputs = list(pool.map(run_group, plan))
    else:
        outputs = [run_group(e) for e in plan]

    all_cases, all_reps = [c for gc, _ in outputs for c in gc], [r for _, gr in outputs for r in gr]
    if set_name != "train" and family.excluded_points:
        excl = np.asarray([pt for _, pt in family.excluded_points], dtype=float)
        for c in all_cases:
            if float(np.min(np.linalg.norm(excl - np.asarray(family.canonicalize(c), dtype=float), axis=1))) < d_min - 1e-12:
                raise AssertionError(f"Case {c['name']} violates exclusion distance d_min={d_min}")
    cov = compute_coverage(all_cases, family)
    if cov["n_groups"] != len(cells):
        raise AssertionError(f"Expected {len(cells)} groups, got {cov['n_groups']}")
    for p in family.conditional_params:
        for s_idx in range(p.n_strata):
            p_cnt = sum(1 for e in plan if e["strata_map"].get(p.name) == s_idx)
            if p_cnt > 0 and cov["conditional_strata"][p.name][s_idx] < p_cnt:
                raise AssertionError(f"Param {p.name!r} stratum {s_idx}: planned {p_cnt}, got {cov['conditional_strata'][p.name][s_idx]}")
    return build_manifest(str(protocol.get("protocol_version") or protocol.get("version") or "draft"), seed, family, dict(adapter.code_version()), dict(protocol.get("remake_commands", {})), all_cases, all_reps, d_min)


def _solver_runs(item, kind, family, adapter, fluid_runner):
    """The runs of one known-answer spec: the kinetic run and the fluid run it asks for (the gate's slow part)."""
    got = {}
    if item.get("run_truth", "case" in item and kind not in ("fluid", "analytic")):
        got["ref_arrays"], got["quality"], _ = adapter.run(item["case"], family, save_flux_history=False)
    if fluid_runner is not None and item.get("run_fluid", kind in ("fluid", "truth_and_fluid")):
        got["fluid_output"] = fluid_runner(item["case"], item["fluid_entry"]) if "fluid_entry" in item else fluid_runner(item["case"])
    return got


def verify_solvers(
    family: ScenarioFamily,
    adapter: TruthAdapter,
    fluid_runner: Callable[..., Any] | None,
    protocol: dict,
    out_dir: Path,
    *,
    report_path: Path | None = None,
    cores: Sequence[int] = (),
) -> SolverCheckReport:
    """With cores, the runs of every spec at the same time, each in its own process on one of the cores
    (closure_judge.pool); the arrays are saved and the checks evaluated in spec order either way."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shared_root = os.environ.get("CLOSURE_JUDGE_STORE", "").strip()
    excl_cells = {tuple(int(x) for x in c) for c in (protocol.get("excluded_cells") or ())}
    cell_assign = protocol.get("cell_assignments") if isinstance(protocol.get("cell_assignments"), dict) else None
    specs = [(dict(spec), str(spec.get("kind", "truth"))) for spec in family.solver_check_specs(protocol)]
    if cores:
        from . import pool
        runs = pool.run(specs, cores, lambda t, mark: _solver_runs(t[0], t[1], family, adapter, fluid_runner))
        bad = [f"{item.get('name', i)}: " + (f"worker process died ({r[1]})" if r[0] == "died" else r[1])
               for i, ((item, _), r) in enumerate(zip(specs, runs)) if r[0] != "ok"]
        if bad:
            raise RuntimeError("solver checks did not run: " + "; ".join(bad))
        runs = [r[1] for r in runs]
    results: list[dict] = []
    for idx, (item, kind) in enumerate(specs):
        got = runs[idx] if cores else _solver_runs(item, kind, family, adapter, fluid_runner)
        item.update(got)
        if "ref_arrays" in got:
            if item.get("save_ref", False):
                ref_name = f"{item.get('name', f'check_{idx}')}.ref.npz"
                raw_cell = ((item.get("case") or {}).get("problem") or {}).get("cell")
                cell_t = tuple(int(x) for x in raw_cell) if raw_cell is not None else None
                is_excluded_or_nontrain = False
                if cell_t is not None:
                    if cell_t in excl_cells:
                        is_excluded_or_nontrain = True
                    elif cell_assign is not None and cell_assign.get(",".join(str(x) for x in cell_t)) != "train":
                        is_excluded_or_nontrain = True
                case_set = str((item.get("case") or {}).get("set", "train"))
                if is_excluded_or_nontrain:
                    # Never write excluded/non-train known-answer .ref.npz into out_dir (Mac-returned tree);
                    # write directly to CLOSURE_JUDGE_STORE/refs/<set>/ when available.
                    if shared_root:
                        s_dst = Path(shared_root) / "refs" / case_set / ref_name
                        item["ref_sha256"] = write_ref_npz(s_dst, item["ref_arrays"])
                        item["ref_path"] = str(s_dst)
                    else:
                        with tempfile.TemporaryDirectory() as td:
                            item["ref_sha256"] = write_ref_npz(Path(td) / ref_name, item["ref_arrays"])
                        item["ref_path"] = None
                else:
                    local_dst = out / ref_name
                    item["ref_sha256"] = write_ref_npz(local_dst, item["ref_arrays"])
                    item["ref_path"] = str(local_dst)
                    if shared_root:
                        s_dst = Path(shared_root) / "refs" / case_set / ref_name
                        write_ref_npz(s_dst, item["ref_arrays"])
        results.append(item)
    ev = family.evaluate_solver_checks(results, protocol)
    report = ev if isinstance(ev, SolverCheckReport) else SolverCheckReport(bool(ev["passed"]), dict(ev.get("checks", {})), str(ev.get("detail", "")))
    rpt_dst = Path(report_path) if report_path is not None else (out / "solver_checks.json")
    rpt_dst.parent.mkdir(parents=True, exist_ok=True)
    rpt_dst.write_text(json.dumps({"passed": report.passed, "checks": report.checks, "detail": report.detail}, indent=2) + "\n", encoding="utf-8")
    return report


def _as_vals(obj: Any) -> list[tuple[str, float]]:
    if obj is None:
        return []
    if isinstance(obj, dict):
        return [(str(k), float(v)) for k, v in obj.items()]
    return [(str(i), float(v)) for i, v in enumerate(obj)] if isinstance(obj, (list, tuple)) else [("0", float(obj))]


def freeze_pilot_numbers(stats: dict, rules: dict) -> FreezeResult:
    blocked, frozen = [], {}
    f_base, f_max = float(rules.get("floor_base", 0.005)), float(rules.get("floor_max", 0.01))
    f_head, f_step = float(rules.get("floor_headroom", 1.25)), float(rules.get("floor_round_step", 0.001))
    replays = _as_vals(stats.get("replay_errors"))
    if not replays or any(not math.isfinite(v) for _, v in replays):
        blocked.append("invalid_or_missing_replay_errors")
        floor = f_base
    else:
        mx = max(v for _, v in replays)
        if rules.get("fixed_floor", False):
            floor = f_base
            if mx > f_max:
                blocked.append(f"replay_error_exceeds_max:{mx:.6g}>{f_max}")
        elif mx <= f_base:
            floor = f_base
        elif mx <= f_max:
            floor = round(math.ceil((f_head * mx) / f_step - 1e-12) * f_step, 10)
        else:
            blocked.append(f"replay_error_exceeds_max:{mx:.6g}>{f_max}")
            floor = f_max
    frozen["floor"] = floor
    if stats.get("cadence_diff") is not None:
        cad, c_lim = float(stats["cadence_diff"]), float(rules.get("cadence_floor_fraction", 0.1)) * floor
        if not math.isfinite(cad) or cad >= c_lim:
            blocked.append(f"cadence_diff_too_large:{cad:.6g}>={c_lim:.6g}")
    for label in ("conv_diffs", "box_diffs"):
        vals = _as_vals(stats.get(label))
        if vals:
            blocked.extend(f"{label}[{k}]_not_below_floor:{v:.6g}>={floor:.6g}" for k, v in vals if not math.isfinite(v) or v >= floor)
            frozen[f"max_{label}"] = max(v for _, v in vals)
    if int(stats.get("non_finite_count", 0)) > 0:
        blocked.append(f"non_finite_runs:{stats['non_finite_count']}")

    g_head = float(rules.get("gate_headroom", 1.25))
    gspecs: dict[str, dict[str, Any]] = dict(rules["gates"]) if isinstance(rules.get("gates"), dict) else {
        **{k: {"op": "<=", "start": float(rules["starting_limits"][k]), "ceiling": float(v)} for k, v in rules.get("upper_ceilings", {}).items()},
        **{k: {"op": ">=", "floor": float(v)} for k, v in rules.get("hard_floors", {}).items()},
    }
    fgates = {}
    for name, spec in gspecs.items():
        vals = [v for _, v in _as_vals(stats.get("gate_metrics", {}).get(name))]
        if not vals or any(not math.isfinite(v) for v in vals):
            blocked.append(f"gate_{name}_missing_or_non_finite")
        elif spec["op"] == "<=":
            mx, st, cl = max(vals), float(spec["start"]), float(spec["ceiling"])
            if mx <= st:
                fgates[name] = st
            elif mx <= cl:
                fgates[name] = min(cl, g_head * mx)
            else:
                blocked.append(f"gate_{name}_exceeds_ceiling:{mx:.6g}>{cl:.6g}")
        elif spec["op"] == ">=":
            mn, hf = min(vals), float(spec.get("floor", spec.get("start")))
            if mn >= hf:
                fgates[name] = hf
            else:
                blocked.append(f"gate_{name}_below_hard_floor:{mn:.6g}<{hf:.6g}")
        else:
            raise ValueError(f"Unsupported gate operator {spec['op']!r}")
    frozen["gates"] = fgates

    d_min, thresh = float(rules["d_min"]), float(rules.get("pair_threshold_multiplier", 2.0)) * floor
    pairs = _as_vals(stats.get("pair_diffs"))
    if len(pairs) < int(rules.get("min_pairs", 1)):
        blocked.append(f"insufficient_pair_diffs:{len(pairs)}<{int(rules.get('min_pairs', 1))}")
    else:
        bad = [f"pair_diff[{k}]_not_above_threshold:{v:.6g}<={thresh:.6g}" for k, v in pairs if not math.isfinite(v) or not (v > thresh)]
        blocked.extend(bad)
        if not bad:
            frozen["d_min"] = d_min

    evo = stats.get("evolution_stats")
    if evo is not None:
        min_ev, min_sp = float(rules.get("min_evolution", 0.15)), float(rules.get("min_spread_ratio", 0.10))
        for idx, rec in enumerate(evo if isinstance(evo, list) else [evo]):
            cid, ev, sp = rec.get("case", str(idx)), float(rec.get("evolution", rec.get("min_evolution", math.inf))), float(rec.get("spread_ratio", rec.get("min_spread_ratio", math.inf)))
            if not math.isfinite(ev) or ev < min_ev:
                blocked.append(f"evolution_too_small[{cid}]:{ev:.6g}<{min_ev:.6g}")
            if not math.isfinite(sp) or sp < min_sp:
                blocked.append(f"spread_ratio_too_small[{cid}]:{sp:.6g}<{min_sp:.6g}")
    return FreezeResult(passed=(len(blocked) == 0), frozen=frozen, blocked_reasons=blocked)
