"""Purely kinetic VLB TruthAdapter for the hot-spot family (zero moments3 imports)."""
from __future__ import annotations

import copy, hashlib, importlib.util, math
from pathlib import Path
from typing import Any
import numpy as np

from closure_judge.specs.hotspot_spec import smooth64
from closure_judge.truth import QualityReport

REPO_ROOT = Path(__file__).resolve().parents[2]
VLB_PATH = REPO_ROOT / "organizers" / "code" / "vlb.py"
SPEC_PATH = REPO_ROOT / "closure_judge" / "specs" / "hotspot_spec.py"
ADAPTER_PATH = Path(__file__).resolve()
DEFAULT_VLB_GATES = {"particle_drift": 1e-8, "energy_balance": 1e-3, "tail_ratio": 1e-6, "cold_vth_cells": 5.0}
_VLB_CLASS = None


def _load_vlb_class():
    global _VLB_CLASS
    if _VLB_CLASS is None:
        spec = importlib.util.spec_from_file_location("_org_vlb", VLB_PATH)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        _VLB_CLASS = mod.VLB
    return _VLB_CLASS


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class HotspotVLBAdapter:
    """Kinetic ground-truth adapter calling unchanged harness vlb.py."""

    family = "hotspot"

    def code_version(self) -> dict[str, str]:
        return {"vlb.py": _sha256_file(VLB_PATH), "hotspot_spec.py": _sha256_file(SPEC_PATH), "hotspot_vlb.py": _sha256_file(ADAPTER_PATH)}

    def run(
        self, case: dict, family: Any, *, save_flux_history: bool = False, dt_save: float | None = None
    ) -> tuple[dict[str, np.ndarray], QualityReport, dict[str, np.ndarray] | None]:
        VLB = _load_vlb_class()
        prob, kg = case["problem"], case["problem"]["kinetic_grid"]
        L, Nx, Nv, vmax, dt = float(prob["L"]), int(kg["Nx"]), int(kg["Nv"]), float(kg["vmax"]), float(kg["dt"])
        score_times = [float(t) for t in case["score_times"]]
        t_end, tol_t = score_times[-1], 1e-9 * max(score_times[-1], 1.0)

        init = family.initial_fields(case)
        heat_arr = init["heating"]
        sim = VLB(L, Nx, Nv, vmax, float(prob["nu0"]), nu_model=str(prob["nu_model"]), field=str(prob["field"]), heating=(None if heat_arr is None else (lambda _x, _t, _h=heat_arr: _h)))
        sim.set_maxwellian(init["n0"], init["u0"], init["T0"])

        m0 = sim.moments(); E0 = sim.efield(m0["n"])
        E_tot0, N0, n_prev, dE_heat = float(sum(sim.energy())), float(m0["n"].sum() * sim.dx), m0["n"].copy(), 0.0
        snaps = {"t": [0.0], "T": [m0["T"].copy()], "n": [m0["n"].copy()], "u": [m0["u"].copy()], "q": [m0["q"].copy()], "E": [E0.copy()]}
        flux_t, flux_q = [0.0], [m0["q"].copy()]
        eff_ds = (min(0.1, t_end / 200.0) if dt_save is None else float(dt_save))
        save_stride = max(1, int(math.floor(eff_ds / dt + 1e-9))) if save_flux_history else 1

        particle_drift = tail_ratio = 0.0
        min_T = min_f = math.inf
        non_finite, step_idx = False, 0

        def _do_step(step_dt: float) -> None:
            nonlocal n_prev, dE_heat, step_idx
            sim.step(step_dt); step_idx += 1
            n_curr = sim.f.sum(1) * sim.dv
            if heat_arr is not None:
                dE_heat += 0.5 * step_dt * sim.dx * float(np.sum((n_prev + n_curr) * heat_arr))
            n_prev = n_curr
            if save_flux_history and step_idx % save_stride == 0:
                flux_t.append(float(sim.t)); flux_q.append(sim.moments()["q"].copy())

        for ts in score_times:
            if non_finite:
                break
            n_int = int(round((ts - sim.t) / dt))
            if n_int >= 0 and abs(sim.t + n_int * dt - ts) <= tol_t:
                for _ in range(n_int):
                    _do_step(dt)
                    if not np.all(np.isfinite(sim.f)):
                        non_finite = True; break
            else:
                while sim.t < ts - tol_t:
                    rem = ts - sim.t
                    _do_step(dt if rem > dt + tol_t else rem)
                    if not np.all(np.isfinite(sim.f)):
                        non_finite = True; break
            if non_finite:
                break
            m = sim.moments(); E = sim.efield(m["n"])
            if not (np.all(np.isfinite(sim.f)) and np.all(np.isfinite(m["n"])) and np.all(m["n"] > 0.0) and np.all(np.isfinite(m["T"])) and np.all(m["T"] > 0.0) and np.all(np.isfinite(m["u"])) and np.all(np.isfinite(m["q"])) and np.all(np.isfinite(E))):
                non_finite = True; break
            snaps["t"].append(float(sim.t))
            for k in ("T", "n", "u", "q"):
                snaps[k].append(m[k].copy())
            snaps["E"].append(E.copy())
            particle_drift = max(particle_drift, abs(float(m["n"].sum() * sim.dx) - N0) / N0)
            f_max = float(np.max(sim.f))
            if f_max <= 0.0 or not math.isfinite(f_max):
                non_finite, tail_ratio = True, math.inf; break
            tail_ratio = max(tail_ratio, float(max(np.max(np.abs(sim.f[:, 0])), np.max(np.abs(sim.f[:, -1])))) / f_max)
            min_T, min_f = min(min_T, float(np.min(m["T"]))), min(min_f, float(np.min(sim.f)))

        if save_flux_history and not non_finite and (not flux_t or abs(flux_t[-1] - sim.t) > tol_t):
            flux_t.append(float(sim.t)); flux_q.append(snaps["q"][-1].copy())

        energy_balance = math.inf if non_finite else abs((float(sum(sim.energy())) - E_tot0) - dE_heat) / (E_tot0 + dE_heat)
        cold_vth_cells = 0.0 if non_finite else math.sqrt(min_T) / sim.dv

        gates = {**DEFAULT_VLB_GATES, **((getattr(family, "protocol", None) or {}).get("vlb_gates") or {})}
        failed: list[str] = ["non_finite"] if non_finite else []
        for name, val in (("particle_drift", particle_drift), ("energy_balance", energy_balance), ("tail_ratio", tail_ratio)):
            if not math.isfinite(val) or val > float(gates[name]):
                failed.append(name)
        if not math.isfinite(cold_vth_cells) or cold_vth_cells < float(gates["cold_vth_cells"]):
            failed.append("cold_vth_cells")

        report = QualityReport(
            passed=(not failed) and (not non_finite), failed_gates=failed, non_finite=bool(non_finite),
            metrics={"particle_drift": float(particle_drift), "energy_balance": float(energy_balance), "tail_ratio": float(tail_ratio), "cold_vth_cells": float(cold_vth_cells), "min_f": float(min_f)},
        )
        ref_arrays = {"x": sim.x.copy(), **{k: np.asarray(v, dtype=float) for k, v in snaps.items()}}
        flux_hist = {"t": np.asarray(flux_t, dtype=float), "q": np.asarray(flux_q, dtype=float)} if save_flux_history else None
        return ref_arrays, report, flux_hist

    def refine(self, case: dict, report: QualityReport, level: int) -> dict:
        """Apply independent multi-flag VLB grid/time-step refinements from QualityReport."""
        out = copy.deepcopy(case)
        kg = out["problem"]["kinetic_grid"]
        Nx, Nv, vmax, dt, nq = int(kg["Nx"]), int(kg["Nv"]), float(kg["vmax"]), float(kg["dt"]), int(kg["steps_per_quarter"])
        flags = set(report.failed_gates) | ({"non_finite"} if report.non_finite else set())
        if "tail_ratio" in flags:
            vmax *= 1.25; Nv = smooth64(1.25 * Nv)
        if "cold_vth_cells" in flags:
            Nv = smooth64(1.5 * Nv)
        if flags & {"particle_drift", "energy_balance", "non_finite"}:
            nq *= 2; dt *= 0.5; Nx = smooth64(1.5 * Nx); Nv = smooth64(1.5 * Nv)
        kg.update({"Nx": Nx, "Nv": Nv, "vmax": vmax, "dt": dt, "steps_per_quarter": nq, "refinement_level": int(level)})
        out["grid"]["shape"] = [Nx]
        if out["problem"]["profile"].get("kind") == "embedded":
            out["problem"]["profile"]["Nx_base"] = Nx // 2
        return out
