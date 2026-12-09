"""Hot-spot scenario-family specification: profiles, ratios, grids, pilot, and checks."""
from __future__ import annotations

import copy, importlib.util, json, math
from pathlib import Path
from typing import Any
import numpy as np

from closure_judge.scenarios import AxisSpec, ConditionalParamSpec, feasible_volume_fraction, find_cell_for_point

REPO_ROOT = Path(__file__).resolve().parents[2]
DECIDING_CASES_PATH = REPO_ROOT / "data" / "deciding_cases.json"   # library generation only (not supported in this repository)
LINEAR_THEORY_PATH = REPO_ROOT / "organizers" / "code" / "linear_theory.py"

VALID_SETS = frozenset({"train", "check", "heldout", "practice", "public", "fixture"})
COLLISIONAL_K0 = (0.72, 0.42, 0.20, 0.10)
LINEAR_CASES = ((0.03, 1000.0), (0.1, 600.0), (0.3, 300.0), (1.0, 200.0), (3.0, 200.0))
LINEAR_REFINED_KL = (0.03, 3.0)
# Protocol version 2:
# c_b=0.7, c_d=0.175 moves public_tesc to (2,3,1); (1,3,3) and (0,2,3) remain reserved if they survive the mask
# (0,1,0) and (1,1,0) remain reserved for the collisional sequence.
RESERVED_TRAIN_CELLS: tuple[tuple[int, int, int], ...] = (
    (2, 3, 1), (2, 3, 2), (1, 2, 2), (2, 3, 0), (1, 1, 2), (0, 1, 0), (1, 1, 0), (1, 3, 3), (0, 2, 3), (3, 3, 3), (3, 0, 1),
)
DEFAULT_C_B = 0.7
DEFAULT_C_D = 0.175
DEFAULT_C_HEAT = 0.002
DEFAULT_DX_PER_W = 36.0
DEFAULT_DX_PER_W_NONE_LOW_K0 = 48.0  # (field-off K0 bins 0-1)
_LOG_C_SPAN = math.log10(10.0 / 1.1)
_U3_LO, _U3_STEP = 0.2 / 1.5, (1.0 - 0.2 / 1.5) / 3.0
_UNITS = {"x": "lambda_D", "t": "1/omega_p", "v": "sqrt(T0/m)", "n": "n0", "T": "T0"}
_SEPARATION_AXES: tuple[AxisSpec, ...] = (
    AxisSpec("K0", "log10", (0.1, 10.0), ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))),
    AxisSpec("C", "log10", (1.1, 10.0), ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))),
    AxisSpec("H_dim", "linear", (0.0, 1.5), ((0.0, 0.0), (_U3_LO, _U3_LO + _U3_STEP), (_U3_LO + _U3_STEP, _U3_LO + 2.0 * _U3_STEP), (_U3_LO + 2.0 * _U3_STEP, 1.0))),
)


def default_protocol() -> dict[str, Any]:
    """Protocol version 2 defaults."""
    return {
        "version": "v2", "frozen": False, "d_min": 0.08, "edge_fraction": 0.5, "cell_seed": 20261205,
        "cell_counts": {"train": 34, "check": 10, "practice": 4, "heldout": 16},
        # check and heldout each require 4 distinct unheated cells;
        # train meets the protocol's >=4 independent unheated groups via expand_train_unheated_cells (>1 group per cell if needed).
        "min_bin_counts": {"check": {"2,0": 4}, "heldout": {"2,0": 4}},
        "floor": 0.005, "replay_limit": 0.01, "guard_fraction": 0.05, "cost_reference": "closures.py:Fourier",
        "c_b": DEFAULT_C_B, "c_d": DEFAULT_C_D, "dx_per_w": DEFAULT_DX_PER_W,
        "dx_per_w_none_low_k0": DEFAULT_DX_PER_W_NONE_LOW_K0, "c_heat": DEFAULT_C_HEAT,
        "collisional_tol": 0.025, "small_wave_tol": 0.015,
        "vlb_gates": {"particle_drift": 1e-8, "energy_balance": 1e-3, "tail_ratio": 1e-6, "cold_vth_cells": 5.0},
        "freeze_rules": {
            "floor_base": 0.005, "floor_max": 0.01, "fixed_floor": True,
            "floor_headroom": 1.25, "floor_round_step": 0.001,
            "cadence_floor_fraction": 0.1, "d_min": 0.08, "pair_threshold_multiplier": 2.0, "min_pairs": 3, "gate_headroom": 1.25,
            "starting_limits": {"particle_drift": 1e-8, "energy_balance": 1e-3, "tail_ratio": 1e-6},
            "upper_ceilings": {"particle_drift": 1e-7, "energy_balance": 2e-3, "tail_ratio": 1e-5},
            "hard_floors": {"cold_vth_cells": 5.0}, "collisional_fourier_ceiling": 0.025,
            "collisional_tol_ceiling": 0.03, "small_wave_ceiling": 0.015, "min_evolution": 0.15, "min_spread_ratio": 0.10,
        },
    }


def raised_cos_p(w: float, L: float) -> float:
    return float(-np.log(2.0) / (2.0 * np.log(np.cos(np.pi * w / (2.0 * L)))))


def fwhm_from_pw(pw: float, L: float) -> float:
    return float((2.0 * L / np.pi) * np.arccos(0.5 ** (1.0 / (2.0 * pw))))


def spot_basis(x: np.ndarray, x0: float, w: float, L: float) -> np.ndarray:
    return ((1.0 + np.cos(2.0 * np.pi * (x - x0) / L)) / 2.0) ** raised_cos_p(w, L)


def eval_profile(profile: dict, L: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    x = np.asarray(x, dtype=float)
    kind = profile["kind"]
    if kind == "cos_power":
        s = ((1.0 + np.cos(2.0 * np.pi * (x - 0.5 * L) / L)) / 2.0) ** profile["pw"]
        H0 = float(profile.get("H0", 0.0))
        return np.full_like(x, float(profile.get("n_mean", 1.0))), np.zeros_like(x), float(profile["Tc"]) + (float(profile["Th"]) - float(profile["Tc"])) * s, (H0 * s if H0 != 0.0 else None)
    if kind == "cos_wave":
        return np.ones_like(x), np.zeros_like(x), 1.0 + float(profile["eps"]) * np.cos(float(profile["k"]) * x), None
    if kind == "raised_cos_spot":
        w, Tc, Th = float(profile["w"]), float(profile["Tc"]), float(profile["Th"])
        H0, n_mean = float(profile.get("H0", 0.0)), float(profile.get("n_mean", 1.0))
        if profile.get("shape", "one_spot") == "two_spots":
            raw = spot_basis(x, 0.5 * L - w, w, L) + 0.75 * spot_basis(x, 0.5 * L + w, w, L)
            s = raw / np.max(raw)
        else:
            s = spot_basis(x, 0.5 * L, w, L)
        if profile.get("density_profile", "uniform") == "varying":
            amp = float(profile.get("density_amp", 0.3))
            n0 = n_mean * (1.0 + amp * (spot_basis(x, 0.5 * L + 0.5 * w, 1.2 * w, L) - spot_basis(x, 0.5 * L - 0.5 * w, 1.2 * w, L)))
        else:
            n0 = np.full_like(x, n_mean)
        return n0, np.zeros_like(x), Tc + (Th - Tc) * s, (H0 * s if H0 != 0.0 else None)
    if kind == "embedded":
        bp, L_base, nx_b = profile["base_profile"], float(profile["L_base"]), len(x) // 2
        if len(x) != 2 * nx_b or nx_b % 2 != 0:
            raise ValueError(f"embedded profile requires len(x) divisible by 4, got {len(x)}")
        bn, bu, bT, bH = eval_profile(bp, L_base, np.arange(nx_b, dtype=float) * (L_base / nx_b))
        sl = slice(nx_b // 2, nx_b // 2 + nx_b)
        n0, u0, T0 = np.full_like(x, float(profile.get("n_bg", bp.get("n_mean", 1.0)))), np.zeros_like(x), np.full_like(x, float(profile.get("T_bg", bp["Tc"])))
        n0[sl], u0[sl], T0[sl] = bn, bu, bT
        H = None
        if bH is not None:
            H = np.zeros_like(x); H[sl] = bH
        return n0, u0, T0, H
    raise ValueError(f"Unknown profile kind: {kind!r}")


def smooth64(val: float) -> int:
    m = max(2, int(math.ceil(round(float(val), 12) / 64.0)))
    while True:
        k = m
        for p in (2, 3, 5):
            while k % p == 0:
                k //= p
        if k == 1:
            return 64 * m
        m += 1


def max_local_knudsen(profile: dict, L: float, Nx: int, nu0: float, nu_model: str) -> float:
    n_pts = 4 * int(Nx)
    dx = L / n_pts
    n0, _, T0, _ = eval_profile(profile, L, np.arange(n_pts, dtype=float) * dx)
    dT = (np.roll(T0, -1) - np.roll(T0, 1)) / (2.0 * dx) if profile["kind"] == "embedded" else np.real(np.fft.ifft(1j * 2.0 * np.pi * np.fft.fftfreq(n_pts, d=dx) * np.fft.fft(T0)))
    nu = np.full_like(T0, float(nu0)) if nu_model == "const" else float(nu0) * n0 * (T0 ** -1.5)
    return float(np.max((np.sqrt(T0) / nu) * np.abs(dT) / T0))


def regime_label(kn: float) -> str:
    return "collisional" if kn < 0.3 else ("mildly nonlocal" if kn < 1.0 else ("nonlocal" if kn < 3.0 else "strongly nonlocal"))


def shock_tube_mach(pressure_ratio: float, temp_ratio: float) -> float:
    """Shock Mach number for a gamma=3 shock tube.

    Solves P = [1 + 1.5*(M^2 - 1)] * [1 - 0.5*sqrt(1/temp_ratio)*(M - 1/M)]^(-3) for M >= 1.
    """
    P, tr = float(pressure_ratio), float(temp_ratio)
    if tr <= 0.0:
        raise ValueError(f"temp_ratio must be positive, got {tr}")
    if P <= 1.0:
        return 1.0
    s = math.sqrt(1.0 / tr)
    m_max = (1.0 / s) + math.sqrt((1.0 / s) ** 2 + 1.0)

    def lhs(m: float) -> float:
        return (1.0 + 1.5 * (m * m - 1.0)) * ((1.0 - 0.5 * s * (m - 1.0 / m)) ** -3)

    lo, hi = 1.0, m_max * (1.0 - 1e-12)
    while lhs(hi) < P:
        hi = 0.5 * (hi + m_max)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if lhs(mid) < P:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_ratios(
    w: float, Tc: float, Th: float, H0: float, nu0: float, nu_model: str,
    *, n_mean: float = 1.0, c_b: float = DEFAULT_C_B, c_d: float = DEFAULT_C_D, t_override: float | None = None,
) -> dict[str, Any]:
    nu_ref = float(nu0) if nu_model == "const" else float(nu0) * float(n_mean) * (float(Th) ** -1.5)
    lam_h = math.sqrt(float(Th)) / nu_ref
    K0, C = lam_h / float(w), float(Th) / float(Tc)
    t_esc = (float(w) / math.sqrt(float(Th))) * (c_b + c_d / K0)
    H_dim = 2.0 * float(H0) * (t_esc if t_override is None else float(t_override)) / float(Th)
    return {"K0": K0, "C": C, "H_dim": H_dim, "t_esc": t_esc, "lam_h": lam_h, "u_norm": (math.log10(K0 / 0.1) / 2.0, math.log10(C / 1.1) / _LOG_C_SPAN, H_dim / 1.5)}


def compute_reach(
    w: float, Tc: float, Th: float, H_dim: float, t_esc: float, nu0: float, nu_model: str,
    field: str, density_profile: str, *, n_mean: float = 1.0,
) -> dict[str, float]:
    """Reach estimate (with the pressure-wave reach for field='none')."""
    T_cap = float(Th) * (1.0 + float(H_dim))
    n_min = float(n_mean) * (0.73 if density_profile == "varying" else 1.0)
    lam_cap = math.sqrt(T_cap) / (float(nu0) if nu_model == "const" else float(nu0) * n_min * (T_cap ** -1.5))
    chi_cap = math.sqrt(T_cap) * lam_cap
    d_ballistic = 4.0 * math.sqrt(T_cap) * float(t_esc)
    d_diffusive = 4.0 * math.sqrt(2.0 * chi_cap * float(t_esc)) + 4.0 * lam_cap
    d_therm = min(d_ballistic, d_diffusive)
    if field == "none":
        r_n = (1.27 / 0.73) if density_profile == "varying" else 1.0
        temp_ratio = T_cap / float(Tc)
        mach = shock_tube_mach(temp_ratio * r_n, temp_ratio)
        d_pressure = mach * math.sqrt(3.0 * float(Tc)) * float(t_esc)
        d_reach = min(d_ballistic, max(d_therm, d_pressure))
    else:
        mach, d_pressure, d_reach = 0.0, 0.0, d_therm
    return {"d_reach": d_reach, "d_ballistic": d_ballistic, "d_diffusive": d_diffusive, "d_pressure": d_pressure, "mach": mach}


def reach_crossover_k0(
    C: float, H_dim: float, *, w: float = 50.0, Th: float = 1.0, nu_model: str = "coulomb",
    density_profile: str = "varying", n_mean: float = 1.0, c_b: float = DEFAULT_C_B, c_d: float = DEFAULT_C_D,
) -> float | None:
    """Solve d_ballistic(K0) == max(d_diffusive(K0), d_pressure(K0)) for field='none' using Plan version 2 reach."""
    Tc = float(Th) / float(C)

    def diff(K0: float) -> float:
        t_esc = (float(w) / math.sqrt(float(Th))) * (float(c_b) + float(c_d) / K0)
        nu0 = math.sqrt(float(Th)) / (K0 * float(w)) if nu_model == "const" else math.sqrt(float(Th)) * (float(Th) ** 1.5) / (K0 * float(w) * float(n_mean))
        r = compute_reach(w, Tc, Th, H_dim, t_esc, nu0, nu_model, "none", density_profile, n_mean=n_mean)
        return r["d_ballistic"] - max(r["d_diffusive"], r["d_pressure"])

    lo, hi = 0.01, 20.0
    flo, fhi = diff(lo), diff(hi)
    if flo * fhi > 0.0:
        return None
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        fm = diff(mid)
        if fm * flo <= 0.0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi)


def compute_grid_and_box(
    w: float, Tc: float, Th: float, H_dim: float, t_esc: float, nu0: float, nu_model: str,
    field: str, shape: str, density_profile: str, *, n_mean: float = 1.0, dx_per_w: float = DEFAULT_DX_PER_W,
    dx_per_w_none_low_k0: float | None = DEFAULT_DX_PER_W_NONE_LOW_K0, c_heat: float | None = DEFAULT_C_HEAT,
) -> dict[str, Any]:
    r_prof = float(w) if shape == "one_spot" else 2.0 * float(w)
    T_cap = float(Th) * (1.0 + float(H_dim))
    d_reach = compute_reach(w, Tc, Th, H_dim, t_esc, nu0, nu_model, field, density_profile, n_mean=n_mean)["d_reach"]
    L = 2.0 * (r_prof + d_reach)
    vmax = max(6.5, 6.5 * math.sqrt(T_cap))
    nu_ref = float(nu0) if nu_model == "const" else float(nu0) * float(n_mean) * (float(Th) ** -1.5)
    K0 = (math.sqrt(float(Th)) / nu_ref) / float(w)
    eff_dx_per_w = float(dx_per_w_none_low_k0) if (dx_per_w_none_low_k0 is not None and field == "none" and K0 < 1.0) else float(dx_per_w)
    Nv, Nx = smooth64(2.0 * vmax * 6.5 / math.sqrt(float(Tc))), smooth64(L / (float(w) / eff_dx_per_w))
    dt0 = min(0.05 if field == "poisson" else 0.10, t_esc / 400.0)
    if c_heat is not None and float(H_dim) > 0.0:
        dt0 = min(dt0, float(c_heat) / nu_ref)
    nq = int(math.ceil(0.25 * t_esc / dt0))
    return {"L": float(L), "Nx": Nx, "Nv": Nv, "vmax": float(vmax), "dt": 0.25 * t_esc / nq, "steps_per_quarter": nq, "score_times": [0.25 * t_esc, 0.50 * t_esc, float(t_esc)]}


def _pack_record(name: str, set_name: str, group_id: str, Nx: int, score_times: list[float], excursion: float, proto: dict, problem: dict) -> dict[str, Any]:
    if set_name not in VALID_SETS:
        raise ValueError(f"Invalid set name: {set_name!r}")
    return {
        "name": name, "set": set_name, "group": group_id, "grid": {"shape": [int(Nx)]}, "score_times": score_times,
        "scored": {"quantity": "T", "scale": {"guard_fraction": float(proto.get("guard_fraction", 0.05)), "excursion": float(excursion)}, "floor": float(proto.get("floor", 0.005)), "cost_reference": str(proto.get("cost_reference", "closures.py:Fourier"))},
        "checksums": {"reference": "", "code": {}}, "problem": problem,
    }


def make_hotspot_case(
    name: str, set_name: str, group_id: str, *, w: float, Tc: float, Th: float, H0: float, nu0: float,
    nu_model: str, field: str, shape: str, density_profile: str, n_mean: float = 1.0,
    density_amp: float = 0.3, protocol: dict | None = None, cell: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    if field == "poisson" and density_profile == "varying":
        raise ValueError("varying density_profile is forbidden when field=='poisson'")
    proto = protocol or default_protocol()
    rat = compute_ratios(w, Tc, Th, H0, nu0, nu_model, n_mean=n_mean, c_b=float(proto.get("c_b", DEFAULT_C_B)), c_d=float(proto.get("c_d", DEFAULT_C_D)))
    gb = compute_grid_and_box(
        w, Tc, Th, rat["H_dim"], rat["t_esc"], nu0, nu_model, field, shape, density_profile,
        n_mean=n_mean, dx_per_w=float(proto.get("dx_per_w", DEFAULT_DX_PER_W)),
        dx_per_w_none_low_k0=proto.get("dx_per_w_none_low_k0", DEFAULT_DX_PER_W_NONE_LOW_K0),
        c_heat=proto.get("c_heat", DEFAULT_C_HEAT),
    )
    prof = {"kind": "raised_cos_spot", "shape": shape, "w": float(w), "Tc": float(Tc), "Th": float(Th), "H0": float(H0), "n_mean": float(n_mean), "density_profile": density_profile, "density_amp": float(density_amp) if density_profile == "varying" else 0.0}
    kn = max_local_knudsen(prof, gb["L"], gb["Nx"], nu0, nu_model)
    u_norm = rat["u_norm"]
    c_idx = find_cell_for_point(_SEPARATION_AXES, u_norm) if cell is None else cell
    prob = {
        "family": "hotspot", "regime": regime_label(kn), "L": gb["L"], "nu0": float(nu0), "nu_model": nu_model,
        "field": field, "profile": prof, "units": dict(_UNITS),
        "ratios": {"K0": float(rat["K0"]), "C": float(rat["C"]), "H_dim": float(rat["H_dim"]), "W_D": float(w) if field == "poisson" else None, "max_local_knudsen": kn},
        "discrete": {"field": field, "shape": shape, "nu_model": nu_model, "density_profile": density_profile, "heating_regime": "unheated" if H0 == 0.0 else "heated"},
        "raw_params": {"w": float(w), "Tc": float(Tc), "Th": float(Th), "H0": float(H0), "n_mean": float(n_mean), "t_esc": float(rat["t_esc"])},
        "kinetic_grid": {"Nx": gb["Nx"], "Nv": gb["Nv"], "vmax": gb["vmax"], "dt": gb["dt"], "steps_per_quarter": gb["steps_per_quarter"], "refinement_level": 0},
        "cell": [int(c) for c in c_idx] if c_idx is not None else None, "u_norm": [float(u) for u in u_norm],
    }
    return _pack_record(name, set_name, group_id, gb["Nx"], gb["score_times"], Th - Tc, proto, prob)


def make_case_from_ratios(
    name: str, set_name: str, group_id: str, *, K0: float, C: float, H_dim: float, field: str, shape: str,
    nu_model: str, density_profile: str, W_D: float | None = None, density_amp: float = 0.3,
    protocol: dict | None = None, cell: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    proto = protocol or default_protocol()
    w = float(W_D) if field == "poisson" else 50.0
    t_esc = w * (float(proto.get("c_b", DEFAULT_C_B)) + float(proto.get("c_d", DEFAULT_C_D)) / float(K0))
    return make_hotspot_case(
        name, set_name, group_id, w=w, Tc=1.0 / float(C), Th=1.0, H0=0.5 * float(H_dim) / t_esc,
        nu0=1.0 / (float(K0) * w), nu_model=nu_model, field=field, shape=shape,
        density_profile=density_profile, density_amp=density_amp, protocol=proto, cell=cell,
    )


def make_rescaled_case(base_case: dict, alpha: float, beta: float, gamma: float, name: str, protocol: dict) -> dict[str, Any]:
    bp = base_case["problem"]
    if bp["field"] != "none":
        raise ValueError("3-parameter rescaling requires field=='none'")
    pr, nm = bp["profile"], bp["nu_model"]
    nu0_s = (beta / alpha) * bp["nu0"] if nm == "const" else (beta ** 4 / (alpha * gamma)) * bp["nu0"]
    return make_hotspot_case(
        name, base_case["set"], base_case["group"], w=alpha * pr["w"], Tc=(beta ** 2) * pr["Tc"],
        Th=(beta ** 2) * pr["Th"], H0=(beta ** 3 / alpha) * pr["H0"], nu0=nu0_s, nu_model=nm, field="none",
        shape=pr["shape"], density_profile=pr["density_profile"], n_mean=gamma * pr.get("n_mean", 1.0),
        density_amp=pr.get("density_amp", 0.3), protocol=protocol, cell=tuple(bp["cell"]) if bp.get("cell") is not None else None,
    )


def make_refined_case(base_case: dict, name: str) -> dict[str, Any]:
    c = copy.deepcopy(base_case); c["name"] = name
    kg = c["problem"]["kinetic_grid"]
    kg["Nx"] *= 2; kg["Nv"] *= 2; kg["dt"] *= 0.5; kg["steps_per_quarter"] *= 2
    kg["refinement_level"] = int(kg.get("refinement_level", 0)) + 1
    c["grid"]["shape"] = [kg["Nx"]]
    return c


def make_box_doubled_case(base_case: dict, name: str) -> dict[str, Any]:
    c = copy.deepcopy(base_case); c["name"] = name; bp = c["problem"]
    L_b, Nx_b, bprof = float(bp["L"]), int(bp["kinetic_grid"]["Nx"]), copy.deepcopy(bp["profile"])
    bp["L"], bp["kinetic_grid"]["Nx"], c["grid"]["shape"] = 2.0 * L_b, 2 * Nx_b, [2 * Nx_b]
    bp["profile"] = {"kind": "embedded", "L_base": L_b, "Nx_base": Nx_b, "base_profile": bprof, "n_bg": float(bprof.get("n_mean", 1.0)), "T_bg": float(bprof["Tc"])}
    return c


def make_small_wave_case(kl: float, t_end: float, *, refined: bool = False, protocol: dict | None = None) -> dict[str, Any]:
    proto, k, eps = protocol or default_protocol(), 0.05, 1e-3
    Nx, Nv, dt = 64, (512 if refined else 256), (0.025 if refined else 0.05)
    st = [float(t) for t in np.linspace(t_end / 200.0, t_end, 200)]
    prob = {
        "family": "hotspot", "regime": "small wave", "L": 2.0 * math.pi / k, "nu0": k / float(kl),
        "nu_model": "const", "field": "poisson", "profile": {"kind": "cos_wave", "k": k, "eps": eps}, "units": dict(_UNITS),
        "ratios": {"K0": float(kl), "C": 1.0 + 2.0 * eps, "H_dim": 0.0, "W_D": None, "max_local_knudsen": float(kl) * eps},
        "discrete": {"field": "poisson", "shape": "cos_wave", "nu_model": "const", "density_profile": "uniform", "heating_regime": "unheated"},
        "raw_params": {"k": k, "eps": eps, "kl": float(kl), "t_end": float(t_end)},
        "kinetic_grid": {"Nx": Nx, "Nv": Nv, "vmax": 6.5, "dt": dt, "steps_per_quarter": int(round(st[0] / dt)), "refinement_level": int(refined)},
        "cell": None, "u_norm": None,
    }
    return _pack_record(f"small_wave_kl{kl:g}{'_ref' if refined else ''}", "fixture", "small_wave", Nx, st, 2.0 * eps, proto, prob)


def _load_linear_theory():
    spec = importlib.util.spec_from_file_location("_org_linear_theory", LINEAR_THEORY_PATH)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def _score_T_slice(ref: dict[str, np.ndarray], score_times: list[float]) -> tuple[np.ndarray, float]:
    t_arr, T_all = np.asarray(ref["t"], float), np.asarray(ref["T"], float)
    idx = [int(np.argmin(np.abs(t_arr - ts))) for ts in score_times]
    return T_all[idx], float(np.max(np.max(T_all, axis=1) - np.min(T_all, axis=1)))


def _raw_temp_err(pred_T: np.ndarray, ref_T: np.ndarray, exc: float, guard: float = 0.05) -> float:
    return float(np.mean([np.sqrt(np.mean((pred_T[k] - ref_T[k]) ** 2)) / max(float(np.std(ref_T[k])), guard * exc) for k in range(ref_T.shape[0])]))


def _build_excluded_points(c_b: float = DEFAULT_C_B, c_d: float = DEFAULT_C_D) -> tuple[tuple[str, tuple[float, float, float]], ...]:
    w_pub = fwhm_from_pw(8.0, 400.0)
    pts: list[tuple[str, tuple[float, float, float]]] = [
        ("public_tesc", compute_ratios(w_pub, 0.1, 1.0, 0.005, 0.005, "coulomb", c_b=c_b, c_d=c_d)["u_norm"]),
        ("public_t100", compute_ratios(w_pub, 0.1, 1.0, 0.005, 0.005, "coulomb", c_b=c_b, c_d=c_d, t_override=100.0)["u_norm"]),
    ]
    dec = json.loads(DECIDING_CASES_PATH.read_text())
    Lc, Th = float(dec["common"]["L"]), float(dec["common"]["Th"])
    for key, cfg in dec["cases"].items():
        w = fwhm_from_pw(float(cfg["pw"]), Lc)
        pts.append((f"deciding_{key}_tesc", compute_ratios(w, float(cfg["Tc"]), Th, float(cfg["H0"]), float(cfg["nu0"]), cfg["nu_model"], c_b=c_b, c_d=c_d)["u_norm"]))
        pts.append((f"deciding_{key}_tend", compute_ratios(w, float(cfg["Tc"]), Th, float(cfg["H0"]), float(cfg["nu0"]), cfg["nu_model"], c_b=c_b, c_d=c_d, t_override=float(cfg["t_end"]))["u_norm"]))
    u2_c = math.log10(2.5 / 1.1) / _LOG_C_SPAN
    pts.extend((f"collisional_K{k0:.2f}", (math.log10(k0 / 0.1) / 2.0, u2_c, 0.0)) for k0 in COLLISIONAL_K0)
    return tuple(pts)


def expand_train_unheated_cells(
    fam: "HotspotFamily",
    train_cells: list[tuple[int, int, int]] | tuple[tuple[int, int, int], ...],
    d_min: float,
    min_unheated_groups: int = 4,
) -> list[tuple[int, int, int]]:
    """Expand train cell slots so train reaches >= min_unheated_groups independent unheated groups."""
    base = [tuple(int(x) for x in c) for c in sorted(train_cells)]
    unh = [c for c in base if c[2] == 0]
    if not unh or len(unh) >= min_unheated_groups:
        return base
    ranked = sorted(
        unh,
        key=lambda c: (-feasible_volume_fraction(fam.separation_axes, c, fam.excluded_points, d_min), c),
    )
    extra = [ranked[i % len(ranked)] for i in range(min_unheated_groups - len(unh))]
    return base + extra


class HotspotFamily:
    """ScenarioFamily implementation for the 1D1V periodic hot-spot problem."""

    name = "hotspot"
    separation_axes = _SEPARATION_AXES
    conditional_params = (ConditionalParamSpec("W_D", "log10", (15.0, 150.0), 10, lambda d: d.get("field", "poisson") == "poisson"),)
    group_discrete_factors = {"shape": ("one_spot", "two_spots"), "nu_model": ("coulomb", "const"), "none_density": ("uniform", "varying")}
    reserved_train_cells = RESERVED_TRAIN_CELLS

    def __init__(self, protocol: dict | None = None) -> None:
        self.protocol = dict(default_protocol() if protocol is None else protocol)
        excl_cells = {tuple(int(x) for x in c) for c in (self.protocol.get("excluded_cells") or ())}
        self.reserved_train_cells = tuple(c for c in RESERVED_TRAIN_CELLS if c not in excl_cells)
        pts = list(_build_excluded_points(float(self.protocol.get("c_b", DEFAULT_C_B)), float(self.protocol.get("c_d", DEFAULT_C_D))))
        for idx, item in enumerate(self.protocol.get("probe_excluded_points") or ()):
            if isinstance(item, dict):
                pts.append((str(item.get("tag", f"probe_{idx}")), tuple(float(v) for v in item["u_norm"])))
            else:
                pts.append((str(item[0]), tuple(float(v) for v in item[1])))
        self.excluded_points = tuple(pts)

    def valid_group_discrete(self, combo: dict[str, str]) -> bool:
        if "field" in combo:
            return combo.get("field") in ("poisson", "none") and combo.get("shape") in ("one_spot", "two_spots") and combo.get("nu_model") in ("coulomb", "const") and combo.get("density_profile") in ("uniform", "varying") and not (combo.get("field") == "poisson" and combo.get("density_profile") == "varying")
        return combo.get("shape") in ("one_spot", "two_spots") and combo.get("nu_model") in ("coulomb", "const") and combo.get("none_density") in ("uniform", "varying")

    def canonicalize(self, case: dict) -> tuple[float, float, float]:
        prob = case["problem"]; prof, L = prob["profile"], float(prob["L"])
        if prof["kind"] == "embedded":
            L, prof = float(prof["L_base"]), prof["base_profile"]
        if prof["kind"] == "cos_wave":
            raise ValueError("cos_wave small-wave checks do not live in the hot-spot ratio cube")
        w = float(prof["w"]) if "w" in prof else fwhm_from_pw(float(prof["pw"]), L)
        return compute_ratios(w, float(prof["Tc"]), float(prof["Th"]), float(prof.get("H0", 0.0)), float(prob["nu0"]), prob["nu_model"], n_mean=float(prof.get("n_mean", 1.0)), c_b=float(self.protocol.get("c_b", DEFAULT_C_B)), c_d=float(self.protocol.get("c_d", DEFAULT_C_D)))["u_norm"]

    def initial_fields(self, case: dict) -> dict[str, Any]:
        prob = case["problem"]; Nx, L = int(case["grid"]["shape"][0]), float(prob["L"])
        x = np.arange(Nx, dtype=float) * (L / Nx)
        n0, u0, T0, H = eval_profile(prob["profile"], L, x)
        return {"x": x, "n0": n0, "u0": u0, "T0": T0, "heating": H}

    def build_group_cases(self, cell: tuple[int, ...], u_norm: tuple[float, ...], cond_vals: dict[str, float], group_discrete: dict[str, str], rng: np.random.Generator, set_name: str, group_id: str, protocol: dict | None = None) -> list[dict[str, Any]]:
        proto = protocol or self.protocol
        K0, C, H_dim = 0.1 * (10.0 ** (2.0 * float(u_norm[0]))), 1.1 * ((10.0 / 1.1) ** float(u_norm[1])), 1.5 * float(u_norm[2])
        shp, nm, ndp = group_discrete["shape"], group_discrete["nu_model"], group_discrete["none_density"]
        amp = 0.3 if int(rng.integers(0, 2)) == 0 else -0.3
        return [
            make_case_from_ratios(f"{group_id}_poisson", set_name, group_id, K0=K0, C=C, H_dim=H_dim, field="poisson", shape=shp, nu_model=nm, density_profile="uniform", W_D=float(cond_vals["W_D"]), protocol=proto, cell=cell),
            make_case_from_ratios(f"{group_id}_none", set_name, group_id, K0=K0, C=C, H_dim=H_dim, field="none", shape=shp, nu_model=nm, density_profile=ndp, density_amp=amp, protocol=proto, cell=cell),
        ]

    def pilot_case_specs(self, protocol: dict | None = None) -> dict[str, Any]:
        proto = protocol or self.protocol
        tasks: list[dict[str, Any]] = []
        u2r = lambda u: (0.1 * (10.0 ** (2.0 * u[0])), 1.1 * ((10.0 / 1.1) ** u[1]), 1.5 * u[2])

        def _base(tag: str, case: dict, cadence: bool = False) -> None:
            dt_s = min(0.1, float(case["score_times"][-1]) / 200.0) * (0.5 if cadence else 1.0)
            tasks.append({"tag": tag, "case": case, "save_flux": True, "dt_save": dt_s, "do_replay": True, "do_cadence_subsample": cadence})

        ext_defs = [
            ("E1", (0, 3, 3), 0.10, 10.0, 1.50, "poisson", "one_spot", "coulomb", "uniform", 75.0),
            ("E2", (3, 3, 3), 10.0, 10.0, 1.50, "poisson", "two_spots", "coulomb", "uniform", 150.0),
            ("E3", (3, 0, 1), 10.0, 1.10, 0.20, "none", "one_spot", "const", "varying", None),
            ("E4", (1, 2, 2), 0.60, 4.50, 0.90, "poisson", "one_spot", "coulomb", "uniform", 15.0),
            ("E5", (0, 3, 3), 0.20, 10.0, 1.50, "none", "one_spot", "coulomb", "varying", None),
        ]
        ext_cases = {}
        for ex, cell, K0, C, H, fld, shp, nm, dp, wd in ext_defs:
            ext_cases[ex] = make_case_from_ratios(f"pilot_{ex}", "train", f"pilot_{ex}", K0=K0, C=C, H_dim=H, field=fld, shape=shp, nu_model=nm, density_profile=dp, W_D=wd, protocol=proto, cell=cell)
            _base(f"base:{ex}", ext_cases[ex], cadence=(ex == "E4"))

        rb_coul = make_case_from_ratios("pilot_rescale_coul_base", "train", "pilot_rescale_coul", K0=0.50, C=4.0, H_dim=0.80, field="none", shape="one_spot", nu_model="coulomb", density_profile="varying", protocol=proto, cell=(1, 2, 2))
        rb_const = make_case_from_ratios("pilot_rescale_const_base", "train", "pilot_rescale_const", K0=2.50, C=7.0, H_dim=0.0, field="none", shape="two_spots", nu_model="const", density_profile="uniform", protocol=proto, cell=(2, 3, 0))
        _base("base:rescale_coulomb", rb_coul); _base("base:rescale_const", rb_const)

        pair_defs = [
            ("u1", (1, 1, 0), (0.33, 0.37, 0.0), (0.42, 0.37, 0.0), "poisson", "one_spot", "coulomb", "uniform", 50.0),
            ("u2", (1, 2, 2), (0.37, 0.58, 0.56), (0.37, 0.67, 0.56), "poisson", "one_spot", "const", "uniform", 80.0),
            ("u3", (2, 3, 2), (0.62, 0.85, 0.50), (0.62, 0.85, 0.59), "none", "two_spots", "coulomb", "uniform", None),
        ]
        d_min_pairs = []
        for lbl, cell, ua, ub, fld, shp, nm, dp, wd in pair_defs:
            for suf, u in (("a", ua), ("b", ub)):
                K0, C, H = u2r(u)
                _base(f"base:pair_{lbl}_{suf}", make_case_from_ratios(f"pilot_pair_{lbl}_{suf}", "train", f"pilot_pair_{lbl}", K0=K0, C=C, H_dim=H, field=fld, shape=shp, nu_model=nm, density_profile=dp, W_D=wd, protocol=proto, cell=cell))
            d_min_pairs.append({"label": lbl, "tag_a": f"base:pair_{lbl}_a", "tag_b": f"base:pair_{lbl}_b"})

        for sname, cell, u, fld, shp, nm, dp, wd in [
            ("strat_1", (0, 1, 0), (0.12, 0.37, 0.0), "none", "two_spots", "const", "varying", None),
            ("strat_2", (1, 1, 2), (0.37, 0.37, 0.56), "poisson", "two_spots", "coulomb", "uniform", 25.0),
            ("strat_3", (2, 3, 0), (0.62, 0.88, 0.0), "poisson", "one_spot", "const", "uniform", 120.0),
            ("strat_4", (2, 3, 2), (0.68, 0.90, 0.62), "poisson", "two_spots", "coulomb", "uniform", 40.0),
            ("strat_5", (3, 0, 1), (0.88, 0.12, 0.25), "poisson", "one_spot", "const", "uniform", 100.0),
            ("strat_6", (3, 3, 3), (0.88, 0.88, 0.88), "none", "one_spot", "coulomb", "uniform", None),
            ("strat_7", (1, 1, 2), (0.40, 0.40, 0.52), "none", "two_spots", "const", "varying", None),
        ]:
            K0, C, H = u2r(u)
            _base(f"base:{sname}", make_case_from_ratios(f"pilot_{sname}", "train", f"pilot_{sname}", K0=K0, C=C, H_dim=H, field=fld, shape=shp, nu_model=nm, density_profile=dp, W_D=wd, protocol=proto, cell=cell))

        tasks.append({"tag": "rescaled:coulomb", "case": make_rescaled_case(rb_coul, 2.0, 1.5, 0.8, "pilot_rescale_coul_scaled", proto)})
        tasks.append({"tag": "rescaled:const", "case": make_rescaled_case(rb_const, 2.0, 1.5, 0.8, "pilot_rescale_const_scaled", proto)})
        for ex, bc in ext_cases.items():
            tasks.append({"tag": f"refined:{ex}", "case": make_refined_case(bc, f"pilot_{ex}_ref")})
            tasks.append({"tag": f"box2x:{ex}", "case": make_box_doubled_case(bc, f"pilot_{ex}_box2x")})

        coll_tags, lin_base, lin_ref = [], [], []
        for s in self.solver_check_specs(proto):
            if s["kind"] == "collisional":
                coll_tags.append(s["id"].split(":", 1)[1]); tasks.append({"tag": s["id"], "case": s["case"], "do_fourier": True})
            elif s["kind"] == "collisional_refined":
                tasks.append({"tag": s["id"], "case": s["case"]})
            elif s["kind"] == "small_wave":
                lin_base.append(s["id"]); tasks.append({"tag": s["id"], "case": s["case"], "do_linear": True})
            else:
                lin_ref.append(s["id"]); tasks.append({"tag": s["id"], "case": s["case"], "do_linear": True})

        return {
            "tasks": tasks, "extremes": [e[0] for e in ext_defs], "d_min_pairs": d_min_pairs,
            "rescale_pairs": [{"label": "coulomb", "base_tag": "base:rescale_coulomb", "rescaled_tag": "rescaled:coulomb", "beta": 1.5}, {"label": "const", "base_tag": "base:rescale_const", "rescaled_tag": "rescaled:const", "beta": 1.5}],
            "collisional_tags": coll_tags, "linear_base_tags": lin_base, "linear_ref_tags": lin_ref,
        }

    def solver_check_specs(self, protocol: dict | None = None) -> list[dict[str, Any]]:
        proto, specs = protocol or self.protocol, []
        for k0 in COLLISIONAL_K0:
            kt, cell = f"K{k0:.2f}", ((0, 1, 0) if k0 <= 0.25 else (1, 1, 0))
            cc = make_case_from_ratios(f"collisional_{kt}", "train", f"collisional_{kt}", K0=k0, C=2.5, H_dim=0.0, field="poisson", shape="one_spot", nu_model="coulomb", density_profile="uniform", W_D=40.0, protocol=proto, cell=cell)
            rc = make_refined_case(cc, f"collisional_{kt}_ref")
            specs.append({"id": f"coll:{kt}", "name": cc["name"], "kind": "collisional", "k0": k0, "case": cc, "run_truth": True, "run_fluid": True, "save_ref": True})
            specs.append({"id": f"coll_ref:{kt}", "name": rc["name"], "kind": "collisional_refined", "k0": k0, "pair_of": f"coll:{kt}", "case": rc, "run_truth": True, "run_fluid": False, "save_ref": False})
        for kl, tend in LINEAR_CASES:
            sc = make_small_wave_case(kl, tend, refined=False, protocol=proto)
            specs.append({"id": f"linear:kl{kl:g}", "name": sc["name"], "kind": "small_wave", "kl": kl, "case": sc, "run_truth": True, "run_fluid": False, "save_ref": False})
            if kl in LINEAR_REFINED_KL:
                src = make_small_wave_case(kl, tend, refined=True, protocol=proto)
                specs.append({"id": f"linear_ref:kl{kl:g}", "name": src["name"], "kind": "small_wave_refined", "kl": kl, "pair_of": f"linear:kl{kl:g}", "case": src, "run_truth": True, "run_fluid": False, "save_ref": False})
        return specs

    def evaluate_solver_checks(self, check_results: list[dict] | dict[str, dict], protocol: dict | None = None) -> dict[str, Any]:
        proto = protocol or self.protocol
        by_id = check_results if isinstance(check_results, dict) else {r["id"]: r for r in check_results}
        floor, guard = float(proto.get("floor", 0.005)), float(proto.get("guard_fraction", 0.05))
        frozen = bool(proto.get("frozen", False))
        coll_lim = float(proto.get("collisional_tol", 0.025))
        sw_lim = float(proto.get("small_wave_tol", 0.015))
        if not frozen:
            coll_lim = min(coll_lim, 0.025)
            sw_lim = min(sw_lim, 0.015)
        lt, issues, coll_errs, coll_dnums, sw_errs = _load_linear_theory(), [], [], [], {}

        for k0 in COLLISIONAL_K0:
            cid, rid = f"coll:K{k0:.2f}", f"coll_ref:K{k0:.2f}"
            rec, rrec = by_id.get(cid), by_id.get(rid)
            if rec is None:
                issues.append(f"missing {cid}"); continue
            for tag, obj in ((cid, rec), (rid, rrec)):
                if obj is not None and "quality" in obj and not getattr(obj["quality"], "passed", True):
                    issues.append(f"{tag} failed VLB gates")
            if "fourier_error" in rec:
                err = math.inf if rec["fourier_error"] is None else float(rec["fourier_error"])
                dnum = math.inf if rec.get("delta_num", 0.0) is None else float(rec.get("delta_num", 0.0))
            else:
                Tb, excb = _score_T_slice(rec["ref_arrays"], rec["case"]["score_times"])
                fout = rec.get("fluid_output", {})
                err = _raw_temp_err(np.asarray(fout["T"], float), Tb, excb, guard) if fout.get("status") == "ok" else 1.0
                dnum = _raw_temp_err(_score_T_slice(rrec["ref_arrays"], rrec["case"]["score_times"])[0][:, ::2], Tb, excb, guard) if (rrec and "ref_arrays" in rrec) else 0.0
            coll_errs.append(err); coll_dnums.append(dnum)
            if not math.isfinite(err):
                issues.append(f"{cid} fourier_error non-finite")
            if not (math.isfinite(dnum) and dnum < floor):
                issues.append(f"{cid} delta_num={dnum:.4g} >= floor={floor}")
        for i in range(len(coll_errs) - 1):
            if not (math.isfinite(coll_errs[i]) and math.isfinite(coll_errs[i + 1]) and coll_errs[i] - coll_errs[i + 1] > 2.0 * max(coll_dnums[i], coll_dnums[i + 1])):
                issues.append(f"collisional drop[{i}] <= 2*delta_num")
        if coll_errs and not (math.isfinite(coll_errs[-1]) and coll_errs[-1] <= coll_lim):
            issues.append(f"e_Fourier(0.10)={coll_errs[-1]:.4g} > collisional_tol={coll_lim:.4g}")

        for sid in [f"linear:kl{kl:g}" for kl, _ in LINEAR_CASES] + [f"linear_ref:kl{kl:g}" for kl in LINEAR_REFINED_KL]:
            rec = by_id.get(sid)
            if rec is None:
                issues.append(f"missing {sid}"); continue
            if "quality" in rec and not getattr(rec["quality"], "passed", True):
                issues.append(f"{sid} failed VLB gates")
            if "linear_error" in rec:
                e = math.inf if rec["linear_error"] is None else float(rec["linear_error"])
            else:
                c = rec["case"]; prob, tout = c["problem"], np.asarray(c["score_times"], float)
                k, nu, eps, Nx = float(prob["profile"]["k"]), float(prob["nu0"]), float(prob["profile"]["eps"]), int(c["grid"]["shape"][0])
                Ts, _ = _score_T_slice(rec["ref_arrays"], c["score_times"])
                Th = np.array([2.0 * np.real(np.fft.fft(Ts[i])[1]) / Nx for i in range(len(tout))])
                tl = np.linspace(0.0, float(tout[-1]), 2001)
                e = float(np.max(np.abs(Th - np.interp(tout, tl, lt.linear_history(k, nu, eps, tl, N=500, poisson=True)[0].real))) / eps)
            sw_errs[sid] = e
            if not (math.isfinite(e) and e <= sw_lim):
                issues.append(f"{sid} linear_error={e:.4g} > {sw_lim}")

        kappa_dev = {f"z={z}": abs((1.0 - float(lt.kappa_static(z)[0])) / (z * z) - 1.0 / 3.0) for z in (0.01, 0.03)}
        issues.extend(f"kappa_static({k}) dev={v:.4g} >= 1e-3" for k, v in kappa_dev.items() if v >= 1e-3)
        return {
            "passed": not issues,
            "detail": "ok" if not issues else "; ".join(issues),
            "checks": {
                "collisional_errors": coll_errs,
                "collisional_delta_num": coll_dnums,
                "small_wave_errors": sw_errs,
                "kappa_static_dev": kappa_dev,
                "tolerances": {"collisional_tol": coll_lim, "small_wave_tol": sw_lim, "floor": floor, "frozen": frozen},
            },
        }

    def qualify_entry(self, entry_errors: dict[str, float], ref_errors: dict[str, float], protocol: dict | None = None) -> tuple[bool, dict[str, Any]]:
        proto = protocol or self.protocol
        tol, floor, by_case, ok = float(proto.get("collisional_tol", 0.03)), float(proto.get("floor", 0.005)), {}, True
        for name, ref_e in ref_errors.items():
            lim, ent = max(float(ref_e) + tol, floor), entry_errors.get(name)
            passed_c = ent is not None and math.isfinite(float(ent)) and float(ent) <= lim
            by_case[name] = {"entry": ent, "fourier": float(ref_e), "limit": lim, "passed": passed_c}
            ok = ok and passed_c
        return ok, {"collisional_tol": tol, "floor": floor, "by_case": by_case}
