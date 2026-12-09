"""Symmetric locally-frozen-rate six-moment chain with a dissipative learned cut-off."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from scipy.linalg import solveh_banded
from moments3 import Closure

DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "weights.npz"
SQRT_FACT_345 = (math.sqrt(6.0), math.sqrt(24.0), math.sqrt(120.0))


def _minmod(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.where(a * b > 0.0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)


def solve_cyclic_spd_tridiag(c_face: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve (I + D_+^T diag(c_face) D_+) y = rhs on a periodic grid via solveh_banded + Sherman-Morrison."""
    n = c_face.shape[0]
    ab = np.zeros((2, n), dtype=np.float64)
    ab[1] = 1.0 + np.roll(c_face, 1) + c_face
    gamma = float(c_face[-1])
    ab[1, 0] -= gamma
    ab[1, -1] -= gamma
    ab[0, 1:] = -c_face[:-1]
    b_mat = np.zeros((n, 2), dtype=np.float64)
    b_mat[:, 0] = rhs
    b_mat[0, 1], b_mat[-1, 1] = 1.0, -1.0
    sol = solveh_banded(ab, b_mat, lower=False, overwrite_ab=True, overwrite_b=True, check_finite=False)
    y, z = sol[:, 0], sol[:, 1]
    return y - (gamma * (y[0] - y[-1]) / (1.0 + gamma * (z[0] - z[-1]))) * z


def fast_bipartite_speed_bound(beta: np.ndarray) -> np.ndarray:
    """Closed-form Gershgorin bound on lambda_max(J(beta)) via bipartite M_even / M_odd split."""
    d0, d1, d2, d3, d4 = np.ones_like(beta), 2.0 * np.ones_like(beta), 3.0 * beta, 4.0 * beta * beta, 5.0 * beta * beta
    o01, o12, o23, o34 = np.sqrt(d0 * d1), np.sqrt(d1 * d2), np.sqrt(d2 * d3), np.sqrt(d3 * d4)
    g_even = np.maximum(d0 + o01, np.maximum(d1 + d2 + o01 + o23, d3 + d4 + o23))
    g_odd = np.maximum(d0 + d1 + o12, np.maximum(d2 + d3 + o12 + o34, d4 + o34))
    return np.sqrt(np.minimum(g_even, g_odd))


def _load_weights(weights_path: Path | str | None, weights_dict: dict | None) -> dict:
    if weights_dict is not None:
        return weights_dict
    p = Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _logcosh(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(x, -x) - math.log(2.0)


class Backbone(Closure):
    """Standalone zero-ML symmetric six-moment control with locally frozen t=0 nu_ref(x)."""

    name = "six-moment chain, backbone"
    n_aux = 3

    def __init__(self, weights_path: Path | str | None = None, weights_dict: dict | None = None,
                 ref_scales: dict | None = None):
        d = _load_weights(weights_path, weights_dict)
        if int(np.asarray(d["format_version"]).item()) != 2 or str(np.asarray(d["nu_ref_mode"]).item()) != "local_t0":
            raise ValueError("weights.npz must have format_version==2 and nu_ref_mode=='local_t0'")
        self.w_g = np.asarray(d["w_g"], dtype=np.float64)
        self.alpha_g = np.asarray(d["alpha_g"], dtype=np.float64)
        self.alpha_rk3_safe = float(np.asarray(d["alpha_rk3_safe"], dtype=np.float64).item())
        self.alpha_rk3_comb = float(np.asarray(d["alpha_rk3_comb"], dtype=np.float64).item())
        self.cfl_aux, self.ref_scales = 0.35, ref_scales
        self.nu_ref: np.ndarray | None = None
        self.sqrt_nu_ref: np.ndarray | None = None
        self.s_refs: tuple[float, float, float] = (1.0, 1.0, 1.0)
        self.T_ref: float = 1.0

    def init_aux(self, grid, s):
        return np.zeros((3, grid.Nx), dtype=np.float64)

    def setup(self, grid, s):
        if self.ref_scales is not None and "nu_ref" in self.ref_scales:
            nr = np.maximum(np.broadcast_to(np.asarray(self.ref_scales["nu_ref"], dtype=np.float64), (grid.Nx,)).copy(), 1e-30)
        else:
            nr = np.maximum(np.asarray(s.nu, dtype=np.float64), 1e-30).copy()
        self.nu_ref, self.sqrt_nu_ref = nr, np.sqrt(nr)
        if self.ref_scales is not None and "s_ref" in self.ref_scales:
            self.s_refs = tuple(max(float(v), 1e-30) for v in self.ref_scales["s_ref"])
        else:
            self.s_refs = tuple(max(float(np.max(s.n * (s.T ** (k / 2.0)) / sf)), 1e-30) for k, sf in zip((3, 4, 5), SQRT_FACT_345))
        self.T_ref = max(float(self.ref_scales["T_ref"]) if (self.ref_scales and "T_ref" in self.ref_scales) else float(np.max(s.T)), 1e-30)

    def _ensure_setup(self, grid, s) -> None:
        if self.nu_ref is None or self.nu_ref.shape[0] != grid.Nx:
            self.setup(grid, s)

    def _beta(self, s) -> np.ndarray:
        assert self.nu_ref is not None
        return self.nu_ref / np.maximum(s.nu, 1e-30)

    def heat_flux(self, grid, s, aux):
        return 3.0 * aux[0]

    def _tail_damper_spd(self, grid, s, f5: np.ndarray) -> np.ndarray:
        assert self.sqrt_nu_ref is not None
        v = self.sqrt_nu_ref * f5
        lam2 = s.lam * s.lam
        lam2_r = np.roll(lam2, -1)
        lam2_h = 2.0 * lam2 * lam2_r / np.maximum(lam2 + lam2_r, 1e-30)
        inv_dx2 = 1.0 / (grid.dx * grid.dx)
        acc = np.zeros_like(f5)
        for wg, ag in zip(self.w_g, self.alpha_g):
            a2 = ag * ag
            acc += (wg / a2) * (v - solve_cyclic_spd_tridiag(a2 * inv_dx2 * lam2_h, v))
        return self.sqrt_nu_ref * acc

    def _cell_wave_speed(self, s, beta: np.ndarray) -> np.ndarray:
        return np.abs(s.u) + fast_bipartite_speed_bound(beta) * np.sqrt(s.T)

    def _head_terms(self, f4: np.ndarray, f5: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z = np.zeros_like(f4)
        return z, z, z

    def _extra_damp_rates(self) -> tuple[float, float]:
        return 0.0, 0.0

    def aux_rhs(self, grid, s, aux):
        self._ensure_setup(grid, s)
        n, u, p, T, nu = s.n, s.u, s.p, s.T, s.nu
        f3, f4, f5 = aux[0], aux[1], aux[2]
        beta = self._beta(s)
        W = np.vstack([u, f3, f4, f5])
        dW = _minmod(W - np.roll(W, 1, axis=1), np.roll(W, -1, axis=1) - W)
        WL, WR = W + 0.5 * dW, np.roll(W - 0.5 * dW, -1, axis=1)
        FL = np.vstack([WL[0] * WL[1], WL[0] * WL[2], WL[0] * WL[3]])
        FR = np.vstack([WR[0] * WR[1], WR[0] * WR[2], WR[0] * WR[3]])
        a_cell = self._cell_wave_speed(s, beta)
        a_face = np.maximum(a_cell, np.roll(a_cell, -1))
        F_face = 0.5 * (FL + FR) - 0.5 * a_face[None, :] * (WR[1:4] - WL[1:4])
        div_adv = (F_face - np.roll(F_face, 1, axis=1)) / grid.dx
        u_face = 0.5 * (WL[0] + WR[0])
        du_m = (u_face - np.roll(u_face, 1)) / grid.dx
        dT, df3, df4, df5 = grid.ddx(T), grid.ddx(f3), grid.ddx(f4), grid.ddx(f5)
        r4, r5, F_th = self._head_terms(f4, f5)
        dF_th = grid.ddx(F_th) if np.any(F_th != 0.0) else 0.0
        rhs3 = -div_adv[0] + f3 * du_m - beta * (4.0 * df4 + 0.5 * p * dT + 3.0 * nu * f3)
        rhs4 = -div_adv[1] + f4 * du_m - beta * (5.0 * df5 + T * df3 + 4.0 * nu * f4) - r4
        rhs5 = -div_adv[2] + f5 * du_m - beta * (T * df4 + dF_th + 5.0 * nu * f5) - r5 - self._tail_damper_spd(grid, s, f5)
        return np.vstack([rhs3, rhs4, rhs5])

    def dt_limit(self, grid, s):
        self._ensure_setup(grid, s)
        assert self.nu_ref is not None
        beta = self._beta(s)
        a_max = float(np.max(self._cell_wave_speed(s, beta)))
        dt_adv = self.cfl_aux * grid.dx / max(a_max, 1e-30)
        z2 = (s.lam / grid.dx) ** 2
        tf = np.sum(8.0 * self.w_g[:, None] * z2[None, :] / (1.0 + 8.0 * (self.alpha_g[:, None] ** 2) * z2[None, :]), axis=0)
        w4_sq, w5_sq = self._extra_damp_rates()
        r_max = float(np.max(np.maximum(3.0, np.maximum(4.0 + w4_sq, 5.0 + w5_sq + tf)) * self.nu_ref))
        dt_damp = self.alpha_rk3_safe / max(r_max, 1e-30)
        dt_comb = self.alpha_rk3_comb / max(2.0 * a_max / grid.dx + r_max, 1e-30)
        dt_pois = (0.20 / math.sqrt(float(np.max(s.n)))) if grid.field == "poisson" else np.inf
        e_rate = float(np.max(np.abs(s.E) / np.sqrt(s.T)))
        return min(dt_adv, dt_damp, dt_comb, dt_pois, 0.25 / e_rate if e_rate > 0.0 else np.inf)


class LearnedChain(Backbone):
    """Backbone plus 12-weight (H=2) S0-dissipative cut-off on f4 and f5 (R_{theta,3} === 0)."""

    name = "six-moment chain, learned cut-off"

    def __init__(self, weights_path: Path | str | None = None, weights_dict: dict | None = None,
                 ref_scales: dict | None = None):
        d = _load_weights(weights_path, weights_dict)
        super().__init__(weights_dict=d, ref_scales=ref_scales)
        self.W_max_sq = np.asarray(d["W_max_sq"], dtype=np.float64)
        self.C_max = float(np.asarray(d["C_max"], dtype=np.float64).item())
        self.a_bounds = np.asarray(d["a_bounds"], dtype=np.float64)
        self.w_d = np.asarray(d["w_d"], dtype=np.float64)
        self.a_d = np.asarray(d["a_d"], dtype=np.float64)
        self.c_f = np.asarray(d["c_f"], dtype=np.float64)
        self.a_f = np.asarray(d["a_f"], dtype=np.float64)
        if np.any(self.a_d <= 0.0) or np.any(self.a_f <= 0.0):
            raise ValueError("a_d and a_f must be strictly positive")
        if (float(np.sum(self.w_d[0] ** 2)) > float(self.W_max_sq[0]) + 1e-12
                or float(np.sum(self.w_d[1] ** 2)) > float(self.W_max_sq[1]) + 1e-12
                or float(np.sum(np.abs(self.c_f))) > self.C_max + 1e-12):
            raise ValueError("LearnedChain weights exceed certified bounds")
        self.has_head = bool(np.any(self.w_d != 0.0) or np.any(self.c_f != 0.0))

    def _cell_wave_speed(self, s, beta: np.ndarray) -> np.ndarray:
        base = super()._cell_wave_speed(s, beta)
        c_l1 = float(np.sum(np.abs(self.c_f)))
        return base if c_l1 == 0.0 else base + beta * (c_l1 * math.sqrt(self.T_ref))

    def _extra_damp_rates(self) -> tuple[float, float]:
        return float(np.sum(self.w_d[0] ** 2)), float(np.sum(self.w_d[1] ** 2))

    def _head_terms(self, f4: np.ndarray, f5: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.has_head:
            return super()._head_terms(f4, f5)
        assert self.nu_ref is not None
        x4, x5 = f4 / self.s_refs[1], f5 / self.s_refs[2]
        r4 = sum((wj * wj) * (x4 - np.tanh(aj * x4) / aj) for wj, aj in zip(self.w_d[0], self.a_d[0])) * (self.nu_ref * self.s_refs[1])
        r5 = sum((wj * wj) * (x5 - np.tanh(aj * x5) / aj) for wj, aj in zip(self.w_d[1], self.a_d[1])) * (self.nu_ref * self.s_refs[2])
        F_th = sum(cj * (_logcosh(aj * x5) / aj) for cj, aj in zip(self.c_f, self.a_f)) * (math.sqrt(self.T_ref) * self.s_refs[2])
        return r4, r5, F_th
