"""Vectorized rate() with identical mathematics to closure.py beside this file.

Subclasses KineticDeparture and keeps closure.py and heating.py byte-identical. Replaces per-stage
Python/NumPy overhead with compiled LAPACK dgtsv, normalized Hankel 3x3 projection with exact
Direct-solve fallback, half-grid padded upwind slices, single-expm1 Bernoulli, and fast aux_rhs.
"""
import numpy as np
from scipy.linalg.lapack import dgtsv
from closure import KineticDeparture, apply_flux

_ARANGE3 = np.arange(3)[:, None, None]


def bernoulli_pair(z):
    """Return (B(-z), B(z)) with one expm1 on |z| >= 0, matching closure.py:59-64 on every branch."""
    a = np.abs(z)
    small = a < 1e-5
    ac = np.minimum(a, 500.0)
    as_ = np.where(small, 1.0, ac)
    bm = np.where(small, 1.0 - 0.5 * ac + (ac * ac) * (1.0 / 12.0), as_ / np.expm1(as_))
    bp = bm + a
    pos = z >= 0.0
    return np.where(pos, bp, bm), np.where(pos, bm, bp)


class KineticDepartureFast(KineticDeparture):
    """Algebraically identical fast variant of KineticDeparture (NumPy + SciPy only, float64)."""
    name = "coarse kinetic solve, fast"

    def setup(self, grid, s):
        super().setup(grid, s)
        V = self.n_aux
        m = V // 2
        assert V % 2 == 0 and np.all(self.v[:m] < 0.0) and np.all(self.v[m:] > 0.0), "nodes must be symmetric nonzero"
        assert grid.Nx >= 2, "upwind stencil requires Nx >= 2"
        self._m, self._v, self._dv = m, self.v[:, None], self.dv[:, None]
        self._half_dv, self._inv_dv, self._inv_h = 0.5 * self._dv, 1.0 / self._dv, 1.0 / self.h
        self._tau_inv_dv = self.tau * self._inv_dv
        self._q_w = 0.5 * (self.dv * self.v**3)
        self._dx = grid.dx
        self._v_lo_6dx = self._v[:m] / (6.0 * grid.dx)
        self._v_hi_6dx = -self._v[m:] / (6.0 * grid.dx)
        self._alloc(grid.Nx)

    def _alloc(self, Nx):
        V, N = self.n_aux, self.n_aux * Nx
        self._nx = Nx
        self._gp = np.empty((V, Nx + 4))
        self._stream = np.empty((V, Nx))
        self._d_2d = np.empty((Nx, V))
        self._dl_2d = np.zeros((Nx, V))
        self._du_2d = np.zeros((Nx, V))
        self._d, self._dl, self._du = self._d_2d.ravel(), self._dl_2d.ravel()[1:], self._du_2d.ravel()[:-1]
        self._B_T = np.empty((2, Nx, V))
        self._B = self._B_T.reshape(2, N).T

    def heat_flux(self, grid, s, aux):
        q = self._q_w @ aux
        if self._est is not None and self._use_est():
            self._est.on_heat_flux(grid, s, q, self.tau)
        return q

    def aux_rhs(self, grid, s, aux):
        return self._rate_core(grid, s, aux, False)

    def rate(self, grid, s, g):
        return self._rate_core(grid, s, g, True)

    def _rate_core(self, grid, s, g, need_diag):
        V, Nx = g.shape
        if Nx != self._nx:
            assert Nx >= 2, "upwind stencil requires Nx >= 2"
            self._alloc(Nx)
        if grid.dx != self._dx:
            self._dx = grid.dx
            self._v_lo_6dx, self._v_hi_6dx = self._v[:self._m] / (6.0 * grid.dx), -self._v[self._m:] / (6.0 * grid.dx)

        v, dv, inv_h, tau = self._v, self._dv, self._inv_h, self.tau
        n, u, T, nu = s.n, s.u, s.T, s.nu
        if self._est is not None and self._use_est():
            H = self._est.value(s)
        elif callable(self.heating):
            H = self.heating(grid.x, s.t)
        else:
            H = 0.0 if self.heating is None else self.heating

        w = v - u
        w3 = w * w * w
        xi = w / np.sqrt(T)
        xi2 = xi * xi
        M = (n / np.sqrt(2.0 * np.pi * T)) * np.exp(-0.5 * xi2)
        ell = self._half_dv * w3

        # Normalized Hankel 3x3 projection with conditioning + scaled residual fallback to the direct solve
        dM = dv * M
        m0 = dM.sum(0)
        dM1 = dM * xi; m1 = dM1.sum(0)
        dM2 = dM1 * xi; m2 = dM2.sum(0)
        dM3 = dM2 * xi; m3 = dM3.sum(0)
        m4, m5 = (dM3 * xi).sum(0), (dM3 * xi2).sum(0)
        inv_m0 = 1.0 / np.where(m0 > 0.0, m0, 1.0)
        s1, s2, s3, s4 = m1 * inv_m0, m2 * inv_m0, m3 * inv_m0, m4 * inv_m0
        a00, a01, a02 = s2 * s4 - s3 * s3, s2 * s3 - s1 * s4, s1 * s3 - s2 * s2
        a11, a12, a22 = s4 - s2 * s2, s1 * s2 - s3, s2 - s1 * s1
        det = a00 + s1 * a01 + s2 * a02
        norm_S = np.maximum(np.maximum(1.0 + np.abs(s1) + np.abs(s2), np.abs(s1) + np.abs(s2) + np.abs(s3)), np.abs(s2) + np.abs(s3) + np.abs(s4))
        norm_A = np.maximum(np.maximum(np.abs(a00) + np.abs(a01) + np.abs(a02), np.abs(a01) + np.abs(a11) + np.abs(a12)), np.abs(a02) + np.abs(a12) + np.abs(a22))
        denom_rc = norm_S * norm_A
        cond_ok = (m0 > 0.0) & np.isfinite(det) & (denom_rc > 0.0) & (np.abs(det) >= 1e-4 * denom_rc)
        inv_det = 1.0 / np.where(cond_ok, det, 1.0)

        def project_p0(r0, r1, r2, y_fast, y_sub):
            n0, n1, n2 = r0 * inv_m0, r1 * inv_m0, r2 * inv_m0
            c0 = (a00 * n0 + a01 * n1 + a02 * n2) * inv_det
            c1 = (a01 * n0 + a11 * n1 + a12 * n2) * inv_det
            c2 = (a02 * n0 + a12 * n1 + a22 * n2) * inv_det
            e0, e1, e2 = np.abs(c0 + s1 * c1 + s2 * c2 - n0), np.abs(s1 * c0 + s2 * c1 + s3 * c2 - n1), np.abs(s2 * c0 + s3 * c1 + s4 * c2 - n2)
            rmax = np.maximum(np.maximum(np.abs(n0), np.abs(n1)), np.maximum(np.abs(n2), 1e-300))
            bad = (~cond_ok) | (~np.isfinite(c0)) | (~np.isfinite(c1)) | (~np.isfinite(c2)) | (np.maximum(np.maximum(e0, e1), e2) > 1e-12 * rmax)
            out = y_fast(c0, c1, c2)
            if np.any(bad):
                idx = np.flatnonzero(bad)
                pw = xi[:, idx] ** _ARANGE3
                wt, bs = dv * pw, M[:, idx] * pw
                yk = y_sub(idx)
                cf = np.linalg.solve(np.einsum("kjx,ljx->xkl", wt, bs), np.einsum("kjx,jx->xk", wt, yk)[..., None])[..., 0]
                out[:, idx] = yk - np.einsum("xl,ljx->jx", cf, bs)
            return out

        phi = project_p0(m3 - 3.0 * m1, m4 - 3.0 * m2, m5 - 3.0 * m3,
                         lambda c0, c1, c2: M * ((xi2 - 3.0) * xi - c0 - c1 * xi - c2 * xi2),
                         lambda idx: M[:, idx] * (xi[:, idx]**3 - 3.0 * xi[:, idx]))
        ell_phi = (ell * phi).sum(0)
        phih = phi / ell_phi

        # Chang-Cooper faces (single-expm1 Bernoulli) + half-grid periodic upwind streaming
        D = nu * T + H
        D_inv_h, h_over_D, drift = D * inv_h, self.h / D, nu * (self.vf - u)
        def faces(E):
            bn, bp = bernoulli_pair((drift + E) * h_over_D)
            return D_inv_h * bn, D_inv_h * bp
        cp, cm = faces(s.E)
        cp0, cm0 = faces(0.0) if np.any(s.E) else (cp, cm)
        dl_w = 0.5 * (w3[:-1] - w3[1:])
        r = (3.0 * nu) * ell; r[1:] += dl_w * cp0; r[:-1] -= dl_w * cm0

        gp, stream, m = self._gp, self._stream, self._m
        gp[:, 2:-2] = g; gp[:, :2] = g[:, -2:]; gp[:, -2:] = g[:, :2]
        stream[:m] = self._v_lo_6dx * (2.0 * gp[:m, 1:-3] + 3.0 * gp[:m, 2:-2] - 6.0 * gp[:m, 3:-1] + gp[:m, 4:])
        stream[m:] = self._v_hi_6dx * (2.0 * gp[m:, 3:-1] + 3.0 * gp[m:, 2:-2] - 6.0 * gp[m:, 1:-3] + gp[m:, :-4])
        source = -phih * (1.5 * n * T * grid.ddx(T))
        b = stream + apply_flux(cp, cm, dv, g) - phih * (r * g).sum(0) + source

        # Compiled block-diagonal LAPACK dgtsv on (I - tau L) + Sherman-Morrison + final P0(x)
        tid = self._tau_inv_dv
        self._d_2d[:] = 1.0
        self._d_2d[:, :-1] += (tid[:-1] * cm).T; self._d_2d[:, 1:] += (tid[1:] * cp).T
        self._du_2d[:, :-1] = -(tid[:-1] * cp).T; self._du_2d[:, -1] = 0.0
        self._dl_2d[:, 0] = 0.0; self._dl_2d[:, 1:] = -(tid[1:] * cm).T
        self._B_T[0] = b.T; self._B_T[1] = phih.T
        _, _, _, sol, info = dgtsv(self._dl, self._d, self._du, self._B, overwrite_dl=1, overwrite_d=1, overwrite_du=1, overwrite_b=1)
        if info != 0:
            raise np.linalg.LinAlgError(f"dgtsv failed with info={info}")
        y, z = sol[:, 0].reshape(Nx, V).T, sol[:, 1].reshape(Nx, V).T
        den = 1.0 + tau * (r * z).sum(0)
        x = y - z * (tau * (r * y).sum(0) / den)

        dvx = dv * x; rx0 = dvx.sum(0); dvx1 = dvx * xi; rx1 = dvx1.sum(0); rx2 = (dvx1 * xi).sum(0)
        G = project_p0(rx0, rx1, rx2, lambda c0, c1, c2: x - M * (c0 + c1 * xi + c2 * xi2), lambda idx: x[:, idx])
        G += phih * (ell * (x - G)).sum(0)
        if not need_diag:
            return G
        return G, dict(x=x, ell=ell, phih=phih, r=r, den=den, stream=stream.copy(), source=source,
                       cp=cp, cm=cm, cp0=cp0, cm0=cm0, M=M, H=H, scale=3.0 * n * (T * np.sqrt(T)) / ell_phi)
