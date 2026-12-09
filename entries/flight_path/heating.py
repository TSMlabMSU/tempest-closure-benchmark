"""Heating-rate estimator from consecutive SSP-RK3 stages.

Recovers H(x) by comparing the stage-2 energy state U1 = U0 + dt * rhs(U0) with the energy RHS
without heating from the solver's MUSCL (MC limiter) + Rusanov flux (the same scheme as
organizers/code/moments3.py lines 79 and 108-122).  Depends on this solver's
flux and stage order.
"""
import numpy as np


def energy_rhs(grid, s, q):
    """Energy RHS without heating (moments3.py lines 79, 108-122)."""
    W = np.array([s.n, s.u, s.p])
    al, ar = W - np.roll(W, 1, axis=1), np.roll(W, -1, axis=1) - W
    from moments3 import _limiter; dW = _limiter(al, ar)    # the organizers' MC limiter, from their moments3.py
    WL, WR = W + 0.5*dW, np.roll(W - 0.5*dW, -1, axis=1)
    EL, ER = 0.5*WL[0]*WL[1]**2 + 0.5*WL[2], 0.5*WR[0]*WR[1]**2 + 0.5*WR[2]
    FL, FR = (EL + WL[2])*WL[1], (ER + WR[2])*WR[1]
    spd = np.maximum(np.abs(WL[1]) + np.sqrt(3*WL[2]/WL[0]), np.abs(WR[1]) + np.sqrt(3*WR[2]/WR[0]))
    F2 = 0.5*(FL + FR) - 0.5*spd*(ER - EL) + 0.5*(q + np.roll(q, -1))
    return -(F2 - np.roll(F2, 1))/grid.dx - s.n*s.u*s.E


class HeatingEstimator:
    """Two-stage SSP-RK3 heating estimator: armed by dt_limit, reads stages 1 and 2 only."""

    def __init__(self):
        self.H, self._next_H, self._armed, self._s0 = 0.0, 0.0, 0, None

    def on_dt_limit(self):
        self.H = self._next_H
        self._armed = 1

    def on_heat_flux(self, grid, s, q, tau):
        if self._armed == 1:
            self._s0 = (0.5*s.n*s.u**2 + 0.5*s.p, energy_rhs(grid, s, q), s.n, s.t)
            self._armed = 2
        elif self._armed == 2:
            W0, dW0, n0, t0 = self._s0
            dt = s.t - t0
            if dt > 0.0:
                self._armed = 0
                if dt >= 0.01*tau:
                    est = ((0.5*s.n*s.u**2 + 0.5*s.p - W0)/dt - dW0)/n0
                    if np.all(np.isfinite(est)):
                        self._next_H = est

    def value(self, s):
        return np.maximum(self.H, -0.5*s.nu*s.T)
