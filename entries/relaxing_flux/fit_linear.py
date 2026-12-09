"""Fit the six constants of the reach operator to the exact static conductivity.

rho(z) = sum_m c_m (a_m z)^2 / (1 + (a_m z)^2),  z = k lambda,  static K(z) = 1 / (1 + rho(z)/3),
fitted to linear_theory.kappa_static on 0.01 <= z <= 30 (log residuals), with sum_m c_m a_m^2 = 1 exactly
(the second-order Chapman-Enskog term of the Dougherty operator).  Linear theory only, never kinetic runs.
Run, from the repository's top folder: python entries/relaxing_flux/fit_linear.py   (seconds)
"""
import os, sys, json
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../../organizers/code"))
from linear_theory import kappa_static

M, ZMIN, ZMAX = 3, 1e-2, 30.0


def rho(z, c, a):
    z = np.asarray(z, float)[..., None]
    return np.sum(c*(a*z)**2/(1 + (a*z)**2), -1)


def fit():
    """Returns (a, c) sorted by decreasing length a, and the largest relative static error on the band."""
    zs = np.logspace(np.log10(ZMIN), np.log10(ZMAX), 120)
    target = 3*(1/kappa_static(zs) - 1)

    def unpack(p):
        a, c = np.exp(p[:M]), np.exp(p[M:])
        return a, c/np.sum(c*a**2)                    # sum c a^2 = 1

    def res(p):
        a, c = unpack(p)
        return np.log(rho(zs, c, a)) - np.log(target)

    best = None
    for s in range(8):
        rng = np.random.default_rng(s)
        p0 = np.concatenate([np.linspace(0, -np.log(ZMAX), M) + rng.normal(0, .2, M), rng.normal(0, 1, M)])
        r = least_squares(res, p0)
        if best is None or r.cost < best.cost:
            best = r
    a, c = unpack(best.x)
    order = np.argsort(-a)
    a, c = a[order], c[order]
    zb = np.logspace(np.log10(ZMIN), np.log10(ZMAX), 200)
    rel = np.abs(1/(1 + rho(zb, c, a)/3) - kappa_static(zb))/kappa_static(zb)
    return a, c, float(rel.max())


if __name__ == "__main__":
    a, c, err = fit()
    print(json.dumps(dict(a=a.tolist(), c=c.tolist(), sum_c_a2=float(np.sum(c*a**2)), sum_c=float(c.sum()),
                          static_maxrel_band=err, band=[ZMIN, ZMAX]), indent=1))
