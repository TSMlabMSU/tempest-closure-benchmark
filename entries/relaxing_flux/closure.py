"""Relaxing heat-flux field with a reach operator in collision depth.

The exact third-moment equation (as closures.Grad4) with the
unknown fourth-moment transport replaced by a relaxation of q toward smoothed copies of itself:

    dq/dt = -d(u q)/dx - 3 q du/dx - (3/2) w p dT/dx - 3 nu q - nu sum_m c_m (q - S_m q),
    S_m = (nu - a_m^2 d/dx (theta/nu) d/dx)^-1 nu        (one periodic tridiagonal solve each),

q = 0 at the start (exact from a Maxwellian).  theta is the carriers' temperature: T (rule L) or the source rule
theta(x) = max_x' T(x') exp(-(|tau(x) - tau(x')| / (b sqrt T(x')))^4), tau = int nu dx (rule S).  The six constants
come from linear theory only (fit_linear.py).  NumPy and SciPy only; runs in the organizers' harness unchanged.
"""
import numpy as np
from scipy.linalg import solve_banded
from moments3 import Closure

# fit_linear.py, sorted by decreasing length; sum c a^2 = 1 (tests.py checks them against a fresh fit)
A = np.array([0.5972508404160931, 0.16781855571600696, 0.029655416172717185])
C = np.array([1.7462230868416655, 10.396162279029264, 95.87816005279657])


def _cyclic_solve(lo, di, up, rhs):
    """Solve the periodic tridiagonal system lo[i] y[i-1] + di[i] y[i] + up[i] y[i+1] = rhs[i] (Sherman-Morrison)."""
    n = len(di)
    gamma = -di[0]
    d = di.copy(); d[0] -= gamma; d[-1] -= lo[0]*up[-1]/gamma
    ab = np.zeros((3, n)); ab[0, 1:] = up[:-1]; ab[1] = d; ab[2, :-1] = lo[1:]
    u = np.zeros(n); u[0] = gamma; u[-1] = up[-1]
    y, z = solve_banded((1, 1), ab, np.column_stack([rhs, u])).T
    vy = y[0] + lo[0]*y[-1]/gamma
    vz = z[0] + lo[0]*z[-1]/gamma
    return y - z*vy/(1 + vz)


class RelaxingFlux(Closure):
    """Version L: one flux field, carriers at the local temperature."""
    name = "Relaxing flux, local reach"
    rule, b, shares = "local", 3.0, (1.0,)      # shares: source weight of each field (sum 1)
    cfl, decay_factor = 0.4, 1.2

    @property
    def n_aux(self):
        return len(self.shares)

    def rules(self):
        return [self.rule]*len(self.shares)

    def theta(self, g, s, rule):
        if rule == "local":
            return s.T
        nu = s.nu
        tau = np.concatenate([[0.0], np.cumsum(0.5*(nu + np.roll(nu, -1))*g.dx)])
        total, tau = tau[-1], tau[:-1]
        d = np.abs(tau[:, None] - tau[None, :])
        d = np.minimum(d, total - d)                       # periodic collision depth between nodes
        r = d/(self.b*np.sqrt(s.T)[None, :])               # column x' is the source
        w = np.where(r < 1.9, np.exp(-np.minimum(r, 1.9)**4), 0.0)
        return np.max(s.T[None, :]*w, axis=1)

    def _faces(self, g, s, th):
        k = th/s.nu
        return 0.5*(k + np.roll(k, -1))                    # (theta/nu) at face i+1/2

    def reach(self, g, s, q, th):
        """nu sum_m c_m (q - S_m q)."""
        kf = self._faces(g, s, th)
        out = np.zeros_like(q)
        for a, c in zip(A, C):
            w = a*a*kf/g.dx**2                              # face coefficient of -a^2 d/dx k d/dx
            wm = np.roll(w, 1)                              # face i-1/2
            y = _cyclic_solve(-wm, s.nu + w + wm, -w, s.nu*q)
            out += c*(q - y)
        return s.nu*out

    def init_aux(self, g, s):
        return np.zeros((self.n_aux, g.Nx))

    def heat_flux(self, g, s, aux):
        return aux.sum(axis=0)

    def aux_rhs(self, g, s, aux):
        dTdx, dudx = g.ddx(s.T), g.ddx(s.u)
        out = np.empty_like(aux)
        for j, (f, rule) in enumerate(zip(self.shares, self.rules())):
            q = aux[j]
            out[j] = (-g.ddx(s.u*q) - 3*q*dudx - 1.5*f*s.p*dTdx - 3*s.nu*q
                      - self.reach(g, s, q, self.theta(g, s, rule)))
        return out

    def decay_bound(self, g, s, th):
        """Certified upper bound on the largest eigenvalue of D = nu (3 + sum c (1 - S))."""
        kf = self._faces(g, s, th)
        tot = 3.0
        for a, c in zip(A, C):
            ell = 2*a*a/g.dx**2*(kf + np.roll(kf, 1))
            tot = tot + c*ell/(s.nu + ell)
        return float(np.max(s.nu*tot))

    def dt_limit(self, g, s):
        dt = np.inf
        for rule in set(self.rules()):
            th = self.theta(g, s, rule)
            dt = min(dt, self.cfl*g.dx/np.max(np.abs(s.u) + 3*np.sqrt(th)),
                     self.decay_factor/self.decay_bound(g, s, th))
        return dt


class RelaxingS3(RelaxingFlux):
    """Version S(3): carriers' temperature by the source rule, launch speed 3 thermal speeds."""
    name, rule, b = "Relaxing flux, source reach b=3", "source", 3.0


class RelaxingS2(RelaxingS3):
    name, b = "Relaxing flux, source reach b=2", 2.0


class RelaxingS4(RelaxingS3):
    name, b = "Relaxing flux, source reach b=4", 4.0


class TwoCarrier(RelaxingFlux):
    """Two carriers: near field (theta = T) and far field (source rule), source weights 1 - f and f.
    b and f are set by subclasses."""
    name, b, f = "Relaxing flux, two carriers", 3.0, 0.3

    @property
    def shares(self):
        return (1.0 - self.f, self.f)

    def rules(self):
        return ["local", "source"]


class RelaxingFluxRepaired(RelaxingFlux):
    """Variant: the factor of the decay bound in dt_limit lowered from 1.2 to 0.6."""
    name, decay_factor = "Relaxing flux, local reach, repaired step", 0.6


class RelaxingS3Repaired(RelaxingS3):
    """The same variant of S(3)."""
    name, decay_factor = "Relaxing flux, source reach b=3, repaired step", 0.6


# Two-carrier definitions: b = 2 or 4, far share f = 0.3 or 0.6.
class TwoCarrierB2F03(TwoCarrier):
    name, b, f = "Relaxing flux, two carriers b=2 f=0.3", 2.0, 0.3


class TwoCarrierB2F06(TwoCarrier):
    name, b, f = "Relaxing flux, two carriers b=2 f=0.6", 2.0, 0.6


class TwoCarrierB4F03(TwoCarrier):
    name, b, f = "Relaxing flux, two carriers b=4 f=0.3", 4.0, 0.3


class TwoCarrierB4F06(TwoCarrier):
    name, b, f = "Relaxing flux, two carriers b=4 f=0.6", 4.0, 0.6


# The same variant (factor of dt_limit 0.6 instead of 1.2) for every other definition.
for _base in (RelaxingS2, RelaxingS4, TwoCarrierB2F03, TwoCarrierB2F06, TwoCarrierB4F03, TwoCarrierB4F06):
    globals()[_base.__name__ + "Repaired"] = type(_base.__name__ + "Repaired", (_base,),
                                                  dict(name=_base.name + ", repaired step", decay_factor=0.6))
del _base
