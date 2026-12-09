"""Coarse kinetic solve: a small kinetic solve for the departure from equilibrium.

The fluid code keeps n, u, T.  This closure carries g = f - M, the departure of the electron
distribution from the Maxwellian M of the fluid's own n, u, T, on a few tens of fixed velocity
nodes, advances it with the kinetic equation of vlb.py and returns its heat flux.  Nothing is
fitted.

    dg/dt + v dg/dx = d/dv[(nu w + E) g + (nu T + H) dg/dv] - M He3(xi) T_x/(2 sqrt T)
                      + M (xi^2 - 1) q_x/(n T),      w = v - u,  xi = w/sqrt(T),  q = 1/2 int w^3 g dv

Memory fields: the node values g_j(x), V of them (n_aux is 1 before setup and V after it).
The rate returned to the fluid code is  G = P (I - tau L')^-1 [ -v D_x g + L' g + S ]:
  D_x  third-order upwind difference in space;
  L    the velocity operator, Chang-Cooper exponentially fitted flux (tridiagonal);
  L'   L plus one rank-one term that makes the collisions damp the heat flux at exactly 3 nu;
  S    the Maxwellian's source, with the exact heat-flux production -(3/2) n T T_x;
  P    removes the sums of weight 1, v, v^2 and leaves the heat flux unchanged;
  tau  dx over the largest node speed.  dt_limit returns tau, or less where the electric field is
       so strong that it would move g across half the smallest velocity cell in one step.
"""
import numpy as np
from moments3 import Closure
from heating import HeatingEstimator


def nodes(sigma_c, sigma_h, beta, reach=8.0, tails=False):
    """Velocity nodes and weights for thermal speeds sigma_c (coldest) and sigma_h (hottest).

    Cell faces at +-v(i eta_max/m), i = 0..m, with m = eta_max rounded up and the last face at
    reach*sigma_h.  A node is the centre of its cell, its weight the cell's width.  The map v(eta):
      first map (tails=False): sigma_c sinh(beta eta) up to sigma_h, then a straight line of slope
        beta sqrt(sigma_c^2 + sigma_h^2); the spacing is beta*sigma_c at v = 0 and grows as
        beta*sqrt(sigma_c^2 + v^2) up to sigma_h;
      second map (tails=True: it resolves the tail of every plasma between
        the coldest and the hottest): spacing beta*sigma_c out to 3 sigma_c, growing as beta*v/3
        up to 3 sigma_h, beta*sigma_h beyond; (reach + 3 ln(sigma_h/sigma_c))/beta cells a side.
    Returns (v, dv), 2m values each, symmetric about v = 0."""
    vmax = reach*sigma_h
    if tails:
        e1 = 3/beta
        e2 = e1 + 3/beta*np.log(sigma_h/sigma_c)
        eta_max = e2 + (reach - 3)/beta
        def v_of(e):
            return np.where(e <= e1, beta*sigma_c*e, np.where(
                e <= e2, 3*sigma_c*np.exp(beta*(np.minimum(e, e2) - e1)/3), 3*sigma_h + beta*sigma_h*(e - e2)))
    else:
        slope = beta*np.hypot(sigma_c, sigma_h)
        eta_h = np.arcsinh(sigma_h/sigma_c)/beta
        eta_max = eta_h + (vmax - sigma_h)/slope
        def v_of(e):
            return np.where(e <= eta_h, sigma_c*np.sinh(beta*np.minimum(e, eta_h)), sigma_h + (e - eta_h)*slope)
    m = int(np.ceil(eta_max - 1e-12))
    f = v_of(np.arange(m + 1)*eta_max/m)
    f[-1] = vmax
    faces = np.concatenate([-f[:0:-1], f])
    return 0.5*(faces[1:] + faces[:-1]), np.diff(faces)


def bernoulli(z):
    """B(z) = z/(exp(z) - 1), with its series near 0 and its limits for large |z|."""
    zc = np.clip(z, -500.0, 500.0)
    small = np.abs(zc) < 1e-5
    zs = np.where(small, 1.0, zc)
    return np.where(small, 1 - zc/2 + zc*zc/12, np.where(z < -500.0, -z, zs/np.expm1(zs)))


def apply_flux(cp, cm, dv, y):
    """The flux-form operator: (F_{j+1/2} - F_{j-1/2})/dv_j with F_{j+1/2} = cp_j y_{j+1} - cm_j y_j
    and zero flux at the two ends."""
    F = cp*y[1:] - cm*y[:-1]
    out = np.zeros_like(y)
    out[:-1] += F
    out[1:] -= F
    return out/dv


def thomas(lo, di, up, rhs):
    """Tridiagonal solve along the node axis, one elimination for all right-hand sides.
    lo, di, up: (V, Nx) (lo[0] and up[-1] unused); rhs: (k, V, Nx)."""
    V = di.shape[0]
    c, d = np.empty_like(di), rhs.copy()
    c[0] = up[0]/di[0]
    d[:, 0] /= di[0]
    for j in range(1, V):
        den = di[j] - lo[j]*c[j - 1]
        c[j] = up[j]/den
        d[:, j] = (d[:, j] - lo[j]*d[:, j - 1])/den
    for j in range(V - 2, -1, -1):
        d[:, j] -= c[j]*d[:, j + 1]
    return d


class KineticDeparture(Closure):
    """beta: the one resolution number (node spacing over thermal speed); reach: last face in
    hottest thermal speeds; courant: tau*(largest node speed)/dx, and the same number for the
    field's shift of g per step over half the smallest cell; heating: "estimate" to read H(x) from
    two consecutive SSP-RK3 stages via HeatingEstimator (default), callable/array/number when
    known, or None for H = 0; sigma: (sigma_c, sigma_h) for the tests, None to take them from the
    starting state; tails: the second node map."""
    name = "coarse kinetic solve"
    n_aux = 1

    def __init__(self, beta=0.6, reach=8.0, courant=1.0, heating="estimate", sigma=None, tails=True):
        self.beta, self.reach, self.courant, self.heating, self.sigma, self.tails = beta, reach, courant, heating, sigma, tails
        self._est = None

    def _use_est(self):
        return isinstance(self.heating, str) and self.heating == "estimate"

    def setup(self, grid, s):
        sc, sh = self.sigma or (np.sqrt(s.T.min()), np.sqrt(s.T.max()))
        self.v, self.dv = nodes(sc, sh, self.beta, self.reach, self.tails)
        self.n_aux = len(self.v)
        self.tau = self.courant*grid.dx/self.v[-1]
        self.h = np.diff(self.v)[:, None]
        self.vf = 0.5*(self.v[1:] + self.v[:-1])[:, None]
        self._est = HeatingEstimator() if self._use_est() else None

    def init_aux(self, grid, s):
        return np.zeros((self.n_aux, grid.Nx))

    def dt_limit(self, grid, s):
        """tau, and no more than the time in which the field moves g across half the smallest cell
        (the organizers' fluid code itself fails when a strong field changes u by about a cold
        thermal speed in one step; on quasi-neutral cases this limit is far above tau)."""
        if self._est is not None and self._use_est():
            self._est.on_dt_limit()
        return min(self.tau, 0.5*self.courant*self.dv.min()/max(np.abs(s.E).max(), 1e-300))

    def heat_flux(self, grid, s, aux):
        q = 0.5*(self.dv*self.v**3) @ aux
        if self._est is not None and self._use_est():
            self._est.on_heat_flux(grid, s, q, self.tau)
        return q

    def aux_rhs(self, grid, s, aux):
        return self.rate(grid, s, aux)[0]

    def rate(self, grid, s, g):
        """G and, for the tests and diagnostics, the pieces it is made of."""
        v, dv, tau = self.v[:, None], self.dv[:, None], self.tau
        n, u, T, nu = s.n, s.u, s.T, s.nu
        if self._est is not None and self._use_est():
            H = self._est.value(s)
        elif callable(self.heating):
            H = self.heating(grid.x, s.t)
        else:
            H = 0.0 if self.heating is None else self.heating
        w = v - u
        xi = w/np.sqrt(T)
        M = n/np.sqrt(2*np.pi*T)*np.exp(-0.5*xi**2)
        ell = 0.5*dv*w**3                                    # heat flux of a vector y: sum(ell*y)

        # P0: remove the three sums by a combination M (a + b xi + c xi^2)
        powers = xi**np.arange(3)[:, None, None]
        basis, weights = M*powers, dv*powers
        gram = np.einsum("kjx,ljx->xkl", weights, basis)

        def p0(y):
            c = np.linalg.solve(gram, np.einsum("kjx,jx->xk", weights, y)[..., None])[..., 0]
            return y - np.einsum("xl,ljx->jx", c, basis)

        phi = p0(M*(xi**3 - 3*xi))                            # the shape that carries the heat flux
        phih = phi/(ell*phi).sum(0)                          # scaled to unit heat flux

        # Chang-Cooper faces of L (with the field) and L0 (without it)
        D = nu*T + H
        drift = nu*(self.vf - u)

        def faces(E):
            z = (drift + E)*self.h/D
            return D/self.h*bernoulli(-z), D/self.h*bernoulli(z)

        cp, cm = faces(s.E)
        cp0, cm0 = faces(0.0) if np.any(s.E) else (cp, cm)
        dl = 0.5*(w[:-1]**3 - w[1:]**3)
        r = 3*nu*ell                                         # r.y = ell(L0 y) + 3 nu ell(y)
        r[1:] += dl*cp0
        r[:-1] -= dl*cm0

        # the bracket: streaming, velocity operator with the rank-one term, source
        up = (2*np.roll(g, -1, 1) + 3*g - 6*np.roll(g, 1, 1) + np.roll(g, 2, 1))/(6*grid.dx)
        dn = -(2*np.roll(g, 1, 1) + 3*g - 6*np.roll(g, -1, 1) + np.roll(g, -2, 1))/(6*grid.dx)
        stream = -v*np.where(v > 0, up, dn)
        source = -phih*1.5*n*T*grid.ddx(T)
        b = stream + apply_flux(cp, cm, dv, g) - phih*(r*g).sum(0) + source

        # (I - tau L') x = b by Sherman-Morrison on the tridiagonal I - tau L
        lo, di, hi = np.zeros_like(M), np.ones_like(M), np.zeros_like(M)
        di[:-1] += tau*cm/dv[:-1]
        di[1:] += tau*cp/dv[1:]
        hi[:-1] = -tau*cp/dv[:-1]
        lo[1:] = -tau*cm/dv[1:]
        y, z = thomas(lo, di, hi, np.array([b, phih]))
        den = 1 + tau*(r*z).sum(0)
        x = y - z*tau*(r*y).sum(0)/den

        G = p0(x)
        G += phih*(ell*(x - G)).sum(0)                       # P leaves the heat flux unchanged
        return G, dict(x=x, ell=ell, phih=phih, r=r, den=den, stream=stream, source=source,
                       cp=cp, cm=cm, cp0=cp0, cm0=cm0, M=M, H=H,
                       scale=3*n*T**1.5/(ell*phi).sum(0))
