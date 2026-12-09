"""Entry `flightpath`: the fourth moment of the heat-flux equation as an integral over the fluid's own past along
electron flight paths.  Definition, settings and limits: CARD.md beside this file.

Model.  Write f = local Maxwellian + g.  With the three fluid equations, g obeys the kinetic equation of vlb.py
(linear in g once n, u, T are given) with the source

    S = f_eq [ He3(z) a3 + He2(z) a2 ],   a3 = -dT/dx / (2 sqrt T),   a2 = dq/dx / (n T),   z = (v - u)/sqrt T

(the flow gradient and the heating cancel out of it), so g(t) is the sum over all earlier sources carried by the
propagator of the collision operator.  For a constant rate nu and a bath uniform in space that propagator is a
Gaussian in (x, v): drag toward the bath's flow, velocity diffusion nu T + H, free flight.  Where the bath varies in
space the closure gives every source-target pair the Gaussian of the bath along that pair's own path (below): that
is its one modelling choice.  The closure evolves q by its exact equation,

    dq/dt = -d(u q)/dx - 3 q du/dx - (3/2) p dT/dx - 3 nu q - (1/2) dF4/dx,

and takes F4 = int (w^4 - 6 T w^2 + 3 T^2) g dv from that integral.  No constant is fitted.

A packet launched at x' with mean velocity v0 and variance T' (the source's) arrives after the lag s as a Gaussian
with (e = exp(-nu s), a = (1 - e)/nu)

    mean position  x' + a v0 + Ux,                     mean velocity  e v0 + Uv,
    Sx = a^2 T' + Wxx,     C = a e T' + Wxv,     Sv = e^2 T' + Wvv,

where the bath's part is taken along the packet's own drag path, x(s') = x' + (x - x') a(s')/a(s), at the time
t - s + s':  (Wxx, Wxv, Wvv) = 2 nu int_0^s (T + H/nu)(x(s'), t - s + s') (a^2, a e, e^2)(s - s') ds'  and
(Ux, Uv) = nu int_0^s u(x(s'), t - s + s') (a, e)(s - s') ds'.  In a uniform, steady bath (u_b, T_b, H_b) these are,
with Tg = T_b + H_b/nu:  Tg (2 nu s - 3 + 4 e - e^2)/nu^2, Tg (1 - e)^2/nu, Tg (1 - e^2), u_b (s - a), u_b (1 - e).

He_j(z) f_eq = n' T'^(j/2) d^j/dv0^j of that packet at v0 = u', so with D = x - x' - a u' - Ux, xi = D/sqrt(Sx),
m = e u' + Uv - u(x) + (C/Sx) D, tau = T(x) - (Sv - C^2/Sx), gam = e - a C/Sx, rho = a/sqrt(Sx) and
P(m) = m^4 - 6 tau m^2 + 3 tau^2:

    k_j(x, x', s) = N(D; Sx) sum_l binom(j, l) rho^(j-l) He_(j-l)(xi) gam^l P^(l)(m),
    F4(x, t) = int_0^t ds int dx' [ A3(x', t - s) k3 + A2(x', t - s) k2 ],   A3 = -n T dT/dx / 2,   A2 = dq/dx.

As a continuum model it is exact for small waves on a state uniform in space at every wavenumber and, without
heating, in the limit of no collisions at any contrast.  The code needs nu > 0 (it divides by it), and its tests of
both limits have finite errors (card).

The field.  The field cancels out of the source S and out of the equation of q (with its part of du/dt), so it acts
on the packets alone: an electron of the departure obeys dv = [-E - nu (v - u)] dt + noise.  With the field on, the
packet of a pair is the Gaussian about the orbit without noise that joins the source to the target, found by shooting
(`orbit_rows`), followed in the fluid's frame: by the fluid's momentum equation
-E = du/dt + u du/dx + (1/n) dp/dx, so the velocity w counted from the flow obeys dw = [(1/n) dp/dx - (nu + du/dx) w] dt
+ noise, and the closure reads the pressure, never the field.  a and e above become the orbit's response to its launch
velocity (the force's gradient is in them), W the noise's covariances along it, U its arrival, with u' = u(x) = 0
in the formulas since velocities are counted from the flow.  Without collisions this is exact for any field while one
orbit joins a source to a target.  With the field off the closed forms along the drag path above are used.  The two
agree for small waves on a uniform state and differ beyond: already at first order in a flow gradient the orbit's
response to its launch velocity changes, which the closed forms hold at its value for uniform drag.

The rate.  With the Coulomb law (nu = nu0 n T^(-3/2), an array over the grid) the rate is not in the source S; it is
in -3 nu q of the equation of q, and in the packets, which then follow the same orbits in the fluid's frame for both
field settings: dw = [(1/n) dp/dx - (nu(x, t) + du/dx) w] dt + noise with the rate where the electron is, its gradient
in the force's gradient, and the velocity diffusion nu T + H with the local rate.  The arrival point grows with the
launch velocity but far from evenly (an electron stops in the cold plasma or crosses the hot core), so the pairs two
Newton updates do not join are searched inside a bracket; a pair still not joined is left out of the sum, counted
(`FlightPath.left`) and reported on the error stream.

The guard.  Every distribution obeys 4 q^2 <= p (M4 - p^2/n), which with M4 = 3 p^2/n + F4 is F4 >= 4 q^2/p - 2 p^2/n.
The integral does not know this bound, and at a heat front as steep as the cold plasma's mean free path (late in
train_g21_none) it falls below it in a few cells.  So each evaluation of F4 is held above 4 q^2/p - BOUND p^2/n at its
own state before it is stored (a margin of 0.1 p^2/n), and so is the extrapolation where the
equation of q reads it; the grid points lifted are counted (`FlightPath.lifted`) and reported on the error stream.  A
guard, not a cure: where it acts the model is outside what it can describe (card, limits).

NumPy only, double precision.
"""
import sys
import numpy as np
from moments3 import Closure
from heating import HeatingEstimator       # the estimator of the heating (the same file as in entries/coarse_kinetic_solve/)

# Every numerical setting.  None is fitted to a kinetic run; each is a choice of how the integral above is sampled and
# when it is evaluated, with the test that set it (card, "Settings").
NGL = 6          # Gauss-Legendre nodes per lag panel
NPATH = 6        # Gauss-Legendre points on a packet's path for the bath's five integrals
RESOLVE = 1.5    # source points per width of the narrowest kernel, on the grid refined a whole number of times
RMAX = 1 << 14   # largest refinement of the grid
COARSE = 3.0     # points per width of the narrowest kernel on the coarser mesh of long lags
WIDEST = 4.0     # the coarser mesh is never coarser than this many cells
REACH = 6.0      # the source sum's window, in widths of the widest kernel of the lag
TOL = 0.003      # F4 is evaluated again when its extrapolation is off by this share of 3 p_max (T_max - T_min)
GROW = 2.0       # the interval between evaluations grows at most this much per evaluation
SAFETY = 0.9     # factor on the interval the error asks for
GMAX = 64        # longest interval between evaluations, in accepted states
# With the orbits of `orbit_rows` (the field on, or the Coulomb law):
CWAVE = 1.0      # no orbit step is longer than the fluid's fastest wave, sqrt(3 T_max), takes to cross this many cells
KMIN = 4         # fewest steps of an orbit
STRIDE = 4       # the launch velocities are first sought with steps this many times as long
LATTICE = 8.0    # the orbits are found for source offsets this many cells apart, and interpolated between (cubic)
JMIN = 5         # fewest offsets of that lattice
NSHOOT = 2       # most Newton updates of the launch velocity at each of the two step lengths
CTOL = 0.05      # no further update once every orbit ends within this share of the narrowest kernel's width
APART = 0.15     # the two step lengths are combined where their orbits end within this share of the noise's width of each other
# With a rate that varies along the orbit (the Coulomb law):
CRATE = 0.5      # CWAVE with such a rate: the rate changes along a step too
NSTIFF = 40      # most passes of the search inside a bracket, for the pairs the Newton updates do not join
FACT = np.cumprod(np.arange(1.0, 12.0))    # FACT[k - 1] = k!
BOUND = 1.9      # F4 is held above 4 q^2/p - BOUND p^2/n: the least value any distribution allows (2), with a margin of 0.1


def drag(nu, s):
    """e, a, and the bath's three covariances per unit bath temperature, for the lag s."""
    x = nu*np.asarray(s, float)
    e, a = np.exp(-x), -np.expm1(-x)/nu
    series = (2/3)*x**3 - 0.5*x**4 + (7/30)*x**5 - (1/12)*x**6
    bxx = np.where(x < 0.02, series, 2*x + 4*np.expm1(-x) - np.expm1(-2*x))/nu**2
    return e, a, bxx, a*a*nu, -np.expm1(-2*x)


def path_bath_rows(nu, s, at, t, m, nt, shift):
    """The bath's part (Wxx, Wxv, Wvv), (Ux, Uv) of every packet of one lag, as arrays [target, shift].  Each of the
    five integrals along the path is its uniform-bath value times a mean of T + H/nu or u over NPATH Gauss-Legendre
    points of the flight, weighted with its own integrand (so a uniform bath is reproduced exactly).  at(time) -> the
    fluid's (u, T, A3, A2, H) on a ring of m nt points; the targets are its points 0, m, 2 m, ..., and every target has
    its sources at the same shifts (in spacings of that ring, any real numbers).  A point of the path at the share f
    of the way back from the target is target + f shift: its cell and its place in the cell depend on the shift
    alone, so the linear interpolation takes whole rows of the bath, rolled round the ring."""
    e, a, bxx, bxv, bvv = drag(nu, s)
    x, w = np.polynomial.legendre.leggauss(NPATH)
    left = 0.5*s*(1 - x)                                   # time still to fly at each point
    el, al = np.exp(-nu*left), -np.expm1(-nu*left)/nu
    back = 1 + np.expm1(-nu*(s - left))/(nu*a)             # 1 - a(s')/a(s): share of the way still to go
    wts = np.array([w*al*al, w*al*el, w*el*el, w*al, w*el])
    wts /= wts.sum(axis=1, keepdims=True)
    XT, XU = np.empty((NPATH, len(shift), nt)), np.empty((NPATH, len(shift), nt))
    for k in range(NPATH):
        f = at(t - left[k])
        p = shift*back[k]
        n0 = np.floor(p).astype(int)
        fr = (p - n0)[:, None]
        for X, g in ((XT, f[1] + f[4]/nu), (XU, f[0])):    # heating adds H to the velocity diffusion nu T
            g2 = np.concatenate([g, g])
            V = np.lib.stride_tricks.as_strided(g2, (len(g), nt), (g2.strides[0], m*g2.strides[0]), writeable=False)
            X[k] = V[n0 % len(g)]*(1 - fr) + V[(n0 + 1) % len(g)]*fr     # V[r, j] = g[(r + m j) mod (m nt)]
    WT, WU = np.tensordot(wts[:3], XT, axes=1), np.tensordot(wts[3:], XU, axes=1)
    return (WT[0].T*bxx, WT[1].T*bxv, WT[2].T*bvv), (WU[0].T*(s - a), WU[1].T*(a*nu))


def drag_step(nu, tau):
    """Drag and velocity diffusion at the rate nu over the time tau, exactly: e; a, the displacement per unit velocity;
    b, the displacement per unit force; and the noise's three covariances per unit diffusion (tau may be an array)."""
    tau = np.asarray(tau, float)
    x = nu*tau
    xs = np.where(x < 0.1, x, 0.0)         # series where the closed forms cancel
    fact = np.cumprod(np.arange(1.0, 15.0))
    ser = lambda c0: sum(c*xs**k for k, c in enumerate(c0))
    em = -np.expm1(-x)
    a = em/nu
    b = np.where(x < 0.1, tau*tau*ser([(-1.0)**k/fact[k - 1] for k in range(2, 14)]), (x - em)/nu**2)
    qxx = np.where(x < 0.1, tau**3*ser([(-1.0)**k*(4 - 2.0**k)/fact[k - 1] for k in range(3, 14)]),
                   (2*x - 4*em - np.expm1(-2*x))/nu**3)
    return 1 - em, a, b, qxx, a*a, -np.expm1(-2*x)/nu


def drag_step_rows(nu, tau):
    """`drag_step` for a rate that is an array (one value per orbit, all positive) and one time tau: the same six
    numbers, the two series by Horner's rule (eight terms, below nu tau = 0.02)."""
    x = nu*tau
    em = -np.expm1(-x)
    a = em/nu
    small = x < 0.02
    xs = np.where(small, x, 0.0)
    pb, pq = 0.0, 0.0
    for k in range(9, 1, -1):
        pb = pb*xs + (-1.0)**k/FACT[k - 1]
    for k in range(10, 2, -1):
        pq = pq*xs + (-1.0)**k*(4 - 2.0**k)/FACT[k - 1]
    b = np.where(small, tau*tau*pb, (x - em)/(nu*nu))
    qxx = np.where(small, tau**3*pq, (2*x - 4*em - np.expm1(-2*x))/(nu*nu*nu))
    return 1 - em, a, b, qxx, a*a, -np.expm1(-2*x)/nu


def orbit_rows(dx, s, nu, at, t, pos, lat, far, low, hmax, TS=None):
    """The packets of one lag along orbits: for every target (grid coordinates pos) and every source offset (lat, in
    cells, ascending), the response A, B of the arrival position and velocity to the launch velocity, the noise's
    covariances (Wxx, Wxv, Wvv) and the arrival (Ux, Uv) of an electron launched at the fluid's flow, as [target, offset].

    An electron of the departure obeys dx = v dt, dv = [-E - nu (v - u)] dt + sqrt(2 (nu T + H)) dW.  The fluid's own
    momentum equation gives -E = du/dt + u du/dx + (1/n) dp/dx, so with w = v - u(x, t), the velocity counted from the
    flow where the electron is,
        dx = (u + w) dt,      dw = [G - (nu + du/dx) w] dt + sqrt(2 (nu T + H)) dW,      G = (1/n) dp/dx.
    The field and the fluid's acceleration, the two large terms that oscillate at the plasma frequency, are gone.  The
    flow u, G and their gradients still carry the plasma waves the grid resolves, the shorter and faster the finer the
    grid; a step that does not resolve them does not average them out but adds their gradients up at random, and the
    closure then feeds them (measured: train_g19_poisson, and every doubled grid with cells near a Debye length).  So
    no step is longer than hmax, the time the fluid's fastest wave takes to cross CWAVE cells.  at(time) -> the
    history's rows (u, T, A3, A2, H, X, Y) with X and Y the running time integrals of u and G at each grid point, so
    a step reads their means over its own duration.

    For every pair the orbit without noise from the source to the target is found by shooting on the launch velocity
    (Newton; the gap left is taken up by the linear response), and the Gaussian of the launch velocities and of the
    noise around it is carried along: the first term of an expansion in weak noise about that orbit.  Each step: the
    rows at the orbit's place at the middle of the step, drag and diffusion exact over each half, and between the
    halves the force's gradient dG/dx - w d2u/dx2 and the stretching du/dx; second order in the step.  The steps are
    equal in time.  The launch velocities are first sought with steps STRIDE times as long (cheap), then with the
    steps themselves, as many Newton updates as it takes (at most NSHOOT at each).  The orbits found are marched once
    more with steps twice as long and the two results combined, (4 fine - coarse)/3, which takes the error in the
    square of the step out where the fields are smooth on the steps; hmax caps the fine steps, the coarse ones are
    twice that, and both resolve the waves.  The combination does not keep a covariance positive
    by itself either: a packet whose combined one is inadmissible keeps the fine steps alone, and so does one whose
    two passes end farther apart than APART of the width the noise gives it (the coarse pass is then no guide).  The orbits are found on a lattice
    of offsets and carried to the sum's own offsets by the cubic through the four nearest; the cubic does not keep a
    covariance positive by itself, so a packet whose noise covariance comes out inadmissible takes the line between its
    two neighbours of the lattice.  far: the half-width of the sum's window; low: the square of the narrowest kernel's
    width.

    TS given (the sources' temperatures, [target, offset]): the rate varies along the orbit.  The history then has an
    eighth row, the rate (nu is then not read).  A step freezes the rate found at the orbit's place at its middle (drag
    and diffusion exact over each half with it), and the rate's gradient is in the force's gradient:
    dG/dx - w (d2u/dx2 + dnu/dx).  There is an orbit for every pair (no lattice).  After the Newton updates the pairs
    that end farther than CTOL of their own packet's width from the target are searched inside a bracket (`search`);
    a pair still not joined gets A = nan, so its kernel is not finite and the sum leaves it out and counts it."""
    N = len(at(t)[0])
    rate = TS is not None
    K = STRIDE*int(np.ceil(max(KMIN, s/hmax)/STRIDE))
    sk = s*np.arange(K + 1)/K
    ddx = lambda f: (np.roll(f, -1) - np.roll(f, 1))*(0.5/dx)
    ends = [at(t - s + x) for x in sk]

    def schedule(stride):
        """The steps between every stride-th of the step ends: their length, the exact drag over half of one, and
        the rows of each (the means of u and G over the step, their gradients, the diffusion's mean over each half)."""
        h, rows = s*stride/K, []
        for k in range(0, K, stride):
            f0, f1 = ends[k], ends[k + stride]
            u, G = (f1[5] - f0[5])/h, (f1[6] - f0[6])/h
            ux = ddx(u)
            r0, r1 = (f0[7], f1[7]) if rate else (nu, nu)
            D0, D1 = r0*f0[1] + f0[4], r1*f1[1] + f1[4]
            row = [u, ux, G, ddx(G), ddx(ux), 0.75*D0 + 0.25*D1, 0.25*D0 + 0.75*D1]
            if rate:                       # the rate's mean over the step; its gradient goes with the flow's second one
                row.append(0.5*(r0 + r1))
                row[4] = row[4] + ddx(row[7])
            rows.append(np.array(row))
        return h, None if rate else drag_step(nu, 0.5*h), rows

    J = int(np.ceil((lat[-1] - lat[0])/LATTICE)) + 1
    nodes = lat if rate or J >= len(lat) or len(lat) < JMIN else np.linspace(lat[0], lat[-1], max(JMIN, J))
    c_src = pos[:, None] + nodes[None, :]
    d = np.broadcast_to(-dx*nodes[None, :], c_src.shape)

    def gather(R, c):
        i0 = np.floor(c)
        fr = c - i0
        i0 = i0.astype(np.intp) % N
        i1 = i0 + 1
        i1[i1 == N] = 0
        g0 = np.take(R, i0, axis=-1)
        return g0 + fr*(np.take(R, i1, axis=-1) - g0)

    def march(om, c, h, half, rows, noise=True):
        """The orbits launched at the velocities om from the grid coordinates c, to the end of the lag: where they end
        (from the source) and how fast, the response A, B, and (noise) the noise's covariances."""
        y, w = np.zeros_like(om), om.copy()
        A, B = np.zeros_like(om), np.ones_like(om)
        Wxx = Wxv = Wvv = 0.0
        up = gather(rows[0][0], c)         # the flow where the electron is, for the place of the first middle
        if rate:
            r = gather(rows[0][7], c)      # and the rate there
        else:
            e, a, b, qxx, qxv, qvv = half
        for f in rows:
            if rate:
                a = -np.expm1(-r*(0.5*h))/r
                u, ux, G, Gx, uxx, D, D2, r = gather(f, c + (y + a*w + 0.5*h*up)/dx)
                e, a, b, qxx, qxv, qvv = drag_step_rows(r, 0.5*h)
            else:
                u, ux, G, Gx, uxx, D, D2 = gather(f, c + (y + a*w + 0.5*h*up)/dx)
            up = u
            wm = e*w + a*G                                        # first half
            y = y + a*w + b*G + 0.5*h*u
            A = A + a*B
            B = e*B
            if noise:
                Wxx = Wxx + 2*a*Wxv + a*a*Wvv + D*qxx
                Wxv = e*(Wxv + a*Wvv) + D*qxv
                Wvv = e*e*Wvv + D*qvv
            st = h*ux                                             # between the halves: gradient and stretching
            kap = h*(Gx - uxx*wm)
            s1, s2 = 1 + st*(1 + 0.5*st), 1 - st*(1 - 0.5*st)
            if noise:
                Wvv = s2*s2*Wvv + 2*kap*s2*Wxv + kap*kap*Wxx
                Wxv = s1*(s2*Wxv + kap*Wxx)
                Wxx = s1*s1*Wxx
            B = s2*B + kap*A
            A = s1*A
            wm = s2*wm
            A = A + a*B                                           # second half
            B = e*B
            if noise:
                Wxx = Wxx + 2*a*Wxv + a*a*Wvv + D2*qxx
                Wxv = e*(Wxv + a*Wvv) + D2*qxv
                Wvv = e*e*Wvv + D2*qvv
            y = y + a*wm + b*G + 0.5*h*u
            w = e*wm + a*G
        return y, w, A, B, (Wxx, Wxv, Wvv)

    core = np.abs(nodes)*dx <= 0.5*far     # the pairs that carry the sum decide whether to shoot again
    if not core.any():
        core[:] = True

    def shoot(om, sched, noise=True):
        """The seven numbers of every packet with the steps of sched, from the first guess om of the launch velocity."""
        for shot in range(NSHOOT + 1):
            y, w, A, B, W = march(om, c_src, *sched, noise=noise)
            if shot == NSHOOT or np.max(np.abs(d - y)[:, core]) <= CTOL*np.sqrt(low):
                break
            om = om + (d - y)*A/(A*A + (1e-6*s)**2)
        return om, [A, B, W[0], W[1], W[2], y - A*om, w - B*om]

    def search(om, sched, nshoot):
        """`shoot` for a rate that varies.  nshoot Newton updates for every pair; then the pairs that end farther than
        CTOL of their own packet's width from the target go on, at most NSTIFF passes: Newton inside the bracket the
        passes so far give (the arrival point grows with the launch velocity), bisection when Newton leaves it or
        does not halve the gap, and while one side is open no more than a doubling of the speed (counted with the
        source's thermal speed).  A pair still not joined gets A = nan."""
        lo, hi = np.full(om.shape, -np.inf), np.full(om.shape, np.inf)
        for _ in range(nshoot):
            y, w, A, B, _ = march(om, c_src, *sched, noise=False)
            lo, hi = np.where(y < d, np.maximum(lo, om), lo), np.where(y > d, np.minimum(hi, om), hi)
            om = om + (d - y)*A/(A*A + (1e-6*s)**2)
        y, w, A, B, W = march(om, c_src, *sched)
        om, W = np.array(om), [np.array(q) for q in W]
        with np.errstate(invalid="ignore"):
            stiff = ~(np.abs(d - y) <= CTOL*np.sqrt(A*A*TS + W[0]))
        if stiff.any():
            ix = np.nonzero(stiff)
            c, dd, ts = c_src[ix], d[ix], TS[ix]
            v, l, u, m, a = om[ix], lo[ix], hi[ix], (d - y)[ix], A[ix]
            live, pm = np.ones(v.shape, bool), np.full(v.shape, np.inf)
            for _ in range(NSTIFF):
                l, u = np.where(live & (m > 0), np.maximum(l, v), l), np.where(live & (m < 0), np.minimum(u, v), u)
                with np.errstate(all="ignore"):
                    vn = v + m/a
                    both = np.isfinite(l) & np.isfinite(u)
                    out = ~((vn > l) & (vn < u))
                    vn = np.where(both & (out | (np.abs(m) > 0.5*pm)), 0.5*(l + u), vn)
                    step = np.abs(v) + np.sqrt(ts)
                    vn = np.where(~both & (out | (np.abs(vn - v) > step)), v + np.sign(m)*step, vn)
                pm = np.where(live, np.abs(m), pm)
                v = np.where(live, vn, v)
                ys, _, an, _, _ = march(v[live], c[live], *sched, noise=False)
                m[live], a[live] = dd[live] - ys, an
                with np.errstate(invalid="ignore"):
                    live[live] = ~(np.abs(m[live]) <= CTOL*np.sqrt(low))     # the narrowest packet's width: none is stricter
                if not live.any():
                    break
            ys, ws, As, Bs, Ws = march(v, c, *sched)
            with np.errstate(invalid="ignore"):
                As = np.where(np.abs(dd - ys) <= CTOL*np.sqrt(As*As*ts + Ws[0]), As, np.nan)
            om[ix], y[ix], w[ix], A[ix], B[ix] = v, ys, ws, As, Bs
            for q, qs in zip(W, Ws):
                q[ix] = qs
        return om, [A, B, W[0], W[1], W[2], y - A*om, w - B*om]

    def inadmissible(q):
        """Where the seven numbers q hold a noise covariance that is not finite or not positive."""
        with np.errstate(invalid="ignore"):
            return ~((q[2] > 0) & (q[4] > 0) & (q[3]*q[3] <= q[2]*q[4]*(1 + 1e-9)) & np.isfinite(q[0] + q[1] + q[5] + q[6]))

    fine = schedule(1)
    if rate:                               # first guess: the launch velocity under drag at the source's own rate
        om = d/drag(gather(ends[0][7], c_src), s)[1]
        if K > STRIDE:
            with np.errstate(all="ignore"):
                om = search(om, schedule(STRIDE), NSHOOT)[0]
            om = np.where(np.isfinite(om), om, 0.0)
            om, out = search(om, fine, 1)
        else:
            om, out = search(om, fine, NSHOOT)
    else:                                  # first guess: the launch velocity that joins the pair under drag alone
        om = d/drag(nu, s)[1]
        if K > STRIDE:
            om = shoot(om, schedule(STRIDE), False)[0]
        om, out = shoot(om, fine)
    with np.errstate(all="ignore"):        # the same orbits (the same launch velocities) with steps twice as long,
        y, w, A, B, W = march(om, c_src, *schedule(2))            # and the two combined: the error in the square of the step goes
    both = [(4*q - q2)/3 for q, q2 in zip(out, [A, B, W[0], W[1], W[2], y - A*om, w - B*om])]
    with np.errstate(invalid="ignore"):    # not where the two passes end farther apart than APART of the noise's width:
        no = inadmissible(both) | ~(np.abs(y - out[5] - out[0]*om) <= APART*np.sqrt(out[2]))       # the coarse one is then no guide
    out = [np.where(no, q, q3) for q, q3 in zip(out, both)] if no.any() else both
    if nodes is not lat:                   # to the sum's own offsets: the cubic through the four nearest of the lattice
        p = (lat - nodes[0])/(nodes[1] - nodes[0])
        j0 = np.clip(np.floor(p).astype(int), 1, len(nodes) - 3)
        z = p - j0
        wts = (-z*(z - 1)*(z - 2)/6, (z + 1)*(z - 1)*(z - 2)/2, -(z + 1)*z*(z - 2)/2, (z + 1)*z*(z - 1)/6)
        cub = [sum(q[:, j0 + m - 1]*wm for m, wm in enumerate(wts)) for q in out]
        no = inadmissible(cub)
        if no.any():
            j1 = np.clip(np.floor(p).astype(int), 0, len(nodes) - 2)
            z = p - j1
            cub = [np.where(no, q[:, j1]*(1 - z) + q[:, j1 + 1]*z, c) for q, c in zip(out, cub)]
        out = cub
    return out[0], out[1], (out[2], out[3], out[4]), (out[5], out[6])


def kernels(d, a, e, uS, TS, ul, Tl, W, U):
    """k3 and k2 for the separations d = x - x': sources with flow uS and temperature TS, targets with ul and Tl, the
    packet's response a, e to its launch velocity (arrival position and velocity per unit of it) and the bath's part
    W, U.  With the orbits (field on) the velocities are counted from the fluid's flow, so uS = ul = 0."""
    Sx = a*a*TS + W[0]
    C = a*e*TS + W[1]
    r = C/Sx
    tau = Tl - (e*e*TS + W[2] - C*r)
    D = d - a*uS - U[0]
    m = e*uS + U[1] - ul + r*D
    gam = e - a*r
    rs = 1/np.sqrt(Sx)
    rho, xi = a*rs, D*rs
    N = np.exp(-0.5*xi*xi)*rs/np.sqrt(2*np.pi)
    m2 = m*m
    P0, P1, P2, P3 = m2*m2 - 6*tau*m2 + 3*tau*tau, 4*m*(m2 - 3*tau), 12*(m2 - tau), 24*m
    H2 = xi*xi - 1
    rho2, gam2 = rho*rho, gam*gam          # products, not powers: much faster
    k3 = rho2*rho*xi*(H2 - 2)*P0 + 3*rho2*H2*gam*P1 + 3*rho*xi*gam2*P2 + gam2*gam*P3
    k2 = rho2*H2*P0 + 2*rho*xi*gam*P1 + gam2*P2
    return N*k3, N*k2


def lag_nodes(t, s0):
    """Gauss-Legendre nodes and weights on (0, t): panels [0, t/2^P], [t/2^P, t/2^(P-1)], ..., [t/2, t], t/2^P <= s0."""
    P = max(0, int(np.ceil(np.log2(t/s0))))
    edges = np.concatenate([[0.0], t*2.0**(-np.arange(P, -1, -1.0))])
    x, w = np.polynomial.legendre.leggauss(NGL)
    lo, hi = edges[:-1, None], edges[1:, None]
    return (0.5*(lo + hi) + 0.5*(hi - lo)*x).ravel(), (0.5*(hi - lo)*w).ravel()


def resample(f, n):
    """f on n points of the same ring through its Fourier modes; those above the Nyquist wavenumber of the coarser
    of the two meshes are dropped (to a coarser mesh: a low-pass; to a finer one: the band-limited interpolant)."""
    F = np.fft.rfft(f)
    G = np.zeros(n//2 + 1, complex)
    m = (min(n, len(f)) + 1)//2            # modes 0 .. (n - 1)/2; the coarser mesh's own Nyquist mode is dropped
    G[:m] = F[:m]
    return np.fft.irfft(G, n)*(n/len(f))


def lag_sum(dx, s, nu, src, ub, Tb, Tmax, t, at, orbit=False, rate=False, hmax=np.inf):
    """int dx' [A3 k3 + A2 k2] at every grid point for one lag; src = (u', T', A3, A2, H) at the time t - s.
    Three samplings of the same integral, by the width of the narrowest kernel of the lag: narrower than RESOLVE
    cells, the sources on the grid refined a whole number of times (linear between grid points); wider than
    COARSE / 0.8 cells, sources and targets on a coarser mesh with COARSE points per that width (A3 and A2 with their
    modes above that mesh's Nyquist wavenumber dropped, flows and temperatures by linear interpolation, the sum back
    to the grid as the band-limited interpolant); in between, the grid itself.  The window may go round the ring more
    than once: the periodic images are in the sum.  rate: the rate varies (orbit is then set too); nu = (the smallest,
    the largest) rate of the history, the largest for the narrowest kernel and the smallest for the window, and Tmax
    the largest of (nu T + H) over the smallest rate.  hmax: the longest step of an orbit, in time.  Returns the sum
    and the number of pairs left out of it (their kernel was not finite: no orbit was found; none without the orbits)."""
    N = len(ub)
    if rate:
        nu_lo, nu = nu
        aw, bw = drag(nu_lo, s)[1:3]
    e, a, bxx, _, _ = drag(nu, s)
    if not rate:
        aw, bw = a, bxx
    uS, TS = src[0], src[1]
    low = a*a*TS.min() + Tb.min()*bxx      # the square of the narrowest kernel's width
    R = int(min(RMAX, max(1, np.ceil(RESOLVE*dx/np.sqrt(low)))))
    Nc = max(int(np.ceil(COARSE*N*dx/np.sqrt(low))), int(np.ceil(N/WIDEST)))
    if R == 1 and Nc <= 0.8*N:
        far = REACH*np.sqrt(aw*aw*TS.max() + Tmax*bw) + (np.abs(ub).max() + np.abs(uS).max())*s
        hc, step = dx*N/Nc, N/Nc
        pos = np.arange(Nc)*step           # the coarser mesh, in cells
        uC, TC, ubC, TbC = (np.interp(pos, np.arange(N + 1), np.append(f, f[0])) for f in (uS, TS, ub, Tb))
        A3, A2 = resample(src[2], Nc), resample(src[3], Nc)
        offs = np.arange(-int(np.ceil(far/hc)), int(np.ceil(far/hc)) + 1)
        idx = (np.arange(Nc)[:, None] + offs[None, :]) % Nc
        mref = int(np.ceil(step))          # the bath on a refinement of the coarser mesh, no coarser than the grid
        fine = np.arange(Nc*mref)*(step/mref)
        onto = lambda tt: np.array([np.interp(fine, np.arange(N + 1), np.append(f, f[0])) for f in at(tt)])
        if orbit:
            A, B, W, U = orbit_rows(dx, s, nu, at, t, pos, offs*step, far, low, hmax, TC[idx] if rate else None)
            k3, k2 = kernels(-hc*offs[None, :], A, B, 0.0, TC[idx], 0.0, TbC[:, None], W, U)
            val = A3[idx]*k3 + A2[idx]*k2
            ok = np.isfinite(val)
            return resample(hc*np.sum(np.where(ok, val, 0.0), axis=1), N), int(val.size - ok.sum())
        W, U = path_bath_rows(nu, s, onto, t, mref, Nc, offs*float(mref))
        k3, k2 = kernels(-hc*offs[None, :], a, e, uC[idx], TC[idx], ubC[:, None], TbC[:, None], W, U)
        return resample(hc*np.sum(A3[idx]*k3 + A2[idx]*k2, axis=1), N), 0
    if R > 1:
        xf = np.arange(N*R)/R
        src = np.array([np.interp(xf, np.arange(N + 1), np.append(f, f[0])) for f in src])
        uS, TS = src[0], src[1]
    h = dx/R
    M = int(np.ceil((REACH*np.sqrt(aw*aw*TS.max() + Tmax*bw) + (np.abs(ub).max() + np.abs(uS).max())*s)/h))
    offs = np.arange(-M, M + 1)
    idx = (np.arange(N)[:, None]*R + offs[None, :]) % (N*R)
    if orbit:
        A, B, W, U = orbit_rows(dx, s, nu, at, t, np.arange(float(N)), offs/R, M*h, low, hmax, TS[idx] if rate else None)
        k3, k2 = kernels(-h*offs[None, :], A, B, 0.0, TS[idx], 0.0, Tb[:, None], W, U)
        val = src[2][idx]*k3 + src[3][idx]*k2
        ok = np.isfinite(val)
        return h*np.sum(np.where(ok, val, 0.0), axis=1), int(val.size - ok.sum())
    W, U = path_bath_rows(nu, s, at, t, 1, N, offs/R)
    k3, k2 = kernels(-h*offs[None, :], a, e, uS[idx], TS[idx], ub[:, None], Tb[:, None], W, U)
    return h*np.sum(src[2][idx]*k3 + src[3][idx]*k2, axis=1), 0


def fourth_moment(dx, t, nu, times, hist, ub, Tb, orbit=False, rate=False):
    """F4 at the time t from the stored history: times[i] and hist[i] = (u, T, A3, A2, H), the last one at t; with the
    orbits two more rows, the running time integrals of u and of G, and with a rate that varies (nu is then not read)
    an eighth, the rate.  Returns F4 and the number of pairs left out of its sums."""
    if t <= 0:
        return np.zeros_like(ub), 0
    times = np.asarray(times)
    Tmax = max(float(h[1].max()) for h in hist)
    nodes, wts = lag_nodes(t, dx/np.sqrt(Tmax))            # the first panel ends where the kernel is one cell wide
    hmax = (CRATE if rate else CWAVE)*dx/np.sqrt(3*Tmax)         # the longest step of an orbit
    if rate:                               # the window: the largest diffusion nu T + H over the smallest rate
        nu = (min(float(h[7].min()) for h in hist), max(float(h[7].max()) for h in hist))
        Tmax = max(float((h[7]*h[1] + h[4]).max()) for h in hist)/nu[0]
    else:
        Tmax = max(float((h[1] + h[4]/nu).max()) for h in hist)   # with heating the window is set by T + H/nu

    def at(tt):                            # the stored fields at any earlier time, linear between accepted states
        i = min(max(int(np.searchsorted(times, tt)) - 1, 0), len(times) - 2)
        th = (tt - times[i])/(times[i + 1] - times[i])
        return (1 - th)*hist[i] + th*hist[i + 1]
    F, left = np.zeros_like(ub), 0
    for s, w in zip(nodes, wts):
        part, bad = lag_sum(dx, s, nu, at(t - s), ub, Tb, Tmax, t, at, orbit, rate, hmax)
        F += w*part
        left += bad
    return F, left


class FlightPath(Closure):
    name = "Flight-path integral"
    n_aux = 1                              # the heat flux q, evolved by its exact equation

    def setup(self, g, s):
        self.rate = g.nu_model != "const"  # the Coulomb law: the rate is read along the orbits
        self.orbit = self.rate or g.field != "none"    # the packets of `orbit_rows`; else those of `path_bath_rows`
        self.left = 0                      # source-target pairs left out of F4 so far (no orbit found)
        self.lifted = 0                    # grid points where an evaluation of F4 was lifted to the moment bound, so far
        self.times, self.hist = [], []     # the history: every accepted state, (u, T, A3, A2, H), and with the field
        #                                    on (or the Coulomb law) the running time integrals of u and of
        #                                    G = (1/n) dp/dx; with the Coulomb law the rate too
        self.ev = [(0.0, np.zeros(g.Nx))]  # the last three evaluations of F4: (time, field); F4 = 0 at the start
        self.accept, self.stage, self.next, self.gap = True, 0, 1, 1.0
        self.est, self.H = HeatingEstimator(), np.zeros(g.Nx)

    def init_aux(self, g, s):
        return np.zeros((1, g.Nx))         # q = 0: exact from a Maxwellian start

    def dt_limit(self, g, s):
        self.est.on_dt_limit()
        self.accept = True                 # the host asks for the step on the accepted state; the next call is stage 1
        return min(0.4*g.dx/np.max(np.abs(s.u) + 3**0.5*np.sqrt(s.T)), 0.8/np.max(3*s.nu))     # the host's own step

    def heat_flux(self, g, s, aux):
        was = self.est._armed
        self.est.on_heat_flux(g, s, aux[0], 0.4*g.dx/(3*np.sqrt(np.max(s.T))))
        if was == 2 and self.est._armed == 0:                      # stage 2: the heating of the step just begun
            self.H = np.maximum(np.broadcast_to(self.est._next_H, s.T.shape), 0.0)
            if self.hist:
                self.hist[-1][4] = self.H
        return aux[0]

    def record(self, g, s, q):
        """Store an accepted state; evaluate F4 there when the interval set by the last evaluation has passed."""
        if self.times and s.t <= self.times[-1] + 1e-13*max(1.0, s.t):
            return
        row = [s.u, s.T, -0.5*s.n*s.T*g.ddx(s.T), g.ddx(q), self.H]
        if self.orbit:
            G = g.ddx(s.p)/s.n
            if self.times:                 # trapezoid in time from the state before
                h, last = 0.5*(s.t - self.times[-1]), self.hist[-1]
                row += [last[5] + h*(self.uG[0] + s.u), last[6] + h*(self.uG[1] + G)]
            else:
                row += [0*s.u, 0*s.u]
            self.uG = (s.u.copy(), G)
            if self.rate:
                row.append(s.nu)
        self.times.append(s.t)
        self.hist.append(np.array(row))
        k = len(self.times) - 1
        if k < self.next:
            return
        F, bad = fourth_moment(g.dx, s.t, float(s.nu[0]), self.times, self.hist, s.u, s.T, self.orbit, self.rate)
        if bad:
            self.left += bad
            sys.stderr.write(f"flightpath: {bad} source-target pairs left out of F4 at t = {s.t:.6g} (no orbit found), {self.left} so far\n")
        low = 4*q*q/s.p - BOUND*s.p*s.p/s.n                     # the guard: 4 q^2 <= p (M4 - p^2/n), M4 = 3 p^2/n + F4
        lifted = int(np.count_nonzero(F < low))
        if lifted:
            self.lifted += lifted
            F = np.maximum(F, low)
            sys.stderr.write(f"flightpath: F4 lifted to the moment bound at {lifted} grid points at t = {s.t:.6g}, {self.lifted} so far\n")
        gap = 1.0                          # the first evaluations one state apart, until three are stored
        if len(self.ev) > 2:               # the gap of the extrapolation over 3 p dT, the size of the main drive
            err = float(np.max(np.abs(F - self.F4(s.t))))/max(3*float(s.p.max()*(s.T.max() - s.T.min())), 1e-300)
            gap = self.gap*min(GROW, SAFETY*(TOL/max(err, 1e-300))**(1.0/3))     # a parabola: third order in the gap
        self.gap = float(min(GMAX, max(1.0, gap)))     # kept as a real number, so that slow growth adds up
        self.next = k + int(self.gap)
        self.ev = (self.ev + [(s.t, F)])[-3:]

    def F4(self, t):
        """F4 at the time t: the parabola through the last three evaluations (the line through two, at the start)."""
        if len(self.ev) < 2:
            return self.ev[-1][1]
        (t1, F1), (t2, F2) = self.ev[-2], self.ev[-1]
        d = (F2 - F1)/(t2 - t1)
        F = F2 + (t - t2)*d
        if len(self.ev) > 2:
            t0, F0 = self.ev[-3]
            F = F + (t - t2)*(t - t1)*(d - (F1 - F0)/(t1 - t0))/(t2 - t0)
        return F

    def F4_used(self, s, q):
        """F4 as the equation of q takes it: the extrapolation, held above the floor of the moment bound (the guard of
        `record`, here for the states between two evaluations)."""
        return np.maximum(self.F4(s.t), 4*q*q/s.p - BOUND*s.p*s.p/s.n)

    def aux_rhs(self, g, s, aux):
        q = aux[0]
        if self.accept or self.stage >= 3:  # stage 1 of a step, or a snapshot after stage 3: an accepted state
            self.record(g, s, q)
        if self.accept:
            self.accept, self.stage = False, 0
        self.stage += 1
        F = self.F4_used(s, q)
        return (-g.ddx(s.u*q) - 3*q*g.ddx(s.u) - 1.5*s.p*g.ddx(s.T) - 3*s.nu*q - 0.5*g.ddx(F))[None, :]
