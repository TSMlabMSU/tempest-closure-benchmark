"""The hot-spot family behind the fluid-run interface: the organizers' moments3.py, called
unchanged, on any case record whose problem.family is "hotspot" (docs/contracts.md)."""
import json, os, pathlib, sys, time
import numpy as np
from ..contract import ROOT

CODE = ROOT / "organizers/code"
sys.path.insert(0, str(CODE))                 # entries say `from moments3 import Closure`
import harness, moments3                      # noqa: E402  the organizers' files

SOLVER_FILES = [CODE / "moments3.py"]
REFERENCE_DIRS = [CODE.parent / "data"]
BASELINE_FILES = [CODE / "closures.py", CODE / "example_entry.py"]   # the organizers' references, which nobody tunes: no check-set budget
ENTRY_RULE_SET = "known_answers"              # the library's folder of case records for the entry rule
PROTOCOL = ROOT / "docs/protocol_cells.json"  # the library's frozen numbers (the file its cli_library._load_protocol reads)
TOL = {"uniform_state_zero_flux": 1e-10, "mirror_symmetry": 1e-8}


def _cos_power(p, L, x):                      # the organizers' hot spot (harness.problem)
    shape = ((1 + np.cos(2*np.pi*(x - L/2)/L))/2)**p["pw"]
    return 1.0, 0.0, p["Tc"] + (p["Th"] - p["Tc"])*shape, p.get("H0", 0.0)*shape


def _cos_wave(p, L, x):                       # their small-wave test (harness.linear_tier)
    return 1.0, 0.0, 1 + p["eps"]*np.cos(p["k"]*x), None


from ..specs.hotspot_spec import eval_profile as _eval_hotspot_profile

PROFILES = {
    "cos_power": _cos_power,
    "cos_wave": _cos_wave,
    "raised_cos_spot": _eval_hotspot_profile,
    "embedded": _eval_hotspot_profile,
}    # kind -> (profile, L, x) -> n, u, T, heating


def build(problem, n):
    """Grid, starting state (n, u, T) and heating profile of a problem block on n points."""
    g = moments3.Grid(problem["L"], n, problem["nu0"], problem["nu_model"], problem["field"])
    n0, u0, T0, H = PROFILES[problem["profile"]["kind"]](problem["profile"], problem["L"], g.x)
    return g, (n0, u0, T0), H


def step_to(g, closure, state, H, times=(), steps=0, density=False):
    """The one stepping routine: the organizers' run_fluid loop from any starting state, to each of
    `times`, then `steps` more steps (snapshots "start" and "end").  Stops, as the organizers' loop does, on a
    state that is not finite or has p <= 0; with density=True also on n <= 0.
    Returns (snapshots by time, status, wall seconds)."""
    m = moments3.Moments3(g, closure, heating=None if H is None else (lambda x, t: H))
    snaps, status, t0 = {}, "ok", time.time()

    def step(dt):
        if not (np.isfinite(dt) and dt > 0):
            raise FloatingPointError("time step not finite")
        m.step(dt)
        n, _, p = m.prim(m.U)
        if not np.all(np.isfinite(m.U)) or np.any(p <= 0):
            raise FloatingPointError("state not finite or p <= 0")
        if density and np.any(n <= 0):
            raise FloatingPointError("density <= 0")

    with np.errstate(all="ignore"):
        try:
            m.set_state(*state)
            for to in times:
                while m.t < to - 1e-12:
                    step(min(m.dt_max(), to - m.t))
                snaps[to] = m.snapshot()
            if steps:
                snaps["start"] = m.snapshot()
                for _ in range(steps):
                    step(m.dt_max())
                snaps["end"] = m.snapshot()
        except Exception as e:
            status = f"failed at t={m.t:.1f} ({type(e).__name__}: {e})"
    return snaps, status, time.time() - t0


def load_entry(spec):
    """'file.py:Class' (a subclass of moments3.Closure); the file is looked for from the current
    folder, the repository root, then the organizers' code folder."""
    path, _, cls = spec.partition(":")
    found = [q for q in (pathlib.Path(path), ROOT / path, CODE / path) if q.is_file()]
    if not found:
        raise FileNotFoundError(f"no entry file {path}")
    p = found[0].resolve()
    inside = ROOT / "entries" in p.parent.parents
    top = ROOT / "entries" / p.relative_to(ROOT / "entries").parts[0] if inside else None
    before = set(sys.modules)
    try:
        factory = harness.load_entry(f"{p}:{cls}" if cls else str(p))
    finally:
        if top:
            forget(top, before)
    files = [p]
    if inside:                                 # every file of entries/<name>/ at any depth, but the judge's results
        rel = lambda q: q.relative_to(top).parts
        files += sorted(q for q in top.rglob("*") if q.is_file() and q != p
                        and rel(q)[0] != "results" and "__pycache__" not in rel(q))
    return factory, files


def forget(folder, before):
    """Drop from sys.modules the modules imported since `before` whose files all lie inside the entry's folder, so that the
    next entry imports its own helper of the same name (coarse_kinetic_solve and six_moment_chain both have a closure.py).  The entry keeps
    the objects it already holds; nothing outside the folder (the judge, NumPy, the organizers' code) is touched."""
    root = os.path.realpath(folder) + os.sep
    for name in [n for n in list(sys.modules) if n not in before]:
        mod = sys.modules[name]
        where = [mod.__file__] if getattr(mod, "__file__", None) else list(getattr(mod, "__path__", None) or [])
        if where and all(os.path.realpath(w).startswith(root) for w in where):
            del sys.modules[name]


def run(case, entry, times, refine=1):
    g, state, H = build(case["problem"], case["grid"]["shape"][0]*refine)
    snaps, status, wall = step_to(g, entry, state, H, times, density=True)
    done = [t for t in times if t in snaps]
    fields = {k: np.array([snaps[t][k][::refine] for t in done]) for k in ("T", "n", "u", "q")}
    return dict(status=status, wall_s=wall, times=done, fields=fields)


def _uniform(case, factory):
    """Largest |q| over n T^1.5 for a uniform state at rest without heating, at the start and after ten steps."""
    g, (_, _, T0), _ = build(case["problem"], case["grid"]["shape"][0])
    Tm = float(np.mean(np.broadcast_to(T0, g.x.shape)))
    snaps, status, _ = step_to(g, factory(), (1.0, 0.0, Tm), None, steps=10, density=True)
    if status != "ok":
        return np.inf
    return max(float(np.max(np.abs(snaps[k]["q"]))) for k in ("start", "end"))/Tm**1.5


def _mirror(case, factory):
    """Largest relative gap between twenty steps of a state without mirror symmetry and of its mirror image.
    With the field on, the density perturbation is small enough that the starting potential perturbation is
    at most 10% of the lowest starting temperature: 10% of the density at the box wavelength is a field of
    0.1 L/(2 pi), at which the fluid code fails on its first step."""
    g, state, H = build(case["problem"], case["grid"]["shape"][0])
    n0, u0, T0 = (np.broadcast_to(np.asarray(a, float), g.x.shape) for a in state)
    w = 2*np.pi*g.x/g.L
    a_n = 0.1 if g.field == "none" else min(0.1, 0.1*float(np.min(T0))*(2*np.pi/g.L)**2)
    A = (n0*(1 + a_n*np.sin(w + 1.0)), u0 + 0.05*np.sin(w + 0.5), T0*(1 + 0.1*np.sin(w + 2.0)))
    flip = lambda a: np.roll(a[::-1], 1)       # node i -> node (-i) mod n, the exact mirror of the periodic grid
    B = (flip(A[0]), -flip(A[1]), flip(A[2]))
    HB = None if H is None else flip(np.broadcast_to(H, g.x.shape))
    (sa, st_a, _), (sb, st_b, _) = (step_to(g, factory(), s, h, steps=20, density=True) for s, h in ((A, H), (B, HB)))
    if st_a != "ok" or st_b != "ok":
        return np.inf
    def gap(k, sign):                          # zero when both vanish, infinite when only the reference does
        d, ref = np.max(np.abs(sb["end"][k] - sign*flip(sa["end"][k]))), np.max(np.abs(sa["end"][k]))
        return float(d/ref) if ref > 0 else 0.0 if d == 0 else np.inf
    return max(gap("T", 1), gap("n", 1), gap("u", -1), gap("q", -1))


def check_entry(factory, scored):
    out = {}
    for name, fn in (("uniform_state_zero_flux", _uniform), ("mirror_symmetry", _mirror)):
        worst, where = max((fn(s["case"], factory), s["case"]["name"]) for s in scored)
        out[name] = dict(state="ok" if worst <= TOL[name] else "failed",
                         detail=f"largest {worst:.1e} (limit {TOL[name]:.0e}), on {where}")
    return out


CHECKS = (("uniform_state_zero_flux", _uniform), ("mirror_symmetry", _mirror))


def check_case(case, factory):
    """The two check values on one case; a check that raises gives the text of its exception instead."""
    out = {}
    for name, fn in CHECKS:
        try:
            out[name] = fn(case, factory)
        except Exception as e:
            out[name] = f"{type(e).__name__}: {e}"
    return out


def check_values(values):
    """The entry checks, as check_entry gives them, from [(case name, check_case values)] in case order: each
    check the worst over the cases; the first exception, uniform state before mirror, fails the entry rules instead."""
    for name, _ in CHECKS:
        for _, v in values:
            if isinstance(v[name], str):
                return dict(entry_rules=dict(state="failed", detail=v[name]))
    out = {}
    for name, _ in CHECKS:
        worst, where = max((v[name], case) for case, v in values)
        out[name] = dict(state="ok" if worst <= TOL[name] else "failed",
                         detail=f"largest {worst:.1e} (limit {TOL[name]:.0e}), on {where}")
    return out


def diagnostics(case, reference, factory, result):
    """Density error; for an entry without its own fields, heat-flux error (the organizers' rel_q, one fresh
    object set up once on the starting state); for a train case, the coupled run's own heat flux against
    the reference's (rel_q again; it holds for an entry with its own fields).  Each the mean over the
    score times; diagnostics, never part of a score."""
    rows, f = reference["_rows"], result["fields"]
    if len(result["times"]) < len(rows):
        return dict(density_error=None, heat_flux_error=None, coupled_flux_error=None)
    coupled = float(np.mean([harness.rel_q(f["q"][i], reference["q"][r]) for i, r in enumerate(rows)])) if case["set"] == "train" else None
    dens = float(np.mean([np.linalg.norm(f["n"][i] - reference["n"][r])/np.linalg.norm(reference["n"][r])
                          for i, r in enumerate(rows)]))
    c, flux = factory(), None
    if c.n_aux == 0:
        g, (n0, u0, T0), _ = build(case["problem"], case["grid"]["shape"][0])
        n0, u0, T0 = (np.broadcast_to(np.asarray(a, float), g.x.shape).copy() for a in (n0, u0, T0))
        c.setup(g, g.state(n0, u0, n0*T0, 0.0))
        with np.errstate(all="ignore"):
            states = [g.state(reference["n"][r], reference["u"][r], reference["n"][r]*reference["T"][r],
                              float(reference["t"][r])) for r in rows]
            flux = float(np.mean([harness.rel_q(c.heat_flux(g, s, c.init_aux(g, s)), reference["q"][r])
                                  for s, r in zip(states, rows)]))
    return dict(density_error=dens, heat_flux_error=flux, coupled_flux_error=coupled)


def regime(case):
    return case["problem"].get("regime", "field on" if case["problem"]["field"] == "poisson" else "field off")


def replay_error(case):
    """The case's replay error on the scoring grid, when its record has one (the library writes it)."""
    return case["problem"].get("replay_error")


def entry_rule(entry_errors, reference_errors):
    """The library's rule on its collisional known answers, called with its frozen protocol; none of it is rewritten here."""
    try:
        from ..specs.hotspot_spec import HotspotFamily
        protocol = json.loads(PROTOCOL.read_text())
    except (ImportError, OSError, ValueError) as e:
        return "not available", f"{type(e).__name__}: {e}"
    if protocol.get("frozen") is not True:
        return "not available", f"the protocol in {PROTOCOL.name} is not frozen"
    spec = HotspotFamily(protocol)
    names = {s["name"] for s in spec.solver_check_specs(protocol) if s["kind"] == "collisional"}
    if set(entry_errors) != names or set(reference_errors) != names:
        return "not available", f"the known-answer folder must hold exactly the cases {sorted(names)}"
    ok, detail = spec.qualify_entry(entry_errors, reference_errors, protocol)
    return "ok" if ok else "failed", str(detail)
