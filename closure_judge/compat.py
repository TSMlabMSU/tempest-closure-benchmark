"""compat: the organizers' scorecard, with its definitions, on the organizers' data, computed through
our stepping routine and profiles (families/hotspot.py); --verify compares it, entry by
entry, with the organizers' evaluate.py run unchanged in the same job."""
import argparse, pickle, subprocess, sys
import numpy as np
from . import judge
from .contract import write_json
from .families import hotspot
from .families.hotspot import CODE, harness as H
from linear_theory import linear_history       # the organizers' file (on the path through hotspot)


def public_problem(P, regime=None):
    """The `problem` block of one of the organizers' hot-spot runs, from its truth file's parameters."""
    return dict(family="hotspot", regime=regime or P["field"], L=P["L"], nu0=P["nu0"], nu_model="coulomb", field=P["field"],
                profile=dict(kind="cos_power", Tc=P["Tc"], Th=P["Th"], pw=P["pw"], H0=P["H0"]))


def load_truth(field):
    path = CODE.parent / "data" / f"hotspot_{field}_256_256_0.05.pkl"
    if not path.is_file():
        raise SystemExit(f"missing {path}: run `python -m closure_judge setup` first")
    return pickle.load(open(path, "rb"))


def hotspot_run(cls, d):
    """The organizers' harness.hotspot_run, the run done by our routine: one object for the coupled run and then the snapshots."""
    P = d["params"]
    g, state, heat = hotspot.build(public_problem(P), P["Nx"])
    c = cls()
    snaps, status, wall = hotspot.step_to(g, c, state, heat, H.TIMES)
    return dict(c=c, g=g, truth={int(round(s["t"])): s for s in d["truth"]}, snaps=snaps, status=status, wall=wall, name=c.name)


def linear_tier(cls, Nx=64, k=0.05, eps=1e-3):
    """The organizers' harness.linear_tier: 64 points, constant collision rate, field on, 200 output times."""
    out = {}
    for kl, tend in H.LINEAR_CASES:
        nu, L = k/kl, 2*np.pi/k
        g, state, heat = hotspot.build(dict(L=L, nu0=nu, nu_model="const", field="poisson",
                                            profile=dict(kind="cos_wave", eps=eps, k=k)), Nx)
        tout = list(np.linspace(tend/200, tend, 200))
        snaps, status, _ = hotspot.step_to(g, cls(), state, heat, tout)
        if status != "ok":
            out[kl] = status; continue
        Th = np.array([2*np.real(np.fft.fft(snaps[t]["T"])[1])/Nx for t in tout])
        tl = np.linspace(0, tend, 2001)
        dT, _ = linear_history(k, nu, eps, tl, N=500)
        out[kl] = float(np.max(np.abs(Th - np.interp(tout, tl, dT.real)))/eps)
    return out


def scorecard(cls, spec):
    """The dictionary the organizers' evaluate.main builds and saves."""
    fourier, _ = hotspot.load_entry("closures.py:Fourier")
    out = dict(entry=spec, tier2={}, baselines={})
    for field in ["poisson", "none"]:
        d = load_truth(field); tr = d["truth"]
        run, ref = hotspot_run(cls, d), hotspot_run(fourier, d)
        pri, post = H.apriori_snapshots(run), H.post_scores(run)
        out["name"] = run["name"]
        out["tier2"][field] = dict(status=run["status"], apriori_by_time=pri,
                                   apriori=None if pri is None else float(np.mean(list(pri.values()))),
                                   aposteriori=post.get(100), cost=run["wall"]/ref["wall"], wall=run["wall"])
        rows = {}
        for nm in d["fluid"]:                       # the baseline rows, from the saved truth file
            Tf = d["fluid"][nm][4]["T"]
            rows[nm] = dict(apriori="n/a" if nm == "Grad (4-moment)" else
                            float(np.mean([H.rel_q(d["apriori"][nm][i], tr[i]["q"]) for i in range(1, 5)])),
                            aposteriori=H.post_score(Tf, tr[4]["T"]) if np.all(np.isfinite(Tf)) else "failed")
        out["baselines"][field] = rows
    out["tier1"] = linear_tier(cls)
    return out


def show(out):
    print(f"Entry: {out['entry']}")
    for field, label in [("poisson", "Tier 2 (Poisson)"), ("none", "Tier 2b (field-free)")]:
        r = out["tier2"][field]
        print(f"\n{label}\n  {'closure':24s} {'a priori q':>10s} {'a posteriori T':>15s} {'cost':>6s}  gate")
        ap = "n/a" if r["apriori"] is None else r["apriori"]
        po = "failed" if r["aposteriori"] is None else r["aposteriori"]
        print(f"  {out['name'][:24]:24s} {H.fmt(ap, 10)} {H.fmt(po, 15)} {H.fmt(r['cost'], 6, 1)}  {r['status']}   <- entry")
        for nm, b in out["baselines"][field].items():
            print(f"  {nm[:24]:24s} {H.fmt(b['apriori'], 10)} {H.fmt(b['aposteriori'], 15)}")
    print("\nTier 1 (linear): max_t |T_hat - exact| / eps")
    for kl, e in out["tier1"].items():
        print(f"  k*lambda = {kl:<5g} {H.fmt(e, 8, 4)}")


def differences(ours, upstream, path="", skip=("cost", "wall", "entry")):
    """Every place where two scorecards differ: numbers by more than 1e-8, anything else at all."""
    if isinstance(ours, dict) and isinstance(upstream, dict):
        return [f"{path}/{k}: only in one" for k in set(ours) ^ set(upstream)] + \
               [x for k in sorted(set(ours) & set(upstream), key=str) if k not in skip for x in differences(ours[k], upstream[k], f"{path}/{k}", skip)]
    if isinstance(ours, float) and isinstance(upstream, float):
        return [] if abs(ours - upstream) <= 1e-8 else [f"{path}: {ours!r} against the organizers' {upstream!r}"]
    return [] if type(ours) is type(upstream) and ours == upstream else [f"{path}: {ours!r} against the organizers' {upstream!r}"]


def parser():
    ap = argparse.ArgumentParser(prog="python -m closure_judge compat", description="the organizers' scorecard for one entry, computed through this judge's fluid-run interface on the organizers' two public runs and five small-wave cases. Its a posteriori number is the organizers' a posteriori error: the error at the last time alone, over the reference's spread; the case error of `score` is the mean over the score times and is another number. Exit status 0: every problem ran to the end; 1: a gate failed (the organizers' script exits 0 then); 3: --verify found a mismatch.")
    ap.add_argument("entry", help="file.py:Class, a subclass of moments3.Closure")
    ap.add_argument("--verify", action="store_true", help="also run the organizers' evaluate.py unchanged and compare every number (to 1e-8) and status")
    return ap


def main(argv):
    a = parser().parse_args(argv)
    cls, files = hotspot.load_entry(a.entry)
    out = scorecard(cls, a.entry)
    show(out)
    gates = [out["tier2"][f]["status"] for f in out["tier2"]] + [v for v in out["tier1"].values() if isinstance(v, str)]
    failed = [g for g in gates if g != "ok"]
    code = 1 if failed else 0
    if a.verify:
        subprocess.run([sys.executable, "evaluate.py", f"{files[0]}:{cls.__name__}"], cwd=CODE, check=True, stdout=subprocess.DEVNULL)
        upstream = pickle.load(open(CODE.parent / "data" / f"eval_{cls.__name__}.pkl", "rb"))
        diff = differences(out, upstream)
        out["verify"] = dict(match=not diff, differences=diff)
        print("\nverify: " + ("match" if not diff else "mismatch\n  " + "\n  ".join(diff)))
        code = 3 if diff else code
    print(f"\ngates: {'all passed' if not failed else '; '.join(failed)}")
    out["gates_passed"] = not failed
    out["tier1"] = {str(k): v for k, v in out["tier1"].items()}
    for r in out["tier2"].values():
        r["apriori_by_time"] = r["apriori_by_time"] and {str(k): v for k, v in r["apriori_by_time"].items()}
    write_json(judge.result_dir(files, a.entry) / "compat_public.json", out)
    return code
