"""The judge's core: the error arithmetic, the scoring of one entry on case records, and the
`score` command.  It names no family, no solver and no quantity: everything about a problem
comes from the case record and from the module closure_judge.families.<problem.family>."""
import argparse, datetime, importlib, os, platform, socket, subprocess
from pathlib import Path
import numpy as np
from . import guard, ledger
from .contract import ROOT, ContractError, find_reference, load_case, load_reference, sha256, write_json

GRID_FACTOR = 1.25          # policy number of the protocol: a doubled grid may raise the error by at most this
TIMED = 4                   # the timing subset: the first four cases in name order (cost ratio)


def time_error(pred, ref, guard):
    """Error at one score time: rms gap over the larger of the reference's spread and the guard."""
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    return float(np.sqrt(np.mean((pred - ref)**2))/max(np.std(ref), guard))


def case_error(by_time, floor):
    """Mean over the score times, held between the floor and 1; anything not finite counts as 1."""
    m = float(np.mean(by_time))
    return min(1.0, max(floor, m)) if np.isfinite(m) else 1.0


def overall(errors):
    """Geometric mean of the case errors."""
    return float(np.exp(np.mean(np.log(errors))))


def family(case):
    return importlib.import_module("closure_judge.families." + case["problem"]["family"])


def _run(fam, case, factory, **kw):
    """One run of a fresh entry object; an object that cannot be made is a failed run."""
    try:
        entry = factory()
    except Exception as e:
        return dict(status=f"failed at t=0 ({type(e).__name__}: {e})", wall_s=0.0, times=[], fields={})
    return fam.run(case, entry, case["score_times"], **kw)


def _raw(case, ref, result):
    """Errors at the score times the run reached, and their mean when it reached them all (else None)."""
    sc = case["scored"]
    pred = result["fields"].get(sc["quantity"], [])
    errs = [time_error(pred[i], ref[sc["quantity"]][row], sc["scale"]["guard_fraction"]*sc["scale"]["excursion"])
            for i, row in enumerate(ref["_rows"][:len(result["times"])])]
    done = result["status"] == "ok" and len(errs) == len(case["score_times"])
    return errs, float(np.mean(errs)) if done else None


def _commit():
    if os.environ.get("CLOSURE_JUDGE_COMMIT"):
        return os.environ["CLOSURE_JUDGE_COMMIT"]
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    try:
        return (git("rev-parse", "HEAD") or "unknown") + ("+changes" if git("status", "--porcelain") else "")
    except OSError:
        return "unknown"


def load(entry_spec, case_paths, data=None, refs=None, need=None):
    """The case records in name order, their references (only those of the cases whose index is in `need`, when given;
    from refs, a cache by case name, when given) and the entry, loaded inside the guard.  Writes nothing."""
    cases = sorted((load_case(p) for p in case_paths), key=lambda c: c["name"])
    if not cases or len({c["problem"]["family"] for c in cases}) != 1:
        raise ContractError("a scoring needs at least one case, and cases of one family")
    sets = {c["set"] for c in cases}
    if "check" in sets and len(sets) > 1:
        raise ContractError("cases of the check set are never scored together with cases of another set")
    setname = sets.pop() if len(sets) == 1 else "mixed"
    fam = family(cases[0])
    shared = os.environ.get("CLOSURE_JUDGE_STORE")
    refused = [c["_path"].parent for c in cases] + [find_reference(c).parent for c in cases] \
        + [d for d in (data, shared) if d] + list(fam.REFERENCE_DIRS)
    hits = []                                        # the guard is on whenever entry code runs; the judge reads files outside it
    refs = {} if refs is None else refs
    for k, c in enumerate(cases):                    # checksums and times are checked before the entry runs
        if (need is None or k in need) and c["name"] not in refs:
            refs[c["name"]] = load_reference(c)
    with guard.on(refused, hits):
        factory, files = fam.load_entry(entry_spec)
    first, eid = Path(files[0]).resolve(), entry_id(files, entry_spec)
    return dict(entry=entry_spec, cases=cases, setname=setname, fam=fam, refused=refused, hits=hits, refs=refs,
                factory=factory, files=files, first=first, eid=eid)


def prepare(entry_spec, case_paths, command="", data=None, stem=None, refs=None):
    """A scoring up to its first case: `load`, then the scoring put on record (ledger.py)."""
    s = load(entry_spec, case_paths, data, refs)
    cases, fam, setname, first, eid = s["cases"], s["fam"], s["setname"], s["first"], s["eid"]
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    commit = _commit()
    log, put = ledger.start(eid, stem or f"score_{setname}", dict(time_utc=now, command=command, entry=entry_spec, set=setname,
                            commit=commit, cases=[c["name"] for c in cases]), inside=ROOT / "entries" / eid in first.parents,
                            baseline=first in [Path(f).resolve() for f in getattr(fam, "BASELINE_FILES", ())])
    s.update(command=command, now=now, commit=commit, log=log, put=put)
    return s


def timing_task(entry_spec, case_paths, data=None, mark=lambda x: None):
    """An entry's timing cases in a process that has loaded only this entry: `load` (with those cases' references
    alone), then `timing_block`.  The parallel judge forks these processes before it loads the frozen entries, so that an
    entry's run times, and its cost ratio, do not depend on the other entries loaded in the same process."""
    s = load(entry_spec, case_paths, data, need=set(range(TIMED)))
    return timing_block(s, range(min(TIMED, len(s["cases"]))), mark)


def timing_block(s, idx, mark=lambda x: None):
    """The timing cases idx of a scoring in one process, as the serial judge times them: the entry on each case, then the
    cost reference on each between two marks, then each case's errors, diagnostics and checks (`_finish`).  Both paths
    use it.  Returns the outcomes in the order of idx."""
    fam, hits, results, walls = s["fam"], {i: [] for i in idx}, {}, {}
    for i in idx:
        with guard.on(s["refused"], hits[i]):
            results[i] = _run(fam, s["cases"][i], s["factory"])
    mark("cost reference")
    for i in idx:
        with guard.on(s["refused"], hits[i]):
            walls[i] = _run(fam, s["cases"][i], fam.load_entry(s["cases"][i]["scored"]["cost_reference"])[0])["wall_s"]
    mark(None)
    return [_finish(s, i, results[i], walls[i], hits[i]) for i in idx]


def case_task(s, i, timed=False, mark=lambda x: None):
    """Case i of a scoring, the same in both paths: the entry's run, then `_finish`; with timed, case i alone through
    `timing_block`."""
    if timed:
        return timing_block(s, [i], mark)[0]
    hits = []
    with guard.on(s["refused"], hits):
        result = _run(s["fam"], s["cases"][i], s["factory"])
    return _finish(s, i, result, None, hits)


def _finish(s, i, result, cost_wall, hits):
    """A case's errors, then its diagnostics and two check values inside the guard.  An exception of the diagnostics
    propagates.  Returns plain values, no field arrays."""
    fam, case = s["fam"], s["cases"][i]
    ref = s["refs"][case["name"]]
    errs, raw = _raw(case, ref, result)
    with guard.on(s["refused"], hits):
        diag = fam.diagnostics(case, ref, s["factory"], result)
        checks = fam.check_case(case, s["factory"])
    return dict(status=result["status"], wall_s=result["wall_s"], errs=errs, raw=raw, diag=diag, checks=checks, hits=hits,
                cost_wall=cost_wall)


def died(code):
    """The outcome of a case whose process ended without a result: the case fails, and so do the entry checks."""
    return dict(status=f"failed: worker process died ({code})", wall_s=0.0, errs=[], raw=None, diag={}, checks=None, hits=[],
                cost_wall=None, died=code)


def score(entry_spec, case_paths, grid_check=False, command="", data=None, stem=None):
    """Score one entry on the given case records and log the scoring (ledger.py); returns the result
    file's content (docs/contracts.md) and writes no result file: that is `save`."""
    s = prepare(entry_spec, case_paths, command, data, stem)
    t = min(TIMED, len(s["cases"]))
    return assemble(s, timing_block(s, range(t)) + [case_task(s, i) for i in range(t, len(s["cases"]))], grid_check)


def assemble(s, outs, grid_check=False):
    """The result file's content from the case outcomes, in case order; the scoring log is marked finished."""
    cases, fam, factory, hits = s["cases"], s["fam"], s["factory"], list(s["hits"])
    rows, raws = [], {}
    for case, o in zip(cases, outs):
        hits += o["hits"]
        errs, raw = o["errs"], o["raw"]
        raws[case["name"]] = raw
        done = raw is not None
        err = case_error(errs, case["scored"]["floor"]) if done else 1.0
        rows.append(dict(name=case["name"], set=case["set"], group=case["group"], regime=fam.regime(case),
                         status=o["status"] if done or o["status"] != "ok" else "failed: score times missing",
                         error=err, by_time={str(t): e for t, e in zip(case["score_times"], errs)},
                         wall_s=o["wall_s"], diagnostics=o["diag"], reference=case["checksums"]["reference"],
                         record=sha256(case["_path"]), raw=raw if done and np.isfinite(raw) else None,
                         floor=case["scored"]["floor"], replay=getattr(fam, "replay_error", lambda c: None)(case)))

    walls = [o["cost_wall"] for o in outs[:TIMED]]  # the timing subset: the first four cases in name order
    ref_wall = sum(walls) if None not in walls else 0.0
    cost = dict(ratio=sum(o["wall_s"] for o in outs[:TIMED])/ref_wall if ref_wall > 0 else None,
                cases=[c["name"] for c in cases[:TIMED]])

    dead = [f"worker process died ({o['died']}) on {c['name']}" for c, o in zip(cases, outs) if "died" in o]
    if dead:
        checks = dict(entry_rules=dict(state="failed", detail="; ".join(dead)))
    else:
        checks = dict(fam.check_values([(c["name"], o["checks"]) for c, o in zip(cases, outs)]))
    bad = [r["name"] for r in rows if r["status"] != "ok"]
    checks["runs_to_the_end"] = dict(state="failed" if bad else "ok", detail="did not finish: " + ", ".join(bad) if bad else "all cases finished")
    checks["no_reference_reads"] = dict(state="failed" if hits else "ok", detail=", ".join(sorted(set(hits))) or "none")
    checks["grid_doubling"] = dict(state="not run", detail="needs --grid-check")
    if grid_check:
        parts, ok = [], True
        for case in cases:
            with guard.on(s["refused"], hits):
                r2 = _run(fam, case, factory, refine=2)
            raw1, raw2 = raws[case["name"]], _raw(case, s["refs"][case["name"]], r2)[1]
            ok &= raw1 is not None and raw2 is not None and (raw2 <= GRID_FACTOR*raw1 or raw2 <= case["scored"]["floor"])
            parts.append(f"{case['name']}: {raw1} at n, {raw2} at 2n")
        checks["grid_doubling"] = dict(state="ok" if ok else "failed", detail="; ".join(parts))

    regimes = {}
    for r in rows:
        regimes.setdefault(r["regime"], []).append(r["error"])
    worst, first, eid, files = max(rows, key=lambda r: r["error"]), s["first"], s["eid"], s["files"]
    folder = ROOT / "entries" / eid if ROOT / "entries" in first.parent.parents else first.parent   # checksums are keyed from entries/<name>/
    try:
        import scipy; scipy_version = scipy.__version__
    except ImportError:
        scipy_version = None
    res = dict(command=s["command"], entry=s["entry"], entry_files={os.path.relpath(f, folder): sha256(f) for f in files},
                commit=s["commit"], solver_files={Path(f).name: sha256(f) for f in fam.SOLVER_FILES},
                versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy_version),
                host=socket.gethostname(), time_utc=s["now"],
                set=s["setname"], label="held-out score" if s["setname"] == "heldout" else "public score, not a ranking",
                overall=overall([r["error"] for r in rows]), completion=sum(r["status"] == "ok" for r in rows)/len(rows),
                worst=dict(name=worst["name"], error=worst["error"]), by_regime={k: overall(v) for k, v in regimes.items()},
                cost=cost, checks=checks, passed=not bad and all(c["state"] != "failed" for c in checks.values()),
                cases=rows, _files=[str(f) for f in files], _log=s["log"])
    s["put"]("finished", entry_files=res["entry_files"], overall=res["overall"])
    return res


def save(res, stem):
    """Write a scoring's result file (the latest of its stem) and the copy no later scoring replaces,
    history/<the scoring's log file name>, both in the entry's result folder; returns the copy's path."""
    folder, kept = result_dir(res.pop("_files"), res["entry"]), res.pop("_log")
    for path in (folder / f"{stem}.json", folder / "history" / kept):
        write_json(path, res)
    return folder / "history" / kept


def _out():
    """Where results of entries outside entries/, and the scoring log, are written (the repository root)."""
    return Path(os.environ.get("CLOSURE_JUDGE_OUT") or ROOT)


def entry_id(files, entry_spec):
    """The entry folder's name under entries/, else <file>-<Class>."""
    first = Path(files[0]).resolve()
    if ROOT / "entries" in first.parents and first.parent != ROOT / "entries":
        return first.relative_to(ROOT / "entries").parts[0]
    return f"{first.stem}-{entry_spec.rpartition(':')[2]}"


def result_dir(files, entry_spec):
    first, eid = Path(files[0]).resolve(), entry_id(files, entry_spec)
    return ROOT / "entries" / eid / "results" if ROOT / "entries" in first.parents and first.parent != ROOT / "entries" \
        else _out() / "results" / eid


def _num(x):
    return "n/a" if x is None else f"{x:.4f}"


def show(res):
    for c in res["cases"]:
        print(f"{c['name']}  [{c['regime']}]  {c['status']}\n    error at "
              + "  ".join(f"t={float(t):g}: {e:.4f}" for t, e in c["by_time"].items())
              + f"\n    raw mean {_num(c['raw'])}   case error {c['error']:.4f}   floor {c['floor']:.4f}   replay {_num(c['replay'])}"
              + ("\n    at the floor: the score cannot tell this case from a better one" if c["raw"] is not None and c["raw"] <= c["floor"] else "")
              + f"\n    run time {c['wall_s']:.1f} s   "
              + "   ".join(f"{k} {v:.4g}" if v is not None else f"{k} n/a" for k, v in c["diagnostics"].items()))
    print(f"overall {res['overall']:.4f}  (set {res['set']}: {res['label']})   completion {res['completion']:.2f}   "
          f"worst {res['worst']['name']} {res['worst']['error']:.4f}")
    print("by regime: " + ";  ".join(f"{k}: {v:.4f}" for k, v in res["by_regime"].items()))
    print("cost (run time over the cost reference's): " + ("n/a" if res["cost"]["ratio"] is None else f"{res['cost']['ratio']:.2f}"))
    for k, c in res["checks"].items():
        print(f"check {k}: {c['state']}  ({c['detail']})")
    print("PASSED (this run and its checks; not a qualification)" if res["passed"] else "FAILED")


def parser():
    ap = argparse.ArgumentParser(prog="python -m closure_judge score", description="Score one entry on one case or one set of case records. Prints the error at every score time, the case errors and the overall score with the name of its set; writes the result file, a copy under history/ that no later scoring replaces, and a scoring-log file; exit status 1 when a case or an entry check failed. PASSED means that this run finished and its checks held (the doubled grid only with --grid-check); it is not a qualification, which is the verdict of `qualify`. The case error is the mean over the score times, held between the floor and 1; it is not the organizers' a posteriori error, the error at the last time alone, which `compat` computes.")
    ap.add_argument("entry", help="file.py:Class (for the hot spot: a subclass of moments3.Closure). An entry computes in double precision; weights stored in single precision are cast")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--case", help="score this one case")
    g.add_argument("--set", help="score every case of this set: public (default), train, check, heldout (the testing set)")
    ap.add_argument("--data", help="root folder of the case records (default: $CLOSURE_JUDGE_DATA, else data/)")
    ap.add_argument("--grid-check", action="store_true", help="also run every case on a doubled grid (about eight times the cost)")
    return ap


def main(argv):
    a = parser().parse_args(argv)
    data, label = Path(a.data or os.environ.get("CLOSURE_JUDGE_DATA") or ROOT / "data"), a.case or a.set or "public"
    stem = f"score_{label}{'_gridcheck' if a.grid_check else ''}"
    try:
        paths = sorted(data.glob(f"*/{a.case}.json")) if a.case else sorted((data / label).glob("*.json"))
        if not paths and label.split("_")[0] == "heldout":
            raise ContractError(f"{label}: no case record of the held-out (testing) set was found; the library is in data/")
        if not paths and label.split("_")[0] == "practice":
            raise ContractError(f"{label}: the practice cases are not part of this repository")
        if not paths or (a.case and len(paths) != 1):
            raise ContractError(f"found {len(paths)} case record(s) for {label} under {data}; has `python -m closure_judge setup` run?")
        res = score(a.entry, paths, a.grid_check, "score " + " ".join(argv), data, stem)
    except ContractError as e:
        print(f"error: {e}")
        return 2
    show(res)
    save(res, stem)
    return 0 if res["passed"] else 1
