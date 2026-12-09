"""The `qualify` command: one verdict for an entry on one set.  A passed run is not a qualification;
this is: every check with grid doubling on, the family's entry rule, and the comparison with the
cost reference scored in the same job.  The output names what failed or was not available."""
import argparse, os
from pathlib import Path
from . import judge
from .compare import comparable, paired_difference
from .contract import ROOT, ContractError, load_case, sha256, write_json


def _trouble(res):
    """What kept a scoring from passing: its failed checks with their details (the unfinished cases among them)."""
    return "; ".join(f"{k}: {c['detail']}" for k, c in res["checks"].items() if c["state"] == "failed")


def parser():
    ap = argparse.ArgumentParser(prog="python -m closure_judge qualify", description="The qualification verdict of one entry on one set, which a PASSED run of `score` is not. Scores the entry with the doubled-grid check, scores the cost reference (Fourier's law for the hot spot) on the same cases and compares the two, and applies the family's entry rule on its known-answer cases. Prints every item as ok, failed or not available, then `VERDICT: QUALIFIES on set NAME` or `VERDICT: DOES NOT QUALIFY on set NAME: <the items>`; writes qualify_<set>.json beside the entry's result files; exit status 0 or 1, and 2 when a scoring was refused. On the check set it spends one of the entry's looks.")
    ap.add_argument("entry", help="file.py:Class, as for `score`")
    ap.add_argument("--set", default="public", help="the set the verdict is about: public (default), train, check")
    ap.add_argument("--data", help="root folder of the case records (default: $CLOSURE_JUDGE_DATA, else data/)")
    ap.add_argument("--resamples", type=int, default=10000, help="resamples of whole groups for the comparison's interval (default 10000)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the resamples (default 0)")
    return ap


def main(argv):
    a = parser().parse_args(argv)
    data = Path(a.data or os.environ.get("CLOSURE_JUDGE_DATA") or ROOT / "data")
    sources, items = {}, {}

    def scoring(role, spec, paths, where, grid=False):
        stem = f"score_{where}{'_gridcheck' if grid else ''}"
        print(f"--- {role}: {spec} on {where}{', doubled grid on' if grid else ''} ---")
        res = judge.score(spec, paths, grid, "qualify " + " ".join(argv), data, stem)
        judge.show(res)
        kept = judge.save(res, stem)
        sources[role] = dict(path=os.path.relpath(kept, ROOT), sha256=sha256(kept))
        return res, kept

    try:
        paths = sorted((data / a.set).glob("*.json"))
        if not paths:
            raise ContractError(f"found 0 case record(s) for {a.set} under {data}; has `python -m closure_judge setup` run?")
        fam = judge.family(load_case(paths[0]))
        rule_set = getattr(fam, "ENTRY_RULE_SET", None)
        rule_paths = sorted((data / rule_set).glob("*.json")) if rule_set else []
        named = {}
        for case in map(load_case, paths + rule_paths):
            named.setdefault(case["scored"]["cost_reference"], []).append(case["name"])
        if len(named) != 1:
            raise ContractError("the cases name more than one cost reference: " + "; ".join(f"{k} ({', '.join(v)})" for k, v in named.items()))
        reference = next(iter(named))

        entry, kept = scoring("entry", a.entry, paths, a.set, grid=True)
        items.update(entry["checks"])
        ref, _ = scoring("reference", reference, paths, a.set)
        why, comparison = _trouble(ref) or "; ".join(comparable(entry, ref)), None
        if not why:
            rows = entry["cases"], ref["cases"]
            comparison = paired_difference(*({r["name"]: r["error"] for r in x} for x in rows), {r["name"]: r["group"] for r in rows[0]}, a.resamples, a.seed)
        items["comparison"] = dict(state="not available", detail=f"the cost reference {reference}: {why}") if why else dict(
            state="ok", detail=f"overall {comparison['overall_a']:.4f} beside the cost reference's {comparison['overall_b']:.4f} ({entry['label']}); "
            + ("95% interval of the difference [{:+.4f}, {:+.4f}]".format(*comparison["interval"]) if comparison["interval"] else "no interval: one group"))
        if rule_set:
            state, detail = "not available", f"no case records in {data / rule_set}"
            if rule_paths:
                e, _ = scoring("entry_rule_entry", a.entry, rule_paths, rule_set)
                r, _ = scoring("entry_rule_reference", reference, rule_paths, rule_set)
                why = _trouble(r) or "; ".join(comparable(e, r) + [f"{c['name']}: no finite raw mean" for c in r["cases"] if c["raw"] is None])
                if why:
                    detail = f"the cost reference {reference}: {why}"
                elif not e["passed"]:
                    state, detail = "failed", _trouble(e)
                else:
                    state, detail = fam.entry_rule(*({c["name"]: c["raw"] for c in x["cases"]} for x in (e, r)))
            items["entry_rule"] = dict(state=state, detail=detail)
    except ContractError as e:
        print(f"error: {e}")
        return 2

    failed = [k for k, v in items.items() if v["state"] != "ok"]
    print(f"--- verdict of {a.entry} on set {a.set} ({entry['label']}) ---")
    for k, v in items.items():
        print(f"{k}: {v['state']}  ({v['detail']})")
    print(f"VERDICT: QUALIFIES on set {a.set}" if not failed else
          f"VERDICT: DOES NOT QUALIFY on set {a.set}: " + ", ".join(f"{k} ({items[k]['state']})" for k in failed))
    write_json(kept.parent.parent / f"qualify_{a.set}.json", {k: entry[k] for k in ("entry", "entry_files", "set", "label", "time_utc", "commit")} | dict(
        verdict="does not qualify" if failed else "qualifies", failed=failed, items=items, comparison=comparison, sources=sources))
    return 1 if failed else 0
