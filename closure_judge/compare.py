"""The `compare` command: did a change help?  A paired difference of two overall scores with an interval from
resampling whole groups of cases, and the check that two result files can be compared at all."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np

FEW_GROUPS = 15        # protocol's number of independent held-out groups; below it the interval is flagged as uncertain


def paired_difference(a, b, groups, resamples=10000, seed=0):
    """Overall A, overall B, A - B and the 95% interval of A - B over resamples of whole groups (same draws for both)."""
    if not (a and set(a) == set(b) == set(groups)):
        raise ValueError(f"a, b and groups need the same, non-empty case names; differing: {sorted(set(a) ^ set(b) ^ set(groups))}")
    for label, errs in (("a", a), ("b", b)):
        bad = sorted(k for k, v in errs.items() if not (np.isfinite(v) and v > 0))
        if bad:
            raise ValueError(f"errors in {label} must be finite and positive; not so for {bad}")
    names = sorted(a)
    la, lb = (np.log([e[n] for n in names]) for e in (a, b))
    gnames = sorted(set(groups.values()))
    member = np.array([[groups[n] == g for n in names] for g in gnames], float)      # groups x cases
    sa, sb, cnt = member @ la, member @ lb, member.sum(1)
    out = dict(overall_a=float(np.exp(la.mean())), overall_b=float(np.exp(lb.mean())), groups=len(gnames), cases=len(names),
               resamples=int(resamples), seed=int(seed), interval=None, tie=None)
    out["difference"], out["ratio"] = out["overall_a"] - out["overall_b"], out["overall_a"]/out["overall_b"]
    if len(gnames) >= 2:
        idx = np.random.default_rng(seed).integers(0, len(gnames), size=(resamples, len(gnames)))
        n = cnt[idx].sum(1)
        d = np.exp(sa[idx].sum(1)/n) - np.exp(sb[idx].sum(1)/n)
        lo, hi = map(float, np.percentile(d, [2.5, 97.5]))
        out["interval"], out["tie"] = [lo, hi], bool(lo <= 0 <= hi)
    return out


def comparable(res_a, res_b):
    """The reasons two result files cannot be compared (each names the case and what differs); empty when they can."""
    rows_a, rows_b = ({r["name"]: r for r in res["cases"]} for res in (res_a, res_b))
    reasons = [f"{n}: only in the {w} file" for w, x, y in (("first", rows_a, rows_b), ("second", rows_b, rows_a)) for n in sorted(set(x) - set(y))]
    for n in sorted(set(rows_a) & set(rows_b)):
        ra, rb = rows_a[n], rows_b[n]
        if "record" not in ra or "record" not in rb:
            reasons.append(f"{n}: no record checksum (scored before records were kept)")
        elif ra["record"] != rb["record"]:
            reasons.append(f"{n}: record differs")
        if ra["reference"] != rb["reference"]:
            reasons.append(f"{n}: reference differs")
    if res_a["solver_files"] != res_b["solver_files"]:
        reasons.append("solver_files differ")
    return reasons


def parser():
    ap = argparse.ArgumentParser(prog="python -m closure_judge compare", description="Compare two result files of `score` scored on the same cases. Refuses (exit status 2) when the case records, reference checksums or solver files differ. Prints both overall scores, the difference A - B, the ratio, the 95% interval from 10,000 resamples of whole groups of cases, and the cases sorted by their difference. Reads two files, writes nothing.")
    ap.add_argument("a", help="result file of the entry A")
    ap.add_argument("b", help="result file of the baseline B (e.g. Fourier's law's saved result)")
    ap.add_argument("--resamples", type=int, default=10000, help="number of resamples of whole groups (default 10000)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the resamples (default 0)")
    return ap


def main(argv):
    a = parser().parse_args(argv)
    try:
        res = [json.loads(Path(p).read_text()) for p in (a.a, a.b)]
    except (OSError, ValueError) as e:
        print(f"error: {e}")
        return 2
    for tag, r in zip("AB", res):
        files = r.get("entry_files")      # the bundled result files of this repository carry none
        print(f"{tag}: {r['entry']}  {r['time_utc']}  set {r['set']}: {r['label']}  entry files "
              + ("n/a" if files is None else hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:8]))
    reasons = comparable(*res)
    if reasons:
        print("not comparable:\n" + "\n".join("  " + s for s in reasons))
        return 2
    rows = [{r["name"]: r for r in x["cases"]} for x in res]
    ea, eb, grp = ({n: r[k] for n, r in rows[i].items()} for i, k in ((0, "error"), (1, "error"), (0, "group")))
    try:
        r = paired_difference(ea, eb, grp, a.resamples, a.seed)
    except ValueError as e:
        print(f"error: {e}")
        return 2
    print(f"overall A {r['overall_a']:.4f}   overall B {r['overall_b']:.4f}   A - B {r['difference']:+.4f}   A / B {r['ratio']:.3f}")
    if r["interval"] is None:
        print(f"no interval: one group  ({r['cases']} cases)")
    else:
        print(f"95% interval of A - B: [{r['interval'][0]:+.4f}, {r['interval'][1]:+.4f}]  ({r['groups']} groups, {r['cases']} cases, "
              f"{r['resamples']} resamples of whole groups, seed {r['seed']}): " + ("contains zero" if r["tie"] else "excludes zero"))
        if r["groups"] < FEW_GROUPS:
            print("with so few independent groups the 95% of this interval is itself uncertain")
    print("cases, by A - B:")
    for n in sorted(ea, key=lambda n: ea[n] - eb[n], reverse=True):
        print(f"  {n}  [{grp[n]}]  A {ea[n]:.4f}  B {eb[n]:.4f}  {ea[n] - eb[n]:+.4f}")
    return 0
