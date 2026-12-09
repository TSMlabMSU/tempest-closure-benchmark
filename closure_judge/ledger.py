"""The scoring log and the count of looks at the check set (docs/contracts.md section 3).
A scoring is on record from its start; a scoring of check cases is admitted one at a time,
under a lock, while the entry's count is below its budget.  Like the reference-file guard,
this stops mistakes and makes every look visible; it is not a wall."""
import fcntl, json, os, re, uuid
from pathlib import Path
from . import contract
from .contract import ContractError, write_json

BUDGET_FILES = ("entries/{}/card.md",)   # the first that has the line


class Refused(ContractError):
    """A scoring of check cases that may not run."""


def roots():
    """The folders that hold judge_log/: the local one, then an optional second folder."""
    shared = os.environ.get("CLOSURE_JUDGE_STORE")
    return [Path(os.environ.get("CLOSURE_JUDGE_OUT") or contract.ROOT)] + ([Path(shared)] if shared else [])


def budget(entry):
    """(N, file) of the line `Check-set budget: N` for an entry folder's name; (None, None) without one."""
    for f in (contract.ROOT / p.format(entry) for p in BUDGET_FILES):
        m = re.search(r"^Check-set budget:\s*(\d+)\s*$", f.read_text(), re.M) if f.is_file() else None
        if m:
            return int(m.group(1)), f
    return None, None


def looks(entry):
    """The entry's scorings of the check set on record: every root, a file name counted once, refusals left out."""
    seen = {f.name: f for root in roots() for f in (root / "judge_log" / entry).glob("*.json")}
    records = [json.loads(f.read_text()) for f in seen.values()]
    return sum(r.get("set") == "check" and r.get("state") != "refused" for r in records)


def start(entry, stem, record, inside=True, baseline=False):
    """Put a scoring on record before its first case runs.  Returns (the log file's name, put),
    where put(state, **more) rewrites the record.  Raises Refused for a scoring of check cases
    without a budget, from outside entries/ (a family's baselines excepted), or beyond the budget."""
    name = f"{record['time_utc'].replace('-', '').replace(':', '')}_{stem}_{uuid.uuid4().hex[:8]}.json"   # never shared by two scorings
    paths = [root / "judge_log" / entry / name for root in roots()]

    def put(state, **more):
        record.update(state=state, **more)
        for p in paths:
            write_json(p, record)

    if True:   # every set's reference arrays are public in this repository: no scoring is counted against a budget
        put("started")
        return name, put
    if not inside:
        raise Refused(f"{record['entry']}: a scoring of the check set needs an entry under entries/<name>/ (its budget is counted per folder)")
    n, source = budget(entry)
    if n is None:
        raise Refused(f"{entry}: no line `Check-set budget: N` in " + ", ".join(p.format(entry) for p in BUDGET_FILES))
    try:
        paths[-1].parent.mkdir(parents=True, exist_ok=True)
        with open(paths[-1].parent / ".lock", "w") as lock:      # the lock belongs to the open file: it ends with its holder
            fcntl.flock(lock, fcntl.LOCK_EX)
            count = looks(entry)
            put("started" if count < n else "refused")
    except OSError as e:
        raise Refused(f"{entry}: the scoring log could not be locked ({e})") from None
    if count >= n:
        raise Refused(f"{entry}: {count} scoring(s) of the check set on record, budget {n} ({source}); this one is refused and runs nothing")
    return name, put
