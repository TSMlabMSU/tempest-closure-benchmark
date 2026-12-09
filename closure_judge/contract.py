"""Reads, checks and writes the case record and reference files of docs/contracts.md."""
import hashlib, json, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TOP = ("name", "set", "group", "grid", "score_times", "scored", "checksums", "problem")
SETS = ("train", "check", "heldout", "practice", "public", "fixture")


class ContractError(ValueError):
    pass


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _check(case):
    def need(ok, msg):
        if not ok:
            raise ContractError(msg)
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
    need(isinstance(case, dict), "the record is not a JSON object")
    need(not set(TOP) - set(case), f"missing top-level key: {sorted(set(TOP) - set(case))}")
    need(not set(case) - set(TOP), f"unknown top-level key: {sorted(set(case) - set(TOP))}")
    need(case["set"] in SETS, f"set {case['set']!r} is not one of {SETS}")
    shape, times, sc = case["grid"].get("shape"), case["score_times"], case["scored"]
    need(isinstance(shape, list) and shape and all(type(n) is int and n > 0 for n in shape),
         "grid.shape must be a non-empty list of positive integers")
    need(isinstance(times, list) and times and all(map(num, times)) and all(a < b for a, b in zip(times, times[1:])),
         "score_times must be a non-empty increasing list of numbers")
    scale = sc.get("scale", {})
    need(isinstance(sc.get("quantity"), str) and isinstance(sc.get("cost_reference"), str) and num(sc.get("floor"))
         and num(scale.get("guard_fraction")) and num(scale.get("excursion")),
         "scored needs quantity, scale.guard_fraction, scale.excursion, floor and cost_reference")
    need(scale["excursion"] > 0, "scored.scale.excursion must be positive")
    need(isinstance(case["checksums"].get("reference"), str) and isinstance(case["checksums"].get("code"), dict),
         "checksums needs reference and code")
    need(isinstance(case["problem"].get("family"), str), "problem.family must be a string")


def load_case(path):
    """Read and check one record; adds the private key _path."""
    path = Path(path).resolve()
    try:
        case = json.loads(path.read_text())
        _check(case)
    except (OSError, ValueError, KeyError, AttributeError, TypeError) as e:
        raise ContractError(f"{path.name}: {e}") from None
    case["_path"] = path
    return case


def find_reference(case):
    name = f"{case['name']}.ref.npz"
    beside = case["_path"].parent / name
    if beside.exists():
        return beside
    shared = os.environ.get("CLOSURE_JUDGE_STORE")
    if shared and (Path(shared) / "refs" / case["set"] / name).exists():
        return Path(shared) / "refs" / case["set"] / name
    if case["set"] in ("check", "heldout", "practice"):
        raise ContractError(f"{case['name']}: the reference arrays of the {case['set']} set are not public, so this case cannot be scored here")
    raise ContractError(f"{case['name']}: no reference file {name} beside the record or in the shared folder")


def load_reference(case):
    """The reference arrays, checked against the record; "_rows" maps score times to stored rows."""
    path = find_reference(case)
    if sha256(path) != case["checksums"]["reference"]:
        raise ContractError(f"{case['name']}: reference file does not match its checksum")
    with np.load(path, allow_pickle=False) as z:
        ref = {k: z[k] for k in z.files}
    q = case["scored"]["quantity"]
    for key in ("x", "t", q):
        if key not in ref:
            raise ContractError(f"{case['name']}: reference file lacks array {key!r}")
    want = (len(ref["t"]), *case["grid"]["shape"])
    if ref[q].shape != want:
        raise ContractError(f"{case['name']}: {q} has shape {ref[q].shape}, expected {want}")
    tol = 1e-9 * case["score_times"][-1]
    rows = []
    for s in case["score_times"]:
        i = int(np.argmin(np.abs(ref["t"] - s)))
        if abs(ref["t"][i] - s) > tol:
            raise ContractError(f"{case['name']}: score time {s} is not a stored time")
        rows.append(i)
    ref["_rows"] = rows
    return ref


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")      # written whole, then renamed: no reader sees half a file
    tmp.write_text(json.dumps(obj, indent=1, default=_plain) + "\n")
    os.replace(tmp, path)


def _plain(o):
    if isinstance(o, (np.generic, np.ndarray)):
        return o.tolist()
    raise TypeError(f"cannot write {type(o).__name__}")


def write_case(folder, record, arrays):
    """Write <name>.ref.npz and <name>.json into folder; returns the record's path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    npz = folder / f"{record['name']}.ref.npz"
    np.savez(npz, **arrays)
    record["checksums"]["reference"] = sha256(npz)
    out = folder / f"{record['name']}.json"
    write_json(out, {k: v for k, v in record.items() if not k.startswith("_")})
    return out
