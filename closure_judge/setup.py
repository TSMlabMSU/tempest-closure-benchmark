"""setup: remake the organizers' two public kinetic runs when they are missing (their
hotspot.py, unchanged), write them as case records and reference arrays (docs/contracts.md),
check the four baselines against the organizers' table, and optionally unpack the public scenario
library archive or regenerate the frozen train set without an archive."""
import argparse, json, os, pathlib, subprocess, sys, tarfile
import numpy as np
from .contract import ROOT, sha256, write_case
from .compat import load_truth, public_problem
from .families.hotspot import CODE, harness as H

# a posteriori T at t = 100 as the organizers' evaluate.py prints it
ORGANIZERS = {"poisson": {"Fourier": "0.23", "Flux-limited (f=0.1)": "0.69", "Linear kernel": "0.22", "Grad (4-moment)": "failed"},
        "none": {"Fourier": "0.19", "Flux-limited (f=0.1)": "0.37", "Linear kernel": "0.18", "Grad (4-moment)": "failed"}}
REGIME = {"poisson": "field on", "none": "field off"}


def public_case(field, folder):
    d = load_truth(field); tr = d["truth"]
    T = np.array([s["T"] for s in tr])
    record = dict(name=f"public_{field}", set="public", group="public", grid=dict(shape=[int(d["params"]["Nx"])]),
                  score_times=[float(t) for t in H.TIMES],
                  scored=dict(quantity="T", scale=dict(guard_fraction=0.05, excursion=float(np.max(T.max(1) - T.min(1)))),
                              floor=0.005, cost_reference="closures.py:Fourier"),
                  checksums=dict(code={f: sha256(CODE / f) for f in ("vlb.py", "hotspot.py")}),
                  problem=public_problem(d["params"], REGIME[field] + "; the error at t=100 is the organizers' a posteriori T"))
    arrays = dict(x=d["x"], t=np.array([s["t"] for s in tr]), T=T, **{k: np.array([s[k] for s in tr]) for k in ("n", "u", "q")})
    return write_case(folder, record, arrays)


def parser():
    ap = argparse.ArgumentParser(prog="python -m closure_judge setup", description="Remake the organizers' two public runs when missing, check the baselines, and unpack the public library archive or regenerate the frozen train set when no archive is available.")
    ap.add_argument("--data", default=os.environ.get("CLOSURE_JUDGE_DATA", ROOT / "data"), help="root folder of the case records (default data/)")
    ap.add_argument("--archive", default="auto", help="path to public library tar.gz to unpack into --data (default 'auto': checks dist/, falling back to --remake-train if train data is absent; use 'none' to skip library setup)")
    ap.add_argument("--remake-train", action="store_true", help="regenerate frozen train cases and references from docs/protocol_cells.json without an archive")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")), help="parallel worker count for --remake-train (default: $SLURM_CPUS_PER_TASK, else 1)")
    ap.add_argument("--seed", type=int, default=20261205, help="draw seed for --remake-train (default 20261205)")
    return ap


def _resolve_archive(spec):
    if not spec or spec == "none":
        return None
    if spec != "auto":
        p = pathlib.Path(spec)
        if not p.is_file():
            raise FileNotFoundError(f"public library archive not found: {p}")
        return p
    cands = [ROOT / "dist/tempest_public_library_v1.tar.gz"]
    shared = os.environ.get("CLOSURE_JUDGE_STORE", "").strip()
    if shared:
        cands.append(pathlib.Path(shared) / "dist/tempest_public_library_v1.tar.gz")
    for p in cands:
        if p.is_file():
            return p
    return None


def _train_set_complete(data_root):
    train_dir = pathlib.Path(data_root) / "train"
    inv_path = ROOT / "data/split.json"
    if inv_path.is_file():
        names = json.loads(inv_path.read_text())["sets"]["train"]["cases"]
        return bool(names) and all((train_dir / f"{n}.json").is_file() and (train_dir / f"{n}.ref.npz").is_file() for n in names)
    proto_path = ROOT / "docs/protocol_cells.json"
    if proto_path.is_file():
        want = 2 * int(json.loads(proto_path.read_text()).get("train_n_groups", 24))
        jsons = {p.stem for p in train_dir.glob("*.json")}
        refs = {p.name[: -len(".ref.npz")] for p in train_dir.glob("*.ref.npz")}
        return len(jsons & refs) >= want
    return False


def main(argv):
    a = parser().parse_args(argv)
    data_root = pathlib.Path(a.data)
    ok = True
    for field in ("poisson", "none"):
        if not (CODE.parent / "data" / f"hotspot_{field}_256_256_0.05.pkl").is_file():
            (CODE.parent / "data").mkdir(exist_ok=True)
            print(f"setup: python hotspot.py {field}  (the organizers' kinetic run)", flush=True)
            subprocess.run([sys.executable, "hotspot.py", field], cwd=CODE, check=True)
        print(f"setup: wrote {public_case(field, data_root / 'public')}")
        d = load_truth(field)
        for nm, want in ORGANIZERS[field].items():
            Tf = d["fluid"][nm][4]["T"]
            got = f"{H.post_score(Tf, d['truth'][4]['T']):.2f}" if np.all(np.isfinite(Tf)) else "failed"
            ok &= got == want
            print(f"  {field:8s} {nm:22s} a posteriori T {got:>6s}   the organizers' table {want:>6s}   {'ok' if got == want else 'MISMATCH'}")
    print("setup: baselines " + ("agree with the organizers' table" if ok else "DO NOT agree with the organizers' table"))
    need_remake = bool(a.remake_train)
    if not need_remake and a.archive and a.archive != "none":
        arc = _resolve_archive(a.archive)
        if arc is not None:
            data_root.mkdir(parents=True, exist_ok=True)
            with tarfile.open(arc, "r:gz") as tf:
                tf.extractall(data_root)
            print(f"setup: unpacked public library archive {arc} into {data_root}", flush=True)
        elif not _train_set_complete(data_root):
            print("setup: no public library archive found and train set incomplete; falling back to archive-free train regeneration", flush=True)
            need_remake = True
    if need_remake:
        from .cli_library import cmd_library
        rc_lib = cmd_library([
            "--production", "--only-set", "train",
            "--seed", str(a.seed),
            "--protocol", str(ROOT / "docs/protocol_cells.json"),
            "--data-dir", str(data_root),
            "--workers", str(a.workers),
        ])
        ok &= rc_lib == 0
    return 0 if ok else 1
