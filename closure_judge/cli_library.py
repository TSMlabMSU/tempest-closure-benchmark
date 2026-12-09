"""CLI entry points for `library` and closure-facing `truth` commands."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import tarfile
from pathlib import Path

from closure_judge.adapters.hotspot_vlb import HotspotVLBAdapter
from closure_judge.scenarios import (
    assign_cells,
    build_manifest,
    compare_manifests,
    compute_coverage,
)
from closure_judge.specs.hotspot_spec import HotspotFamily, default_protocol
from closure_judge.truth import draw_set, run_truth_case, verify_solvers


def _check_dir(override: str | None = None) -> Path:
    shared = os.environ.get("CLOSURE_JUDGE_STORE")
    base = Path(
        os.environ.get(
            "CLOSURE_JUDGE_CHECK_DIR",
            str(Path(shared) / "refs" / "check") if shared else str(Path.home() / "closure_judge_check_truth"),
        )
    ).resolve()
    if override is None:
        return base
    target = (base / override).resolve() if not Path(override).is_absolute() else Path(override).resolve()
    if target != base and base not in target.parents:
        raise ValueError(f"remake output path escapes judge check directory: {target} not under {base}")
    return target


def _parse_min_bin_counts(raw: dict | None) -> dict[str, dict[tuple[int, int], int]] | None:
    if not raw:
        return None
    out: dict[str, dict[tuple[int, int], int]] = {}
    for s, m in raw.items():
        out[str(s)] = {tuple(int(x) for x in k.split(",")): int(v) for k, v in m.items()}
    return out


def _load_protocol(path: Path | None) -> dict:
    if path and path.exists():
        proto = json.loads(path.read_text())
    else:
        default_json = Path("docs/protocol_cells.json")
        proto = json.loads(default_json.read_text()) if default_json.exists() else default_protocol()
    if "cell_assignments" not in proto:
        fam = HotspotFamily(proto)
        cells = assign_cells(
            fam.separation_axes, fam.reserved_train_cells, fam.excluded_points,
            proto["d_min"], proto["cell_counts"], proto["edge_fraction"], proto["cell_seed"],
            excluded_cells=[tuple(c) for c in proto.get("excluded_cells", [])],
            min_bin_counts=_parse_min_bin_counts(proto.get("min_bin_counts")),
        )
        proto["cell_assignments"] = {",".join(str(i) for i in c): s for c, s in sorted(cells.items())}
    return proto


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_public_archive(data_dir: Path, out_tar: Path, *, protocol: dict | None = None) -> dict:
    """Allowlist-only packer: manifest, train records+refs, train-cell known_answers refs (all known_answers records), check records ONLY."""
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    proto = protocol if protocol is not None else (_load_protocol(None) if Path("docs/protocol_cells.json").exists() else None)
    cell_assign = proto.get("cell_assignments") if isinstance(proto, dict) else None
    excluded_cells = {tuple(int(x) for x in c) for c in (proto.get("excluded_cells") or ())} if isinstance(proto, dict) else set()
    allowed: list[tuple[Path, str]] = [(manifest_path, "manifest.json")]
    for c in manifest.get("cases", []):
        s, name = c["set"], c["name"]
        if s not in {"train", "check"}:
            raise ValueError(f"forbidden set in public archive manifest: {s}")
        rec = data_dir / s / f"{name}.json"
        if not rec.exists():
            raise FileNotFoundError(f"missing record: {rec}")
        allowed.append((rec, f"{s}/{name}.json"))
        if s == "train":
            ref = data_dir / "train" / f"{name}.ref.npz"
            if not ref.exists():
                raise FileNotFoundError(f"missing train ref: {ref}")
            allowed.append((ref, f"train/{name}.ref.npz"))
    ka_dir = data_dir / "known_answers"
    ka_non_train_refs: set[str] = set()
    if ka_dir.exists():
        ka_cells: dict[str, tuple[int, ...] | None] = {}
        for p in sorted(ka_dir.iterdir()):
            if p.is_file() and p.name.endswith(".json"):
                if p.name == "solver_checks.json":
                    continue
                try:
                    rec = json.loads(p.read_text())
                except (OSError, ValueError, TypeError):
                    continue
                if not isinstance(rec, dict) or "name" not in rec or "set" not in rec:
                    continue
                allowed.append((p, f"known_answers/{p.name}"))
                raw_cell = (rec.get("problem") or {}).get("cell")
                ka_cells[p.stem] = tuple(int(x) for x in raw_cell) if raw_cell is not None else None
        for p in sorted(ka_dir.iterdir()):
            if p.is_file() and p.name.endswith(".ref.npz"):
                stem = p.name[: -len(".ref.npz")]
                if stem not in ka_cells:
                    ka_non_train_refs.add(f"known_answers/{p.name}")
                    continue
                cell = ka_cells.get(stem)
                is_train = True
                if cell is not None:
                    if cell in excluded_cells:
                        is_train = False
                    elif isinstance(cell_assign, dict):
                        ckey = ",".join(str(x) for x in cell)
                        is_train = cell_assign.get(ckey) == "train"
                if is_train:
                    allowed.append((p, f"known_answers/{p.name}"))
                else:
                    ka_non_train_refs.add(f"known_answers/{p.name}")
    # Hard allowlist assertions: zero check/*.ref.npz, zero non-train/excluded known_answers/*.ref.npz, zero practice/*, zero heldout/*
    for _, arcname in allowed:
        if arcname.startswith("check/") and arcname.endswith(".npz"):
            raise AssertionError(f"forbidden check array in archive: {arcname}")
        if arcname in ka_non_train_refs:
            raise AssertionError(f"forbidden non-train known_answers array in archive: {arcname}")
        if arcname.startswith(("practice/", "heldout/", "rehearsal/", "held_out/")):
            raise AssertionError(f"forbidden set in archive: {arcname}")
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as tf:
        for src, arcname in allowed:
            tf.add(src, arcname=arcname)
    digest = _sha256(out_tar)
    out_tar.with_suffix(out_tar.suffix + ".sha256").write_text(f"{digest}  {out_tar.name}\n")
    return {"archive": str(out_tar), "sha256": digest, "n_files": len(allowed)}


def remake_check(manifest_path: Path, case_name: str | None, remake_all: bool, out_sub: str | None, protocol_path: Path | None) -> list[dict]:
    """Remake manifest-listed check .ref.npz files strictly inside CLOSURE_JUDGE_CHECK_DIR."""
    dest = _check_dir(out_sub)
    dest.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text())
    protocol = _load_protocol(protocol_path)
    family = HotspotFamily(protocol)
    adapter = HotspotVLBAdapter()
    check_entries = [c for c in manifest.get("cases", []) if c["set"] == "check"]
    if case_name:
        check_entries = [c for c in check_entries if c["name"] == case_name]
        if not check_entries:
            raise ValueError(f"check case not found in manifest: {case_name}")
    elif not remake_all:
        raise ValueError("specify --case NAME or --all for --remake-check")
    data_dir = manifest_path.parent
    results = []
    for entry in check_entries:
        rec_path = data_dir / entry["record_path"]
        case = json.loads(rec_path.read_text())
        res = run_truth_case(case, family, adapter, protocol, dest, allow_non_train=True)
        if res.status != "ok":
            raise RuntimeError(f"remake failed for {entry['name']}: {res.status}")
        results.append({"name": entry["name"], "ref_path": res.ref_path, "sha256": res.case["checksums"]["reference"]})
    return results


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m closure_judge library",
        description="Build, preview, verify, remake, or package the scenario library (train/check cases and solver known-answer checks).",
    )
    ap.add_argument("--preview", action="store_true", help="preview cell split, quotas, and exclusions without running solves")
    ap.add_argument("--pilot", action="store_true", help="run the pilot via scripts/analyze_pilot.py")
    ap.add_argument("--probe-only", action="store_true", help="with --pilot, run only the E4 timing probe")
    ap.add_argument("--production", action="store_true", help="generate frozen train (48) and check (20) sets from docs/protocol_cells.json")
    ap.add_argument("--verify-solvers", action="store_true", help="run family solver known-answer checks")
    ap.add_argument("--remake-check", type=Path, help="remake check arrays from a completed manifest.json")
    ap.add_argument("--case", help="single case name for --remake-check")
    ap.add_argument("--all", action="store_true", help="remake all check cases in manifest")
    ap.add_argument("--archive", action="store_true", help="pack allowlist public archive from completed data dir")
    ap.add_argument("--data-dir", type=Path, default=Path("data"), help="library data directory (default data)")
    ap.add_argument("--out", type=str, default=None, help="output path or subdir (for --pilot, --verify-solvers, --remake-check, --archive)")
    ap.add_argument("--protocol", type=Path, default=None, help="frozen protocol JSON (default docs/protocol_cells.json)")
    ap.add_argument("--seed", type=int, default=20261205, help="draw seed for --production")
    ap.add_argument("--workers", type=int, default=1, help="parallel worker count")
    ap.add_argument("--only-set", choices=["train", "check"], default=None, help="optionally regenerate only one set (for archive-free setup)")
    return ap


def cmd_library(argv: list[str] | None = None) -> int:
    ap = parser()
    args = ap.parse_args(argv)

    protocol = _load_protocol(args.protocol)
    family = HotspotFamily(protocol)
    adapter = HotspotVLBAdapter()

    if args.preview:
        cells = assign_cells(
            family.separation_axes, family.reserved_train_cells, family.excluded_points,
            protocol["d_min"], protocol["cell_counts"], protocol["edge_fraction"], protocol["cell_seed"],
            excluded_cells=[tuple(c) for c in protocol.get("excluded_cells", [])],
            min_bin_counts=_parse_min_bin_counts(protocol.get("min_bin_counts")),
        )
        counts = {s: sum(1 for v in cells.values() if v == s) for s in ("train", "check", "practice", "heldout")}
        print(json.dumps({"family": family.name, "d_min": protocol["d_min"], "cell_counts": counts, "total_cells": len(cells)}, indent=2))
        return 0

    if args.pilot:
        from scripts.analyze_pilot import run_pilot
        out_dir = Path(args.out) if args.out else Path("pilot")
        return run_pilot(out_dir=out_dir, workers=args.workers, probe_only=args.probe_only)

    if args.remake_check:
        res = remake_check(args.remake_check, args.case, args.all, args.out, args.protocol)
        print(json.dumps({"remade": res}, indent=2))
        return 0

    if args.archive:
        out_tar = Path(args.out) if args.out else Path("dist/tempest_public_library_v1.tar.gz")
        info = pack_public_archive(args.data_dir, out_tar, protocol=protocol)
        print(json.dumps(info, indent=2))
        return 0

    if args.verify_solvers:
        from scripts.analyze_pilot import direct_fourier_runner
        out_dir = Path(args.out) if args.out else args.data_dir / "known_answers"
        rpt_path = None if args.out else (args.data_dir / "solver_checks.json")
        rep = verify_solvers(family, adapter, direct_fourier_runner, protocol, out_dir, report_path=rpt_path)
        print(json.dumps({"passed": rep.passed, "detail": rep.detail, "checks": rep.checks}, indent=2))
        return 0 if rep.passed else 1

    if args.production:
        from scripts.analyze_pilot import run_production
        return run_production(
            protocol=protocol, data_dir=args.data_dir, check_ref_dir=_check_dir(),
            seed=args.seed, workers=args.workers, only_set=args.only_set,
        )

    ap.print_help()
    return 2


def truth_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m closure_judge truth",
        description="Run the kinetic truth solver on one case record strictly inside a train cell interior.",
    )
    ap.add_argument("case_json", type=Path, help="path to case JSON record (must lie in a train cell interior)")
    ap.add_argument("--ref-dir", type=Path, default=Path("data/train_custom"), help="output directory for reference array")
    ap.add_argument("--protocol", type=Path, default=None, help="frozen protocol JSON (default docs/protocol_cells.json)")
    return ap


def cmd_truth(argv: list[str] | None = None) -> int:
    """Closure-facing truth CLI: strictly train-cell-only, no non-train override."""
    ap = truth_parser()
    args = ap.parse_args(argv)
    protocol = _load_protocol(args.protocol)
    family = HotspotFamily(protocol)
    adapter = HotspotVLBAdapter()
    case = json.loads(args.case_json.read_text())
    res = run_truth_case(case, family, adapter, protocol, args.ref_dir, allow_non_train=False)
    print(json.dumps({"status": res.status, "ref_path": res.ref_path, "refinement_level": res.refinement_level, "log_path": res.log_path, "quality": res.quality.__dict__}, indent=2))
    return 0 if res.status == "ok" else 1


main = cmd_library


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "truth":
        raise SystemExit(cmd_truth(sys.argv[2:]))
    raise SystemExit(cmd_library(sys.argv[2:] if len(sys.argv) > 1 and sys.argv[1] == "library" else sys.argv[1:]))
