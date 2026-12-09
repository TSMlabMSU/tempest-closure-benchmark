"""Items 3, 4 and 5: the score output, the coupled heat-flux diagnostic, the count of looks at the check set."""
import contextlib, io, json, os, shutil, subprocess, sys, tempfile, threading, unittest
from pathlib import Path
from unittest import mock
import numpy as np
from closure_judge import contract, judge, ledger, qualify
from closure_judge.contract import ROOT, ContractError, load_case, load_reference
from closure_judge.families import toy

FIXTURE, TOY = ROOT / "tests/fixtures/fixture", f"{ROOT / 'tests/toy_entries.py'}:"
UNIT = f"{toy.__file__}:Unit"


def run(main, argv, out, shared=None):
    """A command with its output folder (and the shared folder) under a temporary one; returns (exit status, printed text)."""
    env = {"CLOSURE_JUDGE_OUT": str(out)} | ({"CLOSURE_JUDGE_STORE": str(shared)} if shared else {})
    with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()) as text:
        if not shared:
            os.environ.pop("CLOSURE_JUDGE_STORE", None)
        return main([str(a) for a in argv]), text.getvalue()


def recorded(folder, name="small_spot", **change):
    """A copy of the small recorded case under another folder, name, set or floor, or with keys of `problem` changed."""
    rec = json.loads((FIXTURE / "small_spot.json").read_text())
    rec["scored"]["floor"] = change.pop("floor", rec["scored"]["floor"])
    rec.update(name=name, **{k: v for k, v in change.items() if k in rec})
    rec["problem"].update({k: v for k, v in change.items() if k not in rec})
    Path(folder).mkdir(parents=True, exist_ok=True)
    shutil.copy(FIXTURE / "small_spot.ref.npz", Path(folder) / f"{name}.ref.npz")
    (Path(folder) / f"{name}.json").write_text(json.dumps(rec))


class Output(unittest.TestCase):
    def test_raw_mean_case_error_floor_and_replay_side_by_side(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorded(Path(tmp) / "fixture", replay_error=0.0123)
            status, text = run(judge.main, ["tests/hot_entries.py:Good", "--case", "small_spot", "--data", tmp], tmp)
            row = json.loads((Path(tmp) / "results/hot_entries-Good/score_small_spot.json").read_text())["cases"][0]
        self.assertEqual((status, row["raw"], row["floor"], row["replay"]), (0, float(np.mean(list(row["by_time"].values()))), 0.005, 0.0123))
        self.assertIn(f"raw mean {row['raw']:.4f}   case error {row['error']:.4f}   floor 0.0050   replay 0.0123", text)
        self.assertNotIn("at the floor", text)

    def test_a_case_at_the_floor_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            toy.make_case(Path(tmp) / "fixture")
            _, text = run(judge.main, [UNIT, "--case", "toy_ring", "--data", tmp], tmp)
            row = json.loads((Path(tmp) / "results/toy-Unit/score_toy_ring.json").read_text())["cases"][0]
        self.assertEqual((row["raw"], row["error"], row["replay"]), (0.0, 0.005, None))
        self.assertIn("replay n/a\n    at the floor: the score cannot tell this case from a better one", text)


class CoupledFlux(unittest.TestCase):
    def test_coupled_run_flux_against_the_reference_on_a_train_case(self):
        from closure_judge.families import hotspot
        with tempfile.TemporaryDirectory() as tmp:
            recorded(Path(tmp) / "train", set="train")
            diag = {}
            for cls in ("Relaxing", "Good"):
                run(judge.main, [f"tests/hot_entries.py:{cls}", "--case", "small_spot", "--data", tmp], tmp)
                diag[cls] = json.loads((Path(tmp) / f"results/hot_entries-{cls}/score_small_spot.json").read_text())["cases"][0]["diagnostics"]
            case = load_case(Path(tmp) / "train/small_spot.json")
            ref = load_reference(case)
            q = hotspot.run(case, hotspot.load_entry("tests/hot_entries.py:Relaxing")[0](), case["score_times"])["fields"]["q"]
        own = float(np.mean([np.linalg.norm(q[i] - ref["q"][r])/np.linalg.norm(ref["q"][r]) for i, r in enumerate(ref["_rows"])]))
        self.assertAlmostEqual(diag["Relaxing"]["coupled_flux_error"], own, delta=1e-12)
        self.assertIsNone(diag["Relaxing"]["heat_flux_error"])               # an entry with its own fields has no a priori number
        self.assertNotIn(diag["Relaxing"]["coupled_flux_error"], (1.0, diag["Good"]["coupled_flux_error"]))   # 1.0: the field set back to its start
        with tempfile.TemporaryDirectory() as tmp:
            run(judge.main, ["tests/hot_entries.py:Relaxing", "--case", "small_spot", "--data", ROOT / "tests/fixtures"], tmp)
            row = json.loads((Path(tmp) / "results/hot_entries-Relaxing/score_small_spot.json").read_text())["cases"][0]
        self.assertIsNone(row["diagnostics"]["coupled_flux_error"])           # only train cases show it


