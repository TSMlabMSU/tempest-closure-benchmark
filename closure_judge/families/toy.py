"""Made-up family: a tracer in a ring of tanks, to show the judge is not tied to one problem."""
import importlib.util, time
from pathlib import Path
import numpy as np
from closure_judge import contract        # absolute: this file is also loaded by path, as the cost reference

SOLVER_FILES = [Path(__file__)]
REFERENCE_DIRS = []
BASELINE_FILES = [Path(__file__)]         # the reference nobody tunes: scored on the check set without a budget
ENTRY_RULE_SET = "known_answers"          # the folder of case records the entry rule is judged on


class Unit:
    """The cost reference."""
    def gain(self, t):
        return 1.0


def load_entry(spec):
    path, _, cls = spec.rpartition(":")
    path = Path(path)
    path = path if path.is_absolute() else contract.ROOT / path
    mod_spec = importlib.util.spec_from_file_location(f"_entry_{path.stem}", path)
    module = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(module)
    return getattr(module, cls), [str(path)]


def _concentration(p, t, gain):
    sign = np.where(np.arange(p["tanks"]) % 2 == 0, 1.0, -1.0)
    return p["dose"] * 2.0 ** (-t / p["half_life"]) * (1 + 0.5 * sign * gain)


def run(case, entry, times, refine=1):
    """Stops at the first time the entry's gain fails."""
    start, rows, status = time.perf_counter(), [], "ok"
    for t in times:
        try:
            rows.append(_concentration(case["problem"], t, entry.gain(t)))
        except Exception as e:
            status = f"failed at t={t:g} ({type(e).__name__}: {e})"
            break
    fields = np.array(rows).reshape(len(rows), case["problem"]["tanks"])
    return {"status": status, "wall_s": time.perf_counter() - start,
            "times": list(times[:len(rows)]), "fields": {"c": fields}}


def check_entry(factory, scored):
    entry = factory()
    try:
        gains = [entry.gain(t) for s in scored for t in s["case"]["score_times"]]
        ok = all(np.isfinite(g) and g > 0 for g in gains)
        detail = "gain finite and positive" if ok else "gain is not finite and positive"
    except Exception as e:
        ok, detail = False, f"gain raised {type(e).__name__}: {e}"
    return {"gain_positive": {"state": "ok" if ok else "failed", "detail": detail}}


def check_case(case, factory):
    """True when the gain is finite and positive at every score time of the case; the text of an exception instead."""
    try:
        entry = factory()
        gains = [entry.gain(t) for t in case["score_times"]]
        return {"gain_positive": all(np.isfinite(g) and g > 0 for g in gains)}
    except Exception as e:
        return {"gain_positive": f"gain raised {type(e).__name__}: {e}"}


def check_values(values):
    raised = [v["gain_positive"] for _, v in values if isinstance(v["gain_positive"], str)]
    ok = not raised and all(v["gain_positive"] for _, v in values)
    detail = raised[0] if raised else "gain finite and positive" if ok else "gain is not finite and positive"
    return {"gain_positive": {"state": "ok" if ok else "failed", "detail": detail}}


def diagnostics(case, reference, factory, result):
    return {}


def regime(case):
    return case["problem"].get("regime", "toy")


def entry_rule(entry_errors, reference_errors):
    """The toy's own rule: on every known-answer case a raw error at most the reference's plus 0.2."""
    bad = sorted(k for k in reference_errors if not entry_errors[k] <= reference_errors[k] + 0.2)
    return ("failed", "above the reference's error plus 0.2 on " + ", ".join(bad)) if bad else ("ok", "within 0.2 of the reference on every case")


def make_case(folder, name="toy_ring", tanks=8, half_life=1.0, dose=1.0, times=(1.0, 2.0, 3.0), set="fixture", group="toy",
              cost_reference="closure_judge/families/toy.py:Unit"):
    problem = {"family": "toy", "regime": "toy", "tanks": tanks, "half_life": half_life, "dose": dose}
    stored = [0.0, *times]
    record = {
        "name": name, "set": set, "group": group, "grid": {"shape": [tanks]},
        "score_times": list(times),
        "scored": {"quantity": "c", "scale": {"guard_fraction": 0.05, "excursion": dose},
                   "floor": 0.005, "cost_reference": cost_reference},
        "checksums": {"reference": "", "code": {"toy.py": contract.sha256(__file__)}},
        "problem": problem}
    arrays = {"x": np.arange(tanks), "t": np.array(stored),
              "c": np.array([_concentration(problem, t, 1.0) for t in stored])}
    return contract.write_case(folder, record, arrays)
