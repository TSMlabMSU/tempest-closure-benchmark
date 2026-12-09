"""python -m closure_judge <command> [arguments]: the commands of the judge.

  setup    remake the organizers' two public runs when missing, write them as case records, check the baselines
  score    score one entry on one case or one set; PASSED means this run and its checks, not a qualification
  compare  did a change help: two result files scored on the same cases, the difference with its interval
  qualify  the qualification verdict of one entry on one set (not supported in this repository)
  compat   the organizers' scorecard for one entry; --verify compares it with the organizers' evaluate.py
  library  preview, pilot, generate, verify, remake, or archive the scenario library (not supported in this repository)
  truth    run the kinetic truth solver on one case record strictly inside a train cell (not supported in this repository)
  test     the fast tests (seconds)

setup, score, compare and compat explain themselves with --help; docs/manual.md covers the five commands of this repository.
"""
import importlib, sys, unittest

COMMANDS = {
    "setup": "closure_judge.setup",
    "score": "closure_judge.judge",
    "compare": "closure_judge.compare",
    "qualify": "closure_judge.qualify",
    "compat": "closure_judge.compat",
    "library": "closure_judge.cli_library",
    "truth": "closure_judge.cli_truth",
}   # name -> module with main(argv)


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    command, rest = argv[0], argv[1:]
    if command == "test":
        from .contract import ROOT
        result = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT)))
        return 0 if result.wasSuccessful() else 1
    if command not in COMMANDS:
        print(f"unknown command `{command}`\n{__doc__}")
        return 2
    return importlib.import_module(COMMANDS[command]).main(rest)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
