# Manual of the judge

The commands' own help text (`python -m closure_judge <command> --help`), gathered on one page. Run every command from the folder that holds `README.md`.

## Quick start

Needs Python 3.11 or newer with NumPy and SciPy; nothing else.

```sh
python -m closure_judge setup                                    # the public runs, the baselines, the case library
python -m closure_judge score example_entry.py:MyClosure         # the two public runs
python -m closure_judge score closures.py:Fourier --case train_g00_none
python -m closure_judge test                                     # the judge's tests
```

An entry is one Python class with the `Closure` interface of the organizers' fluid code (`organizers/code/moments3.py`; template `example_entry.py`), so the same file runs in the organizers' harness and here. An entry file named without a folder is looked for in the current folder, then in this folder, then in the organizers' code folder. The file layouts (case record, reference arrays, result file) are in `docs/contracts.md`.

Where things are written: the result file to `results/<file>-<Class>/`, beside it a copy of every scoring's result in `history/`, which no later scoring replaces; one scoring-log file per scoring to `judge_log/<entry>/` (the environment variable `CLOSURE_JUDGE_OUT` names another folder for both). The case records and reference arrays are in `data/` (the environment variable `CLOSURE_JUDGE_DATA`, or `--data`, names another).

## `setup`

Remake the organizers' two public runs when missing (into `data/public/`) and check the baselines. The case library is already in `data/`; setup checks that the training set is complete (`data/split.json`).

```
usage: python -m closure_judge setup [-h] [--data DATA] [--archive ARCHIVE]
```

| Argument | Meaning |
|---|---|
| `--data` | root folder of the case records (default data/) |
| `--archive` | not needed in this repository (the library is in `data/`); keep the default |

## `score`

Score one entry on one case or one set of case records. Prints the error at every score time, the case errors and the overall score with the name of its set; writes the result file, a copy under history/ that no later scoring replaces, and a scoring-log file; exit status 1 when a case or an entry check failed, 2 when the scoring was refused. PASSED means that this run finished and its checks held (the doubled grid only with --grid-check); it is not a qualification. The case error is the mean over the score times, held between the floor and 1; it is not the organizers' a posteriori error, the error at the last time alone, which `compat` computes. The sets train, check, heldout (the testing set) and public can be scored; of the four known-answer records only two ship with reference arrays.

```
usage: python -m closure_judge score [-h] [--case CASE | --set SET] [--data DATA] [--grid-check] entry
```

| Argument | Meaning |
|---|---|
| `entry` | file.py:Class (for the hot spot: a subclass of moments3.Closure). An entry computes in double precision; weights stored in single precision are cast |
| `--case` | score this one case |
| `--set` | score every case of this set: public (default), train, check, heldout (the testing set) |
| `--data` | root folder of the case records (default: $CLOSURE_JUDGE_DATA, else data/) |
| `--grid-check` | also run every case on a doubled grid (about eight times the cost) |

## `compare`

Compare two result files of `score` scored on the same cases. Refuses (exit status 2) when the case records, reference checksums or solver files differ. Prints both overall scores, the difference A - B, the ratio, the 95% interval from 10,000 resamples of whole groups of cases, and the cases sorted by their difference. Reads two files, writes nothing.

```
usage: python -m closure_judge compare [-h] [--resamples RESAMPLES] [--seed SEED] a b
```

| Argument | Meaning |
|---|---|
| `a` | result file of the entry A |
| `b` | result file of the baseline B (e.g. Fourier's law's saved result) |
| `--resamples` | number of resamples of whole groups (default 10000) |
| `--seed` | seed of the resamples (default 0) |

## `compat`

The organizers' scorecard for one entry, computed through this judge's fluid-run interface on the organizers' two public runs and five small-wave cases. Its a posteriori number is the organizers' a posteriori error: the error at the last time alone, over the reference's spread; the case error of `score` is the mean over the score times and is another number. Exit status 0: every problem ran to the end; 1: a gate failed (the organizers' script exits 0 then); 3: --verify found a mismatch.

```
usage: python -m closure_judge compat [-h] [--verify] entry
```

| Argument | Meaning |
|---|---|
| `entry` | file.py:Class, a subclass of moments3.Closure |
| `--verify` | also run the organizers' evaluate.py unchanged and compare every number (to 1e-8) and status |

## `test`

The judge's own tests, on small recorded cases: `python -m closure_judge test`. Exit status 0 when all pass.
