# TEMPEST closure benchmark: heat-flux closures for a hot spot in a plasma

Preliminary; corrections welcome.

A short interactive explainer of what this is, how closures are judged, each model and the results: https://tsmlabmsu.github.io/tempest-closure-benchmark/

This repository holds a judge for heat-flux closures, a library of 100 test cases with their kinetic reference runs, three proposed closures, and the scores of these and of existing closures on 32 testing cases. Everything here runs on a laptop with Python, NumPy and SciPy (matplotlib for the image), once the organizers' sprint code has been fetched by one command (step 1 below; it needs a network connection once).

## The problem

A one-dimensional plasma (one space and one velocity dimension, periodic box) starts with one or two hot spots of electrons (two in half of the library's cases), sometimes heated, sometimes with an electric field. Collisions use the same model operator in every case, the Lenard-Bernstein (Dougherty) operator of the organizers' kinetic solver; only its rate differs: constant in half of the library's cases, and in the other half scaling with density and temperature as n T^(-3/2), as Coulomb collisions do. A fluid code carries the density, flow and temperature of the electrons. To close its energy equation it needs the heat flux, which the fluid variables do not determine: the heat flux is a moment of the velocity distribution, and far from equilibrium it depends on the distribution's shape, which a fluid code does not know. A heat-flux closure supplies it from the fluid state, much as a turbulence closure supplies the Reynolds stress from the mean flow. When the mean free path is short compared with the temperature gradient's length and the evolution is slow compared with collisions, Fourier's law is the first non-zero heat flux (the Chapman-Enskog limit). When the electrons' mean free path is not small compared with the temperature gradient's length, transport becomes nonlocal: fast electrons carry heat ahead of the front and the local law fails.

The judge runs a closure inside the organizers' fluid code, unchanged, and compares the temperature it produces with a kinetic reference run of the same problem (the organizers' kinetic solver, which evolves the whole distribution; each library case record's `problem.kinetic_grid` gives the reference run's grid and time step, and docs/protocol.md section 2, "Time and grid", states how they are set). For the library cases the score compares temperature profiles at three times (0.25, 0.5 and 1 times the heat-escape time `t_esc`, docs/protocol.md), not the heat flux itself. The cases run from collisional (near equilibrium) to nonlocal conditions.

## What is in this repository

| Folder or file | What it holds |
|---|---|
| `closure_judge/` | The judge: `setup`, `score`, `compare`, `compat`, `test` (`docs/manual.md`). |
| `data/` | The case library: 48 training, 20 check and 32 testing cases (`train/`, `check/`, `heldout/`), each a case record (`.json`) and its kinetic reference arrays (`.ref.npz`), four known-answer cases (`known_answers/`), the split (`split.json`), the manifest of the training and check cases (`manifest.json`; the testing cases are listed in `split.json`) and the SHA-256 checksum of every file (`SHA256SUMS`). |
| `entries/` | The three proposed closures and the coarse kinetic solve, each with a short card (`CARD.md`): what it is, what is derived and what is tuned, its limits. |
| `results/testing/` | The result files of the testing set for the four baselines, the three proposed closures and the coarse kinetic solve, and the ranking with its ties (`ranking.json`). |
| `figure/` | The image (`testing_map.png`, `.pdf`), its caption, its data table (`testing_map_data.csv`) and the script that draws it from the table (`make_figure.py`). |
| `organizers/` | `fetch.sh` fetches the organizers' sprint code into `organizers/code/` and `SHA256SUMS` checks every file; the fetched code is not part of this repository. |
| `docs/` | The judging protocol, the file layouts and the manual of the commands. |
| `tests/` | The judge's own tests. |

## The image

![Accuracy against cost on the 32 testing cases](figure/testing_map.png)

Each point is one method on the 32 testing cases, which were not used for training, except the solid flight-path point, which runs the 16 of them with a constant collision rate. The hollow circle is the flight path on all 32, with the 16 Coulomb cases run by a prototype whose code is not in this repository (its case errors are in `results/testing/flight_path_coulomb_prototype.json`): error 0.0059, and cost 18.9 measured as the summed run time over the 32 cases divided by Fourier's law's in the same scoring runs.

- **Up the page: the normalized temperature error.** For one case, at each of three score times, the root-mean-square difference between the closure's temperature and the kinetic reference temperature, divided by the spread (standard deviation) of the reference temperature profile, or by 5% of the temperature excursion (the largest difference between the hottest and coldest reference temperature at any one stored time, the start included) if that is larger; 1 means about as wrong as predicting a flat profile at the mean temperature. The case error is the mean over the three times, held between 0.005 and 1 (a run that stops early scores 1). The point is the geometric mean of the case errors.
- **The floor at 0.005.** Even the kinetic reference's own heat flux, fed back through the fluid code, reproduces the kinetic temperature only to within up to about 0.01 (the replay error: 0.00991 is the largest among the probe runs of the kept boxes, docs/protocol.md, not a value of the cases shipped here; boxes whose probe runs exceeded 0.01 were removed). Differences below 0.005 are therefore not taken to mean anything, and errors below it are counted as 0.005: a scoring convention motivated by the replay error, not a measured uncertainty of each case. The solid flight-path point sits on the floor.
- **Across: the run time relative to Fourier's law** on the same machine (one core, median of three runs). It is measured on four training cases (`train_g00_none`, `train_g00_poisson`, `train_g01_none`, `train_g01_poisson`), not on the testing cases, and it depends on the cases timed (see the limits); the hollow circle is the one exception: its cost is the summed run time over the 32 testing cases divided by Fourier's law's.
- Lower is more accurate; further left is faster. Orange squares: the organizers' baselines. Red triangles: existing closures, run unchanged. Black circles: the proposed closures. Grey diamond: the coarse kinetic solve, which is not a closure (it solves the kinetic equation on a coarse velocity grid) and is shown for comparison.

The caption is in `figure/caption.md`, and every point's numbers are in `figure/testing_map_data.csv` (columns: `err` the error, `n` the number of cases, `raw` the error before the floor where it differs, `err_same_cases` the error over the flight path's 16 cases, `cost` the run time relative to Fourier's law on the four training cases (for the hollow circle alone, the summed run time over the 32 testing cases divided by Fourier's law's), `draw_cost` the run time relative to Fourier's law on the testing set's first four cases, `cost_cases`, `spec` where the code is).

## The library and the split

Every case is one hot spot, or two (half of the cases), of width `w` in a periodic box, set by three dimensionless ratios: the Knudsen number `K0` (the mean free path of a hot electron over `w`, 0.1 to 10), the temperature contrast `C` (hot over cold temperature, 1.1 to 10) and the heating `H_dim` (the heat added over the escape time, relative to the hot temperature, 0 to 1.5). Each range is cut into four bins, which gives 4 x 4 x 4 = 64 boxes; the cases of a set are drawn inside boxes assigned to that set, so no two sets share a box. Each drawn point gives two cases, one with the electric field (`poisson`) and one without (`none`); half of the points use a constant collision rate and half the Coulomb law. 52 boxes are kept: 22 for training (48 cases), 10 for checking (20 cases), 16 for testing (32 cases), and 4 for a rehearsal draw not included here.

| Set | Cases | Use during the work | Collisional | Mildly nonlocal | Nonlocal | Strongly nonlocal |
|---|---|---|---|---|---|---|
| training (`train`) | 48 | everything visible; closures may be fitted on it | 12 | 14 | 8 | 14 |
| check (`check`) | 20 | scores only, to choose between versions | 6 | 2 | 6 | 6 |
| testing (`heldout`) | 32 | not used for training | 4 | 9 | 9 | 10 |

The level of nonlocality of a case is set by its largest local Knudsen number at the start, the mean free path over the temperature gradient length, `max(lambda |dT/dx| / T)`, a different measure from `K0`; this library's four bins are: collisional below 0.3, mildly nonlocal from 0.3 to 1, nonlocal from 1 to 3, strongly nonlocal above 3. The case names keep the set names of the judge (`train_`, `check_`, `heldout_`); `heldout` is the testing set.

## The closures

Proposed closures (`entries/`, each with its card):

| Method | Code | Testing error | In one line |
|---|---|---|---|
| six-moment chain | `entries/six_moment_chain/round3.py:DiagAdvectionChain` | 0.0160 (32 cases) | Three more moments of the distribution evolved by moment equations (some terms dropped and the coupling, source and collision terms multiplied by the ratio of the starting collision rate to the local one, see the card); the chain is cut off above the sixth moment by a damper fitted to linear theory, with three advection numbers chosen on six training cases. |
| relaxing flux | `entries/relaxing_flux/closure.py:RelaxingFlux` | 0.0348 (32 cases) | Starts from the exact heat-flux equation and replaces the unknown fourth-moment transport by relaxation toward three smoothed copies of the flux; six constants fitted to the static linear response (linear theory only). |
| flight path | `entries/flight_path/constant_rate.py:FlightPathConstantRate` | 0.0050 (the 16 cases it runs) | The fourth moment as an integral over the fluid's own past along electron flight paths; no fitted physical coefficient, its time-evaluation setting and stop thresholds set on training runs; constant collision rate only. |
| coarse kinetic solve (not a closure) | `entries/coarse_kinetic_solve/closure_fast.py:KineticDepartureFast` | 0.0056 (32 cases) | The kinetic equation for the departure from the local Maxwellian on 28 to 40 velocity nodes; shown for comparison. |

Baselines (the organizers' `closures.py`): Fourier's law, flux-limited, linear kernel, Grad's four-moment closure (`closures-Fourier`, `closures-FluxLimited`, `closures-LinearKernel`, `closures-Grad4` in `results/testing/`).

Existing closures: from the TEMPEST-model-bake-off repository at commit `c5c9acb`. None of its code, weights or files are in this repository; they were run unchanged in the same judge. Only their rows of the image's data table and their places in `ranking.json` are here. They are named as on the image:

| Method (image, table and `ranking.json`) | Class in the TEMPEST-model-bake-off repository |
|---|---|
| Chain-closed q equation | `ChainClosure` |
| Chain + full second-order source | `ChainBurnett` (after the Burnett equations) |
| Chain q eq., depth kernel, source vt, corrected source | `DepthSrc` |
| 5-moment chain (q, r-r_M evolved) | `Chain5` |
| 5-moment chain, T-gradient source | `Chain5T` |
| Dynamic chain J=4 | `Dyn4` |
| Dynamic chain J=6, linear tail | `Lin6` |
| Linear kernel (local lambda) | `LocalKernel` |
| Chain + q^2/p, in-loop tuned (beta, g, d) | `TunedChain` |
| Hybrid chain (a_q=2, a_tail=2) | `HybridChainFit` |
| PINN local closure | `PinnClosure` |
| learned kernel v2 + drive-rate term (stateless, uses t) | `LearnedAB2` |
| learned kernel v2 + MLP ensemble (stateless, uses t) | `MLPAB2_ens` |
| Quasi-steady | `QuasiSteady` |

## The ranking

`results/testing/ranking.json` orders the methods that finished every testing case and passed every check that ran, by their error (`order`); `not_ranked` names the others and why. Every method is compared with Fourier's law: `ratio_to_comparison` is the ratio of its error to Fourier's law's, and `interval_vs_comparison` is the 95% interval of the difference between its error and Fourier's law's (not of the ratio), from 10,000 resamplings of whole groups of cases (a group is the field-on and field-off pair of one drawn point). Two methods are tied when the 95% interval of their paired difference includes zero (`pairs`, `tied_with`, pairwise and never chained). On the testing cases the checks run were: zero flux for a uniform state, mirror symmetry, the run reaches the end, and no reading of reference files. The doubled-grid check was not run on the testing cases (it was run on training and check cases).

## Limits

- Close points are often statistical ties: read `tied_with` in `ranking.json` before reading an order into two nearby points (some close pairs are not tied, for example the relaxing flux and the chain-closed q equation).
- The proposed closures were developed on this library's training cases: their designs and settings were tried and chosen there (each card says what was fitted, and on what: some constants come from linear theory alone). The existing closures were run unchanged: not retrained or retuned on this library.
- The run time depends on the cases timed. It is measured on four training cases; on the testing set's own four timing cases the existing chain closures ran at 4.1 to 8.3 times Fourier's law (the variant with a depth kernel at 39), the six-moment chain at 0.54 and the relaxing flux at 0.22.
- The flight path runs only the 16 testing cases with a constant collision rate (it refuses the Coulomb law), so it is not ranked. On those 16 cases its error is 0.0050 (the geometric mean over the 16; `score --set heldout` counts the 16 refused cases as failed and prints a higher overall); Fourier's law has 0.22 there, and the two existing closures with the lowest error over all 32, "Hybrid chain (a_q=2, a_tail=2)" and "Dynamic chain J=6, linear tail", have 0.013 and 0.015.
- Three methods are not drawn: Grad's four-moment closure (it did not finish 10 of the 32 testing cases), "learned kernel v2 + MLP ensemble" (it failed the mirror-symmetry check) and "Quasi-steady" (it did not finish 5 of the 32). They did not pass in this setup; the cause is not established.
- 12 of the 64 boxes, all at the collisional end (`K0` below 1), are excluded: in each, a probe run missed the replay limit of 0.01, a quality check of the kinetic run, or the minimum-spread rule. Nothing is claimed for them. Removing collisional boxes can favour nonlocal closures; the net effect on the ranking is unknown.
- One problem family (a hot spot in one space and one velocity dimension), one fluid code and one kinetic solver.

## How to run

You need macOS or Linux (the judge uses `fcntl`) and Python 3.11 or newer with NumPy and SciPy (tested with Python 3.13.5, NumPy 2.3.2, SciPy 1.16.1, on Linux cluster nodes with Intel Xeon Gold 6148 and AMD EPYC 7H12 processors), and matplotlib for the image. Step 1 needs a network connection once, `curl`, and `sha256sum` or `shasum`; everything after it runs offline, with no compiler or environment variable. Run every command from the repository's top folder.

**1. Fetch the organizers' code.** The judge runs the organizers' sprint code (fluid code `moments3.py`, kinetic solver `vlb.py`, baselines `closures.py`, harness `harness.py`, `evaluate.py`, `example_entry.py` and the other files listed in `organizers/SHA256SUMS`). It is not part of this repository. One command downloads it from the public TEMPEST-model-bake-off repository at the fixed commit `c5c9acb` (https://github.com/annacgilbert/TEMPEST-model-bake-off, folder `model-bakeoff/code/`) into `organizers/code/` and checks every file against `organizers/SHA256SUMS`:

```sh
sh organizers/fetch.sh
```

It ends with `fetch: 13 files in organizers/code/, every one matches organizers/SHA256SUMS`, and stops with an error on any mismatch. It needs `curl`; the folder is ignored by git.

**2. Set up.** `python -m closure_judge setup` makes the organizers' two public kinetic runs only (a few minutes; the 100 library cases come with their reference arrays), checks the four baselines against the organizers' table and checks that the training set is complete (`data/split.json`); `data/SHA256SUMS` checks every file of the library (`(cd data && shasum -a 256 -c SHA256SUMS)`, or `sha256sum -c SHA256SUMS` inside `data/`). It ends with `setup: baselines agree with the organizers' table`. The Grad baseline fails on both public runs, as in the organizers' table, and NumPy prints a warning when it does; both are expected.

**3. Score one case.**

```sh
python -m closure_judge score closures.py:Fourier --case train_g00_none                        # case error 0.0200
python -m closure_judge score entries/relaxing_flux/closure.py:RelaxingFlux --case heldout_g000_none
python -m closure_judge score closures.py:Fourier --set train                                  # overall 0.1360, about eight minutes
```

`score` prints the error at each score time, the case errors and the overall score with the name of its set, runs the entry checks, and writes its result file to `results/<file>-<Class>/` (or `entries/<name>/results/`). `--set` takes `train`, `check`, `heldout` (the testing set) or `public`; `--grid-check` adds the doubled-grid check. By default `score` checks zero flux for a uniform state, mirror symmetry, that the run reaches the end and that no reference file is read; `--grid-check` adds the doubled grid (about eight times the cost); passing these here is not the sprint's qualification, which also has an entry rule on the known-answer cases and a comparison with Fourier's law (docs/manual.md, docs/protocol.md). `python -m closure_judge test` runs the judge's own tests. On one core, the first command took about 5 s end to end (Intel Xeon Gold 6148), and Fourier's law's recorded run times on the 32 testing cases sum to about 410 s (AMD EPYC 7H12); a failed case's reason is in its result file (`cases[].status`, and `checks` for a failed entry check), and every scoring is logged under `judge_log/<entry>/` (docs/manual.md).

**4. Score a closure of your own.** A closure is a subclass of `Closure` from `moments3.py`, created with no arguments; start from a copy of the organizers' `example_entry.py`:

```python
from moments3 import Closure

class MyClosure(Closure):
    name = "my-closure"
    def heat_flux(self, grid, s, aux):
        # s.n, s.u, s.T, s.p, s.E, s.t; s.nu, s.lam = sqrt(T)/nu, s.kappaF = nT/(2 nu)
        return -s.kappaF*grid.ddx(s.T)
    def dt_limit(self, grid, s):
        return 0.3*grid.dx**2/(2*s.kappaF/s.n).max()
```

Put it in `entries/<name>/` and run `python -m closure_judge score entries/<name>/my_entry.py:MyClosure --set train`, then `--set check` and `--set heldout`. A closure sees only the fluid state, the time and the fields it carries itself; it computes in double precision and may read its own weight files, never a file of `data/`. Compare two result files on the same cases with `python -m closure_judge compare A.json B.json` (the difference of the overall scores, with its 95% interval only when the two files share at least two groups of cases). For a point of your own on the image: `score --set heldout` gives the error (`overall` in the result file; use it only when `passed` is true), and `score --set train` gives `cost.ratio`, the run time over Fourier's law's on the same four training cases as the image (one run each, not the median of three); a row of `figure/testing_map_data.csv` with `name`, `whose` (`baseline`, `existing`, `proposed` or `reference`), `shown` = `yes`, `err`, `n` and `cost` is enough for `make_figure.py` to draw it and place its label.

**5. Remake the image.** `python figure/make_figure.py` redraws the stored scores of `figure/testing_map_data.csv` alone into `figure/testing_map.png` and `.pdf`, overwriting both; it needs only matplotlib.

## Licence

Code (`closure_judge/`, `tests/`, the closures and their weight files, `figure/make_figure.py`, `organizers/fetch.sh`, `organizers/SHA256SUMS`): MIT (`LICENSE`). Data, image and text (`data/`, `results/`, the image, its caption and table, the cards, this README and `docs/`): CC BY 4.0 (`LICENSE-DATA.md`). Copyright holder: the TEMPEST closure benchmark authors. The organizers' sprint code is not part of this repository.

## Questions and corrections

Please open an issue in this repository; for a method you think was run wrongly, name the method, the case, the command you ran and the result file.
