# The file contract

The judge exchanges plain files: a case record in JSON and arrays in NumPy format. This page fixes three layouts: the case record, the reference arrays, the result file. Code that reads and checks these files: `closure_judge/contract.py`.

## 1. Case record

One JSON file per case, at `data/<set>/<name>.json`. The top level is fixed and holds exactly these eight keys. A record with a missing or an unknown top-level key is refused. There is no version key.

```json
{
  "name": "public_poisson",
  "set": "public",
  "group": "public",
  "grid": {"shape": [256]},
  "score_times": [10.0, 25.0, 50.0, 100.0],
  "scored": {
    "quantity": "T",
    "scale": {"guard_fraction": 0.05, "excursion": 0.9},
    "floor": 0.005,
    "cost_reference": "closures.py:Fourier"
  },
  "checksums": {
    "reference": "<SHA-256 of public_poisson.ref.npz>",
    "code": {"vlb.py": "<SHA-256>", "hotspot.py": "<SHA-256>"}
  },
  "problem": {
    "family": "hotspot",
    "regime": "field on",
    "L": 400.0,
    "nu0": 0.005,
    "nu_model": "coulomb",
    "field": "poisson",
    "profile": {"kind": "cos_power", "Tc": 0.1, "Th": 1.0, "pw": 8, "H0": 0.005}
  }
}
```

| Key | Type | Meaning |
|---|---|---|
| `name` | string | The case's name; also the stem of its files. Letters, digits, `_`, `-`, `.` |
| `set` | string | One of `train`, `check`, `heldout`, `practice` (a rehearsal draw; none in this repository), `public` (the organizers' two runs), `fixture` (test data) |
| `group` | string | Independent scenario-group identifier (`<set>_gNN` for library draws). Paired cases of one group always stay in one set; a `train` cell may hold more than one independent group when required by discrete coverage, while the ratio-space cell index itself is recorded in `problem.cell` |
| `grid` | object | `shape`: the shape of the array of points at which the scored quantity is compared, one number per space dimension. The coordinates of the points are the array `x` of the reference file, which is the authority. How the points are laid out, and how a finer grid maps onto them, belongs to the family |
| `score_times` | list of numbers | The times at which the case is scored, increasing. A score time matches a stored reference time when they differ by less than 10⁻⁹ of the last score time |
| `scored.quantity` | string | The name of the scored array in the reference file and in the fluid run's output |
| `scored.scale` | object | `guard_fraction` and `excursion`. The judge divides the gap at one time by the larger of the reference's spread at that time and `guard_fraction * excursion`. `excursion` is the largest value over the reference run, the starting state included, of (maximum minus minimum over space) of the scored quantity; whoever makes the reference computes it from all the outputs it has. It must be positive |
| `scored.floor` | number | The lower bound of the case error |
| `scored.cost_reference` | string | The entry whose run time is the unit of cost, in the family's entry notation |
| `checksums.reference` | string | SHA-256 of the reference file. The judge refuses a file that does not match |
| `checksums.code` | object | SHA-256 of each file that made the reference, by file name; which files is the family's choice |
| `problem` | object | Belongs to the scenario family. One key is read by the judge's core: `family`, the name of the module `closure_judge.families.<family>` that runs this case |

### The block `problem` of the hot-spot family

The hot-spot module reads these keys; the library records also carry the frozen family keys (ratios, units, discrete labels, kinetic grid, cell coordinates).

| Key | Meaning |
|---|---|
| `family` | `"hotspot"` |
| `regime` | A label; the judge prints the score broken down by it |
| `L` | Length of the periodic domain. The points are `x_i = i * L / n` for `i = 0 .. n-1` (the nodes of `vlb.py` and `moments3.py`); a doubled grid has every second node on them |
| `nu0`, `nu_model` | Collision rate and its law, as in `vlb.py` and `moments3.py`: `"const"` or `"coulomb"` |
| `field` | `"poisson"` (electric field on) or `"none"` |
| `profile` | The starting state and the heating. `kind` names a function `(profile, L, x) -> n, u, T, heating` registered in the family's module; the heating is a profile in space, constant in time. The fluid run, the doubled-grid check and the kinetic run all call the same function, on their own grids, so both codes start from one definition |
| `units` | Frozen physical units dictionary (`{"x": "lambda_D", "t": "1/omega_p", "v": "sqrt(T0/m)", "n": "n0", "T": "T0"}`) |
| `ratios` | Dimensionless ratios (`K0`, `C`, `H_dim`, `W_D` or `null` when `field="none"`, `max_local_knudsen`) |
| `discrete` | Discrete regime tags (`field`, `shape`, `nu_model`, `density_profile`, `heating_regime`) |
| `raw_params` | Dimensional parameters derived from the ratios (`w`, `Tc`, `Th`, `H0`, `n_mean`, `t_esc`) |
| `kinetic_grid` | Kinetic reference solver grid (`Nx`, `Nv`, `vmax`, `dt`, `steps_per_quarter`, `refinement_level`) |
| `cell` | 3-element integer cell index `[c0, c1, c2]` in the 4x4x4 ratio-space grid |
| `u_norm` | 3-element normalized ratio coordinate `[u1, u2, u3]` in `[0, 1]^3` |
| `replay_error` | Optional float: kinetic-to-fluid heat-flux replay error measured during truth generation (read by `closure_judge.families.hotspot.replay_error`) |

Profile kinds (the first two in the organizers' own expressions):

- `cos_power` (their hot spot): with `shape(x) = ((1 + cos(2π(x − L/2)/L)) / 2) ** pw`: `n = 1`, `u = 0`, `T = Tc + (Th − Tc) * shape(x)`, `heating = H0 * shape(x)`.
- `cos_wave` (their small-wave test): `n = 1`, `u = 0`, `T = 1 + eps * cos(k x)`, no heating.
- `raised_cos_spot` (the library's hot-spot family): raised-cosine single spot (`one_spot`) or asymmetric two-spot (`two_spots`, separation `2w`, peak ratio `0.75`) of exact FWHM `w`, with `uniform` (`n = n_mean`) or zero-integral dipole `varying` density (`density_amp = ±0.3`, `field="none"` only).
- `embedded` (box-doubling verification profile): embeds an inner profile of width `L/2` onto the central half `[L/4, 3L/4]` with uniform background `(n_mean, Tc, 0)` outside.

## 2. Reference arrays

One file `<name>.ref.npz` (NumPy, uncompressed or compressed). The judge looks for it beside the record.

| Array | Shape | Meaning |
|---|---|---|
| `x` | `shape` (for one dimension), or one coordinate array per dimension stacked first | The points |
| `t` | (nt,) | The stored times. Every score time is among them |
| the name in `scored.quantity` | (nt, *shape) | The reference answer |
| more, by family | (nt, *shape) | The hot spot stores `n`, `u` and `q` (density, flow, heat flux) for the two diagnostics |

The small recorded case of the tests lies under `tests/fixtures/`.

## 3. Result file

JSON, written by `score`, `qualify` and `compat`. Its place: `results/<file>-<Class>/` in this folder. Its name: `<command>_<set or case name>.json`, and `<command>_<set or case name>_gridcheck.json` for a scoring with `--grid-check`. A repeated scoring replaces the file, and every scoring also writes the same content to `history/<name of its scoring-log file>` in the same folder, which nothing replaces: `compare` reads two such files.

```json
{
  "command": "score my_entry.py:X --set train",
  "entry": "my_entry.py:X",
  "entry_files": {"my_entry.py": "<SHA-256>"},
  "commit": "<the git commit of this folder when it is a git checkout, else 'unknown'>",
  "solver_files": {"moments3.py": "<SHA-256>"},
  "versions": {"python": "3.13.5", "numpy": "2.3.2", "scipy": "1.16.1"},
  "host": "<machine>",
  "time_utc": "2026-12-06T04:00:00Z",
  "set": "train",
  "label": "public score, not a ranking",
  "overall": 0.21,
  "completion": 1.0,
  "worst": {"name": "<case>", "error": 0.4},
  "by_regime": {"field on": 0.23, "field off": 0.19},
  "cost": {"ratio": 1.0, "cases": ["<case>", "..."]},
  "checks": {"<check>": {"state": "ok | failed | not run", "detail": "..."}},
  "passed": true,
  "cases": [
    {"name": "<case>", "set": "train", "group": "<group>", "regime": "field on",
     "status": "ok", "error": 0.2, "by_time": {"10.0": 0.3, "25.0": 0.25},
     "wall_s": 6.1, "diagnostics": {"density_error": 0.001, "heat_flux_error": 2.2, "coupled_flux_error": 1.9},
     "reference": "<SHA-256>", "record": "<SHA-256 of the case record file>",
     "raw": 0.2, "floor": 0.005, "replay": null}
  ]
}
```

- `overall` is the geometric mean of the case errors. It is always stored with its `set`; `label` reads "public score, not a ranking" for every set but `heldout`.
- A case whose run stopped early has `status` "failed at t=...", `error` 1, and makes `passed` false.
- `passed` says that nothing failed in this scoring (no case, no check); a check that was not run is `not run`, not `ok`.
- `raw` is the mean over the score times before the floor and the cap (`null` when the run did not finish or the mean is not finite); `error` is `raw` held between `floor` and 1. `replay` is the case's replay error when the record's `problem` has one (the family reads it), else `null`.
- `passed` is not a qualification. The verdict is `qualify_<set>.json`, written by `qualify` (not supported in this repository: it needs the protocol's cell map, which is not included) beside the result files: `entry`, `entry_files`, `set`, `label`, `time_utc`, `commit`, `verdict` ("qualifies" or "does not qualify"), `failed` (names of the items that failed or were not available), `items` (`{name: {state, detail}}` for every check, the comparison with the cost reference and the family's entry rule; `state` is `ok`, `failed` or `not available`), `comparison` (what `closure_judge.compare.paired_difference` returns, or `null`) and `sources` (for each scoring made, by its role `entry`, `reference`, `entry_rule_entry`, `entry_rule_reference`: the path, from this folder, and the SHA-256 of its copy in `history/`).
- `diagnostics.coupled_flux_error` (hot spot): the coupled run's own heat flux against the reference's, for cases of set `train` only, `null` elsewhere. A diagnostic; it enters no score.

The scorecard that `compat` writes has the layout of the organizers' `evaluate.py` (the dictionary it saves), as JSON, with the verdict of `--verify`.

**Scoring log.** Every scoring writes one small JSON file `judge_log/<entry>/<time>_<label>_<unique part>.json`. It is written before the first case runs with `state` "started" (time, command, entry, set, cases, commit) and rewritten at the end with `state` "finished", the entry files' checksums and the overall score; a job that dies leaves its "started" file. Cases of the check set are never scored together with cases of another set, so `set` is "check" exactly when the scoring looked at the check set.

