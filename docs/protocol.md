# Judging protocol (hot-spot family, version 2)

This page states the judging rules, the frozen numbers, the domain mask and the draw for the 1D1V periodic hot-spot closure sprint. The file layouts are in [`contracts.md`](contracts.md).

## 1. Scoring and entry rules

- **Case error**: mean over the score times `[0.25, 0.50, 1.0] * t_esc` of `rms(T_pred - T_ref) / max(std(T_ref), 0.05 * excursion)`, held between `floor` (`0.005`) and `1.0`. An early stop or a non-finite output scores `1.0` and fails completion.
- **Overall score**: equal-weight geometric mean of the case errors, always reported with the set name and the breakdown by regime. Only `heldout` ranks entries; every other set is labelled `public score, not a ranking`. Cost is wall time over `closures.py:Fourier` on the first four cases in name order.
- **Entry isolation and checks**: each case runs a fresh `Closure` object in double precision inside the unchanged `moments3.py` (fluid inputs only, NumPy and SciPy and the entry's own frozen weights, no reference reads). Every entry must pass: zero flux for a uniform state (`<= 1e-10`), mirror symmetry (`<= 1e-8`), positive `n` and `p`, completion, doubled-grid stability (raw error at most `1.25` times, or at most the floor), no reference reads, and the collisional entry rule (`e_entry(K0) <= max(e_Fourier(K0) + collisional_tol, floor)` on the known-answer cases).
- **The sets in this repository**: every case record and every reference array of the three sets is public here, so every set can be scored. During the sprint the check set's arrays were held back (closures were chosen on its scores only) and the held-out set was drawn once, after the closures were frozen; the testing set of this repository is that draw. A score you compute on it now is no longer blind.

## 2. Frozen numbers and domain mask

**Policy numbers:** `>= 4` independent groups per discrete choice in each of `train`, `check` and `heldout`; exact 50/50 field on (`poisson`) and field off (`none`); `>= 15` independent `heldout` groups (`16` assigned); `guard_fraction = 0.05`; error cap `1.0`; doubled-grid factor `<= 1.25`; no `heldout` case exists before the freeze; entry bar `<= 0.5` times Fourier's law on `heldout`, with the 95% paired group-resampling interval excluding zero, and cost `<= 5` times Fourier's law. Collision laws and discrete choices stay independent of the cell. `vlb.py` is unchanged.

**Settings and measured numbers:**
- **Time and grid**: heat-escape end time `c_b = 0.7`, `c_d = 0.175`; field-off box pressure-wave reach `d_reach = min(d_ballistic, max(d_therm, M * sqrt(3 * T_c) * t_esc))` with the gamma=3 shock-tube Mach number `M` (field-on boxes use `d_therm`); heated time step `dt <= 0.002 / nu_ref` when `H_dim > 0`. Grid `w / 48` for field-off `K0` bins 0 and 1, `w / 36` elsewhere.
- **Error floor and replay limit**: scoring `floor = 0.005`; the kinetic heat flux replayed through the fluid code must stay within `replay_limit = 0.01` of the kinetic temperature (largest kept-cell replay error `0.00991`).
- **Minimum distance between sets**: `d_min = 0.08` in the normalized ratio coordinates.
- **Kinetic reference quality gates**: `particle_drift <= 1.0e-08`, `energy_balance <= 0.001`, `tail_ratio <= 1.0e-06`, `cold_vth_cells >= 5.0`, finite and positive `n` and `T`.
- **Solver known-answer tolerances (checked on every draw)**: `collisional_tol = 0.01`, `small_wave_tol = 0.00387`.
- **Kept cells (`52` of `64`, `seed = 20261205`)**: `22` `train` cells (`24` groups, `48` cases), `10` `check` cells (`20` cases), `4` `practice` cells (a rehearsal draw), `16` `heldout` cells (`32` cases), with at least `4` unheated groups in each of `train`, `check` and `heldout`.
- **Known-answer-only cell**: `(0, 1, 0)` fails with the field off; it holds two known-answer points with the field on and no scored case.
- **Removed cells (`12`)**: `(0,0,0)`, `(0,1,0)`, `(0,2,0)`, `(0,2,1)`, `(0,2,2)`, `(0,2,3)`, `(0,3,0)`, `(0,3,1)`, `(0,3,2)`, `(0,3,3)`, `(1,0,0)`, `(1,3,0)`. In each, a probe run missed the replay limit, a kinetic quality gate, or the minimum-spread rule.
- **Limits on claims**: nothing is claimed for the removed cells, all of which lie in the two most collisional `K0` bins (`K0 < 1`; failing probes at `K0` between `0.10` and `0.38`); entries are still checked at the collisional end with the field on; the organizers' public case lies in cell `(2,3,1)`, which is kept; physical explanations of the field-off failures are hypotheses; removing collisional cells can favour nonlocal closures, and removing sharp fronts can spare closures that mishandle them; the net effect on the ranking is unknown. Every claim is limited to the `52` kept cells.

## 3. Freeze and draw

Before any held-out evaluation, each submitted entry (and Fourier's law as the fallback) is frozen by the SHA-256 checksums of all its files, checked again after scoring. The single draw after the freeze checks the solvers against the frozen tolerances above, draws the `heldout` cases inside the `16` held-out cells, and scores each frozen entry once (100% completion is required to rank).
