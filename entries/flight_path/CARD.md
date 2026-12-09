# Flight-path integral (constant collision rate)

## What it is

The closure evolves the heat flux q by its exact equation; the only unknown is F4, the departure of the fourth moment from its Maxwellian value. The departure of the distribution from the local Maxwellian obeys the kinetic equation with a source made of fluid quantities alone (the temperature slope and the slope of q). The closure stores the fluid's own past and sums every earlier source, each carried along the path its electrons fly and spread by collisions. For a constant collision rate in a uniform plasma the carried packet is an exact Gaussian in position and velocity. Where the plasma varies, each source-target pair gets the Gaussian of the plasma along its own drag path; this is the one modelling choice. The electric field acts on the packets only. Heating enters as extra velocity diffusion, estimated from the fluid's energy.

## What is derived and what is tuned

Nothing is fitted: no constant comes from a kinetic run, and there is no weight file. Numerical settings (quadrature points, summation window, evaluation interval) were set by known-answer tests: exact small waves, collisionless free streaming, the exact linear theory of a heated wave. Training scores entered in two places: the time evaluation (a parabola through earlier evaluations, interval set by a tolerance) was chosen on train_g13_none and train_g22_none, and the thresholds of the stops below were read from training-run logs, not scanned.

## Limits

The class refuses the Coulomb collision law, so the judge records those cases as failed; it runs only the 16 constant-collision-rate testing cases of the 32. Three declared stops end a case as failed: the fourth moment reaches its floor (4q^2/p - 1.9p^2/n); the plasma cools below half its coldest starting temperature; the allowed time step falls below a tenth of the starting step. None acts on any constant-rate training case. The same model with the Coulomb law fails on heat fronts as steep as the cold plasma's mean free path (six of 24 training cases). Cost is 4 to 46 s per training case, 391 s for all 24; memory grows with run length.

## Testing-set error

0.0050 over the 16 constant-rate testing cases it runs (geometric mean over those 16). `--set heldout` scores all 32 and counts the 16 Coulomb cases, which the class refuses, as failed, so its printed overall is higher. A prototype that also runs the Coulomb law (its code is not in this repository) runs the other 16 testing cases; with it, the flight path's error over all 32 is 0.0059 (31 cases at the floor and one stopped by the prototype's own stop, counted as 1), at 18.9 times Fourier's law's summed run time on the same 32 cases (`results/testing/flight_path_coulomb_prototype.json`). This is the smallest error the score resolves, so it does not order closures near it.

## Run it

`python -m closure_judge score entries/flight_path/constant_rate.py:FlightPathConstantRate --case train_g00_none`, and `--set heldout` for the testing set.
