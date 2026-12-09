# Coarse kinetic solve (not a closure)

## What it is

This entry is not a closure in the usual sense. It solves the kinetic equation itself, on a coarse velocity grid, and is shown for comparison with the closures. The fluid code keeps density, flow and temperature. The entry carries g, the departure of the electron distribution from the local Maxwellian, on 28 to 40 fixed velocity nodes. It advances g with the kinetic equation (free streaming, electric field, Dougherty collisions plus a source made of fluid quantities) and returns the heat flux q = (1/2) sum of w^3 g. Space uses third-order upwind differences and velocity uses the Chang-Cooper scheme, with one rank-one correction so collisions damp the heat flux at exactly 3 nu. The heating rate is estimated from the fluid's energy over two Runge-Kutta stages. The class is a faster, algebraically identical version of the slower one.

## What is derived and what is tuned

Nothing is fitted: no constant comes from simulation data and there is no weight file. Numerical settings: node spacing beta = 0.6, set by known-answer small-wave tests (the only value that passed on the node map used) and confirmed on the 48 training cases; velocity reach of 8 thermal speeds; Courant number 1. Reach 10 and Courant 0.5 changed no training case by more than 0.0005. Including the heating estimate was decided on training scores.

## Limits

The heating estimator depends on this fluid code's flux and stage order. Velocity convergence is first order on unequal cells at high-contrast fronts. Its run time is about 2.7 times Fourier's law on the four training cases timed for the image, and wall time grows roughly as the square of the number of grid points on refinement.

## Testing-set error

0.0056 over all 32 testing cases (worst case heldout_g013_poisson, 0.0133). The score floor is 0.005, so differences near it are not resolved.

## Run it

`python -m closure_judge score entries/coarse_kinetic_solve/closure_fast.py:KineticDepartureFast --case train_g00_none`, and `--set heldout` for the testing set.
