# Relaxing heat-flux field

## What it is

The closure evolves the heat flux q with its exact equation. In that equation the one unknown, the transport of the excess fourth moment, is replaced by a relaxation of q toward three smoothed copies of itself, each smoothing being a Helmholtz solve in collision depth (distance measured in mean free paths):

dq/dt = -d(uq)/dx - 3q du/dx - (3/2) p dT/dx - 3 nu q - nu sum_m c_m (q - S_m q)

Without the last term this is Grad's local four-moment closure, and its long-wave limit is the Guyer-Krumhansl form. The last term supplies the nonlocal reach. It sits in the same family as collisional Landau-fluid closures. The carriers' temperature in the smoothing is the local temperature. Each smoothing is one periodic tridiagonal solve, and q starts at zero, which is exact from a Maxwellian.

## What is derived and what is tuned

- Six constants: three smoothing lengths a = (0.597, 0.168, 0.0297) and three weights c = (1.746, 10.40, 95.88). They are fitted to the exact static conductivity of linear theory on k times the mean free path from 0.01 to 30 (largest error 1.18 percent), with the sum of c a^2 equal to 1 to keep the exact second-order Chapman-Enskog term. Linear theory only; no simulation data and no training case.
- The time-step factors (Courant number 0.4, decay factor 1.2) are numerical settings.
- Nothing else is fitted or tuned.

## Limits

Beyond k times the mean free path of about 30 the damping saturates. At the hot fronts of strongly nonlocal cases the flux reaches too short a distance into the cold plasma (12.9 against the kinetic 21.3, late in train_g21_poisson), and the early front flux is 25 to 34 percent low. Even for small waves the time history of the response is off by 0.10 to 0.21, because the relaxation is fitted to the steady response only. Cost is low.

## Testing-set error

0.0348 over all 32 testing cases (worst case heldout_g013_none, 0.1178).

## Run it

`python -m closure_judge score entries/relaxing_flux/closure.py:RelaxingFlux --case train_g00_none`, and `--set heldout` for the testing set.
