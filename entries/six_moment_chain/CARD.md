# Six-moment chain with a damped tail

## What it is

The fluid code carries density, flow and temperature. This closure adds three more Hermite moments of the electron distribution about the local Maxwellian (the heat flux and the next two), evolves them with the exact moment equations, and cuts the chain off above the sixth moment. The cut-off is a damper: the static linear response of all omitted moments, represented by three positive smoothing solves (Helmholtz solves in local mean free paths). The terms of the exact chain that depend on the heat flux itself are dropped, and in each row the coupling, source and collision terms are multiplied by the ratio of the starting collision rate to the local one, with the starting rate frozen in time; bulk advection, the velocity-gradient term and the tail damper are outside it. This is a stability device, not physics. A nonlinear advection term is added to the heat-flux row: it advects the third moment at the local thermal speed times c33 tanh(a3 f3 / s3), times the same ratio.

## What is derived and what is tuned

- The tail damper has three weights and three widths (six numbers), fitted to the exact static linear response of the kinetic equation on k times the mean free path from 0.01 to 30, to 0.79 percent. Linear theory only; no simulation data.
- The advection term has three numbers: c33 = 1.0, c44 = 0.0, a3 = 2.0. They were picked from a scan of 36 variants on six strongly nonlocal training cases and then fixed; no optimizer fitted them. The form of the term is empirical, not derived from kinetic theory.
- Two stability bounds (a3 between 0.5 and 8, advection amplitude at most 2) are limits, not fitted.

## Limits

The dropped terms leave the chain inconsistent with the exact kinetic balance (the source coefficient of the heat flux times the temperature gradient is +4 where the exact value is -2). The frozen collision-rate profile is not carried with the flow, so a boosted state with a non-uniform collision rate is not handled consistently. The tail is steady and symmetric, so it carries no memory. Error is largest for strongly nonlocal cases with the field off.

## Testing-set error

0.0160 over all 32 testing cases (worst case heldout_g013_none, 0.0794).

## Run it

`python -m closure_judge score entries/six_moment_chain/round3.py:DiagAdvectionChain --case train_g00_none`, and `--set heldout` for the testing set.
