"""The entry flightpath with three declared stops: when one of them acts, the case ends as a failed case.

`FlightPathStops` is `FlightPath` of `closure.py` with nothing of its arithmetic changed: while no stop acts, every
number is the same.  It raises `Unsound` (the judge then records the case as failed at that time) when

1. an evaluation of F4 came out, at some grid point, below the floor of `closure.py` and was lifted to it.  The floor
   is 4 q^2/p - 1.9 p^2/n: the bound every distribution obeys has 2 in place of 1.9.
2. the plasma is somewhere colder than COOLED times its coldest point at the start.
3. the time step the state allows (`allowed`: the fastest wave across a cell, and the collision time) is below
   SHRUNK times the step the starting state allowed.

The reasons, and the training runs the two numbers were read from, are on the entry's card ("The declared stops").

Stop 1 is read after an evaluation of F4 has returned; it counts no states and has no number of its own.  Stops 2
and 3 do not read F4: both are checked in `record`, at every accepted state, before F4 is evaluated there
(`fourth_moment`).  What holds: no evaluation of F4 starts at an accepted state that is colder than half the start or
allows less than a tenth of the starting step (which caps that state's fastest wave and its largest collision
rate), and a run goes on only through accepted states that allow at least a tenth of the starting step.  What does
not: the stages of a step between two accepted states are not checked; the smallest collision rate (a hot, thin
plasma), which sizes the window of one evaluation, is not bounded; and nothing here counts seconds, so an evaluation
that does not return is not turned into a failed case.

`closure.py` is loaded from this folder by its path, under a name of its own: a draw loads every entry in one
interpreter, other entries have a `closure.py` too, and `from closure import ...` would take whichever was loaded first.
"""
import importlib.util
import os

import numpy as np

_spec = importlib.util.spec_from_file_location("flightpath_closure", os.path.join(os.path.dirname(os.path.abspath(__file__)), "closure.py"))
_closure = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_closure)
FlightPath = _closure.FlightPath

COOLED = 0.5     # stop 2: the coldest point below this share of the coldest point at the start
SHRUNK = 0.1     # stop 3: the step the state allows below this share of the step the starting state allowed


class Unsound(RuntimeError):
    """A declared stop condition was met: the entry ends the case."""


def allowed(g, s):
    """The time step the state allows: the limit `FlightPath.dt_limit` returns, written again here because asking
    `dt_limit` for it would tell the entry that a step has been accepted."""
    return min(0.4*g.dx/np.max(np.abs(s.u) + 3**0.5*np.sqrt(s.T)), 0.8/np.max(3*s.nu))


class FlightPathStops(FlightPath):
    name = "Flight-path integral, with its declared stops"

    def setup(self, g, s):
        super().setup(g, s)
        self.coldest, self.step0 = float(s.T.min()), allowed(g, s)

    def record(self, g, s, q):
        if float(s.T.min()) < COOLED*self.coldest:
            raise Unsound(f"flightpath: the plasma has cooled to {float(s.T.min())/self.coldest:.2f} of its coldest starting temperature")
        if allowed(g, s) < SHRUNK*self.step0:
            raise Unsound(f"flightpath: the step the state allows has shrunk to {allowed(g, s)/self.step0:.3f} of the step at the start")
        super().record(g, s, q)
        if self.lifted:
            raise Unsound(f"flightpath: an evaluation of F4 fell below the floor at {self.lifted} grid points")
