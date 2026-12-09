"""The entry flightpath for a constant collision rate alone.

`FlightPathConstantRate` is `FlightPathStops` of `stops.py` (`FlightPath` of `closure.py`, unchanged, with its three
declared stops) for the cases with a constant collision rate (field on or off); it refuses the Coulomb law.  The
training results with both collision laws are on the entry's card.

`stops.py` is loaded from this folder by its path, under a name of its own, as it loads `closure.py`: a draw loads
every entry in one interpreter, and a plain import would take whichever module of that name was loaded first.
"""
import importlib.util
import os

_spec = importlib.util.spec_from_file_location("flightpath_stops", os.path.join(os.path.dirname(os.path.abspath(__file__)), "stops.py"))
_stops = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_stops)


class FlightPathConstantRate(_stops.FlightPathStops):
    name = "Flight-path integral, constant collision rate"

    def setup(self, g, s):
        if g.nu_model != "const":
            raise NotImplementedError("flightpath: constant collision rate only (FlightPath of closure.py runs the Coulomb law)")
        super().setup(g, s)
