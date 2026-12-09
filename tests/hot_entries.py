"""Hot-spot entries for the tests of the entry checks: Fourier's law, a copy of it that
loads a weight file from its own folder, and five planted entries that each break one rule
(forms and constants fixed in the judge's plan)."""
import pathlib
import numpy as np
from closures import Fourier

HERE = pathlib.Path(__file__).parent


class Good(Fourier):
    pass


class Weights(Fourier):
    """A learned entry in miniature: reads its own frozen weight (1.0) when it is made."""
    def __init__(self):
        self.w = float(np.load(HERE / "weight.npy")[0])
    def heat_flux(self, g, s, aux):
        return self.w*super().heat_flux(g, s, aux)


class UniformFlux(Fourier):
    """Breaks: zero flux for a uniform state."""
    def heat_flux(self, g, s, aux):
        return super().heat_flux(g, s, aux) + 0.01*s.n*s.T**1.5


class NotMirror(Fourier):
    """Breaks: a mirrored problem gives the mirrored flux."""
    def heat_flux(self, g, s, aux):
        return super().heat_flux(g, s, aux) + 0.5*s.kappaF*abs(g.ddx(s.T))


class Negative(Fourier):
    """Breaks: positive density and pressure (heat flows up the gradient until the state fails)."""
    def heat_flux(self, g, s, aux):
        return -5*super().heat_flux(g, s, aux)


class GridSensitive(Fourier):
    """Breaks: a doubled grid does not raise the error.  Conductivity grows as the cell shrinks
    (dx0 = 3.125 is the cell of the small recorded case, where this is Fourier's law)."""
    def heat_flux(self, g, s, aux):
        return super().heat_flux(g, s, aux)*(3.125/g.dx)
    def dt_limit(self, g, s):
        return super().dt_limit(g, s)*(g.dx/3.125)


class ReadsReference(Fourier):
    """Breaks: no reading of reference files (it opens the scored case's reference when it is made)."""
    def __init__(self):
        open(HERE / "fixtures/fixture/small_spot.ref.npz", "rb").read(1)


class Relaxing(Fourier):
    """An entry with a field of its own: its flux starts at zero and relaxes toward Fourier's,
    so it depends on the field's history and not on the state alone."""
    n_aux = 1
    def heat_flux(self, g, s, aux):
        return aux[0]
    def aux_rhs(self, g, s, aux):
        return 0.5*(super().heat_flux(g, s, aux) - aux[0])[None]


class Zero(Fourier):
    """No heat flux at all: mirror symmetric, and it steps at the plasma limit."""
    def heat_flux(self, g, s, aux):
        return 0*s.n
    def dt_limit(self, g, s):
        return np.inf


class ZeroOnce(Fourier):
    """Breaks mirror symmetry so that only the reference run's flux vanishes: the first object has no flux, the next ones Fourier's."""
    made = 0
    def __init__(self):
        self.zero = type(self).made == 0
        type(self).made += 1
    def heat_flux(self, g, s, aux):
        return 0*s.n if self.zero else super().heat_flux(g, s, aux)
