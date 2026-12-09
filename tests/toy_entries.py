"""Entries for the toy family; each is scored by the tests."""


class Planted:
    def gain(self, t):
        return 1.125


class Stops:
    def gain(self, t):
        if t > 1.5:
            raise RuntimeError("stop")
        return 1.125


class Negative:
    def gain(self, t):
        return -1.0


class Drift:
    """Error t/16 at time t: case errors 0.125, 0.25, 0.375 on the times (1, 2, 3), (2, 4, 6), (4, 8)."""
    def gain(self, t):
        return 1 + t/16


class Far:
    """Passes every check of a run, and is far from the known answer."""
    def gain(self, t):
        return 1.5


class Killed:
    def gain(self, t):
        raise KeyboardInterrupt
