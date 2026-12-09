"""Six-moment chain: the 3-parameter diagonal S0-symmetric local-scale advection closure."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

_ENTRY_DIR = Path(__file__).resolve().parent
if str(_ENTRY_DIR) not in sys.path:
    sys.path.insert(0, str(_ENTRY_DIR))

from closure import Backbone, SQRT_FACT_345, _load_weights  # noqa: E402

DEFAULT_R3_WEIGHTS = _ENTRY_DIR / "weights_r3.npz"
A_BOUNDS_R3 = (0.5, 8.0)
M_CAP_MAX = 2.0


class DiagAdvectionChain(Backbone):
    """Backbone plus 3-parameter diagonal S0-symmetric local-scale advection on (f3, f4)."""

    name = "six-moment chain"

    def __init__(
        self,
        weights_path: Path | str | None = None,
        weights_dict: dict | None = None,
        ref_scales: dict | None = None,
        m_max_override: float | None = None,
    ):
        p = DEFAULT_R3_WEIGHTS if (weights_path is None and weights_dict is None) else weights_path
        d = _load_weights(p, weights_dict)
        if (
            int(np.asarray(d["format_version"]).item()) != 3
            or str(np.asarray(d["nu_ref_mode"]).item()) != "local_t0"
            or str(np.asarray(d["advection_mode"]).item()) != "s0_diag_local_tanh"
        ):
            raise ValueError("weights_r3.npz must have format_version==3, nu_ref_mode=='local_t0', advection_mode=='s0_diag_local_tanh'")
        self.M_cap = float(np.asarray(d["M_cap"], dtype=np.float64).item())
        self.c_adv = np.asarray(d["c_adv"], dtype=np.float64).reshape(-1)
        self.a_adv = np.asarray(d["a_adv"], dtype=np.float64).reshape(-1)
        if self.c_adv.shape != (2,) or self.a_adv.shape != (1,) or not (np.isfinite(self.M_cap) and np.all(np.isfinite(self.c_adv)) and np.all(np.isfinite(self.a_adv))):
            raise ValueError("c_adv(2,), a_adv(1,), and M_cap must be finite float64")
        if self.M_cap <= 0.0 or self.M_cap > M_CAP_MAX + 1e-12:
            raise ValueError(f"M_cap={self.M_cap} outside (0, {M_CAP_MAX}]")
        a3 = float(self.a_adv[0])
        if not (A_BOUNDS_R3[0] - 1e-12 <= a3 <= A_BOUNDS_R3[1] + 1e-12):
            raise ValueError(f"a3={a3} outside [{A_BOUNDS_R3[0]}, {A_BOUNDS_R3[1]}]")
        m_nat = float(np.max(np.abs(self.c_adv)))
        if m_nat > self.M_cap + 1e-12:
            raise ValueError(f"m_max(c_adv)={m_nat} exceeds M_cap={self.M_cap}")
        self.m_max = m_nat if m_max_override is None else float(m_max_override)
        if not np.isfinite(self.m_max) or self.m_max < m_nat - 1e-12 or self.m_max > self.M_cap + 1e-12:
            raise ValueError(f"m_max={self.m_max} outside [{m_nat}, {self.M_cap}]")
        self.has_adv = bool(np.any(self.c_adv != 0.0))
        bb_dict = {**d, "format_version": np.asarray(2)}
        super().__init__(weights_dict=bb_dict, ref_scales=ref_scales)

    def _cell_wave_speed(self, s, beta: np.ndarray) -> np.ndarray:
        base = super()._cell_wave_speed(s, beta)
        return base if self.m_max == 0.0 else base + (self.m_max * beta) * np.sqrt(s.T)

    def aux_rhs(self, grid, s, aux):
        base = super().aux_rhs(grid, s, aux)
        if not self.has_adv:
            return base
        sqT = np.sqrt(s.T)
        s3 = np.maximum(s.n * s.T * sqT / SQRT_FACT_345[0], 1e-30)
        t3 = np.tanh(float(self.a_adv[0]) * (aux[0] / s3))
        scale = self._beta(s) * t3 * sqT
        c33, c44 = float(self.c_adv[0]), float(self.c_adv[1])
        if c33 != 0.0:
            base[0] -= (c33 * scale) * grid.ddx(aux[0])
        if c44 != 0.0:
            base[1] -= (c44 * scale) * grid.ddx(aux[1])
        return base
