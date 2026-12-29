"""Parameters of the four-valley PbSe and PbS neck model.

These controls are sensitivity experiments, not fitted material constants.
Defaults preserve the original full-column Hamiltonian and probe rates.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True, kw_only=True)
class ValleyControls:
    """Vary one assumption at a time in a matched PbSe or PbS column.

    leakage is the non-projective hopping amplitude fraction.
    splitting multiplies the site-disorder scale in the valley shifts.
    probe_scale scales the probe broadening in the quantum transport
    calculation only, leaving the static disorder and the classical null fixed.
    intervalley_fraction overrides the temperature-dependent fraction of
    that broadening that couples to all four valley combinations.
    Setting phase_enabled to False makes an odd step behave like the even control.
    """

    leakage: float = 0.045
    splitting: float = 0.08
    probe_scale: float = 1.0
    intervalley_fraction: float | None = None
    phase_enabled: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.leakage <= 1.0:
            raise ValueError("leakage must lie between zero and one")
        for name in ("splitting", "probe_scale"):
            x = getattr(self, name)
            if not math.isfinite(x) or x < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.intervalley_fraction is not None and not 0 <= self.intervalley_fraction <= 1:
            raise ValueError("intervalley_fraction must lie between zero and one")
        if not isinstance(self.phase_enabled, bool):
            raise TypeError("phase_enabled must be a boolean")

    def fraction(self, temperature_K: float) -> float:
        if self.intervalley_fraction is not None:
            return self.intervalley_fraction
        return min(0.45, 0.42 * (min(temperature_K, 400.0) / 300.0) ** 6.0)


DEFAULT_VALLEY_CONTROLS = ValleyControls()


def valley_bond_operator(parity: int, controls: ValleyControls = DEFAULT_VALLEY_CONTROLS) -> np.ndarray:
    """Return the dimensionless hopping block for a directed rock-salt bond.

    The reverse block is the conjugate transpose. Multiplication by a sign
    matrix on the right preserves the modulus of every single-bond element.
    """
    mixing = np.full((4, 4), (1.0 - controls.leakage) * 0.25, dtype=np.complex128)
    mixing += controls.leakage * np.eye(4)
    if controls.phase_enabled and int(parity) % 2:
        mixing[:, 1::2] *= -1
    return mixing
