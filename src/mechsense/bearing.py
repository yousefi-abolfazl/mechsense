"""Bearing geometry and characteristic fault-frequency calculations.

The four classic defect frequencies for a rolling-element bearing are:

- BPFO: ball pass frequency of the outer race
- BPFI: ball pass frequency of the inner race
- BSF:  ball spin frequency
- FTF:  fundamental train frequency (cage frequency)

With ``n`` rolling elements, ball diameter ``d``, pitch diameter ``D``,
contact angle ``theta`` and shaft frequency ``fr`` (Hz)::

    BPFO = (n / 2) * fr * (1 - (d / D) * cos(theta))
    BPFI = (n / 2) * fr * (1 + (d / D) * cos(theta))
    BSF  = (D / (2d)) * fr * (1 - ((d / D) * cos(theta)) ** 2)
    FTF  = (fr / 2) * (1 - (d / D) * cos(theta))

Diameters may be in any consistent unit (mm is typical); only their
ratio matters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class BearingGeometry:
    """Geometry of a rolling-element bearing.

    Attributes:
        n_balls: Number of rolling elements.
        ball_diameter: Diameter of one rolling element (e.g. mm).
        pitch_diameter: Pitch diameter of the bearing (same unit).
        contact_angle_deg: Contact angle in degrees (0 for a typical
            deep-groove ball bearing under radial load).
    """

    n_balls: int
    ball_diameter: float
    pitch_diameter: float
    contact_angle_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.n_balls < 1:
            raise ValueError("n_balls must be at least 1")
        if self.ball_diameter <= 0:
            raise ValueError("ball_diameter must be positive")
        if self.pitch_diameter <= 0:
            raise ValueError("pitch_diameter must be positive")
        if self.ball_diameter >= self.pitch_diameter:
            raise ValueError("ball_diameter must be smaller than pitch_diameter")
        if not -90.0 < self.contact_angle_deg < 90.0:
            raise ValueError("contact_angle_deg must be between -90 and 90 degrees")

    @property
    def diameter_ratio(self) -> float:
        """Ratio d/D scaled by cos(contact angle), the term in every formula."""
        return (self.ball_diameter / self.pitch_diameter) * math.cos(
            math.radians(self.contact_angle_deg)
        )


@dataclass(frozen=True)
class CharacteristicFrequencies:
    """Bearing defect frequencies in Hz for a given shaft speed."""

    bpfo: float
    bpfi: float
    bsf: float
    ftf: float
    shaft_hz: float

    def as_dict(self) -> dict[str, float]:
        return {
            "BPFO": self.bpfo,
            "BPFI": self.bpfi,
            "BSF": self.bsf,
            "FTF": self.ftf,
        }


def fault_frequencies(
    geometry: BearingGeometry, shaft_rpm: float
) -> CharacteristicFrequencies:
    """Compute BPFO/BPFI/BSF/FTF in Hz for ``geometry`` at ``shaft_rpm``."""
    if shaft_rpm <= 0:
        raise ValueError("shaft_rpm must be positive")

    fr = shaft_rpm / 60.0
    ratio = geometry.diameter_ratio
    n = geometry.n_balls

    bpfo = (n / 2.0) * fr * (1.0 - ratio)
    bpfi = (n / 2.0) * fr * (1.0 + ratio)
    bsf = (geometry.pitch_diameter / (2.0 * geometry.ball_diameter)) * fr * (
        1.0 - ratio**2
    )
    ftf = (fr / 2.0) * (1.0 - ratio)

    return CharacteristicFrequencies(
        bpfo=bpfo, bpfi=bpfi, bsf=bsf, ftf=ftf, shaft_hz=fr
    )


# Geometry close to a common SKF 6205 deep-groove ball bearing, handy as a
# default for demos and tests.
SKF_6205 = BearingGeometry(
    n_balls=9, ball_diameter=7.94, pitch_diameter=39.04, contact_angle_deg=0.0
)
