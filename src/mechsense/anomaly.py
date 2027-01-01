"""Anomaly detection against a healthy baseline (phase 2).

The defect-frequency detector answers "is there a peak at BPFO/BPFI/...?".
This module answers a different, earlier question: "does this recording
still look like the healthy recordings of this machine?"  It learns a
baseline from healthy signals only -- no fault labels needed -- and scores
new recordings by how far their features sit from that baseline.

Features per recording: log RMS, excess kurtosis, crest factor, and the
log10 envelope-spectrum SNR at each of the four defect frequencies.  The
model is deliberately simple and explainable (no scikit-learn dependency):
each feature gets a robust z-score using the baseline median and MAD
(median absolute deviation), and the anomaly score is the root-mean-square
of the clipped z-scores.  ``contributions`` ranks which features drove a
score, so a flag can always be explained in plain terms ("BPFO envelope
SNR is 40 robust-sigmas above the healthy baseline").

Honest limits: the baseline must come from the same machine, sensor and
operating condition, or ordinary changes (speed, load, mounting) will flag
as anomalies.  An anomaly says "unlike healthy", not which fault it is --
pair it with :func:`mechsense.detect_faults` for the diagnosis.  With few
baseline recordings the MAD estimates are crude; use at least a handful,
more is better.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .analysis import detect_faults
from .bearing import SKF_6205, BearingGeometry

FEATURE_NAMES = (
    "log10_rms",
    "kurtosis",
    "crest_factor",
    "log10_snr_bpfo",
    "log10_snr_bpfi",
    "log10_snr_bsf",
    "log10_snr_ftf",
)

# Robust z-scores are clipped so one extreme feature cannot drown the
# rest; a genuine fault still saturates several features at once.
_Z_CLIP = 50.0
# MAD of a near-constant feature can be ~0; floor the scale so tiny
# baseline wobble does not turn into enormous z-scores.
_SCALE_FLOOR = 1e-3


def extract_features(
    signal: np.ndarray,
    fs: float,
    geometry: BearingGeometry = SKF_6205,
    shaft_rpm: float = 1800.0,
) -> np.ndarray:
    """Feature vector (see ``FEATURE_NAMES``) for one recording."""
    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 1 or len(signal) < 16:
        raise ValueError("signal must be a 1-D array with at least 16 samples")
    if not np.all(np.isfinite(signal)):
        raise ValueError("signal contains non-finite values")
    centered = signal - signal.mean()
    rms = float(np.sqrt(np.mean(centered**2)))
    if rms <= 0:
        raise ValueError("signal is constant; nothing to analyse")
    kurtosis = float(np.mean(centered**4) / rms**4 - 3.0)
    crest = float(np.max(np.abs(centered)) / rms)
    report = detect_faults(
        signal, fs, geometry, shaft_rpm, method="envelope"
    )
    snr_features = [
        float(np.log10(max(finding.snr, 1e-9))) for finding in report.findings
    ]
    return np.array(
        [np.log10(rms), kurtosis, crest, *snr_features], dtype=float
    )


@dataclass(frozen=True)
class AnomalyResult:
    """Score of one recording against a fitted healthy baseline."""

    score: float
    threshold: float
    contributions: tuple[tuple[str, float], ...]  # (feature, robust z), ranked

    @property
    def is_anomaly(self) -> bool:
        return self.score > self.threshold

    def describe(self) -> str:
        verdict = "ANOMALY" if self.is_anomaly else "normal"
        top = ", ".join(
            f"{name} z={z:+.1f}" for name, z in self.contributions[:3]
        )
        return (
            f"{verdict}: score {self.score:.2f} vs threshold "
            f"{self.threshold:.2f}; strongest deviations: {top}"
        )


class AnomalyDetector:
    """Healthy-baseline anomaly detector (robust z-scores, see module)."""

    def __init__(self) -> None:
        self._median: np.ndarray | None = None
        self._scale: np.ndarray | None = None
        self.threshold: float | None = None
        self.baseline_scores: tuple[float, ...] = ()

    def fit_features(
        self, features: Sequence[np.ndarray], *, threshold_factor: float = 2.0
    ) -> "AnomalyDetector":
        """Fit on precomputed healthy feature vectors (>= 5)."""
        matrix = np.asarray(features, dtype=float)
        if matrix.ndim != 2 or matrix.shape[1] != len(FEATURE_NAMES):
            raise ValueError(
                f"features must be a 2-D array with {len(FEATURE_NAMES)} columns"
            )
        if len(matrix) < 5:
            raise ValueError(
                f"healthy baseline needs at least 5 recordings, got {len(matrix)}"
            )
        if threshold_factor <= 1.0:
            raise ValueError("threshold_factor must be > 1")
        self._median = np.median(matrix, axis=0)
        mad = np.median(np.abs(matrix - self._median), axis=0)
        # 1.4826 * MAD estimates sigma for normal data.
        self._scale = np.maximum(1.4826 * mad, _SCALE_FLOOR)
        scores = [self._score_row(row)[0] for row in matrix]
        self.baseline_scores = tuple(scores)
        # Threshold: comfortably above every baseline score, with a floor
        # so an unnaturally uniform baseline does not flag normal wobble.
        self.threshold = max(threshold_factor * max(scores), 3.0)
        return self

    def fit(
        self,
        signals: Sequence[np.ndarray],
        fs: float,
        geometry: BearingGeometry = SKF_6205,
        shaft_rpm: float = 1800.0,
        *,
        threshold_factor: float = 2.0,
    ) -> "AnomalyDetector":
        """Fit on healthy recordings from the same machine/condition."""
        return self.fit_features(
            [extract_features(s, fs, geometry, shaft_rpm) for s in signals],
            threshold_factor=threshold_factor,
        )

    def _score_row(self, row: np.ndarray) -> tuple[float, np.ndarray]:
        z = (row - self._median) / self._scale
        clipped = np.clip(z, -_Z_CLIP, _Z_CLIP)
        return float(np.sqrt(np.mean(clipped**2))), z

    def score_features(self, features: np.ndarray) -> AnomalyResult:
        if self._median is None or self.threshold is None:
            raise ValueError("detector is not fitted yet; call fit() first")
        row = np.asarray(features, dtype=float)
        if row.shape != (len(FEATURE_NAMES),):
            raise ValueError(
                f"features must have {len(FEATURE_NAMES)} values"
            )
        score, z = self._score_row(row)
        ranked = sorted(
            zip(FEATURE_NAMES, (float(v) for v in z)),
            key=lambda item: abs(item[1]),
            reverse=True,
        )
        return AnomalyResult(
            score=score, threshold=self.threshold, contributions=tuple(ranked)
        )

    def score(
        self,
        signal: np.ndarray,
        fs: float,
        geometry: BearingGeometry = SKF_6205,
        shaft_rpm: float = 1800.0,
    ) -> AnomalyResult:
        """Score one new recording against the healthy baseline."""
        return self.score_features(
            extract_features(signal, fs, geometry, shaft_rpm)
        )
