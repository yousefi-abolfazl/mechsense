"""Severity trending: how a bearing fault grows across measurements.

One recording answers "is there a defect peak?"; condition monitoring
also asks "is it getting worse, and how fast?". This module takes a
time-ordered series of measurements of the *same* bearing (repeated
recordings days or weeks apart, say) and, for each characteristic
frequency, tracks the defect peak's severity over time.

The severity metric is the peak SNR already reported by
:func:`~mechsense.analysis.detect_faults` — peak amplitude divided by
the local noise floor — preferably from the envelope spectrum, which
is the method that separates defect impacts from deterministic rig
lines on real data. SNR is dimensionless and multiplicative, so the
trend slope is fitted to ``log10(SNR)`` against time: a slope of
+0.3 per week means the peak roughly doubles every week, whatever
units the caller uses for time (days, weeks, measurement index...).
The raw peak amplitudes are kept alongside, because SNR can also move
when the noise floor moves; a severity claim is strongest when both
grow together.

Each fault gets a plain severity ``level`` from its latest SNR,
relative to the same detection threshold ``detect_faults`` uses
(6x the noise floor by default):

- ``"normal"``: below the detection threshold;
- ``"watch"``: detected, up to 3x the threshold;
- ``"warning"``: 3x to 10x the threshold;
- ``"alarm"``: at least 10x the threshold.

These bands are a transparent heuristic for triage, not an absolute
vibration-severity standard (such as ISO 10816 velocity limits): SNR
depends on the sensor, mounting and noise floor, so levels are only
comparable within one installation measured the same way. That is
also why growth versus the series' own baseline is reported next to
the level — "40x its baseline and rising" travels better than any
absolute band.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .analysis import AnalysisReport, detect_faults
from .bearing import BearingGeometry

#: Severity levels from least to most severe (see module docstring).
SEVERITY_LEVELS = ("normal", "watch", "warning", "alarm")


def severity_level(snr: float, *, snr_threshold: float = 6.0) -> str:
    """Plain severity level for one peak SNR (see module docstring).

    Bands are multiples of the detection threshold: below it is
    ``"normal"``, then ``"watch"`` (< 3x), ``"warning"`` (< 10x) and
    ``"alarm"`` (>= 10x).
    """
    if snr_threshold <= 0:
        raise ValueError("snr_threshold must be positive")
    if snr < snr_threshold:
        return "normal"
    if snr < 3.0 * snr_threshold:
        return "watch"
    if snr < 10.0 * snr_threshold:
        return "warning"
    return "alarm"


@dataclass(frozen=True)
class FaultTrend:
    """Severity history of one characteristic frequency.

    ``times`` are in whatever unit the caller supplied (days since
    installation, measurement index, ...); ``slope_log10_per_time`` is
    the least-squares slope of ``log10(SNR)`` against those times, so
    ``10 ** slope`` is the fitted SNR multiplier per time unit.
    ``direction`` calls the series ``"rising"``/``"falling"`` only
    when the *fitted* change across the whole series exceeds the
    direction threshold (2x by default), so noise-level wobble on a
    healthy bearing reads as ``"stable"``. ``baseline_snr`` is the
    median SNR of the first ``baseline_points`` measurements and
    ``growth_factor`` the latest SNR divided by it.
    """

    name: str
    times: tuple[float, ...]
    snr_values: tuple[float, ...]
    peak_amplitudes: tuple[float, ...]
    baseline_snr: float
    baseline_peak_amplitude: float
    slope_log10_per_time: float
    direction: str  # "rising", "falling" or "stable"
    level: str  # one of SEVERITY_LEVELS, from the latest SNR
    snr_threshold: float = 6.0

    @property
    def latest_snr(self) -> float:
        return self.snr_values[-1]

    @property
    def latest_peak_amplitude(self) -> float:
        return self.peak_amplitudes[-1]

    @property
    def growth_factor(self) -> float:
        """Latest SNR relative to the baseline SNR."""
        return _ratio(self.latest_snr, self.baseline_snr)

    @property
    def amplitude_growth_factor(self) -> float:
        """Latest peak amplitude relative to the baseline amplitude."""
        return _ratio(
            self.latest_peak_amplitude, self.baseline_peak_amplitude
        )

    @property
    def alarm(self) -> bool:
        """True when the latest level needs attention (warning/alarm)."""
        return self.level in ("warning", "alarm")

    @property
    def levels(self) -> tuple[str, ...]:
        """Severity level at every measurement, oldest first."""
        return tuple(
            severity_level(snr, snr_threshold=self.snr_threshold)
            for snr in self.snr_values
        )

    @property
    def is_monotonic_increasing(self) -> bool:
        """True when severity never fell between measurements.

        A fitted slope can read "rising" across a series that dips in
        the middle (the CWRU fault-size series does exactly that), so
        monotonicity is reported separately rather than implied.
        """
        return all(
            b >= a for a, b in zip(self.snr_values, self.snr_values[1:])
        )

    @property
    def is_monotonic_decreasing(self) -> bool:
        """True when severity never rose between measurements."""
        return all(
            b <= a for a, b in zip(self.snr_values, self.snr_values[1:])
        )

    def describe(self) -> str:
        direction = self.direction
        if direction == "rising" and not self.is_monotonic_increasing:
            direction += " (non-monotonic)"
        elif direction == "falling" and not self.is_monotonic_decreasing:
            direction += " (non-monotonic)"
        return (
            f"{self.name}: SNR {self.snr_values[0]:.1f}x -> "
            f"{self.latest_snr:.1f}x over {len(self.times)} measurements "
            f"(growth {self.growth_factor:.1f}x vs baseline, "
            f"slope {self.slope_log10_per_time:+.3f} log10/time unit, "
            f"{direction}); latest level: {self.level}"
        )


@dataclass(frozen=True)
class TrendReport:
    """Severity trends for every characteristic frequency."""

    times: tuple[float, ...]
    trends: tuple[FaultTrend, ...]
    labels: tuple[str, ...] = ()

    def trend(self, name: str) -> FaultTrend:
        """The trend for one fault name, e.g. ``report.trend("BPFO")``."""
        for trend in self.trends:
            if trend.name == name:
                return trend
        raise KeyError(
            f"no trend for {name!r}; available: "
            + ", ".join(t.name for t in self.trends)
        )

    @property
    def rising_faults(self) -> tuple[str, ...]:
        return tuple(t.name for t in self.trends if t.direction == "rising")

    @property
    def alarming_faults(self) -> tuple[str, ...]:
        """Faults whose latest level is warning or alarm."""
        return tuple(t.name for t in self.trends if t.alarm)

    def summary(self) -> str:
        lines = [t.describe() for t in self.trends]
        if self.alarming_faults:
            conclusion = (
                "Conclusion: severity alarm for "
                + ", ".join(self.alarming_faults)
            )
            rising = [n for n in self.rising_faults if n in self.alarming_faults]
            if rising:
                conclusion += " (rising: " + ", ".join(rising) + ")"
            lines.append(conclusion + ".")
        elif self.rising_faults:
            lines.append(
                "Conclusion: no severity alarm, but rising trend for "
                + ", ".join(self.rising_faults)
                + " — keep watching."
            )
        else:
            lines.append(
                "Conclusion: no severity alarm; all fault trends stable "
                "or falling."
            )
        return "\n".join(lines)


def _ratio(latest: float, baseline: float) -> float:
    if baseline > 0:
        return latest / baseline
    return float("inf") if latest > 0 else 1.0


def _validate_series(
    count: int,
    times: Sequence[float] | None,
    labels: Sequence[str] | None,
    baseline_points: int,
    snr_threshold: float,
    direction_threshold: float,
) -> tuple[tuple[float, ...], tuple[str, ...]]:
    if count < 2:
        raise ValueError(
            f"severity trending needs at least 2 measurements, got {count}"
        )
    if times is None:
        time_values = tuple(float(i) for i in range(count))
    else:
        time_values = tuple(float(t) for t in times)
        if len(time_values) != count:
            raise ValueError(
                f"times has {len(time_values)} entries for "
                f"{count} measurements"
            )
        if not all(math.isfinite(t) for t in time_values):
            raise ValueError("times must be finite")
        if any(b <= a for a, b in zip(time_values, time_values[1:])):
            raise ValueError("times must be strictly increasing")
    if labels is None:
        label_values: tuple[str, ...] = ()
    else:
        label_values = tuple(str(label) for label in labels)
        if len(label_values) != count:
            raise ValueError(
                f"labels has {len(label_values)} entries for "
                f"{count} measurements"
            )
    if not 1 <= baseline_points < count:
        raise ValueError(
            f"baseline_points must be between 1 and {count - 1} "
            f"for {count} measurements, got {baseline_points}"
        )
    if snr_threshold <= 0:
        raise ValueError("snr_threshold must be positive")
    if direction_threshold <= 1.0:
        raise ValueError("direction_threshold must be greater than 1")
    return time_values, label_values


def _log10_slope(times: tuple[float, ...], snr_values: tuple[float, ...]) -> float:
    """Least-squares slope of log10(SNR) against time."""
    t = np.asarray(times, dtype=float)
    # SNR is 0 only for a zero peak and inf only for a zero noise
    # floor; clip so one degenerate point cannot poison the fit.
    log_snr = np.log10(np.clip(np.asarray(snr_values, dtype=float), 1e-12, 1e12))
    t_centered = t - t.mean()
    denominator = float(np.dot(t_centered, t_centered))
    if denominator == 0.0:  # unreachable: times strictly increase
        return 0.0
    return float(np.dot(t_centered, log_snr - log_snr.mean()) / denominator)


def trend_severity(
    reports: Sequence[AnalysisReport],
    times: Sequence[float] | None = None,
    labels: Sequence[str] | None = None,
    *,
    baseline_points: int = 1,
    snr_threshold: float = 6.0,
    direction_threshold: float = 2.0,
) -> TrendReport:
    """Track per-fault severity across a series of analysis reports.

    ``reports`` are :class:`~mechsense.analysis.AnalysisReport` objects
    in time order, all for the same bearing measured the same way
    (same method — envelope SNR and raw-FFT SNR are not comparable).
    ``times`` optionally gives each measurement's time in any unit
    (default: 0, 1, 2, ...); ``labels`` optionally names each point
    for plots and reports. ``baseline_points`` is how many of the
    first measurements form the baseline (their median SNR); use more
    than 1 when the series starts with a known-healthy baseline
    period. ``direction_threshold`` is the fitted SNR change across
    the series required to call a trend rising or falling.
    """
    reports = list(reports)
    time_values, label_values = _validate_series(
        len(reports), times, labels, baseline_points,
        snr_threshold, direction_threshold,
    )

    names = [f.name for f in reports[0].findings]
    findings_by_name: dict[str, list] = {name: [] for name in names}
    for index, report in enumerate(reports):
        by_name = {f.name: f for f in report.findings}
        if set(by_name) != set(names):
            raise ValueError(
                f"report {index} has findings {sorted(by_name)}, "
                f"expected {sorted(names)}; trend one bearing measured "
                "the same way"
            )
        for name in names:
            findings_by_name[name].append(by_name[name])

    span = time_values[-1] - time_values[0]
    deadband = math.log10(direction_threshold)
    trends = []
    for name in names:
        findings = findings_by_name[name]
        snr_values = tuple(float(f.snr) for f in findings)
        amplitudes = tuple(float(f.peak_amplitude) for f in findings)
        slope = _log10_slope(time_values, snr_values)
        fitted_change = slope * span
        if fitted_change > deadband:
            direction = "rising"
        elif fitted_change < -deadband:
            direction = "falling"
        else:
            direction = "stable"
        trends.append(
            FaultTrend(
                name=name,
                times=time_values,
                snr_values=snr_values,
                peak_amplitudes=amplitudes,
                baseline_snr=float(np.median(snr_values[:baseline_points])),
                baseline_peak_amplitude=float(
                    np.median(amplitudes[:baseline_points])
                ),
                slope_log10_per_time=slope,
                direction=direction,
                level=severity_level(
                    snr_values[-1], snr_threshold=snr_threshold
                ),
                snr_threshold=float(snr_threshold),
            )
        )
    return TrendReport(
        times=time_values, trends=tuple(trends), labels=label_values
    )


def _broadcast(value: float | Sequence[float], count: int, name: str) -> list[float]:
    if isinstance(value, (int, float, np.integer, np.floating)):
        return [float(value)] * count
    values = [float(v) for v in value]
    if len(values) != count:
        raise ValueError(
            f"{name} has {len(values)} entries for {count} signals; "
            f"pass a single value or one per signal"
        )
    return values


def trend_signals(
    signals: Sequence[np.ndarray],
    fs: float | Sequence[float],
    geometry: BearingGeometry,
    shaft_rpm: float | Sequence[float],
    times: Sequence[float] | None = None,
    labels: Sequence[str] | None = None,
    *,
    method: str = "envelope",
    band: tuple[float, float] | None = None,
    baseline_points: int = 1,
    snr_threshold: float = 6.0,
    direction_threshold: float = 2.0,
    tolerance_rel: float = 0.02,
    tolerance_hz: float = 2.0,
) -> TrendReport:
    """Trend severity directly from a time-ordered series of signals.

    Convenience wrapper: runs :func:`~mechsense.analysis.detect_faults`
    on each signal, then :func:`trend_severity`. ``fs`` and
    ``shaft_rpm`` may be single values or one per signal (real rigs
    drift a few rpm between recordings). ``method`` defaults to
    ``"envelope"`` — unlike ``detect_faults`` — because the envelope
    spectrum is what separates defect impacts from deterministic rig
    lines, which matters most when comparing severity over time.
    """
    signals = list(signals)
    fs_values = _broadcast(fs, len(signals), "fs")
    rpm_values = _broadcast(shaft_rpm, len(signals), "shaft_rpm")
    reports = [
        detect_faults(
            signal,
            fs=fs_value,
            geometry=geometry,
            shaft_rpm=rpm_value,
            tolerance_rel=tolerance_rel,
            tolerance_hz=tolerance_hz,
            snr_threshold=snr_threshold,
            method=method,
            band=band,
        )
        for signal, fs_value, rpm_value in zip(signals, fs_values, rpm_values)
    ]
    return trend_severity(
        reports,
        times=times,
        labels=labels,
        baseline_points=baseline_points,
        snr_threshold=snr_threshold,
        direction_threshold=direction_threshold,
    )
