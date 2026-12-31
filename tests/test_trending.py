"""Severity trending: synthetic degradation rises, healthy stays flat,
and the level/direction rules behave at their boundaries."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from mechsense import (
    SKF_6205,
    AnalysisReport,
    CharacteristicFrequencies,
    FaultFinding,
    generate_signal,
    severity_level,
    trend_severity,
    trend_signals,
)
from mechsense.plotting import plot_trend, save_trend_plot

FS = 10_000.0
RPM = 1800.0
AMPLITUDES = (0.02, 0.05, 0.1, 0.2, 0.4, 1.0)


def _degradation_signals():
    return [
        generate_signal(
            "bpfo", fs=FS, duration=2.0, shaft_rpm=RPM,
            fault_amplitude=amplitude,
        )[1]
        for amplitude in AMPLITUDES
    ]


def test_synthetic_degradation_severity_rises_monotonically():
    report = trend_signals(_degradation_signals(), FS, SKF_6205, RPM)
    trend = report.trend("BPFO")

    assert trend.is_monotonic_increasing
    assert all(
        b > a for a, b in zip(trend.snr_values, trend.snr_values[1:])
    )
    # Peak amplitude grows with SNR, so this is not a noise-floor artefact.
    assert all(
        b > a
        for a, b in zip(trend.peak_amplitudes, trend.peak_amplitudes[1:])
    )
    assert trend.direction == "rising"
    assert trend.slope_log10_per_time > 0
    assert trend.growth_factor > 50.0
    assert trend.amplitude_growth_factor > 50.0
    assert trend.levels == (
        "normal", "normal", "watch", "warning", "alarm", "alarm",
    )
    assert trend.level == "alarm"
    assert trend.alarm
    assert report.rising_faults == ("BPFO",)
    assert report.alarming_faults == ("BPFO",)
    assert "severity alarm for BPFO (rising: BPFO)" in report.summary()
    # The other characteristic frequencies stay quiet throughout.
    for name in ("BPFI", "BSF", "FTF"):
        other = report.trend(name)
        assert other.direction == "stable"
        assert other.level == "normal"
        assert not other.alarm


def test_healthy_series_stays_flat_no_alarm():
    signals = [
        generate_signal("healthy", fs=FS, shaft_rpm=RPM, seed=seed)[1]
        for seed in range(6)
    ]
    report = trend_signals(signals, FS, SKF_6205, RPM)
    assert report.rising_faults == ()
    assert report.alarming_faults == ()
    assert all(t.direction == "stable" for t in report.trends)
    assert all(t.level == "normal" for t in report.trends)
    assert all(t.latest_snr < 6.0 for t in report.trends)
    assert "no severity alarm" in report.summary()


def test_fault_amplitude_zero_matches_healthy_and_negative_rejected():
    _, healthy = generate_signal("healthy", fs=FS, shaft_rpm=RPM)
    _, zero = generate_signal(
        "bpfo", fs=FS, shaft_rpm=RPM, fault_amplitude=0.0
    )
    np.testing.assert_allclose(zero, healthy)
    with pytest.raises(ValueError, match="fault_amplitude"):
        generate_signal("bpfo", fault_amplitude=-0.1)


@pytest.mark.parametrize(
    "snr,level",
    [
        (0.0, "normal"),
        (5.9, "normal"),
        (6.0, "watch"),
        (17.9, "watch"),
        (18.0, "warning"),
        (59.9, "warning"),
        (60.0, "alarm"),
        (700.0, "alarm"),
    ],
)
def test_severity_level_bands(snr, level):
    assert severity_level(snr) == level
    # Bands scale with the detection threshold: halving the threshold
    # is the same as doubling the SNR.
    assert severity_level(snr, snr_threshold=3.0) == severity_level(2.0 * snr)


def test_severity_level_rejects_bad_threshold():
    with pytest.raises(ValueError):
        severity_level(10.0, snr_threshold=0.0)


def _report(bpfo_snr, bpfi_snr=1.0):
    """Hand-built report with exact SNRs (noise floor 1.0)."""
    frequencies = CharacteristicFrequencies(
        bpfo=107.5, bpfi=162.5, bsf=70.7, ftf=11.9, shaft_hz=30.0
    )
    findings = tuple(
        FaultFinding(
            name=name,
            expected_hz=hz,
            peak_hz=hz,
            peak_amplitude=snr,
            noise_floor=1.0,
            detected=snr >= 6.0,
        )
        for name, hz, snr in (
            ("BPFO", 107.5, bpfo_snr),
            ("BPFI", 162.5, bpfi_snr),
            ("BSF", 70.7, 1.0),
            ("FTF", 11.9, 1.0),
        )
    )
    return AnalysisReport(frequencies=frequencies, findings=findings)


def test_trend_severity_baseline_median_and_growth():
    # First three are a healthy baseline period; median SNR is 2.0.
    reports = [_report(snr) for snr in (1.0, 2.0, 3.0, 20.0, 80.0)]
    report = trend_severity(reports, baseline_points=3)
    trend = report.trend("BPFO")
    assert trend.baseline_snr == pytest.approx(2.0)
    assert trend.growth_factor == pytest.approx(40.0)
    assert trend.direction == "rising"
    assert trend.is_monotonic_increasing
    assert trend.level == "alarm"


def test_trend_severity_falling_and_non_monotonic_rising():
    falling = trend_severity(
        [_report(snr) for snr in (100.0, 50.0, 10.0, 5.0)]
    ).trend("BPFO")
    assert falling.direction == "falling"
    assert falling.is_monotonic_decreasing
    assert falling.level == "normal"
    assert not falling.alarm

    # Endpoints rise 100x but the middle dips: slope says rising,
    # monotonicity says no, and describe() must not hide the dip.
    dipped = trend_severity(
        [_report(snr) for snr in (1.0, 500.0, 5.0, 100.0)]
    ).trend("BPFO")
    assert dipped.direction == "rising"
    assert not dipped.is_monotonic_increasing
    assert "rising (non-monotonic)" in dipped.describe()


def test_trend_severity_slope_uses_time_units():
    reports = [_report(snr) for snr in (1.0, 10.0, 100.0)]
    per_week = trend_severity(reports, times=[0.0, 1.0, 2.0]).trend("BPFO")
    per_day = trend_severity(reports, times=[0.0, 7.0, 14.0]).trend("BPFO")
    # log10(SNR) grows by 1 per week, i.e. 1/7 per day.
    assert per_week.slope_log10_per_time == pytest.approx(1.0)
    assert per_day.slope_log10_per_time == pytest.approx(1.0 / 7.0)
    assert per_week.direction == per_day.direction == "rising"


def test_trend_severity_small_wobble_is_stable():
    report = trend_severity([_report(snr) for snr in (2.0, 2.5, 1.8, 2.2)])
    trend = report.trend("BPFO")
    assert trend.direction == "stable"
    assert report.rising_faults == ()
    assert report.alarming_faults == ()


def test_trend_severity_validation():
    reports = [_report(1.0), _report(10.0)]
    with pytest.raises(ValueError, match="at least 2"):
        trend_severity(reports[:1])
    with pytest.raises(ValueError, match="times has 3 entries"):
        trend_severity(reports, times=[0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        trend_severity(reports, times=[1.0, 1.0])
    with pytest.raises(ValueError, match="labels has 1 entries"):
        trend_severity(reports, labels=["only"])
    with pytest.raises(ValueError, match="baseline_points"):
        trend_severity(reports, baseline_points=2)
    with pytest.raises(ValueError, match="direction_threshold"):
        trend_severity(reports, direction_threshold=1.0)
    with pytest.raises(ValueError, match="snr_threshold"):
        trend_severity(reports, snr_threshold=0.0)
    with pytest.raises(KeyError, match="no trend for"):
        trend_severity(reports).trend("NOPE")


def test_trend_severity_rejects_mismatched_findings():
    good = _report(1.0)
    frequencies = good.frequencies
    partial = AnalysisReport(
        frequencies=frequencies, findings=good.findings[:2]
    )
    with pytest.raises(ValueError, match="expected"):
        trend_severity([good, partial])


def test_trend_signals_per_signal_rpm_and_broadcast_errors():
    signals = _degradation_signals()[:3]
    report = trend_signals(
        signals, FS, SKF_6205, [1796.0, 1797.0, 1796.0],
        labels=["a", "b", "c"],
    )
    assert report.labels == ("a", "b", "c")
    assert report.trend("BPFO").direction == "rising"
    with pytest.raises(ValueError, match="shaft_rpm has 2 entries"):
        trend_signals(signals, FS, SKF_6205, [1800.0, 1800.0])
    with pytest.raises(ValueError, match="fs has 1 entries"):
        trend_signals(signals, [FS], SKF_6205, RPM)


def test_trend_plot_and_save(tmp_path):
    report = trend_signals(
        _degradation_signals(), FS, SKF_6205, RPM,
        labels=[f"{a:g}x" for a in AMPLITUDES],
    )
    fig = plot_trend(report, xlabel="defect impulse amplitude")
    assert len(fig.axes) == 1
    path = save_trend_plot(report, tmp_path / "trend.png")
    assert path.exists() and path.stat().st_size > 0


def test_trending_example_offline_parts():
    # The example's synthetic series and its verified CWRU record IDs,
    # without any network access.
    example = (
        Path(__file__).resolve().parents[1]
        / "examples" / "trending_example.py"
    )
    spec = importlib.util.spec_from_file_location(
        "trending_example", example
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    assert [r.file_id for r in module.CWRU_SEVERITY_RECORDS] == [
        97, 130, 197, 234,
    ]
    trend = module.synthetic_trend().trend("BPFO")
    assert trend.is_monotonic_increasing
    assert trend.direction == "rising"
    assert trend.level == "alarm"
    healthy = module.healthy_trend()
    assert healthy.alarming_faults == ()
    assert healthy.rising_faults == ()
