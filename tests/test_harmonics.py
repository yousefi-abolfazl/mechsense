"""Harmonic/sideband scoring: a real defect has a peak family, a lone
deterministic rig line does not."""

import numpy as np
import pytest

from mechsense import (
    SKF_6205,
    FaultFinding,
    SupportingPeak,
    detect_faults,
    fault_frequencies,
    generate_signal,
)

FS = 10_000.0
RPM = 1800.0


def _finding(report, name):
    return {f.name: f for f in report.findings}[name]


def test_synthetic_bpfo_harmonics_confirmed_envelope():
    _, signal = generate_signal("bpfo", fs=FS, shaft_rpm=RPM)
    report = detect_faults(signal, FS, SKF_6205, RPM, method="envelope")
    finding = _finding(report, "BPFO")

    assert finding.detected
    assert [h.label for h in finding.harmonics] == ["2x", "3x", "4x"]
    for order, harmonic in zip((2, 3, 4), finding.harmonics):
        assert harmonic.kind == "harmonic"
        assert harmonic.expected_hz == pytest.approx(
            order * finding.expected_hz
        )
        assert harmonic.detected
        assert harmonic.snr >= 6.0
    assert finding.confidence == "confirmed"
    assert finding.harmonic_confirmed
    assert "BPFO" in report.confirmed_faults


def test_synthetic_bpfo_harmonics_confirmed_raw_fft():
    _, signal = generate_signal("bpfo", fs=FS, shaft_rpm=RPM)
    report = detect_faults(signal, FS, SKF_6205, RPM)
    finding = _finding(report, "BPFO")
    assert finding.detected
    assert len(finding.supporting_peaks) >= 2
    assert finding.confidence == "confirmed"


def test_healthy_signal_no_confirmed_fault():
    _, signal = generate_signal("healthy", fs=FS, shaft_rpm=RPM)
    for method in ("fft", "envelope"):
        report = detect_faults(signal, FS, SKF_6205, RPM, method=method)
        assert report.detected_faults == ()
        assert report.confirmed_faults == ()
        assert all(f.confidence == "not detected" for f in report.findings)


def test_lone_line_at_bpfo_is_unconfirmed_single_peak():
    # The false-alarm discriminator: a pure sine sitting exactly on BPFO
    # (a deterministic rig line) is a huge fundamental peak, but it has
    # no harmonic family, so it must not be harmonic-confirmed.
    _, signal = generate_signal("healthy", fs=FS, shaft_rpm=RPM)
    t = np.arange(len(signal)) / FS
    bpfo = fault_frequencies(SKF_6205, RPM).bpfo
    signal = signal + 0.3 * np.sin(2 * np.pi * bpfo * t)

    report = detect_faults(signal, FS, SKF_6205, RPM)
    finding = _finding(report, "BPFO")

    assert finding.detected
    assert finding.snr > 50.0  # the lone line itself is unmistakable
    assert finding.supporting_peaks == ()
    assert not any(h.detected for h in finding.harmonics)
    assert finding.confidence == "unconfirmed-single-peak"
    assert not finding.harmonic_confirmed
    assert "BPFO" not in report.confirmed_faults
    assert "unconfirmed-single-peak" in report.summary()


def test_bpfi_sidebands_detected_envelope():
    # Inner-race defects rotate through the load zone, so the envelope
    # spectrum shows BPFI +/- shaft frequency sidebands.
    _, signal = generate_signal("bpfi", fs=FS, shaft_rpm=RPM)
    report = detect_faults(signal, FS, SKF_6205, RPM, method="envelope")
    finding = _finding(report, "BPFI")
    shaft_hz = RPM / 60.0

    assert finding.detected
    assert [s.label for s in finding.sidebands] == ["BPFI-fr", "BPFI+fr"]
    lower, upper = finding.sidebands
    assert lower.expected_hz == pytest.approx(finding.expected_hz - shaft_hz)
    assert upper.expected_hz == pytest.approx(finding.expected_hz + shaft_hz)
    assert all(s.kind == "sideband" and s.detected for s in finding.sidebands)
    assert finding.confidence == "confirmed"


def test_bsf_sidebands_searched_at_cage_rate():
    _, signal = generate_signal("healthy", fs=FS, shaft_rpm=RPM)
    report = detect_faults(signal, FS, SKF_6205, RPM)
    finding = _finding(report, "BSF")
    ftf = fault_frequencies(SKF_6205, RPM).ftf
    assert [s.label for s in finding.sidebands] == ["BSF-FTF", "BSF+FTF"]
    assert finding.sidebands[0].expected_hz == pytest.approx(
        finding.expected_hz - ftf
    )
    assert finding.sidebands[1].expected_hz == pytest.approx(
        finding.expected_hz + ftf
    )


def test_summary_shows_harmonic_evidence():
    _, signal = generate_signal("bpfo", fs=FS, shaft_rpm=RPM)
    summary = detect_faults(
        signal, FS, SKF_6205, RPM, method="envelope"
    ).summary()
    assert "confidence: confirmed" in summary
    assert "harmonic support:" in summary
    assert "2x at" in summary
    assert "harmonic-confirmed: BPFO" in summary


def test_harmonics_outside_spectrum_are_skipped():
    # At fs=800 Hz (Nyquist 400 Hz) the 4xBPFO harmonic (~430 Hz) is out
    # of range and must be skipped, not reported as absent.
    _, signal = generate_signal("healthy", fs=800.0, shaft_rpm=RPM)
    report = detect_faults(signal, 800.0, SKF_6205, RPM)
    finding = _finding(report, "BPFO")
    assert [h.label for h in finding.harmonics] == ["2x", "3x"]


def _supporting(label, detected):
    return SupportingPeak(
        label=label,
        kind="harmonic",
        expected_hz=200.0,
        peak_hz=200.0,
        peak_amplitude=10.0,
        noise_floor=1.0,
        detected=detected,
    )


def test_confidence_rules():
    base = dict(
        name="BPFO",
        expected_hz=100.0,
        peak_hz=100.0,
        peak_amplitude=10.0,
        noise_floor=1.0,
    )
    assert (
        FaultFinding(**base, detected=False).confidence == "not detected"
    )
    assert (
        FaultFinding(**base, detected=True).confidence
        == "unconfirmed-single-peak"
    )
    one = FaultFinding(
        **base, detected=True, harmonics=(_supporting("2x", True),)
    )
    assert one.confidence == "likely"
    assert not one.harmonic_confirmed
    two = FaultFinding(
        **base,
        detected=True,
        harmonics=(_supporting("2x", True), _supporting("3x", True)),
    )
    assert two.confidence == "confirmed"
    assert two.harmonic_confirmed
    # Undetected supporting peaks do not count as support.
    none_found = FaultFinding(
        **base,
        detected=True,
        harmonics=(_supporting("2x", False), _supporting("3x", False)),
    )
    assert none_found.confidence == "unconfirmed-single-peak"


def test_fault_finding_backward_compatible_construction():
    # Pre-v0.4.0 positional construction still works, with no evidence.
    finding = FaultFinding("BPFO", 107.5, 108.0, 1.0, 0.1, True)
    assert finding.harmonics == ()
    assert finding.sidebands == ()
    assert finding.snr == pytest.approx(10.0)
    assert "Peak near BPFO detected" in finding.describe()
