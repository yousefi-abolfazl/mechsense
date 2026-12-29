import numpy as np
import pytest

from mechsense import (
    SKF_6205,
    compute_envelope_spectrum,
    detect_faults,
    generate_signal,
)

FS = 10_000.0
RPM = 1800.0


def test_envelope_spectrum_recovers_modulation_frequency():
    # A 2.5 kHz resonance whose amplitude pulses at 120 Hz: the raw FFT
    # peaks at the carrier, the envelope spectrum at the pulse rate.
    t = np.arange(int(FS)) / FS
    signal = (1.0 + 0.8 * np.sin(2 * np.pi * 120 * t)) * np.sin(
        2 * np.pi * 2500 * t
    )
    freqs, amplitude = compute_envelope_spectrum(signal, FS)
    low = freqs < 500
    peak = freqs[low][np.argmax(amplitude[low])]
    assert peak == pytest.approx(120.0, abs=2.0)


def test_envelope_detects_bpfo_fault():
    _, signal = generate_signal("bpfo", fs=FS, shaft_rpm=RPM)
    report = detect_faults(signal, FS, SKF_6205, RPM, method="envelope")
    finding = {f.name: f for f in report.findings}["BPFO"]
    assert finding.detected
    assert finding.peak_hz == pytest.approx(finding.expected_hz, abs=3.0)


def test_envelope_healthy_signal_no_fault_detected():
    _, signal = generate_signal("healthy", fs=FS, shaft_rpm=RPM)
    report = detect_faults(signal, FS, SKF_6205, RPM, method="envelope")
    assert report.detected_faults == ()


def test_envelope_custom_band():
    _, signal = generate_signal("bpfo", fs=FS, shaft_rpm=RPM)
    report = detect_faults(
        signal, FS, SKF_6205, RPM, method="envelope", band=(1500.0, 4000.0)
    )
    assert "BPFO" in report.detected_faults


def test_envelope_rejects_invalid_band():
    _, signal = generate_signal("healthy", fs=FS, shaft_rpm=RPM)
    with pytest.raises(ValueError):
        compute_envelope_spectrum(signal, FS, band=(4000.0, 1500.0))
    with pytest.raises(ValueError):
        compute_envelope_spectrum(signal, FS, band=(0.0, FS))


def test_detect_faults_rejects_unknown_method():
    _, signal = generate_signal("healthy", fs=FS, shaft_rpm=RPM)
    with pytest.raises(ValueError):
        detect_faults(signal, FS, SKF_6205, RPM, method="wavelet")
