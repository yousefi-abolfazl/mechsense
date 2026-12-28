import numpy as np
import pytest

from mechsense import SKF_6205, compute_spectrum, detect_faults, generate_signal

FS = 10_000.0
RPM = 1800.0


def test_spectrum_of_pure_sine():
    t = np.arange(int(FS)) / FS
    signal = 2.0 * np.sin(2 * np.pi * 100 * t)
    freqs, amplitude = compute_spectrum(signal, FS)
    peak = freqs[np.argmax(amplitude)]
    assert peak == pytest.approx(100.0, abs=1.0)
    assert amplitude.max() == pytest.approx(2.0, rel=0.05)


def test_synthetic_signal_shape_and_reproducibility():
    t1, x1 = generate_signal("bpfo", fs=FS, duration=0.5)
    t2, x2 = generate_signal("bpfo", fs=FS, duration=0.5)
    assert len(t1) == len(x1) == int(FS * 0.5)
    np.testing.assert_allclose(x1, x2)


def test_synthetic_rejects_unknown_fault():
    with pytest.raises(ValueError):
        generate_signal("cage")


def test_bpfo_fault_detected():
    _, signal = generate_signal("bpfo", fs=FS, shaft_rpm=RPM)
    report = detect_faults(signal, FS, SKF_6205, RPM)
    finding = {f.name: f for f in report.findings}["BPFO"]
    assert finding.detected
    assert finding.peak_hz == pytest.approx(finding.expected_hz, abs=3.0)
    assert "BPFO" in report.detected_faults


def test_bpfi_fault_detected():
    _, signal = generate_signal("bpfi", fs=FS, shaft_rpm=RPM)
    report = detect_faults(signal, FS, SKF_6205, RPM)
    assert "BPFI" in report.detected_faults


def test_healthy_signal_no_fault_detected():
    _, signal = generate_signal("healthy", fs=FS, shaft_rpm=RPM)
    report = detect_faults(signal, FS, SKF_6205, RPM)
    assert report.detected_faults == ()
    assert "no bearing fault" in report.summary().lower()


def test_summary_mentions_all_frequencies():
    _, signal = generate_signal("bpfo", fs=FS, shaft_rpm=RPM)
    summary = detect_faults(signal, FS, SKF_6205, RPM).summary()
    for name in ("BPFO", "BPFI", "BSF", "FTF"):
        assert name in summary
