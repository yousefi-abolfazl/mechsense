"""Offline tests for examples/cwru_example.py (no network, no SciPy)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from mechsense import SKF_6205, compute_spectrum, detect_faults

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cwru_example.py"
spec = importlib.util.spec_from_file_location("cwru_example", EXAMPLE)
cwru = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = cwru  # dataclasses resolve annotations via sys.modules
spec.loader.exec_module(cwru)


def test_records_point_at_official_cwru_files():
    by_id = {r.file_id: r for r in cwru.RECORDS}
    assert set(by_id) == {97, 105, 130}
    for record in cwru.RECORDS:
        assert record.url == (
            f"https://engineering.case.edu/sites/default/files/{record.file_id}.mat"
        )
    # The normal baseline record is 48 kHz; the fault records are 12 kHz.
    assert by_id[97].fs == 48_000.0
    assert by_id[105].fs == by_id[130].fs == 12_000.0


def test_select_drive_end_uses_exact_variable_name():
    record = cwru.CwruRecord(130, "outer", fs=12_000.0)
    mat = {
        # Leftover variables from a neighbouring record must be ignored.
        "X129_DE_time": np.zeros((10, 1)),
        "X130_DE_time": np.arange(10.0).reshape(-1, 1),
        "X130_FE_time": np.full((10, 1), -1.0),
        "X130RPM": np.array([[1796.0]]),
        "__header__": b"MATLAB 5.0",
    }
    signal, rpm = cwru.select_drive_end(mat, record)
    assert np.array_equal(signal, np.arange(10.0))
    assert rpm == 1796.0


def test_select_drive_end_rejects_missing_variables():
    record = cwru.CwruRecord(97, "healthy", fs=48_000.0)
    with pytest.raises(KeyError, match="X097_DE_time"):
        cwru.select_drive_end({"X098_DE_time": np.zeros((4, 1))}, record)


def test_decimate_48k_to_12k_preserves_low_frequency_tone():
    fs = 48_000.0
    t = np.arange(int(fs)) / fs
    signal = np.sin(2 * np.pi * 100 * t) + np.sin(2 * np.pi * 10_000 * t)
    decimated, out_fs = cwru.decimate(signal, fs)
    assert out_fs == 12_000.0
    assert len(decimated) == 12_000
    freqs, amplitude = compute_spectrum(decimated, out_fs)
    peak = freqs[np.argmax(amplitude)]
    assert peak == pytest.approx(100.0, abs=1.0)
    # The 10 kHz tone is above the new Nyquist and must not alias back.
    assert amplitude.max() == pytest.approx(1.0, abs=0.05)


def test_decimate_rejects_non_integer_factor():
    with pytest.raises(ValueError, match="integer factor"):
        cwru.decimate(np.zeros(1000), fs=10_000.0, target_fs=12_000.0)


def test_download_record_caches(tmp_path):
    record = cwru.CwruRecord(130, "outer", fs=12_000.0)
    calls = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b"fake-mat-bytes"

    def fake_opener(request, timeout=None):
        calls.append(request.full_url)
        return FakeResponse()

    path = cwru.download_record(record, tmp_path, opener=fake_opener)
    assert path.read_bytes() == b"fake-mat-bytes"
    assert calls == [record.url]
    # Second call is served from cache: no further download.
    assert cwru.download_record(record, tmp_path, opener=fake_opener) == path
    assert len(calls) == 1


def test_envelope_pipeline_on_mat_like_fixture():
    # A synthetic stand-in for a CWRU outer-race record at 12 kHz:
    # BPFO-rate impacts exciting a 3 kHz resonance, plus shaft harmonics.
    fs, rpm = 12_000.0, 1796.0
    bpfo = 107.3
    t = np.arange(int(2 * fs)) / fs
    rng = np.random.default_rng(7)
    signal = 0.05 * np.sin(2 * np.pi * (rpm / 60) * t) + 0.02 * rng.standard_normal(len(t))
    for start in np.arange(0, 2.0, 1.0 / bpfo):
        i0 = int(start * fs)
        burst = np.exp(-np.arange(240) / 40.0) * np.sin(
            2 * np.pi * 3000 * np.arange(240) / fs
        )
        signal[i0 : i0 + 240] += burst[: len(signal) - i0]
    mat = {"X130_DE_time": signal.reshape(-1, 1), "X130RPM": np.array([[rpm]])}
    loaded, loaded_rpm = cwru.select_drive_end(
        mat, cwru.CwruRecord(130, "outer", fs=fs)
    )
    report = detect_faults(
        loaded, fs=fs, geometry=SKF_6205, shaft_rpm=loaded_rpm, method="envelope"
    )
    finding = {f.name: f for f in report.findings}["BPFO"]
    assert finding.detected
    assert finding.peak_hz == pytest.approx(bpfo, abs=2.0)
