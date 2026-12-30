"""Validate MechSense on real bearing data from the CWRU Bearing Data Center.

Downloads three drive-end records on demand from Case Western Reserve
University (nothing is vendored in this repository) and runs the envelope
detector on each:

- ``97.mat``  Normal_0   -- healthy baseline, 0 HP, 1796 rpm
- ``130.mat`` OR007@6_0  -- 0.007" outer-race fault at 6:00, 0 HP, 1796 rpm
- ``105.mat`` IR007_0    -- 0.007" inner-race fault, 0 HP, 1797 rpm

The drive-end bearing on the CWRU rig is an SKF 6205-2RS JEM (ball
diameter 0.3126 in = 7.94 mm, pitch diameter 1.537 in = 39.04 mm), which
is exactly MechSense's ``SKF_6205`` default geometry:
https://engineering.case.edu/bearingdatacenter/bearing-information

Two dataset quirks this example handles explicitly:

1. The fault records are sampled at 12 kHz, but the normal baseline
   record is 48 kHz (the official pages do not state its rate; its
   spectral lines only line up with the rig's known lines at 48 kHz).
   It is decimated to 12 kHz here so all three records are compared
   like for like.
2. Some CWRU files contain leftover variables from neighbouring
   records, so the drive-end channel is selected by its exact name
   (``X130_DE_time`` etc.), never by "first key ending in _DE_time".

Expected result (envelope method, full records): the healthy record
shows no defect peak (BPFO 1.8x, BPFI 2.5x the noise floor), the
outer-race record peaks at BPFO (107.6 Hz, ~700x) and the inner-race
record at BPFI (161.7 Hz, ~257x). The raw-FFT method is printed too,
as a caution: on this rig it reports false positives even on the
healthy record, because deterministic rig lines sit near 107.6 and
161.7 Hz. Envelope demodulation is what separates defect impacts
from those lines.

Usage (SciPy is only needed to read the .mat files)::

    pip install scipy
    python examples/cwru_example.py [--cache-dir DIR] [--plot cwru.png]

Data source: CWRU Bearing Data Center,
https://engineering.case.edu/bearingdatacenter/download-data-file
Please cite CWRU if you use the data; check their site for terms.
"""

from __future__ import annotations

import argparse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mechsense import SKF_6205, compute_envelope_spectrum, detect_faults, fault_frequencies

BASE_URL = "https://engineering.case.edu/sites/default/files"


@dataclass(frozen=True)
class CwruRecord:
    """One CWRU record: file id, label, and its true sampling rate."""

    file_id: int
    label: str
    fs: float

    @property
    def filename(self) -> str:
        return f"{self.file_id}.mat"

    @property
    def url(self) -> str:
        return f"{BASE_URL}/{self.filename}"

    @property
    def de_variable(self) -> str:
        return f"X{self.file_id:03d}_DE_time"

    @property
    def rpm_variable(self) -> str:
        return f"X{self.file_id:03d}RPM"


RECORDS = (
    CwruRecord(97, "Healthy (Normal_0, 0 HP)", fs=48_000.0),
    CwruRecord(130, "Outer-race fault 0.007in @6:00 (OR007@6_0, 0 HP)", fs=12_000.0),
    CwruRecord(105, "Inner-race fault 0.007in (IR007_0, 0 HP)", fs=12_000.0),
)

TARGET_FS = 12_000.0


def download_record(record: CwruRecord, cache_dir: Path, opener=None) -> Path:
    """Return the local path of ``record``, downloading it if needed."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / record.filename
    if path.exists() and path.stat().st_size > 0:
        return path
    request = urllib.request.Request(
        record.url, headers={"User-Agent": "mechsense-cwru-example"}
    )
    open_url = opener or urllib.request.urlopen
    with open_url(request, timeout=120) as response:
        path.write_bytes(response.read())
    return path


def select_drive_end(mat: dict, record: CwruRecord) -> tuple[np.ndarray, float]:
    """Extract (drive-end signal, rpm) by exact variable name.

    Raises KeyError if the expected variables are absent, rather than
    silently falling back to a leftover variable from another record.
    """
    missing = [v for v in (record.de_variable, record.rpm_variable) if v not in mat]
    if missing:
        raise KeyError(
            f"{record.filename}: expected variables {missing} not found; "
            f"file contains {sorted(k for k in mat if not k.startswith('__'))}"
        )
    signal = np.asarray(mat[record.de_variable], dtype=float).ravel()
    rpm = float(np.asarray(mat[record.rpm_variable], dtype=float).ravel()[0])
    return signal, rpm


def decimate(signal: np.ndarray, fs: float, target_fs: float = TARGET_FS) -> tuple[np.ndarray, float]:
    """Anti-aliased decimation by an integer factor (FFT brick-wall)."""
    if fs == target_fs:
        return signal, fs
    factor = int(round(fs / target_fs))
    if factor < 1 or abs(fs / factor - target_fs) > 1e-9:
        raise ValueError(f"cannot decimate {fs:g} Hz to {target_fs:g} Hz by an integer factor")
    spectrum = np.fft.rfft(signal - signal.mean())
    keep = len(spectrum) // factor + 1
    decimated = np.fft.irfft(spectrum[:keep], n=len(signal) // factor) / factor
    return decimated, target_fs


def load_record(record: CwruRecord, cache_dir: Path) -> tuple[np.ndarray, float, float]:
    """Download (if needed) and return (signal at TARGET_FS, fs, rpm)."""
    try:
        from scipy.io import loadmat
    except ImportError as exc:  # pragma: no cover - exercised by users
        raise SystemExit(
            "SciPy is required to read CWRU .mat files: pip install scipy"
        ) from exc
    path = download_record(record, cache_dir)
    signal, rpm = select_drive_end(loadmat(path), record)
    signal, fs = decimate(signal, record.fs)
    return signal, fs, rpm


def analyze(cache_dir: Path) -> list[tuple[CwruRecord, np.ndarray, float, float]]:
    results = []
    for record in RECORDS:
        signal, fs, rpm = load_record(record, cache_dir)
        results.append((record, signal, fs, rpm))
        print(f"\n=== {record.label} — {record.filename}, {rpm:.0f} rpm, "
              f"{len(signal)} samples @ {fs:g} Hz ===")
        for method in ("envelope", "fft"):
            report = detect_faults(
                signal, fs=fs, geometry=SKF_6205, shaft_rpm=rpm, method=method
            )
            print(f"[{method}]")
            print(report.summary())
    return results


def plot(results, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(results), 1, figsize=(11, 8.5), sharex=True)
    for ax, (record, signal, fs, rpm) in zip(axes, results):
        freqs, amplitude = compute_envelope_spectrum(signal, fs)
        mask = (freqs >= 5) & (freqs <= 500)
        ax.semilogy(freqs[mask], np.maximum(amplitude[mask], 1e-6), lw=0.7)
        ax.set_xlim(5, 500)
        ax.set_ylim(1e-5, 2)
        ax.grid(True, which="both", alpha=0.25)
        ax.set_ylabel("envelope amplitude")
        ax.set_title(f"{record.label} — {record.filename}, {rpm:.0f} rpm",
                     fontsize=10, loc="left")
        characteristic = fault_frequencies(SKF_6205, rpm)
        for name, hz in (("BPFO", characteristic.bpfo), ("BPFI", characteristic.bpfi)):
            ax.axvline(hz, ls="--", lw=1.0, alpha=0.8)
            ax.text(hz + 3, 0.7, f"{name}\n{hz:.1f} Hz", fontsize=8, va="top")
    axes[-1].set_xlabel("frequency (Hz) — envelope spectrum, drive-end accelerometer")
    fig.suptitle("MechSense envelope spectrum on real CWRU bearing data "
                 "(SKF 6205-2RS JEM, drive end)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=160)
    print(f"\nsaved plot to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--cache-dir", type=Path, default=Path.home() / ".cache" / "mechsense" / "cwru",
        help="where to cache the downloaded .mat files (default: %(default)s)",
    )
    parser.add_argument("--plot", type=Path, default=None,
                        help="also save a healthy-vs-fault envelope plot to this path")
    args = parser.parse_args()
    results = analyze(args.cache_dir)
    if args.plot is not None:
        plot(results, args.plot)


if __name__ == "__main__":
    main()
