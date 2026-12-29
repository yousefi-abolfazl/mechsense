"""FFT and envelope spectrum computation and bearing-fault detection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bearing import BearingGeometry, CharacteristicFrequencies, fault_frequencies


def compute_spectrum(
    signal: np.ndarray, fs: float
) -> tuple[np.ndarray, np.ndarray]:
    """One-sided amplitude spectrum of ``signal`` sampled at ``fs`` Hz.

    A Hann window is applied and amplitudes are corrected for its
    coherent gain, so a pure sine of amplitude A peaks near A.
    """
    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 1 or len(signal) < 4:
        raise ValueError("signal must be a 1-D array with at least 4 samples")
    if fs <= 0:
        raise ValueError("fs must be positive")

    window = np.hanning(len(signal))
    spectrum = np.fft.rfft((signal - signal.mean()) * window)
    amplitude = 2.0 * np.abs(spectrum) / window.sum()
    amplitude[0] /= 2.0  # DC bin is not doubled
    freqs = np.fft.rfftfreq(len(signal), d=1.0 / fs)
    return freqs, amplitude


def _analytic_signal(signal: np.ndarray) -> np.ndarray:
    """Analytic signal via the FFT Hilbert transform (no SciPy needed)."""
    n = len(signal)
    spectrum = np.fft.fft(signal)
    multiplier = np.zeros(n)
    multiplier[0] = 1.0
    if n % 2 == 0:
        multiplier[n // 2] = 1.0
        multiplier[1 : n // 2] = 2.0
    else:
        multiplier[1 : (n + 1) // 2] = 2.0
    return np.fft.ifft(spectrum * multiplier)


def compute_envelope_spectrum(
    signal: np.ndarray,
    fs: float,
    *,
    band: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Envelope (demodulation) spectrum of ``signal`` sampled at ``fs`` Hz.

    Early bearing faults hide as weak impacts that excite a structural
    resonance, so the defect frequency barely shows in the raw FFT. The
    envelope spectrum first isolates a resonance band (``band``, in Hz;
    by default everything above 10% of Nyquist, which drops shaft
    harmonics), takes the Hilbert envelope of that band, and returns the
    FFT of the envelope — where the impact repetition rate, i.e. the
    defect frequency, stands out as a clear low-frequency peak.
    """
    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 1 or len(signal) < 4:
        raise ValueError("signal must be a 1-D array with at least 4 samples")
    if fs <= 0:
        raise ValueError("fs must be positive")

    nyquist = fs / 2.0
    low, high = band if band is not None else (0.1 * nyquist, nyquist)
    if not 0.0 <= low < high <= nyquist:
        raise ValueError(
            f"band must satisfy 0 <= low < high <= {nyquist:g} Hz, "
            f"got ({low:g}, {high:g})"
        )

    # Brick-wall band-pass in the frequency domain, then demodulate.
    spectrum = np.fft.rfft(signal - signal.mean())
    freqs = np.fft.rfftfreq(len(signal), d=1.0 / fs)
    spectrum[(freqs < low) | (freqs > high)] = 0.0
    filtered = np.fft.irfft(spectrum, n=len(signal))
    envelope = np.abs(_analytic_signal(filtered))
    return compute_spectrum(envelope, fs)


@dataclass(frozen=True)
class FaultFinding:
    """Detection result for one characteristic frequency."""

    name: str
    expected_hz: float
    peak_hz: float
    peak_amplitude: float
    noise_floor: float
    detected: bool

    @property
    def snr(self) -> float:
        """Peak amplitude relative to the local noise floor."""
        if self.noise_floor <= 0:
            return float("inf")
        return self.peak_amplitude / self.noise_floor

    def describe(self) -> str:
        if self.detected:
            return (
                f"Peak near {self.name} detected: {self.peak_hz:.1f} Hz "
                f"(expected {self.expected_hz:.1f} Hz, "
                f"{self.snr:.1f}x above noise floor)"
            )
        return (
            f"No significant peak near {self.name} "
            f"(expected {self.expected_hz:.1f} Hz, "
            f"strongest nearby {self.peak_hz:.1f} Hz at "
            f"{self.snr:.1f}x noise floor)"
        )


@dataclass(frozen=True)
class AnalysisReport:
    """Full bearing-fault analysis of one signal."""

    frequencies: CharacteristicFrequencies
    findings: tuple[FaultFinding, ...]

    @property
    def detected_faults(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.findings if f.detected)

    def summary(self) -> str:
        lines = [
            "Characteristic frequencies (Hz): "
            + ", ".join(
                f"{name}={hz:.1f}"
                for name, hz in self.frequencies.as_dict().items()
            )
        ]
        lines.extend(f.describe() for f in self.findings)
        if self.detected_faults:
            lines.append(
                "Conclusion: possible bearing fault indicated by "
                + ", ".join(self.detected_faults)
                + "."
            )
        else:
            lines.append("Conclusion: no bearing fault peaks detected.")
        return "\n".join(lines)


def detect_faults(
    signal: np.ndarray,
    fs: float,
    geometry: BearingGeometry,
    shaft_rpm: float,
    *,
    tolerance_rel: float = 0.02,
    tolerance_hz: float = 2.0,
    snr_threshold: float = 6.0,
    method: str = "fft",
    band: tuple[float, float] | None = None,
) -> AnalysisReport:
    """Look for spectral peaks at the bearing defect frequencies.

    For each characteristic frequency, the strongest spectral peak inside
    a tolerance window (``max(tolerance_hz, tolerance_rel * f)``) is
    compared with the median amplitude of a surrounding band. The fault
    is reported when the peak stands at least ``snr_threshold`` times
    above that local noise floor.

    ``method="fft"`` (default) searches the raw amplitude spectrum.
    ``method="envelope"`` searches the envelope spectrum instead, which
    reveals early-stage faults whose impacts only modulate a resonance;
    ``band`` optionally picks that resonance band in Hz.
    """
    if method == "fft":
        freqs, amplitude = compute_spectrum(signal, fs)
    elif method == "envelope":
        freqs, amplitude = compute_envelope_spectrum(signal, fs, band=band)
    else:
        raise ValueError(f"method must be 'fft' or 'envelope', got {method!r}")
    characteristic = fault_frequencies(geometry, shaft_rpm)

    findings = []
    for name, expected in characteristic.as_dict().items():
        tolerance = max(tolerance_hz, tolerance_rel * expected)
        window = (freqs >= expected - tolerance) & (freqs <= expected + tolerance)
        if not window.any():
            findings.append(
                FaultFinding(name, expected, expected, 0.0, 0.0, False)
            )
            continue

        window_freqs = freqs[window]
        window_amp = amplitude[window]
        peak_idx = int(np.argmax(window_amp))
        peak_hz = float(window_freqs[peak_idx])
        peak_amp = float(window_amp[peak_idx])

        # Local noise floor: median amplitude in a wider band around the
        # expected frequency, excluding the tolerance window itself.
        band_half_width = max(10.0 * tolerance, 50.0)
        band = (
            (freqs >= expected - band_half_width)
            & (freqs <= expected + band_half_width)
            & ~window
        )
        noise_floor = float(np.median(amplitude[band])) if band.any() else 0.0

        detected = noise_floor > 0 and peak_amp >= snr_threshold * noise_floor
        findings.append(
            FaultFinding(
                name=name,
                expected_hz=float(expected),
                peak_hz=peak_hz,
                peak_amplitude=peak_amp,
                noise_floor=noise_floor,
                detected=bool(detected),
            )
        )

    return AnalysisReport(
        frequencies=characteristic, findings=tuple(findings)
    )
