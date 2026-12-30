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
class SupportingPeak:
    """A harmonic or sideband peak searched as supporting evidence.

    A real localized defect repeats once per defect period, so it
    produces not just the fundamental defect frequency but a harmonic
    series (2f, 3f, 4f, ...); inner-race defects are additionally
    amplitude-modulated once per shaft revolution, giving sidebands at
    BPFI ± shaft frequency (rolling-element defects similarly show
    BSF ± FTF cage-rate sidebands). A lone deterministic rig line that
    happens to sit near a defect frequency has no such family, which is
    what makes these peaks useful evidence.
    """

    label: str  # e.g. "2x", "BPFI-fr", "BSF+FTF"
    kind: str  # "harmonic" or "sideband"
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
        return (
            f"{self.label} at {self.peak_hz:.1f} Hz "
            f"({self.snr:.1f}x noise floor)"
        )


@dataclass(frozen=True)
class FaultFinding:
    """Detection result for one characteristic frequency.

    ``harmonics`` and ``sidebands`` hold the supporting peaks searched
    around this frequency (empty for findings constructed by hand, as
    before v0.4.0). ``confidence`` grades a detected fundamental by how
    much of that family showed up with it:

    - ``"confirmed"``: at least two supporting peaks detected;
    - ``"likely"``: exactly one supporting peak detected;
    - ``"unconfirmed-single-peak"``: fundamental only — consistent
      with a lone deterministic rig line, so treat with suspicion;
    - ``"not detected"``: the fundamental itself was not detected.
    """

    name: str
    expected_hz: float
    peak_hz: float
    peak_amplitude: float
    noise_floor: float
    detected: bool
    harmonics: tuple[SupportingPeak, ...] = ()
    sidebands: tuple[SupportingPeak, ...] = ()

    @property
    def snr(self) -> float:
        """Peak amplitude relative to the local noise floor."""
        if self.noise_floor <= 0:
            return float("inf")
        return self.peak_amplitude / self.noise_floor

    @property
    def supporting_peaks(self) -> tuple[SupportingPeak, ...]:
        """Detected harmonic/sideband peaks backing this finding."""
        return tuple(
            peak
            for peak in (*self.harmonics, *self.sidebands)
            if peak.detected
        )

    @property
    def confidence(self) -> str:
        """Confidence grade from harmonic/sideband support (see class)."""
        if not self.detected:
            return "not detected"
        support = len(self.supporting_peaks)
        if support >= 2:
            return "confirmed"
        if support == 1:
            return "likely"
        return "unconfirmed-single-peak"

    @property
    def harmonic_confirmed(self) -> bool:
        """True when the peak family confirms a real defect pattern."""
        return self.confidence == "confirmed"

    def describe(self) -> str:
        if not self.detected:
            return (
                f"No significant peak near {self.name} "
                f"(expected {self.expected_hz:.1f} Hz, "
                f"strongest nearby {self.peak_hz:.1f} Hz at "
                f"{self.snr:.1f}x noise floor)"
            )
        text = (
            f"Peak near {self.name} detected: {self.peak_hz:.1f} Hz "
            f"(expected {self.expected_hz:.1f} Hz, "
            f"{self.snr:.1f}x above noise floor)"
        )
        evidence = []
        for kind, peaks in (
            ("harmonic", self.harmonics),
            ("sideband", self.sidebands),
        ):
            found = [peak.describe() for peak in peaks if peak.detected]
            if found:
                evidence.append(f"{kind} support: " + ", ".join(found))
        if evidence:
            text += f"; confidence: {self.confidence} — " + "; ".join(evidence)
        else:
            text += (
                "; confidence: unconfirmed-single-peak "
                "(no harmonic or sideband support)"
            )
        return text


@dataclass(frozen=True)
class AnalysisReport:
    """Full bearing-fault analysis of one signal."""

    frequencies: CharacteristicFrequencies
    findings: tuple[FaultFinding, ...]

    @property
    def detected_faults(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.findings if f.detected)

    @property
    def confirmed_faults(self) -> tuple[str, ...]:
        """Detected faults backed by at least two supporting peaks."""
        return tuple(f.name for f in self.findings if f.harmonic_confirmed)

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
            conclusion = (
                "Conclusion: possible bearing fault indicated by "
                + ", ".join(self.detected_faults)
            )
            if self.confirmed_faults:
                conclusion += (
                    " (harmonic-confirmed: "
                    + ", ".join(self.confirmed_faults)
                    + ")"
                )
            elif all(
                f.confidence == "unconfirmed-single-peak"
                for f in self.findings
                if f.detected
            ):
                conclusion += (
                    ", but unconfirmed — single peak(s) with no harmonic "
                    "support, which can also be a deterministic rig line"
                )
            lines.append(conclusion + ".")
        else:
            lines.append("Conclusion: no bearing fault peaks detected.")
        return "\n".join(lines)



def _peak_near(
    freqs: np.ndarray,
    amplitude: np.ndarray,
    expected: float,
    *,
    tolerance_rel: float,
    tolerance_hz: float,
    snr_threshold: float,
) -> tuple[float, float, float, bool]:
    """Strongest peak near ``expected`` vs its local noise floor.

    Returns ``(peak_hz, peak_amplitude, noise_floor, detected)``. The
    peak is searched inside ``max(tolerance_hz, tolerance_rel * f)`` and
    compared with the median amplitude of a wider surrounding band
    (excluding the search window); it counts as detected at
    ``snr_threshold`` times that floor. Used identically for defect
    fundamentals, their harmonics and their sidebands, so every SNR in
    a report means the same thing.
    """
    tolerance = max(tolerance_hz, tolerance_rel * expected)
    window = (freqs >= expected - tolerance) & (freqs <= expected + tolerance)
    if not window.any():
        return float(expected), 0.0, 0.0, False

    window_freqs = freqs[window]
    window_amp = amplitude[window]
    peak_idx = int(np.argmax(window_amp))
    peak_hz = float(window_freqs[peak_idx])
    peak_amp = float(window_amp[peak_idx])

    # Local noise floor: median amplitude in a wider band around the
    # expected frequency, excluding the tolerance window itself.
    band_half_width = max(10.0 * tolerance, 50.0)
    noise_band = (
        (freqs >= expected - band_half_width)
        & (freqs <= expected + band_half_width)
        & ~window
    )
    noise_floor = float(np.median(amplitude[noise_band])) if noise_band.any() else 0.0

    detected = noise_floor > 0 and peak_amp >= snr_threshold * noise_floor
    return peak_hz, peak_amp, noise_floor, bool(detected)


def _supporting_peaks(
    freqs: np.ndarray,
    amplitude: np.ndarray,
    name: str,
    expected: float,
    characteristic: CharacteristicFrequencies,
    *,
    tolerance_rel: float,
    tolerance_hz: float,
    snr_threshold: float,
) -> tuple[tuple[SupportingPeak, ...], tuple[SupportingPeak, ...]]:
    """Search the harmonic series and modulation sidebands of one defect.

    Harmonics 2f/3f/4f are searched for every characteristic frequency.
    Sidebands are searched where the physics predicts amplitude
    modulation: BPFI \u00b1 shaft frequency (the inner-race defect rotates
    through the load zone once per revolution) and BSF \u00b1 FTF (the
    rolling element is carried around by the cage). Peaks outside the
    spectrum range are skipped rather than reported as absent.
    """
    specs: list[tuple[str, str, float]] = [
        (f"{order}x", "harmonic", order * expected) for order in (2, 3, 4)
    ]
    if name == "BPFI":
        shaft_hz = characteristic.shaft_hz
        specs += [
            ("BPFI-fr", "sideband", expected - shaft_hz),
            ("BPFI+fr", "sideband", expected + shaft_hz),
        ]
    elif name == "BSF":
        ftf = characteristic.ftf
        specs += [
            ("BSF-FTF", "sideband", expected - ftf),
            ("BSF+FTF", "sideband", expected + ftf),
        ]

    harmonics: list[SupportingPeak] = []
    sidebands: list[SupportingPeak] = []
    for label, kind, target in specs:
        if target <= 0 or target > freqs[-1]:
            continue
        peak_hz, peak_amp, noise_floor, detected = _peak_near(
            freqs,
            amplitude,
            target,
            tolerance_rel=tolerance_rel,
            tolerance_hz=tolerance_hz,
            snr_threshold=snr_threshold,
        )
        peak = SupportingPeak(
            label=label,
            kind=kind,
            expected_hz=float(target),
            peak_hz=peak_hz,
            peak_amplitude=peak_amp,
            noise_floor=noise_floor,
            detected=detected,
        )
        (harmonics if kind == "harmonic" else sidebands).append(peak)
    return tuple(harmonics), tuple(sidebands)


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

    Each finding also carries harmonic/sideband evidence: peaks at
    2f/3f/4f, plus BPFI \u00b1 shaft frequency and BSF \u00b1 FTF sidebands,
    searched with the same tolerance and noise-floor logic. A real
    defect produces that whole family; a lone deterministic rig line
    near a defect frequency does not. ``finding.confidence`` grades the
    result accordingly: ``"confirmed"`` (\u22652 supporting peaks),
    ``"likely"`` (1), ``"unconfirmed-single-peak"`` (0) or
    ``"not detected"``.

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
        peak_hz, peak_amp, noise_floor, detected = _peak_near(
            freqs,
            amplitude,
            expected,
            tolerance_rel=tolerance_rel,
            tolerance_hz=tolerance_hz,
            snr_threshold=snr_threshold,
        )
        harmonics, sidebands = _supporting_peaks(
            freqs,
            amplitude,
            name,
            expected,
            characteristic,
            tolerance_rel=tolerance_rel,
            tolerance_hz=tolerance_hz,
            snr_threshold=snr_threshold,
        )
        findings.append(
            FaultFinding(
                name=name,
                expected_hz=float(expected),
                peak_hz=peak_hz,
                peak_amplitude=peak_amp,
                noise_floor=noise_floor,
                detected=detected,
                harmonics=harmonics,
                sidebands=sidebands,
            )
        )

    return AnalysisReport(
        frequencies=characteristic, findings=tuple(findings)
    )
