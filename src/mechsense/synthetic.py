"""Synthetic accelerometer signals for demos and tests.

A healthy signal is shaft harmonics plus noise. A faulty signal adds a
train of decaying resonance impulses repeating at the chosen defect
frequency (BPFO or BPFI), which is how a localized bearing defect shows
up in a real accelerometer recording.
"""

from __future__ import annotations

import numpy as np

from .bearing import SKF_6205, BearingGeometry, fault_frequencies

FAULT_TYPES = ("healthy", "bpfo", "bpfi")


def generate_signal(
    fault: str = "bpfo",
    *,
    fs: float = 10_000.0,
    duration: float = 1.0,
    shaft_rpm: float = 1800.0,
    geometry: BearingGeometry = SKF_6205,
    noise_std: float = 0.05,
    seed: int = 42,
    fault_amplitude: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic vibration signal.

    Args:
        fault: ``"healthy"``, ``"bpfo"`` (outer-race defect) or
            ``"bpfi"`` (inner-race defect).
        fs: Sampling frequency in Hz.
        duration: Signal length in seconds.
        shaft_rpm: Shaft speed in revolutions per minute.
        geometry: Bearing geometry used to place the defect frequency.
        noise_std: Standard deviation of additive Gaussian noise.
        seed: Random seed for reproducibility.
        fault_amplitude: Scale of the defect impulse train (1.0 is the
            usual demo fault). Values below 1 model an earlier-stage
            defect whose impacts are weaker; sweeping it with a fixed
            seed gives a synthetic degradation series for severity
            trending. Ignored for ``"healthy"``.

    Returns:
        ``(time, acceleration)`` arrays.
    """
    fault = fault.lower()
    if fault not in FAULT_TYPES:
        raise ValueError(f"fault must be one of {FAULT_TYPES}, got {fault!r}")
    if fs <= 0 or duration <= 0:
        raise ValueError("fs and duration must be positive")
    if fault_amplitude < 0:
        raise ValueError("fault_amplitude must not be negative")

    rng = np.random.default_rng(seed)
    n_samples = int(round(fs * duration))
    t = np.arange(n_samples) / fs
    shaft_hz = shaft_rpm / 60.0

    # Shaft harmonics (1x, 2x, 3x) present in any real machine.
    signal = (
        0.30 * np.sin(2 * np.pi * shaft_hz * t)
        + 0.15 * np.sin(2 * np.pi * 2 * shaft_hz * t + 0.4)
        + 0.07 * np.sin(2 * np.pi * 3 * shaft_hz * t + 1.1)
    )

    if fault != "healthy":
        freqs = fault_frequencies(geometry, shaft_rpm)
        defect_hz = freqs.bpfo if fault == "bpfo" else freqs.bpfi
        signal = signal + fault_amplitude * _impulse_train(
            t, fs, defect_hz, shaft_hz, fault
        )

    signal = signal + rng.normal(0.0, noise_std, size=n_samples)
    return t, signal


def _impulse_train(
    t: np.ndarray,
    fs: float,
    defect_hz: float,
    shaft_hz: float,
    fault: str,
    resonance_hz: float = 2500.0,
    decay: float = 900.0,
) -> np.ndarray:
    """Decaying resonance bursts repeating at the defect frequency."""
    signal = np.zeros_like(t)
    period = 1.0 / defect_hz
    burst_len = min(len(t), int(0.02 * fs))  # 20 ms of ringing per impact
    burst_t = np.arange(burst_len) / fs
    burst = np.exp(-decay * burst_t) * np.sin(2 * np.pi * resonance_hz * burst_t)

    impact_times = np.arange(0.0, t[-1], period)
    for impact in impact_times:
        start = int(round(impact * fs))
        if start >= len(t):
            break
        # Inner-race defects rotate through the load zone, so their
        # amplitude is modulated once per shaft revolution.
        amplitude = 1.0
        if fault == "bpfi":
            amplitude = 0.6 + 0.4 * np.sin(2 * np.pi * shaft_hz * impact)
        end = min(len(t), start + burst_len)
        signal[start:end] += amplitude * burst[: end - start]
    return signal
