"""Loading accelerometer CSV files.

Accepted layouts (with or without a header row):

- one column: acceleration samples (sampling frequency given separately)
- two columns: time, acceleration
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_csv(path: str | Path) -> tuple[np.ndarray | None, np.ndarray]:
    """Load a CSV recording.

    Returns ``(time, signal)`` where ``time`` is ``None`` for
    single-column files.
    """
    path = Path(path)
    with path.open() as handle:
        first_line = handle.readline().strip()
    # A header row contains at least one non-numeric field.
    has_header = False
    for field in first_line.split(","):
        try:
            float(field)
        except ValueError:
            has_header = True
            break
    data = np.genfromtxt(
        path, delimiter=",", skip_header=1 if has_header else 0
    )

    data = np.asarray(data, dtype=float)
    if data.ndim == 1:
        signal = data[~np.isnan(data)]
        if len(signal) < 4:
            raise ValueError(f"{path} does not contain enough numeric samples")
        return None, signal

    data = data[~np.isnan(data).any(axis=1)]
    if len(data) < 4:
        raise ValueError(f"{path} does not contain enough numeric samples")
    if data.shape[1] == 1:
        return None, data[:, 0]
    return data[:, 0], data[:, 1]


def sampling_frequency(time: np.ndarray) -> float:
    """Estimate sampling frequency from a uniformly sampled time column."""
    diffs = np.diff(time)
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        raise ValueError("time column is not increasing")
    return float(1.0 / np.median(diffs))
