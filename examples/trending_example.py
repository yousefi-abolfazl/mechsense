"""Severity trending demo: a synthetic degradation series, and CWRU.

Synthetic part (no downloads): six outer-race recordings whose defect
impulse amplitude grows from 0.02 to 1.0 (same seed, 2 s each), plus a
healthy series with varying noise seeds. The envelope BPFO severity
rises monotonically through the degradation series
(SNR 2.2x -> 3.6x -> 10.3x -> 30.0x -> 75.9x -> 209.8x, level
normal -> alarm), while the healthy series stays flat and stable.

Real-data part (``--cwru``, downloads on demand via the sibling
``cwru_example.py``): the CWRU drive-end outer-race fault-size series
at 6:00, 0 HP — healthy ``97.mat``, then 0.007" ``130.mat``,
0.014" ``197.mat`` and 0.021" ``234.mat`` (file IDs from the CWRU
12k drive-end table). Envelope BPFO SNR, measured with this code:

    healthy 1.8x | 0.007" 699.6x | 0.014" 5.0x | 0.021" 92.9x

That is honestly *not* monotonic in fault diameter, and this example
does not pretend otherwise. These are four different bearings with
seeded faults, not one bearing degrading over time; the 0.014"
record is genuinely quiet (drive-end RMS 0.10, vs 0.67 for 0.007" and
0.58 for 0.021"), and its BPFO fundamental sits below the detection
threshold even though its harmonics show. Fault diameter is not a
severity time series — trending is for repeated measurements of the
same bearing, which is what the synthetic series models. What the
CWRU series does show is the level scale on real data: healthy reads
``normal``, the two strong faults read ``alarm``, and the weak
0.014" record reads ``normal`` at the fundamental — a reminder that
a single quiet snapshot is not proof of a healthy bearing.

Usage::

    python examples/trending_example.py [--plot trend.png]
    pip install scipy   # only for --cwru, to read the .mat files
    python examples/trending_example.py --cwru [--plot trend.png]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# The CWRU record loader lives in the sibling example; make it
# importable whether this file is run as a script or imported.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cwru_example import CwruRecord, load_record  # noqa: E402

from mechsense import SKF_6205, TrendReport, generate_signal, trend_signals  # noqa: E402

FS = 10_000.0
RPM = 1800.0
SYNTHETIC_AMPLITUDES = (0.02, 0.05, 0.1, 0.2, 0.4, 1.0)

CWRU_SEVERITY_RECORDS = (
    CwruRecord(97, "Healthy (Normal_0, 0 HP)", fs=48_000.0),
    CwruRecord(130, "OR 0.007in @6:00 (OR007@6_0, 0 HP)", fs=12_000.0),
    CwruRecord(197, "OR 0.014in @6:00 (OR014@6_0, 0 HP)", fs=12_000.0),
    CwruRecord(234, "OR 0.021in @6:00 (OR021@6_0, 0 HP)", fs=12_000.0),
)
CWRU_LABELS = ("healthy", '0.007"', '0.014"', '0.021"')


def synthetic_trend() -> TrendReport:
    """Growing outer-race fault: impulse amplitude 0.02 -> 1.0."""
    signals = [
        generate_signal(
            "bpfo", fs=FS, duration=2.0, shaft_rpm=RPM,
            fault_amplitude=amplitude,
        )[1]
        for amplitude in SYNTHETIC_AMPLITUDES
    ]
    return trend_signals(
        signals,
        fs=FS,
        geometry=SKF_6205,
        shaft_rpm=RPM,
        labels=[f"{a:g}x" for a in SYNTHETIC_AMPLITUDES],
    )


def healthy_trend() -> TrendReport:
    """Six healthy recordings, different noise seeds: should stay flat."""
    signals = [
        generate_signal("healthy", fs=FS, shaft_rpm=RPM, seed=seed)[1]
        for seed in range(6)
    ]
    return trend_signals(signals, fs=FS, geometry=SKF_6205, shaft_rpm=RPM)


def cwru_trend(cache_dir: Path) -> TrendReport:
    """Envelope severity across the CWRU outer-race fault sizes.

    A fault-size series across different bearings, not a degradation
    time series — see the module docstring for the honest numbers.
    """
    signals, rpms = [], []
    for record in CWRU_SEVERITY_RECORDS:
        signal, _fs, rpm = load_record(record, cache_dir)
        signals.append(signal)
        rpms.append(rpm)
        print(f"{record.label} — {record.filename}, {rpm:.0f} rpm")
    return trend_signals(
        signals,
        fs=12_000.0,  # load_record decimates the 48 kHz baseline to 12 kHz
        geometry=SKF_6205,
        shaft_rpm=rpms,
        labels=CWRU_LABELS,
    )


def plot(panels: list[tuple[TrendReport, str, str]], path: Path) -> None:
    """One log-SNR panel per (report, title, xlabel), BPFO highlighted."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(
        1, len(panels), figsize=(6.2 * len(panels), 4.8), squeeze=False
    )
    for ax, (report, title, xlabel) in zip(axes[0], panels):
        for trend in report.trends:
            highlighted = trend.name == "BPFO"
            ax.semilogy(
                report.times,
                np.maximum(trend.snr_values, 1e-3),
                marker="o",
                lw=2.2 if highlighted else 1.0,
                alpha=1.0 if highlighted else 0.55,
                label=f"{trend.name} ({trend.direction}, {trend.level})",
            )
            if highlighted:
                for x, snr in zip(report.times, trend.snr_values):
                    ax.annotate(
                        f"{snr:.1f}x", (x, snr),
                        textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=8,
                    )
        threshold = report.trends[0].snr_threshold
        for multiple, label in ((1, "watch"), (3, "warning"), (10, "alarm")):
            ax.axhline(multiple * threshold, color="#888888", ls="--", lw=0.9)
            ax.text(report.times[0], multiple * threshold * 1.15, label,
                    fontsize=8, color="#555555")
        if report.labels:
            ax.set_xticks(list(report.times))
            ax.set_xticklabels(report.labels)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("envelope peak SNR (x noise floor)")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("MechSense severity trending", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=160)
    print(f"\nsaved plot to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cwru", action="store_true",
                        help="also trend the CWRU outer-race fault-size series")
    parser.add_argument(
        "--cache-dir", type=Path,
        default=Path.home() / ".cache" / "mechsense" / "cwru",
        help="where to cache the downloaded .mat files (default: %(default)s)",
    )
    parser.add_argument("--plot", type=Path, default=None,
                        help="also save a severity-trend plot to this path")
    args = parser.parse_args()

    panels = []
    print("=== Synthetic degradation (BPFO impulse amplitude grows) ===")
    report = synthetic_trend()
    print(report.summary())
    panels.append(
        (report, "Synthetic degradation: same bearing, fault grows",
         "defect impulse amplitude (relative)")
    )

    print("\n=== Synthetic healthy series (varying noise) ===")
    print(healthy_trend().summary())

    if args.cwru:
        print("\n=== CWRU outer-race fault sizes @6:00, 0 HP ===")
        print("(different bearings per size — not a time series; "
              "see module docstring)")
        report = cwru_trend(args.cache_dir)
        print(report.summary())
        panels.append(
            (report, "CWRU fault sizes: severity is not monotonic in diameter",
             "seeded outer-race fault diameter")
        )

    if args.plot is not None:
        plot(panels, args.plot)


if __name__ == "__main__":
    main()
