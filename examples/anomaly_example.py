"""Anomaly-detection demo: learn "healthy", flag what stops looking healthy.

Trains :class:`mechsense.AnomalyDetector` on twelve synthetic healthy
recordings (different noise seeds, no fault labels anywhere), then scores
a held-out healthy recording and outer-/inner-race faults of growing
amplitude.  The healthy score stays under the threshold while fault
scores climb far above it, and the top contributing feature names the
defect frequency responsible -- the flag explains itself.

Usage::

    python examples/anomaly_example.py [--plot anomaly.png]
"""

from __future__ import annotations

import argparse

from mechsense import AnomalyDetector, generate_signal

FS = 10_000.0
RPM = 1800.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", help="save a score chart to this PNG path")
    args = parser.parse_args()

    baseline = [
        generate_signal("healthy", fs=FS, shaft_rpm=RPM, seed=seed)[1]
        for seed in range(12)
    ]
    detector = AnomalyDetector().fit(baseline, fs=FS, shaft_rpm=RPM)
    print(
        f"Baseline: 12 healthy recordings, scores "
        f"{min(detector.baseline_scores):.2f}-{max(detector.baseline_scores):.2f}, "
        f"threshold {detector.threshold:.2f}"
    )

    cases: list[tuple[str, object]] = [
        ("healthy (held out)", generate_signal(
            "healthy", fs=FS, shaft_rpm=RPM, seed=99)[1]),
    ]
    for amplitude in (0.05, 0.1, 0.2, 0.5, 1.0):
        cases.append((
            f"outer-race fault x{amplitude:g}",
            generate_signal("bpfo", fs=FS, shaft_rpm=RPM,
                            fault_amplitude=amplitude)[1],
        ))
    cases.append((
        "inner-race fault x1",
        generate_signal("bpfi", fs=FS, shaft_rpm=RPM)[1],
    ))

    labels, scores = [], []
    for label, signal in cases:
        result = detector.score(signal, fs=FS, shaft_rpm=RPM)
        labels.append(label)
        scores.append(result.score)
        print(f"{label:24s} {result.describe()}")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 4.5))
        colors = ["tab:green" if s <= detector.threshold else "tab:red"
                  for s in scores]
        ax.bar(labels, scores, color=colors)
        ax.axhline(detector.threshold, color="black", linestyle="--",
                   label=f"threshold {detector.threshold:.2f}")
        ax.set_yscale("log")
        ax.set_ylabel("anomaly score (log scale)")
        ax.set_title("MechSense anomaly score vs healthy baseline")
        ax.legend()
        fig.autofmt_xdate(rotation=30)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"Saved plot to {args.plot}")


if __name__ == "__main__":
    main()
