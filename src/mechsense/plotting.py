"""Annotated time-signal and spectrum plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe; Streamlit uses its own rendering path
import matplotlib.pyplot as plt
import numpy as np

from .analysis import AnalysisReport, compute_spectrum
from .trending import TrendReport

_FAULT_COLORS = {"BPFO": "#d62728", "BPFI": "#9467bd", "BSF": "#ff7f0e", "FTF": "#2ca02c"}


def plot_analysis(
    time: np.ndarray,
    signal: np.ndarray,
    fs: float,
    report: AnalysisReport,
    *,
    max_freq_hz: float = 1000.0,
    title: str = "MechSense bearing analysis",
) -> plt.Figure:
    """Two-panel figure: time signal on top, annotated FFT spectrum below."""
    freqs, amplitude = compute_spectrum(signal, fs)

    fig, (ax_time, ax_freq) = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    ax_time.plot(time, signal, linewidth=0.6, color="#1f77b4")
    ax_time.set_xlabel("Time (s)")
    ax_time.set_ylabel("Acceleration")
    ax_time.set_title("Time signal", loc="left", fontsize=10)
    ax_time.grid(alpha=0.3)

    visible = freqs <= max_freq_hz
    ax_freq.semilogy(freqs[visible], amplitude[visible], linewidth=0.8, color="#1f77b4")
    ax_freq.set_xlim(0, max_freq_hz)
    ax_freq.set_xlabel("Frequency (Hz)")
    ax_freq.set_ylabel("Amplitude")
    ax_freq.set_title("FFT spectrum with bearing fault frequencies", loc="left", fontsize=10)
    ax_freq.grid(alpha=0.3)

    y_top = float(amplitude[visible].max()) if visible.any() else 1.0
    for finding in report.findings:
        if finding.expected_hz > max_freq_hz:
            continue
        color = _FAULT_COLORS.get(finding.name, "#333333")
        style = "-" if finding.detected else "--"
        ax_freq.axvline(
            finding.expected_hz, color=color, linestyle=style, linewidth=1.2, alpha=0.9
        )
        label = finding.name + (" ✓" if finding.detected else "")
        ax_freq.annotate(
            label,
            xy=(finding.expected_hz, y_top * 0.92),
            xytext=(4, 0),
            textcoords="offset points",
            color=color,
            fontsize=9,
            fontweight="bold" if finding.detected else "normal",
            rotation=90,
            va="top",
        )

    return fig


def save_plot(
    time: np.ndarray,
    signal: np.ndarray,
    fs: float,
    report: AnalysisReport,
    path: str | Path,
    *,
    max_freq_hz: float = 1000.0,
    title: str = "MechSense bearing analysis",
) -> Path:
    """Render :func:`plot_analysis` and save it to ``path`` (PNG by default)."""
    fig = plot_analysis(
        time, signal, fs, report, max_freq_hz=max_freq_hz, title=title
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_trend(
    report: TrendReport,
    *,
    title: str = "MechSense severity trend",
    xlabel: str = "Measurement",
) -> plt.Figure:
    """Severity trend figure: peak SNR per fault across measurements.

    Log scale, because SNR growth is multiplicative. Horizontal lines
    mark the severity-level boundaries (detection threshold, then the
    watch/warning and warning/alarm edges at 3x and 10x it). Point
    labels from the report, when present, become the x tick labels.
    """
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for trend in report.trends:
        color = _FAULT_COLORS.get(trend.name, "#333333")
        ax.semilogy(
            report.times,
            np.maximum(np.asarray(trend.snr_values, dtype=float), 1e-3),
            marker="o",
            linewidth=1.6,
            color=color,
            label=f"{trend.name} ({trend.direction}, {trend.level})",
        )

    if report.trends:
        threshold = report.trends[0].snr_threshold
        for multiple, label in (
            (1.0, "detection / watch"),
            (3.0, "warning"),
            (10.0, "alarm"),
        ):
            ax.axhline(
                multiple * threshold,
                color="#888888",
                linestyle="--",
                linewidth=0.9,
                alpha=0.8,
            )
            ax.text(
                report.times[0],
                multiple * threshold * 1.12,
                label,
                fontsize=8,
                color="#555555",
                va="bottom",
            )

    if report.labels:
        ax.set_xticks(list(report.times))
        ax.set_xticklabels(report.labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Peak SNR (x noise floor)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=9)
    return fig


def save_trend_plot(
    report: TrendReport,
    path: str | Path,
    *,
    title: str = "MechSense severity trend",
    xlabel: str = "Measurement",
) -> Path:
    """Render :func:`plot_trend` and save it to ``path`` (PNG by default)."""
    fig = plot_trend(report, title=title, xlabel=xlabel)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
