"""Command-line interface: ``mechsense demo`` and ``mechsense analyze``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .analysis import detect_faults
from .bearing import SKF_6205, BearingGeometry
from .io import load_csv, sampling_frequency
from .plotting import save_plot
from .synthetic import FAULT_TYPES, generate_signal


def _add_bearing_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--rpm", type=float, default=1800.0, help="shaft speed (rpm)")
    parser.add_argument(
        "--balls", type=int, default=SKF_6205.n_balls, help="number of rolling elements"
    )
    parser.add_argument(
        "--ball-diameter",
        type=float,
        default=SKF_6205.ball_diameter,
        help="ball diameter (mm)",
    )
    parser.add_argument(
        "--pitch-diameter",
        type=float,
        default=SKF_6205.pitch_diameter,
        help="pitch diameter (mm)",
    )
    parser.add_argument(
        "--contact-angle",
        type=float,
        default=SKF_6205.contact_angle_deg,
        help="contact angle (degrees)",
    )


def _geometry_from_args(args: argparse.Namespace) -> BearingGeometry:
    return BearingGeometry(
        n_balls=args.balls,
        ball_diameter=args.ball_diameter,
        pitch_diameter=args.pitch_diameter,
        contact_angle_deg=args.contact_angle,
    )


def _run_demo(args: argparse.Namespace) -> int:
    geometry = _geometry_from_args(args)
    time, signal = generate_signal(
        args.fault, fs=args.fs, duration=args.duration,
        shaft_rpm=args.rpm, geometry=geometry,
    )
    report = detect_faults(signal, args.fs, geometry, args.rpm)
    print(report.summary())
    if args.csv:
        np.savetxt(
            args.csv,
            np.column_stack([time, signal]),
            delimiter=",",
            header="time,acceleration",
            comments="",
        )
        print(f"Synthetic signal written to {args.csv}")
    if args.plot:
        save_plot(
            time, signal, args.fs, report, args.plot,
            title=f"MechSense demo — synthetic {args.fault} signal",
        )
        print(f"Plot written to {args.plot}")
    return 0


def _run_analyze(args: argparse.Namespace) -> int:
    geometry = _geometry_from_args(args)
    time, signal = load_csv(args.csv_file)
    if args.fs is not None:
        fs = args.fs
    elif time is not None:
        fs = sampling_frequency(time)
    else:
        print(
            "error: single-column CSV needs --fs (sampling frequency in Hz)",
            file=sys.stderr,
        )
        return 2
    if time is None:
        time = np.arange(len(signal)) / fs

    report = detect_faults(signal, fs, geometry, args.rpm)
    print(report.summary())
    if args.plot:
        save_plot(time, signal, fs, report, args.plot)
        print(f"Plot written to {args.plot}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mechsense",
        description="Vibration analysis and bearing fault detection.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="analyze a synthetic healthy/faulty signal")
    demo.add_argument("--fault", choices=FAULT_TYPES, default="bpfo")
    demo.add_argument("--fs", type=float, default=10_000.0)
    demo.add_argument("--duration", type=float, default=1.0)
    demo.add_argument("--plot", type=Path, help="save annotated plot to this path")
    demo.add_argument("--csv", type=Path, help="also write the synthetic signal as CSV")
    _add_bearing_args(demo)
    demo.set_defaults(func=_run_demo)

    analyze = sub.add_parser("analyze", help="analyze an accelerometer CSV file")
    analyze.add_argument("csv_file", type=Path)
    analyze.add_argument("--fs", type=float, help="sampling frequency in Hz")
    analyze.add_argument("--plot", type=Path, help="save annotated plot to this path")
    _add_bearing_args(analyze)
    analyze.set_defaults(func=_run_analyze)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
