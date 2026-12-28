import numpy as np

from mechsense.cli import main
from mechsense.io import load_csv, sampling_frequency


def test_demo_cli_writes_plot_and_csv(tmp_path, capsys):
    plot = tmp_path / "demo.png"
    csv = tmp_path / "signal.csv"
    exit_code = main(
        ["demo", "--fault", "bpfo", "--plot", str(plot), "--csv", str(csv)]
    )
    assert exit_code == 0
    assert plot.exists() and plot.stat().st_size > 0
    assert csv.exists()
    out = capsys.readouterr().out
    assert "BPFO" in out


def test_analyze_cli_on_generated_csv(tmp_path, capsys):
    csv = tmp_path / "signal.csv"
    assert main(["demo", "--fault", "bpfi", "--csv", str(csv)]) == 0
    capsys.readouterr()
    assert main(["analyze", str(csv)]) == 0
    out = capsys.readouterr().out
    assert "BPFI" in out


def test_load_csv_two_columns_with_header(tmp_path):
    path = tmp_path / "rec.csv"
    path.write_text("time,acceleration\n0.0,0.1\n0.001,0.2\n0.002,0.3\n0.003,0.4\n")
    time, signal = load_csv(path)
    np.testing.assert_allclose(signal, [0.1, 0.2, 0.3, 0.4])
    assert sampling_frequency(time) == 1000.0


def test_load_csv_single_column(tmp_path):
    path = tmp_path / "rec.csv"
    path.write_text("0.1\n0.2\n0.3\n0.4\n0.5\n")
    time, signal = load_csv(path)
    assert time is None
    np.testing.assert_allclose(signal, [0.1, 0.2, 0.3, 0.4, 0.5])
