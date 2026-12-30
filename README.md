# MechSense 🔧

[![tests](https://github.com/yousefi-abolfazl/mechsense/actions/workflows/tests.yml/badge.svg)](https://github.com/yousefi-abolfazl/mechsense/actions/workflows/tests.yml)

**Vibration analysis and bearing fault detection in Python** — give it an
accelerometer recording, get back an annotated FFT spectrum and a plain
report of which bearing defect frequencies (BPFO / BPFI / BSF / FTF) show
up in your machine.

![MechSense demo: synthetic outer-race fault, BPFO peak detected](docs/example.svg)

![Raw FFT vs envelope spectrum: BPFO peak 8.8x above noise in raw FFT, 105.5x in envelope spectrum](docs/envelope-vs-fft.png)

## Why

Rolling-element bearings announce their failures in the vibration
spectrum long before they seize: a localized defect produces impacts at
a characteristic frequency determined by the bearing geometry and shaft
speed. MechSense computes those frequencies, looks for peaks near them,
and tells you what it found — no sensor required to try it, thanks to a
built-in synthetic signal generator.

## Features

- **Bearing fault frequencies** — BPFO, BPFI, BSF and FTF from bearing
  geometry (rolling elements, ball/pitch diameters, contact angle) and
  shaft speed, using the standard kinematic formulas.
- **Peak detection** — searches a tolerance window around each defect
  frequency and compares the strongest peak with the local noise floor.
- **Envelope spectrum** — Hilbert demodulation of a resonance band, the
  standard technique for early-stage faults whose impacts only modulate
  a high-frequency resonance; on the synthetic BPFO demo the defect peak
  stands ~105× above the noise floor, vs ~9× in the raw FFT.
- **Annotated plots** — time signal plus log-scale FFT spectrum with the
  four defect frequencies marked (detected ones highlighted).
- **Synthetic data** — healthy, outer-race (BPFO) and inner-race (BPFI)
  fault signals with shaft harmonics, resonance bursts and noise, so the
  whole pipeline is testable without hardware.
- **CSV input** — one acceleration column, or `time,acceleration`.
- **Streamlit demo** — upload a recording or play with synthetic faults
  in the browser.
- **CLI** — `mechsense demo` and `mechsense analyze`.

## Install

```bash
git clone https://github.com/yousefi-abolfazl/mechsense.git
cd mechsense
pip install -e .            # core library + CLI
pip install -e ".[app]"     # + Streamlit demo
```

Requires Python ≥ 3.10, NumPy and Matplotlib.

## Quickstart

No sensor handy? Run the synthetic demo (SKF 6205 geometry at 1800 rpm):

```bash
mechsense demo --fault bpfo --plot example.png
```

```text
Characteristic frequencies (Hz): BPFO=107.5, BPFI=162.5, BSF=70.7, FTF=11.9
Peak near BPFO detected: 108.0 Hz (expected 107.5 Hz, 8.8x above noise floor)
No significant peak near BPFI (expected 162.5 Hz, strongest nearby 161.0 Hz at 1.3x noise floor)
...
Conclusion: possible bearing fault indicated by BPFO.
```

Analyze your own recording:

```bash
mechsense analyze recording.csv --rpm 1800 \
    --balls 9 --ball-diameter 7.94 --pitch-diameter 39.04 \
    --plot report.png
```

Or from Python:

```python
from mechsense import SKF_6205, detect_faults, generate_signal

time, signal = generate_signal("bpfo", fs=10_000, shaft_rpm=1800)
report = detect_faults(signal, fs=10_000, geometry=SKF_6205, shaft_rpm=1800)
print(report.summary())

# Early-stage fault? Search the envelope spectrum instead:
report = detect_faults(
    signal, fs=10_000, geometry=SKF_6205, shaft_rpm=1800, method="envelope"
)
```

## Streamlit demo

```bash
pip install -e ".[app]"
streamlit run app/streamlit_app.py
```

## Real data: CWRU bearing dataset

MechSense was validated on real recordings from the
[CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter)
(Case Western Reserve University). The drive-end bearing on that rig is
an SKF 6205-2RS JEM — the same geometry as the `SKF_6205` default — so
no tuning was needed. Three 0 HP drive-end records, envelope method:

| Record | Condition | Result |
|---|---|---|
| `97.mat` (Normal_0, 1796 rpm) | healthy | no defect peak (BPFO 1.8×, BPFI 2.5× noise floor) |
| `130.mat` (OR007@6_0, 1796 rpm) | 0.007″ outer-race fault | BPFO peak at 107.6 Hz (expected 107.3 Hz), ~700× noise floor, harmonics at 2×/3×/4× |
| `105.mat` (IR007_0, 1797 rpm) | 0.007″ inner-race fault | BPFI peak at 161.7 Hz (expected 162.2 Hz), ~257× noise floor |

![Envelope spectra of healthy, outer-race and inner-race CWRU records](docs/cwru-validation.png)

One honest caveat: the raw-FFT method false-alarms on this rig — it
reports BPFO/BPFI peaks even on the healthy record, because
deterministic rig lines sit near 107.6 and 161.7 Hz. Envelope
demodulation is what separates defect impacts from those lines, which
is why `method="envelope"` is the recommended default for real data.

Reproduce it (downloads the records from CWRU on demand; nothing is
vendored here):

```bash
pip install scipy   # only to read the .mat files
python examples/cwru_example.py --plot cwru.png
```

Note the example handles two dataset quirks: the normal baseline
record is sampled at 48 kHz (the fault records at 12 kHz), and some
files carry leftover variables from neighbouring records, so channels
are selected by exact name.

## Bearing geometry inputs

| Input | Meaning |
|---|---|
| `--balls` | Number of rolling elements, `n` |
| `--ball-diameter` | Rolling-element diameter, `d` (mm) |
| `--pitch-diameter` | Pitch diameter, `D` (mm) |
| `--contact-angle` | Contact angle `θ` in degrees (0 for typical deep-groove bearings) |
| `--rpm` | Shaft speed; `fr = rpm / 60` Hz |

With those, the defect frequencies are:

```text
BPFO = (n/2)·fr·(1 − (d/D)·cosθ)     outer race
BPFI = (n/2)·fr·(1 + (d/D)·cosθ)     inner race
BSF  = (D/2d)·fr·(1 − ((d/D)·cosθ)²) rolling element spin
FTF  = (fr/2)·(1 − (d/D)·cosθ)       cage / fundamental train
```

Defaults match an SKF 6205 (9 balls, d = 7.94 mm, D = 39.04 mm).

## How detection works

1. Hann-windowed FFT amplitude spectrum of the recording — or, with
   `method="envelope"`, the envelope spectrum: band-pass a resonance
   band, take its Hilbert envelope, and FFT that.
2. For each defect frequency, find the strongest peak within
   `max(2 Hz, 2% of f)`.
3. Compare it with the median amplitude of the surrounding band
   (local noise floor). A peak at least 6× the noise floor is reported
   as detected.

## Roadmap

- [x] Fault-frequency math, synthetic signals, FFT peak detection
- [x] CLI + Streamlit demo
- [x] Envelope (demodulation) spectrum analysis for early-stage faults
- [ ] Harmonic/sideband scoring (2×BPFO, BPFI ± shaft speed, …)
- [ ] ML anomaly detection on spectral features (phase 2)
- [x] Real bearing dataset examples (CWRU) — see `examples/cwru_example.py`
- [ ] Severity trending

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT — see [LICENSE](LICENSE).
