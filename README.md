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
- **Harmonic/sideband scoring** — each finding also searches the
  harmonic series 2f/3f/4f (plus BPFI ± shaft-speed and BSF ± FTF
  sidebands) and grades confidence: `confirmed` (≥2 supporting
  peaks), `likely` (1), or `unconfirmed-single-peak` (0 — what a lone
  deterministic rig line sitting on a defect frequency looks like).
![Harmonic/sideband scoring: confirmed fault family vs lone unconfirmed line](docs/harmonic-scoring.png)

- **Envelope spectrum** — Hilbert demodulation of a resonance band, the
  standard technique for early-stage faults whose impacts only modulate
  a high-frequency resonance; on the synthetic BPFO demo the defect peak
  stands ~105× above the noise floor, vs ~9× in the raw FFT.
- **Severity trending** — feed a time-ordered series of recordings of
  the same bearing and get, per defect frequency, the envelope peak
  SNR history, its log-scale trend slope and direction
  (`rising`/`falling`/`stable`), growth versus the baseline
  measurements, and a plain severity level
  (`normal`/`watch`/`warning`/`alarm`).
- **Anomaly detection** — learn a healthy baseline from recordings of
  one machine (no fault labels needed) and score new recordings by how
  far their features (RMS, kurtosis, crest factor, envelope SNR at the
  four defect frequencies) sit from it, with the driving features named.
- **Annotated plots** — time signal plus log-scale FFT spectrum with the
  four defect frequencies marked (detected ones highlighted), and
  log-scale severity-trend plots with the level boundaries marked.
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
Peak near BPFO detected: 108.0 Hz (expected 107.5 Hz, 8.8x above noise floor); confidence: confirmed — harmonic support: 2x at 215.0 Hz (11.7x noise floor), 3x at 323.0 Hz (10.4x noise floor), 4x at 430.0 Hz (10.4x noise floor)
No significant peak near BPFI (expected 162.5 Hz, strongest nearby 161.0 Hz at 1.3x noise floor)
...
Conclusion: possible bearing fault indicated by BPFO (harmonic-confirmed: BPFO).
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

# Repeated recordings of the same bearing? Trend the severity.
# (Synthetic stand-in: a fault whose impacts grow measurement by
# measurement. With real data, pass your recordings and their times
# in days/weeks instead.)
from mechsense import trend_signals

signals = [
    generate_signal(
        "bpfo", fs=10_000, duration=2.0, shaft_rpm=1800,
        fault_amplitude=amplitude,
    )[1]
    for amplitude in (0.02, 0.05, 0.1, 0.2, 0.4, 1.0)
]
trend = trend_signals(signals, fs=10_000, geometry=SKF_6205, shaft_rpm=1800)
print(trend.summary())
# BPFO: SNR 2.2x -> 209.8x over 6 measurements (growth 95.6x vs
# baseline, slope +0.410 log10/time unit, rising); latest level: alarm
# ...
# Conclusion: severity alarm for BPFO (rising: BPFO).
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
| `130.mat` (OR007@6_0, 1796 rpm) | 0.007″ outer-race fault | BPFO peak at 107.6 Hz (expected 107.3 Hz), ~700× noise floor, harmonic-confirmed: 2×/3×/4× at ~487×/339×/298× |
| `105.mat` (IR007_0, 1797 rpm) | 0.007″ inner-race fault | BPFI peak at 161.7 Hz (expected 162.2 Hz), ~257× noise floor, harmonic-confirmed: 2×/3×/4× at ~90×/63×/28×, BPFI ± shaft-speed sidebands at ~29×/16× |

![Envelope spectra of healthy, outer-race and inner-race CWRU records](docs/cwru-validation.png)

One honest caveat: the raw-FFT method false-alarms on this rig — it
reports BPFO/BPFI peaks even on the healthy record, because
deterministic rig lines sit near 107.6 and 161.7 Hz. Harmonic scoring
does not rescue the raw FFT here: those rig lines carry harmonic
families of their own (on the healthy record the raw BPFO line is
~16× with 2×/3×/4× support and the BPFI line ~232× with harmonics
and sidebands), so they still grade `confirmed`. Harmonic scoring
flags a *lone* line as `unconfirmed-single-peak`; separating periodic
rig lines from defect impacts is the envelope spectrum's job, which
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

## Severity trending

One recording answers "is there a defect peak?"; trending answers
"is it getting worse, and how fast?". `trend_signals` runs the
envelope detector on a time-ordered series of recordings of the
*same* bearing and tracks each defect peak's SNR (peak amplitude over
local noise floor) across the series; `trend_severity` does the same
from precomputed `AnalysisReport`s. Per fault you get:

- the SNR and peak-amplitude history, and the severity level at each
  point;
- a trend slope fitted to `log10(SNR)` against time (SNR growth is
  multiplicative, so +0.3/week means roughly doubling every week),
  called `rising`/`falling` only when the fitted change across the
  series exceeds 2×, so healthy noise wobble reads as `stable`;
- growth versus the baseline (median of the first measurements —
  pass `baseline_points` if the series starts with a known-healthy
  period), for both SNR and raw peak amplitude, so a moving noise
  floor cannot fake a severity claim on its own;
- a plain latest level from the SNR, in multiples of the 6×
  detection threshold: `normal` (< 6×), `watch` (< 18×), `warning`
  (< 60×), `alarm` (≥ 60×). These bands are a transparent triage
  heuristic, not an absolute vibration standard like ISO 10816: SNR
  depends on sensor, mounting and noise floor, so levels are only
  comparable within one installation measured the same way. Growth
  versus the bearing's own baseline is the number that travels.

Synthetic validation (outer-race impacts growing 0.02× → 1.0×, same
seed): envelope BPFO SNR rises monotonically
2.2× → 3.6× → 10.3× → 30.0× → 75.9× → 209.8×, levels
`normal → normal → watch → warning → alarm → alarm`, direction
`rising`, growth 95.6× versus baseline — while a healthy series with
varying noise stays flat (`stable`, `normal`, no alarm) and the
other three frequencies stay quiet throughout the degradation.

![Severity trending: synthetic degradation rises monotonically; CWRU fault-size severity does not](docs/severity-trending.png)

On real CWRU data the same code was run across the drive-end
outer-race fault sizes at 6:00, 0 HP (envelope BPFO SNR):

| Record | Condition | Envelope BPFO SNR | Level |
|---|---|---|---|
| `97.mat` (Normal_0) | healthy | 1.8× | normal |
| `130.mat` (OR007@6_0) | 0.007″ outer-race fault | 699.6× | alarm |
| `197.mat` (OR014@6_0) | 0.014″ outer-race fault | 5.0× | normal |
| `234.mat` (OR021@6_0) | 0.021″ outer-race fault | 92.9× | alarm |

Read that table honestly: severity is **not** monotonic in seeded
fault diameter. These are four different bearings, not one bearing
degrading over time, and the 0.014″ record is genuinely quiet
(drive-end RMS 0.10, vs 0.67 for 0.007″ and 0.58 for 0.021″); its
BPFO fundamental sits below the detection threshold even though its
harmonics show (2×/3×/4× at ~6.5×/12.6×/8.5×). The trend report
says so itself — BPFO reads `rising (non-monotonic)`, because a
fitted slope must not hide a dip in the middle. Fault diameter is
not a severity time series; trending earns its keep on repeated
measurements of the same bearing, and a single quiet snapshot is
not proof of a healthy one.

Reproduce it:

```bash
python examples/trending_example.py --plot trend.png          # synthetic
pip install scipy   # only to read the .mat files
python examples/trending_example.py --cwru --plot trend.png   # + CWRU
```

## Anomaly detection

The defect detector needs to know where to look; anomaly detection
learns what *healthy* looks like for one machine and flags recordings
that stop resembling it -- no fault labels required. `AnomalyDetector`
fits a robust baseline (median and MAD per feature) on healthy
recordings, then scores new ones by the root-mean-square of their
clipped robust z-scores across seven features: log RMS, excess
kurtosis, crest factor, and log10 envelope SNR at BPFO/BPFI/BSF/FTF.
Every result names its strongest contributing features, so a flag
explains itself ("`log10_snr_bpfo` z=+15.3") instead of being a black
box. No scikit-learn dependency -- the model is transparent arithmetic.

Synthetic validation (baseline: 12 healthy recordings, scores
0.54-1.68, threshold 3.36): a held-out healthy recording scores 1.56
(normal); an outer-race fault scores 6.14 at 0.2x amplitude, 15.96 at
0.5x and 29.72 at 1.0x; an inner-race fault scores 28.27. Read the
limit honestly: very weak faults (0.05x-0.1x amplitude, scores
1.20-3.19) still pass as normal -- the envelope detector's BPFO
z-score is already +7.8 at 0.1x, but the combined score has not
crossed the threshold yet. Anomaly detection complements the defect
detector; it does not replace it, and the baseline must come from the
same machine, sensor and operating condition or ordinary changes in
speed or load will flag as anomalies.

![Anomaly scores: held-out healthy under threshold, faults far above](docs/anomaly-detection.png)

Reproduce it:

```bash
python examples/anomaly_example.py --plot anomaly.png
```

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
4. Score the peak family: search harmonics 2f/3f/4f and, where the
   physics predicts amplitude modulation, sidebands (BPFI ± shaft
   frequency, BSF ± FTF), each with the same tolerance window and
   noise-floor logic. A real defect repeats every defect period, so
   it produces that whole family; a lone deterministic rig line that
   happens to sit on a defect frequency does not. The finding's
   `confidence` is `confirmed` with ≥2 supporting peaks, `likely`
   with 1, and `unconfirmed-single-peak` with none.
5. For a series of recordings, severity trending repeats the envelope
   measurement per recording and fits `log10(SNR)` against time per
   defect frequency, reporting slope/direction, growth versus the
   baseline measurements, and a plain severity level (see
   [Severity trending](#severity-trending)).

## Roadmap

- [x] Fault-frequency math, synthetic signals, FFT peak detection
- [x] CLI + Streamlit demo
- [x] Envelope (demodulation) spectrum analysis for early-stage faults
- [x] Harmonic/sideband scoring (2×BPFO, BPFI ± shaft speed, …)
- [x] Anomaly detection on spectral features — see `examples/anomaly_example.py`
- [x] Real bearing dataset examples (CWRU) — see `examples/cwru_example.py`
- [x] Severity trending — see `examples/trending_example.py`

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT — see [LICENSE](LICENSE).
