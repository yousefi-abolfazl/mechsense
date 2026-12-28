"""MechSense Streamlit demo.

Run with:  streamlit run app/streamlit_app.py
"""

import io

import numpy as np
import streamlit as st

from mechsense import SKF_6205, BearingGeometry, detect_faults, generate_signal
from mechsense.io import sampling_frequency
from mechsense.plotting import plot_analysis

st.set_page_config(page_title="MechSense", page_icon="🔧", layout="wide")
st.title("🔧 MechSense — bearing fault detection")
st.write(
    "Upload an accelerometer CSV (one acceleration column, or time + "
    "acceleration), or explore a synthetic signal. MechSense computes "
    "the FFT spectrum, marks the bearing characteristic frequencies "
    "(BPFO/BPFI/BSF/FTF) and reports peaks near them."
)

with st.sidebar:
    st.header("Bearing & machine")
    rpm = st.number_input("Shaft speed (rpm)", value=1800.0, min_value=1.0)
    n_balls = st.number_input("Rolling elements", value=SKF_6205.n_balls, min_value=1)
    ball_diameter = st.number_input(
        "Ball diameter (mm)", value=SKF_6205.ball_diameter, min_value=0.1
    )
    pitch_diameter = st.number_input(
        "Pitch diameter (mm)", value=SKF_6205.pitch_diameter, min_value=0.1
    )
    contact_angle = st.number_input("Contact angle (deg)", value=0.0)
    max_freq = st.slider("Max frequency shown (Hz)", 100, 5000, 1000, step=50)

geometry = BearingGeometry(
    n_balls=int(n_balls),
    ball_diameter=float(ball_diameter),
    pitch_diameter=float(pitch_diameter),
    contact_angle_deg=float(contact_angle),
)

source = st.radio("Signal source", ["Synthetic demo", "Upload CSV"], horizontal=True)

time = signal = None
fs = 10_000.0
if source == "Synthetic demo":
    fault = st.selectbox(
        "Synthetic condition",
        ["bpfo", "bpfi", "healthy"],
        format_func=lambda f: {
            "bpfo": "Outer-race fault (BPFO)",
            "bpfi": "Inner-race fault (BPFI)",
            "healthy": "Healthy bearing",
        }[f],
    )
    time, signal = generate_signal(fault, fs=fs, shaft_rpm=rpm, geometry=geometry)
else:
    uploaded = st.file_uploader("Accelerometer CSV", type=["csv"])
    fs = st.number_input(
        "Sampling frequency (Hz, if CSV has no time column)",
        value=10_000.0,
        min_value=1.0,
    )
    if uploaded is not None:
        data = np.genfromtxt(
            io.BytesIO(uploaded.getvalue()), delimiter=",", skip_header=1
        )
        if data.ndim == 1:
            signal = data[~np.isnan(data)]
            time = np.arange(len(signal)) / fs
        else:
            data = data[~np.isnan(data).any(axis=1)]
            time, signal = data[:, 0], data[:, 1]
            fs = sampling_frequency(time)

if signal is not None and len(signal) >= 4:
    report = detect_faults(signal, fs, geometry, rpm)
    fig = plot_analysis(time, signal, fs, report, max_freq_hz=float(max_freq))
    st.pyplot(fig)

    st.subheader("Findings")
    st.table(
        [
            {
                "Frequency": f.name,
                "Expected (Hz)": round(f.expected_hz, 1),
                "Peak (Hz)": round(f.peak_hz, 1),
                "Peak / noise floor": round(f.snr, 1),
                "Detected": "✅" if f.detected else "—",
            }
            for f in report.findings
        ]
    )
    if report.detected_faults:
        st.warning(
            "Possible bearing fault indicated by "
            + ", ".join(report.detected_faults)
            + "."
        )
    else:
        st.success("No bearing fault peaks detected.")
