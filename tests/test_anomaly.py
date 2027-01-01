"""Tests for the healthy-baseline anomaly detector (v0.6.0)."""

import numpy as np
import pytest

from mechsense import AnomalyDetector, extract_features, generate_signal
from mechsense.anomaly import FEATURE_NAMES

FS = 10_000.0
RPM = 1800.0


def healthy(seed: int) -> np.ndarray:
    return generate_signal("healthy", fs=FS, shaft_rpm=RPM, seed=seed)[1]


def fitted() -> AnomalyDetector:
    return AnomalyDetector().fit(
        [healthy(seed) for seed in range(12)], fs=FS, shaft_rpm=RPM
    )


def test_feature_vector_shape_and_names():
    features = extract_features(healthy(0), FS, shaft_rpm=RPM)
    assert features.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(features))


def test_held_out_healthy_is_normal():
    result = fitted().score(healthy(99), fs=FS, shaft_rpm=RPM)
    assert not result.is_anomaly


def test_outer_race_fault_is_anomaly_with_bpfo_contribution():
    signal = generate_signal("bpfo", fs=FS, shaft_rpm=RPM)[1]
    result = fitted().score(signal, fs=FS, shaft_rpm=RPM)
    assert result.is_anomaly
    assert result.score > 5 * result.threshold
    top_features = [name for name, _ in result.contributions[:3]]
    assert "log10_snr_bpfo" in top_features


def test_inner_race_fault_is_anomaly():
    signal = generate_signal("bpfi", fs=FS, shaft_rpm=RPM)[1]
    result = fitted().score(signal, fs=FS, shaft_rpm=RPM)
    assert result.is_anomaly


def test_weak_fault_scores_above_healthy():
    detector = fitted()
    weak = generate_signal(
        "bpfo", fs=FS, shaft_rpm=RPM, fault_amplitude=0.1
    )[1]
    assert detector.score(weak, fs=FS, shaft_rpm=RPM).score > detector.score(
        healthy(99), fs=FS, shaft_rpm=RPM
    ).score


def test_baseline_scores_below_threshold():
    detector = fitted()
    assert max(detector.baseline_scores) < detector.threshold


def test_fit_requires_at_least_five_recordings():
    with pytest.raises(ValueError):
        AnomalyDetector().fit([healthy(s) for s in range(4)], fs=FS)


def test_score_before_fit_raises():
    with pytest.raises(ValueError):
        AnomalyDetector().score(healthy(0), fs=FS)


def test_constant_signal_rejected():
    with pytest.raises(ValueError):
        extract_features(np.zeros(1000), FS)


def test_describe_mentions_verdict_and_features():
    signal = generate_signal("bpfo", fs=FS, shaft_rpm=RPM)[1]
    text = fitted().score(signal, fs=FS, shaft_rpm=RPM).describe()
    assert text.startswith("ANOMALY")
    assert "log10_snr_bpfo" in text
