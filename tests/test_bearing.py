import math

import pytest

from mechsense import SKF_6205, BearingGeometry, fault_frequencies


def test_skf_6205_at_1800_rpm():
    # Reference values computed by hand from the standard formulas:
    # fr = 30 Hz, d/D = 7.94/39.04 = 0.20338...
    freqs = fault_frequencies(SKF_6205, shaft_rpm=1800)
    ratio = 7.94 / 39.04
    assert freqs.shaft_hz == pytest.approx(30.0)
    assert freqs.bpfo == pytest.approx(4.5 * 30 * (1 - ratio))
    assert freqs.bpfi == pytest.approx(4.5 * 30 * (1 + ratio))
    assert freqs.bsf == pytest.approx((39.04 / (2 * 7.94)) * 30 * (1 - ratio**2))
    assert freqs.ftf == pytest.approx(15 * (1 - ratio))
    # Sanity: known ballpark for a 6205 at 1800 rpm.
    assert 105 < freqs.bpfo < 110
    assert 160 < freqs.bpfi < 165


def test_bpfo_plus_bpfi_equals_n_times_shaft():
    geometry = BearingGeometry(n_balls=8, ball_diameter=10.0, pitch_diameter=50.0)
    freqs = fault_frequencies(geometry, shaft_rpm=1200)
    assert freqs.bpfo + freqs.bpfi == pytest.approx(8 * freqs.shaft_hz)


def test_contact_angle_reduces_ratio():
    flat = BearingGeometry(9, 7.94, 39.04, contact_angle_deg=0)
    angled = BearingGeometry(9, 7.94, 39.04, contact_angle_deg=30)
    f_flat = fault_frequencies(flat, 1800)
    f_angled = fault_frequencies(angled, 1800)
    # cos(30°) < 1 shrinks the ratio term: BPFO rises toward n/2*fr,
    # BPFI falls toward it.
    assert f_angled.bpfo > f_flat.bpfo
    assert f_angled.bpfi < f_flat.bpfi
    expected_ratio = (7.94 / 39.04) * math.cos(math.radians(30))
    assert f_angled.ftf == pytest.approx(15 * (1 - expected_ratio))


def test_frequencies_scale_with_speed():
    slow = fault_frequencies(SKF_6205, shaft_rpm=900)
    fast = fault_frequencies(SKF_6205, shaft_rpm=1800)
    assert fast.bpfo == pytest.approx(2 * slow.bpfo)
    assert fast.bsf == pytest.approx(2 * slow.bsf)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_balls": 0, "ball_diameter": 8, "pitch_diameter": 40},
        {"n_balls": 9, "ball_diameter": 0, "pitch_diameter": 40},
        {"n_balls": 9, "ball_diameter": 40, "pitch_diameter": 40},
        {"n_balls": 9, "ball_diameter": 8, "pitch_diameter": 40, "contact_angle_deg": 90},
    ],
)
def test_invalid_geometry_rejected(kwargs):
    with pytest.raises(ValueError):
        BearingGeometry(**kwargs)


def test_invalid_speed_rejected():
    with pytest.raises(ValueError):
        fault_frequencies(SKF_6205, shaft_rpm=0)
