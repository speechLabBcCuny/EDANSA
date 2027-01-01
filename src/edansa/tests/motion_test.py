"""Small, deterministic checks for the shared motion calculations."""

import json

import numpy as np
import pytest

from edansa.motion import _rolling_mean, compute_motion


def stream(duration=6.0, rate=50.0, counts=16384.0):
    t = np.arange(0.0, duration, 1.0 / rate)
    # z is a one-g static gravity vector and x contains a 4 Hz vibration.
    x = 0.08 * counts * np.sin(2 * np.pi * 4 * t)
    return np.column_stack([t, x, np.zeros_like(t), np.full_like(t, counts)])


def test_missing_streams_are_json_safe():
    result = compute_motion(acc=None, mag=None, duration=2, counts_per_g=16384)
    assert result["acc"] is None
    assert result["mag"] is None
    assert result["vedba"] is None
    assert result["quality"] == {"acc_coverage": 0.0, "mag_coverage": 0.0,
                                  "acc_rate_hz": None, "mag_rate_hz": None,
                                  "acc_context_complete": False,
                                  "mag_context_complete": False}
    json.dumps(result, allow_nan=False)


def test_static_gravity_has_no_movement_and_axis_elevation():
    source = stream()
    source[:, 1] = 0
    result = compute_motion(acc=source, mag=None,
                            duration=6, counts_per_g=16384)
    assert result["quality"]["acc_coverage"] < 1.0
    assert result["summary"]["vedba_mean"] == pytest.approx(0.0, abs=1e-10)
    assert result["summary"]["pitch_mean"] == pytest.approx(0.0, abs=1e-8)
    assert result["summary"]["roll_mean"] == pytest.approx(90.0, abs=1e-8)


def test_scale_invariance_for_accelerometer():
    source = stream()
    first = compute_motion(acc=source, mag=None, duration=6, counts_per_g=16384)
    scaled = source.copy()
    scaled[:, 1:] *= 7
    second = compute_motion(acc=scaled, mag=None, duration=6, counts_per_g=16384 * 7)
    for key in ("vedba_mean", "vedba_sd", "pitch_mean", "pitch_sd", "roll_mean", "roll_sd"):
        assert second["summary"][key] == pytest.approx(first["summary"][key], abs=1e-8)


def test_scale_invariance_includes_motion_spectrum():
    source = stream(duration=8)
    first = compute_motion(acc=source, mag=None, duration=8, counts_per_g=16384)
    scaled = source.copy()
    scaled[:, 1:] *= 11
    second = compute_motion(acc=scaled, mag=None, duration=8, counts_per_g=16384 * 11)
    assert np.asarray(second["acc"]["f"]) == pytest.approx(first["acc"]["f"])
    assert np.asarray(second["acc"]["t"]) == pytest.approx(first["acc"]["t"])
    assert np.asarray(second["acc"]["db"]) == pytest.approx(np.asarray(first["acc"]["db"]))


def test_centered_window_and_magnetic_rate_match_legacy_convention():
    # pandas rolling(window=4, center=True, min_periods=1), used by the
    # legacy viewer, has this even-window alignment.
    values = np.arange(10.0)[:, None]
    assert _rolling_mean(values, 4).ravel().tolist() == pytest.approx(
        [0.5, 1.0, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.0]
    )

    # The legacy magnetic feature smooths for 0.5 seconds, differentiates the
    # smoothed field and reports a population SD.  A linear 10 counts/s field
    # makes the expected edge effects explicit.
    t = np.arange(0.0, 8.0, 0.1)
    mag = np.column_stack([t, 10.0 * t, np.zeros_like(t), np.zeros_like(t)])
    result = compute_motion(acc=None, mag=mag, duration=8, counts_per_g=1)
    assert result["summary"]["mag_rate_mean"] == pytest.approx(9.743589743589741)
    assert result["summary"]["mag_rate_sd"] == pytest.approx(1.102862213723413)


def test_gap_reduces_coverage_and_does_not_join_spectra():
    source = stream(duration=8)
    source = source[(source[:, 0] < 2) | (source[:, 0] >= 5)]
    result = compute_motion(acc=source, mag=None, duration=8, counts_per_g=16384)
    assert result["quality"]["acc_coverage"] < 0.9
    assert result["summary"]["vedba_mean"] is None
    # No frame may be manufactured in the 2–5 second missing interval.
    assert all(not (2 <= t <= 5) for t in result["acc"]["t"])


def test_timestamp_reset_is_a_boundary():
    first = stream(duration=4)
    second = stream(duration=4)
    second[:, 0] -= 4
    source = np.vstack([first, second])
    with pytest.raises(ValueError, match="strictly increasing"):
        compute_motion(acc=source, mag=None, duration=4, counts_per_g=16384)


def test_overlapping_timestamps_and_same_orientation_axes_are_rejected():
    source = stream(duration=2)
    source[10, 0] = source[9, 0]
    with pytest.raises(ValueError, match="strictly increasing"):
        compute_motion(acc=source, mag=None, duration=2, counts_per_g=16384)
    with pytest.raises(ValueError, match="different axes"):
        compute_motion(acc=stream(), mag=None, duration=6, counts_per_g=16384,
                       forward_axis="y", lateral_axis="-y")


def test_padding_produces_same_interior_trace_and_psd():
    source = stream(duration=10)
    unpadded = compute_motion(acc=source, mag=None, duration=8, counts_per_g=16384)
    padded_source = stream(duration=12)
    padded_source[:, 0] -= 2
    padded = compute_motion(acc=padded_source, mag=None, duration=8, counts_per_g=16384)
    assert padded["quality"]["acc_context_complete"] is True
    assert np.asarray(padded["vedba"]["v"][110:-110], dtype=float) == pytest.approx(
        np.asarray(unpadded["vedba"]["v"][110:-110], dtype=float), abs=1e-10
    )
    # Compare frames after the two-second gravity context has become valid.
    padded_db = np.asarray(padded["acc"]["db"])[:, 10:]
    unpadded_db = np.asarray(unpadded["acc"]["db"])[:, 5:]
    assert padded_db == pytest.approx(unpadded_db, abs=1e-8)


def test_motion_spectrum_has_expected_peak_and_clip_times():
    result = compute_motion(acc=stream(duration=8), mag=None, duration=8, counts_per_g=16384)
    assert result["acc"] is not None
    spectrum = np.asarray(result["acc"]["db"])
    frequencies = np.asarray(result["acc"]["f"])
    peak = frequencies[np.argmax(spectrum[:, spectrum.shape[1] // 2])]
    assert peak == pytest.approx(4.0, abs=0.6)
    assert min(result["acc"]["t"]) >= 0
    assert max(result["acc"]["t"]) <= 8


def test_gap_inserts_null_trace_and_spectrum_columns():
    first = stream(duration=4)
    second = stream(duration=4)
    second[:, 0] += 7
    source = np.vstack([first, second])
    result = compute_motion(acc=source, mag=None, duration=10, counts_per_g=16384)
    assert any(value is None for value in result["vedba"]["v"])
    assert any(any(value is None for value in row) for row in result["acc"]["db"])


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        compute_motion(acc=None, mag=None, duration=0, counts_per_g=1)
    with pytest.raises(ValueError):
        compute_motion(acc=None, mag=None, duration=1, counts_per_g=0)
    with pytest.raises(ValueError):
        compute_motion(acc=None, mag=None, duration=1, counts_per_g=1, forward_axis="q")



def test_near_50_hz_preserves_last_real_bin():
    rate = 1 / .020052
    t = np.arange(-3, 18, .020052)
    a = np.column_stack((t, np.sin(2*np.pi*t), np.zeros_like(t), np.ones_like(t)))
    result = compute_motion(acc=a, mag=None, duration=15, counts_per_g=1)
    assert len(result["acc"]["f"]) == 51
    assert result["acc"]["f"][-1] == pytest.approx(rate/2)


def test_context_without_in_clip_samples_has_no_traces():
    source = stream()
    source[:, 0] -= 7
    result = compute_motion(acc=source, mag=source, duration=2, counts_per_g=16384)
    assert all(result[k] is None for k in ("vedba", "pitch", "roll", "acc", "mag"))
    assert all(v is None for v in result["summary"].values())


def test_signed_axes_and_zero_gravity():
    source = stream()
    source[:, 1:] = [0, 3, 4]
    result = compute_motion(acc=source, mag=None, duration=6, counts_per_g=5,
                            forward_axis="-y", lateral_axis="z")
    assert result["summary"]["pitch_mean"] == pytest.approx(-36.869898)
    assert result["summary"]["roll_mean"] == pytest.approx(53.130102)
    source[:, 1:] = 0
    result = compute_motion(acc=source, mag=None, duration=6, counts_per_g=5)
    assert all(v is None for v in result["pitch"]["v"])
    assert result["summary"]["roll_mean"] is None
    json.dumps(result, allow_nan=False)
