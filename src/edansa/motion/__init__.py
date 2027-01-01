"""Small, dependency-light motion feature extraction for EDANSA.

The public entry point is :func:`compute_motion`.  It deliberately accepts
arrays instead of filenames so that dataset-specific timestamp and logger
handling stays in the preparation tools.  An input row is ``time, x, y, z``
where time is seconds relative to the corrected clip start.  Rows outside the
clip are useful as context for centred filters.

The result contains only Python lists, floats and ``None`` values and can be
written directly as JSON.  The numerical defaults mirror the legacy viewer,
but callers must provide the accelerometer scale explicitly.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
from scipy.signal import spectrogram as _scipy_spectrogram

__all__ = ["compute_motion"]

_ACC_WINDOW_SECONDS = 2.0
_MAG_WINDOW_SECONDS = 3.0
_MAG_SMOOTH_SECONDS = 0.5
_EPSILON = 1e-12


def _finite(value: Any) -> float | None:
    """Convert a scalar to a JSON-safe float."""

    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _json_list(values: Iterable[Any]) -> list[float | None]:
    return [_finite(value) for value in values]


def _as_stream(value: Any, name: str) -> np.ndarray | None:
    if value is None:
        return None
    stream = np.asarray(value, dtype=float)
    if stream.ndim != 2 or stream.shape[1] != 4:
        raise ValueError(f"{name} must have shape (n, 4) with time, x, y, z")
    if stream.shape[0] == 0:
        return None
    return stream


def _axis_index(axis: str) -> tuple[int, float]:
    if not isinstance(axis, str):
        raise ValueError("axis names must be x, y, z, or a signed form such as -y")
    sign = -1.0 if axis.startswith("-") else 1.0
    name = axis[1:] if axis.startswith("-") else axis
    if name not in {"x", "y", "z"}:
        raise ValueError(f"unknown axis {axis!r}")
    return {"x": 0, "y": 1, "z": 2}[name], sign


def _segments(stream: np.ndarray, max_gap: float) -> tuple[list[np.ndarray], float | None]:
    """Return finite, strictly increasing runs and their nominal sample rate."""

    if stream is None or len(stream) == 0:
        return [], None
    finite = np.isfinite(stream).all(axis=1)
    finite_times = stream[np.isfinite(stream[:, 0]), 0]
    if len(finite_times) > 1 and np.any(np.diff(finite_times) <= 0):
        raise ValueError("timestamps must be strictly increasing; overlapping or reset clocks are invalid")
    delta = np.diff(stream[:, 0])
    adjacent_good = finite[:-1] & finite[1:]
    good = delta[adjacent_good & np.isfinite(delta) & (delta > 0)]
    if len(good) == 0:
        return [], None
    nominal = float(np.median(good))
    if not np.isfinite(nominal) or nominal <= 0:
        return [], None
    # Keep source order. Sorting would turn a logger clock reset into a fake
    # continuous trace and could make a reset look like a real movement event.
    runs: list[np.ndarray] = []
    current: list[np.ndarray] = []
    for row, is_finite in zip(stream, finite):
        if not is_finite:
            if len(current) >= 2:
                runs.append(np.asarray(current, dtype=float))
            current = []
            continue
        if current:
            dt = float(row[0] - current[-1][0])
            if not np.isfinite(dt) or dt <= 0:
                raise ValueError("timestamps must be strictly increasing; overlapping or reset clocks are invalid")
            if dt > max_gap * nominal:
                if len(current) >= 2:
                    runs.append(np.asarray(current, dtype=float))
                current = []
        current.append(row)
    if len(current) >= 2:
        runs.append(np.asarray(current, dtype=float))
    return runs, float(1.0 / nominal)


def _coverage(segments: list[np.ndarray], duration: float, rate: float | None) -> float:
    if not segments or not rate or rate <= 0:
        return 0.0
    total = 0.0
    for segment in segments:
        start = max(0.0, float(segment[0, 0]))
        end = min(duration, float(segment[-1, 0]))
        if end > start:
            total += end - start
    return float(np.clip(total / duration, 0.0, 1.0))


def _rolling_mean(values: np.ndarray, width: int) -> np.ndarray:
    """Centered sample-window mean with partial windows at the edges."""

    width = max(1, int(width))
    if len(values) == 0:
        return np.empty_like(values, dtype=float)
    prefix = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)])
    indices = np.arange(len(values))
    left = width // 2
    right = width - left - 1
    lo = np.maximum(0, indices - left)
    hi = np.minimum(len(values), indices + right + 1)
    return (prefix[hi] - prefix[lo]) / (hi - lo)[:, None]


def _empty_acc_summary() -> dict[str, float | None]:
    return {"vedba_mean": None, "vedba_sd": None, "pitch_mean": None,
            "pitch_sd": None, "roll_mean": None, "roll_sd": None}


def _acc_features(segments: list[np.ndarray], rate: float, counts_per_g: float) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Calibrate and filter raw acceleration once.

    The returned tuples contain source timestamps, calibrated static gravity,
    and calibrated dynamic acceleration.  Keeping the dynamic vector here is
    important: the trace and PSD must not each estimate gravity independently
    after different resampling operations.
    """

    width = max(1, int(round(_ACC_WINDOW_SECONDS * rate)))
    features = []
    for segment in segments:
        calibrated = segment[:, 1:] / counts_per_g
        static = _rolling_mean(calibrated, width)
        features.append((segment[:, 0].copy(), static, calibrated - static))
    return features


def _trace_for_features(
    features: list[tuple[np.ndarray, np.ndarray, np.ndarray]], duration: float,
    forward_axis: str, lateral_axis: str, rate: float, coverage: float,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None, dict[str, float | None]]:
    if not features or not rate:
        return None, None, None, _empty_acc_summary()
    forward, forward_sign = _axis_index(forward_axis)
    lateral, lateral_sign = _axis_index(lateral_axis)
    t_out: list[float] = []
    vedba_out: list[float | None] = []
    pitch_out: list[float | None] = []
    roll_out: list[float | None] = []
    previous_end: float | None = None
    for raw_t, static, dynamic in features:
        keep = (raw_t >= 0) & (raw_t < duration)
        if not np.any(keep):
            continue
        selected_t = raw_t[keep]
        norm = np.linalg.norm(static, axis=1)
        vedba = np.linalg.norm(dynamic, axis=1)
        pitch_arg = np.divide(forward_sign * static[:, forward], norm,
                              out=np.full(len(norm), np.nan), where=norm > _EPSILON)
        roll_arg = np.divide(lateral_sign * static[:, lateral], norm,
                             out=np.full(len(norm), np.nan), where=norm > _EPSILON)
        if previous_end is not None and selected_t[0] - previous_end > 1.5 / rate:
            midpoint = (previous_end + float(selected_t[0])) / 2.0
            if 0 < midpoint < duration:
                t_out.append(midpoint)
                vedba_out.append(None)
                pitch_out.append(None)
                roll_out.append(None)
        t_out.extend(float(x) for x in selected_t)
        vedba_out.extend(_json_list(vedba[keep]))
        pitch_out.extend(_json_list(np.degrees(np.arcsin(np.clip(pitch_arg[keep], -1, 1)))))
        roll_out.extend(_json_list(np.degrees(np.arcsin(np.clip(roll_arg[keep], -1, 1)))))
        previous_end = float(selected_t[-1])

    if not t_out:
        return None, None, None, _empty_acc_summary()

    def stats(values: list[float | None]) -> tuple[float | None, float | None]:
        valid = np.asarray([x for x in values if x is not None], dtype=float)
        return (float(valid.mean()), float(valid.std(ddof=1))) if len(valid) > 1 else (None, None)

    vm, vs = stats(vedba_out) if coverage >= 0.9 else (None, None)
    pm, ps = stats(pitch_out) if coverage >= 0.9 else (None, None)
    rm, rs = stats(roll_out) if coverage >= 0.9 else (None, None)
    summary = {"vedba_mean": vm, "vedba_sd": vs, "pitch_mean": pm,
               "pitch_sd": ps, "roll_mean": rm, "roll_sd": rs}
    return ({"t": t_out, "v": vedba_out}, {"t": t_out, "v": pitch_out},
            {"t": t_out, "v": roll_out}, summary)


def _regular_segments(
    segments: list[np.ndarray], duration: float, rate: float, pad: float = 0.0
) -> list[tuple[np.ndarray, np.ndarray]]:
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for segment in segments:
        source = segment[(segment[:, 0] >= -pad) & (segment[:, 0] < duration + pad)]
        if len(source) < 2:
            continue
        # Match the legacy exporter: the final source sample is an endpoint,
        # not an additional interpolated sample.
        start = float(source[0, 0])
        end = float(source[-1, 0])
        grid = np.arange(start, end, 1.0 / rate)
        if len(grid) < 2:
            continue
        values = np.column_stack([np.interp(grid, source[:, 0], source[:, c]) for c in range(1, 4)])
        out.append((grid, values))
    return out


def _spectrogram(segments: list[np.ndarray], duration: float, rate: float, kind: str, pad: float) -> dict[str, Any] | None:
    regular = _regular_segments(segments, duration, rate, pad=pad)
    win_sec = _ACC_WINDOW_SECONDS if kind == "acc" else _MAG_WINDOW_SECONDS
    nper = max(2, int(round(win_sec * rate)))
    if not regular or max(len(grid) for grid, _ in regular) < nper:
        return None
    all_t: list[float] = []
    all_db: list[np.ndarray | None] = []
    frequencies: np.ndarray | None = None
    previous_end: float | None = None
    for grid, values in regular:
        if len(grid) < nper:
            continue
        power = None
        for axis in range(3):
            freq, frame_t, axis_power = _scipy_spectrogram(
                values[:, axis], fs=rate, window=("tukey", 0.25), nperseg=nper,
                noverlap=int(nper * 0.9), detrend="linear", scaling="density", mode="psd",
            )
            power = axis_power if power is None else power + axis_power
        # scipy reports frame centers relative to the array passed to it.
        # The browser contract uses clip-relative seconds.
        frame_t = np.asarray(frame_t, dtype=float) + grid[0]
        keep = (frame_t >= 0) & (frame_t <= duration)
        if not np.any(keep):
            continue
        if frequencies is None:
            frequencies = np.asarray(freq, dtype=float)
        elif len(freq) != len(frequencies) or not np.allclose(freq, frequencies):
            continue
        selected_t = np.asarray(frame_t)[keep]
        if previous_end is not None and selected_t[0] - previous_end > 1.5 / rate:
            midpoint = (previous_end + float(selected_t[0])) / 2.0
            if 0 < midpoint < duration:
                all_t.append(midpoint)
                all_db.append(None)
        all_t.extend(float(x) for x in selected_t)
        all_db.extend((10 * np.log10(np.maximum(power[:, i], 1e-12))).astype(float)
                      for i in np.flatnonzero(keep))
        previous_end = float(selected_t[-1])
    if not all_t or frequencies is None:
        return None
    order = np.argsort(all_t)
    fmax = 25.0 if kind == "acc" else 5.0
    # FFT bins already stop at Nyquist. A second rate/2 comparison can
    # discard the final bin through floating-point rounding.
    fkeep = frequencies <= fmax + 1e-9
    ordered_columns = [all_db[i] for i in order]
    return {
        "t": [float(x) for x in np.asarray(all_t)[order]],
        "f": [float(x) for x in frequencies[fkeep]],
        "db": [[None if column is None else _finite(column[index])
                for column in ordered_columns] for index in np.flatnonzero(fkeep)],
    }


def _mag_rate(segments: list[np.ndarray], duration: float, rate: float, coverage: float) -> tuple[float | None, float | None]:
    values: list[float] = []
    for grid, xyz in _regular_segments(segments, duration, rate):
        smooth = _rolling_mean(xyz, max(1, int(round(_MAG_SMOOTH_SECONDS * rate))))
        if len(smooth) > 1:
            values.extend((np.linalg.norm(np.diff(smooth, axis=0), axis=1) * rate).tolist())
    valid = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    # The legacy magnetic summary used NumPy's population standard deviation,
    # while the accelerometer summaries used pandas' sample standard deviation.
    # Keep that distinction for parity until a versioned feature change is made.
    if coverage < 0.9:
        return None, None
    return (float(valid.mean()), float(valid.std(ddof=0))) if len(valid) > 1 else (None, None)


def _has_context(segments: list[np.ndarray], duration: float, pad: float) -> bool:
    """Whether source data cover both sides needed by a centred filter."""

    if not segments:
        return False
    return any(run[0, 0] <= -pad and run[-1, 0] + np.median(np.diff(run[:, 0])) >= duration + pad - 1e-9
               for run in segments)


def compute_motion(*, acc: Any, mag: Any, duration: float, counts_per_g: float,
                   forward_axis: str = "y", lateral_axis: str = "z", max_gap: float = 3.0) -> dict[str, Any]:
    """Compute synchronized traces and spectra for one clip.

    ``acc`` and ``mag`` are arrays shaped ``(n, 4)`` with relative seconds in
    the first column.  Rows before zero and after ``duration`` are accepted as
    context for centered windows. Missing sensors produce ``None`` panels.
    Supply the sensor's counts per g and two distinct signed mounting axes
    (e.g. "y" and "-z"). VeDBA is in g. The pitch and roll fields are
    independent axis elevations in degrees relative to the estimated gravity
    vector, not a full attitude estimate. Magnetometer values retain the
    input scale. Spectral power densities are in dB relative to one squared
    input unit per Hz (g for acceleration).

    Traces contain timestamps t and values v. Spectra contain frequencies f
    in Hz and a frequency-by-time db matrix. Gap markers are None. Summary
    statistics require at least 90% time coverage for the corresponding
    sensor. Inspect quality for sample rates, coverage and filter context.
    """

    if not np.isfinite(float(duration)) or float(duration) <= 0:
        raise ValueError("duration must be a positive finite number")
    if not np.isfinite(float(counts_per_g)) or float(counts_per_g) <= 0:
        raise ValueError("counts_per_g must be a positive finite number")
    if not np.isfinite(float(max_gap)) or float(max_gap) <= 0:
        raise ValueError("max_gap must be a positive multiple of the nominal sample interval")
    max_gap = float(max_gap)
    forward_index, _ = _axis_index(forward_axis)
    lateral_index, _ = _axis_index(lateral_axis)
    if forward_index == lateral_index:
        raise ValueError("forward_axis and lateral_axis must refer to different axes")
    duration = float(duration)
    acc_stream, mag_stream = _as_stream(acc, "acc"), _as_stream(mag, "mag")
    acc_segments, acc_rate = _segments(acc_stream, max_gap) if acc_stream is not None else ([], None)
    mag_segments, mag_rate = _segments(mag_stream, max_gap) if mag_stream is not None else ([], None)
    acc_coverage = _coverage(acc_segments, duration, acc_rate)
    mag_coverage = _coverage(mag_segments, duration, mag_rate)
    acc_features = _acc_features(acc_segments, acc_rate, float(counts_per_g)) if acc_rate else []
    vedba, pitch, roll, acc_summary = _trace_for_features(
        acc_features, duration, forward_axis, lateral_axis, acc_rate or 0.0, acc_coverage
    )
    summary: dict[str, float | None] = dict(acc_summary)
    mag_mean, mag_sd = _mag_rate(mag_segments, duration, mag_rate, mag_coverage) if mag_rate else (None, None)
    summary.update({"mag_rate_mean": mag_mean, "mag_rate_sd": mag_sd})
    dynamic_segments = [np.column_stack([times, dynamic]) for times, _, dynamic in acc_features]
    acc_context = _has_context(acc_segments, duration, _ACC_WINDOW_SECONDS)
    mag_context = _has_context(mag_segments, duration, _MAG_WINDOW_SECONDS / 2)
    return {
        "duration": duration,
        "acc": _spectrogram(dynamic_segments, duration, acc_rate, "acc", _ACC_WINDOW_SECONDS / 2) if acc_rate else None,
        "mag": _spectrogram(mag_segments, duration, mag_rate, "mag", _MAG_WINDOW_SECONDS / 2) if mag_rate else None,
        "vedba": vedba,
        "pitch": pitch,
        "roll": roll,
        "summary": summary,
        "quality": {"acc_coverage": acc_coverage,
                    "mag_coverage": mag_coverage,
                    "acc_rate_hz": acc_rate, "mag_rate_hz": mag_rate,
                    "acc_context_complete": acc_context,
                    "mag_context_complete": mag_context},
    }
