"""Sustain and harmonic numbers for one held note. A phrase without one returns nothing."""

from __future__ import annotations

import math

import numpy as np

MIN_HOLD_SECONDS = 0.4
F0_LOW_HZ = 70.0
F0_HIGH_HZ = 400.0
F0_TOLERANCE = 0.03
PITCH_WINDOW = 2048
PITCH_HOP = 512
ENVELOPE_SECONDS = 0.04
ENVELOPE_HOP_SECONDS = 0.01
ATTACK_SKIP_SECONDS = 0.03
ATTACK_WINDOW_SECONDS = 0.05
SUSTAIN_HORIZON_SECONDS = 1.0
MIN_CORR = 0.45


def note_report(
    di: np.ndarray,
    tone_a: np.ndarray,
    tone_b: np.ndarray,
    samplerate: int,
) -> dict | None:
    """Decay, relative sustain, and harmonic ratio. None when the DI is not one held note."""
    if samplerate <= 0:
        return None
    dry = np.asarray(di, dtype=np.float64).reshape(-1)
    region = _held_note(dry, samplerate)
    if region is None:
        return None
    f0, start, end = region
    left = _envelope(np.asarray(tone_a, dtype=np.float64).reshape(-1), samplerate, f0, start, end)
    right = _envelope(np.asarray(tone_b, dtype=np.float64).reshape(-1), samplerate, f0, start, end)
    if left is None or right is None:
        return None
    t0 = start + ATTACK_SKIP_SECONDS
    slope_a = _slope(left[0], left[1], t0)
    slope_b = _slope(right[0], right[1], t0)
    level_a0 = _window_level(left[0], left[1], t0)
    level_b0 = _window_level(right[0], right[1], t0)
    if None in (slope_a, slope_b, level_a0, level_b0):
        return None
    horizon = min(t0 + SUSTAIN_HORIZON_SECONDS, float(left[0][-1]), float(right[0][-1]))
    if horizon <= t0:
        return None
    level_a = _nearest_level(left[0], left[1], horizon)
    level_b = _nearest_level(right[0], right[1], horizon)
    ratio_a = _ratio(left, t0)
    ratio_b = _ratio(right, t0)
    harmonics = None
    if ratio_a is not None and ratio_b is not None:
        harmonics = {
            "a": round(ratio_a, 4),
            "b": round(ratio_b, 4),
            "b_minus_a": round(ratio_b - ratio_a, 4),
        }
    return {
        "f0_hz": round(f0, 2),
        "region_seconds": [round(start, 4), round(end, 4)],
        "duration_seconds": round(end - start, 4),
        "pitch_tolerance_fraction": F0_TOLERANCE,
        "decay_slope_db_per_s": {
            "a": round(slope_a, 2),
            "b": round(slope_b, 2),
            "b_minus_a": round(slope_b - slope_a, 2),
        },
        "sustain_gain_db": round((level_b - level_b0) - (level_a - level_a0), 2),
        "sustain_at_seconds": round(horizon - t0, 3),
        "harmonic_ratio": harmonics,
    }


def _held_note(data: np.ndarray, samplerate: int) -> tuple[float, float, float] | None:
    if data.size < PITCH_WINDOW:
        return None
    frames = []
    for start in range(0, data.size - PITCH_WINDOW + 1, PITCH_HOP):
        center = (start + PITCH_WINDOW / 2) / samplerate
        frames.append((center, _frame_f0(data[start : start + PITCH_WINDOW], samplerate)))
    best = None
    run: list[tuple[float, float]] = []

    def close() -> None:
        nonlocal best, run
        if len(run) < 4:
            run = []
            return
        pitches = np.asarray([item[1] for item in run], dtype=np.float64)
        median = float(np.median(pitches))
        duration = run[-1][0] - run[0][0]
        stable = median > 0 and float(np.max(np.abs(pitches - median) / median)) <= F0_TOLERANCE
        if stable and duration >= MIN_HOLD_SECONDS and (best is None or duration > best[0]):
            best = (duration, median, run[0][0], run[-1][0])
        run = []

    for center, pitch in frames:
        if pitch is None:
            close()
            continue
        if run:
            trial = np.median([item[1] for item in run] + [pitch])
            if abs(pitch - trial) / trial > F0_TOLERANCE:
                close()
        run.append((center, pitch))
    close()
    if best is None:
        return None
    _duration, f0, start, end = best
    return f0, start, end


def _frame_f0(frame: np.ndarray, samplerate: int) -> float | None:
    window = frame * np.hanning(frame.size)
    centered = window - float(window.mean())
    energy = float(np.dot(centered, centered))
    if energy <= 1e-8:
        return None
    corr = np.correlate(centered, centered, mode="full")
    corr = corr[corr.size // 2 :]
    low = max(1, int(samplerate / F0_HIGH_HZ))
    high = min(corr.size - 1, int(samplerate / F0_LOW_HZ))
    if high <= low:
        return None
    lag = low + int(np.argmax(corr[low : high + 1]))
    if corr[0] <= 0 or corr[lag] / corr[0] < MIN_CORR:
        return None
    return float(samplerate / lag)


def _envelope(
    signal: np.ndarray,
    samplerate: int,
    f0: float,
    start: float,
    end: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    window = max(256, int(round(samplerate * ENVELOPE_SECONDS)))
    hop = max(1, int(round(samplerate * ENVELOPE_HOP_SECONDS)))
    first = max(0, int(start * samplerate))
    last = min(signal.size, int(end * samplerate))
    if last - first < window:
        return None
    times = []
    levels = []
    fundamentals = []
    harmonics = []
    for pos in range(first, last - window + 1, hop):
        fundamental, overtones = _harmonic_energy(signal[pos : pos + window], samplerate, f0)
        total = fundamental + overtones
        if total <= 1e-12:
            continue
        times.append((pos + window / 2) / samplerate)
        levels.append(10.0 * math.log10(total))
        fundamentals.append(fundamental)
        harmonics.append(overtones)
    if len(times) < 4:
        return None
    return (
        np.asarray(times),
        np.asarray(levels),
        np.asarray(fundamentals),
        np.asarray(harmonics),
    )


def _harmonic_energy(frame: np.ndarray, samplerate: int, f0: float) -> tuple[float, float]:
    windowed = frame * np.hanning(frame.size)
    power = np.abs(np.fft.rfft(windowed)) ** 2
    freqs = np.fft.rfftfreq(frame.size, d=1.0 / samplerate)
    nyquist = samplerate / 2
    fundamental = _band_energy(power, freqs, f0)
    overtones = 0.0
    for order in range(2, 9):
        center = order * f0
        if center >= nyquist:
            break
        overtones += _band_energy(power, freqs, center)
    return fundamental, overtones


def _band_energy(power: np.ndarray, freqs: np.ndarray, center: float) -> float:
    half = max(8.0, center * 0.03)
    selected = (freqs >= center - half) & (freqs < center + half)
    if not np.any(selected):
        return 0.0
    return float(power[selected].sum())


def _slope(times: np.ndarray, levels: np.ndarray, t0: float) -> float | None:
    chosen = times >= t0
    if int(np.count_nonzero(chosen)) < 2:
        return None
    slope, _intercept = np.polyfit(times[chosen], levels[chosen], 1)
    return float(slope)


def _window_level(times: np.ndarray, levels: np.ndarray, t0: float) -> float | None:
    chosen = (times >= t0) & (times < t0 + ATTACK_WINDOW_SECONDS)
    if np.any(chosen):
        return float(np.mean(levels[chosen]))
    later = times >= t0
    if not np.any(later):
        return None
    return float(levels[later][0])


def _nearest_level(times: np.ndarray, levels: np.ndarray, moment: float) -> float:
    return float(levels[int(np.argmin(np.abs(times - moment)))])


def _ratio(
    envelope: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    t0: float,
) -> float | None:
    times, _levels, fundamentals, harmonics = envelope
    chosen = times >= t0
    base = float(fundamentals[chosen].sum())
    if base <= 1e-12:
        return None
    return float(harmonics[chosen].sum() / base)
