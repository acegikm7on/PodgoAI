"""A playful tempo guess. Fast notes and delay stay as candidates."""

from __future__ import annotations

import math

import numpy as np

PREFER_BPM = 80.0
BPM_MIN = 40.0
BPM_MAX = 200.0
_HOP_HZ = 200
_SCALES = (0.25, 0.5, 1.0, 2.0)


def beat_half_ms(bpm: float) -> int:
    """Half of one beat. A full on-off cycle of the record light is one beat."""
    tempo = min(BPM_MAX, max(BPM_MIN, float(bpm)))
    return max(40, int(round(30_000 / tempo)))


def choose_tempo(
    samples: np.ndarray,
    samplerate: int,
    previous: float | None = None,
) -> float | None:
    """Pick the candidate nearest 80, or nearest the previous guess."""
    found = tempo_candidates(samples, samplerate)
    if not found:
        return None
    target = PREFER_BPM if previous is None else float(previous)

    def rank(item: tuple[float, float]) -> tuple[float, float]:
        bpm, strength = item
        return (abs(math.log(bpm / target)), -strength)

    bpm, _strength = min(found, key=rank)
    return float(bpm)


def tempo_candidates(samples: np.ndarray, samplerate: int) -> list[tuple[float, float]]:
    """Peaks in the onset rhythm, including halves and doubles."""
    envelope = _onset_envelope(samples, samplerate)
    if envelope.size < _HOP_HZ * 2:
        return []
    centered = envelope - float(np.mean(envelope))
    if float(np.max(np.abs(centered))) < 1e-5:
        return []
    correlation = np.correlate(centered, centered, mode="full")
    correlation = correlation[centered.size - 1:]
    scale = float(correlation[0])
    if scale <= 0:
        return []
    correlation = correlation / scale
    lag_min = max(1, int(round(60 * _HOP_HZ / 320)))
    lag_max = min(correlation.size - 2, int(round(60 * _HOP_HZ / BPM_MIN)))
    if lag_max <= lag_min + 2:
        return []
    window = correlation[lag_min:lag_max + 1]
    peaks: list[tuple[float, float]] = []
    for index in range(1, window.size - 1):
        strength = float(window[index])
        if strength < 0.12:
            continue
        if strength < float(window[index - 1]) or strength < float(window[index + 1]):
            continue
        lag = lag_min + index
        peaks.append((60.0 * _HOP_HZ / lag, strength))
    folded: list[tuple[float, float]] = []
    for bpm, strength in peaks:
        for factor in _SCALES:
            candidate = bpm * factor
            if BPM_MIN <= candidate <= BPM_MAX:
                folded.append((candidate, strength))
    folded.sort(key=lambda item: item[0])
    merged: list[tuple[float, float]] = []
    for bpm, strength in folded:
        if merged and abs(merged[-1][0] - bpm) < 3:
            if strength > merged[-1][1]:
                merged[-1] = (bpm, strength)
            continue
        merged.append((bpm, strength))
    return merged


def _onset_envelope(samples: np.ndarray, samplerate: int) -> np.ndarray:
    audio = np.asarray(samples, dtype=np.float32)
    if audio.size == 0 or samplerate <= 0:
        return np.zeros(0, dtype=np.float32)
    if audio.ndim == 1:
        mixed = np.abs(audio)
    elif audio.ndim == 2:
        mixed = np.max(np.abs(audio), axis=1)
    else:
        return np.zeros(0, dtype=np.float32)
    hop = max(1, int(round(samplerate / _HOP_HZ)))
    frames = mixed.size // hop
    if frames < 4:
        return np.zeros(0, dtype=np.float32)
    energy = np.sqrt(np.mean(mixed[:frames * hop].reshape(frames, hop) ** 2, axis=1))
    difference = np.diff(energy, prepend=energy[0])
    return np.maximum(difference, 0).astype(np.float32)
