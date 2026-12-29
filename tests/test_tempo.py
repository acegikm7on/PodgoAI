"""Tempo guesses stay near 80, then near the previous guess."""

import numpy as np
import pytest

from podgoai.record.tempo import PREFER_BPM, beat_half_ms, choose_tempo, tempo_candidates


def _grid(bpm: float, rate: int = 8000, seconds: float = 6.0) -> np.ndarray:
    total = int(rate * seconds)
    audio = np.zeros((total, 2), dtype=np.float32)
    step = max(1, int(round(rate * 60 / bpm)))
    for start in range(rate // 10, total, step):
        audio[start:start + 6, 1] = 0.8
    return audio


def test_a_steady_pulse_is_read_near_its_tempo():
    guess = choose_tempo(_grid(80), 8000)
    assert guess == pytest.approx(80, abs=4)


def test_fast_notes_still_offer_a_candidate_near_80_at_first():
    rate = 8000
    audio = _grid(80, rate)
    audio += _grid(320, rate)
    first = choose_tempo(audio, rate)
    assert first is not None
    assert abs(first - PREFER_BPM) < abs(first - 160)
    again = choose_tempo(audio, rate, previous=155)
    assert again is not None
    assert abs(again - 155) < abs(again - PREFER_BPM)


def test_silence_and_a_short_take_have_no_guess():
    assert choose_tempo(np.zeros((8000, 2), dtype=np.float32), 8000) is None
    assert choose_tempo(_grid(80)[:1000], 8000) is None
    assert tempo_candidates(np.zeros((0, 2), dtype=np.float32), 8000) == []


def test_a_slower_beat_blinks_more_slowly():
    assert beat_half_ms(80) > beat_half_ms(160)
