"""Paired attack/sustain energy on DI-selected onsets and transients.

Describes envelope contrast and dynamic compression across attack and sustain.
Supports both isolated notes and continuous guitar riffs via adaptive sustain windows.
Both renders must share the DI time origin (reamp latency correction).
"""
from __future__ import annotations

import numpy as np


def attack_sustain(di, tone_a, tone_b, samplerate: int) -> dict:
    if samplerate <= 0:
        return {"valid": False, "reason": "invalid_samplerate", "events": [], "b_minus_a_db": None}

    hop = max(1, round(0.01 * samplerate))
    dry = np.asarray(di, dtype=float).reshape(-1)
    levels = np.array([np.sqrt(np.mean(dry[i : i + hop] ** 2)) for i in range(0, dry.size - hop + 1, hop)])

    events: list[int] = []
    min_onset_gap = round(0.15 * samplerate)  # 150 ms minimum onset separation

    if levels.size:
        floor = max(1e-6, float(levels.max()) * 10 ** (-30.0 / 20.0))
        for i, value in enumerate(levels):
            previous = float(levels[max(0, i - 3) : i].mean()) if i else 0.0
            if value > floor and value > 2.0 * previous:
                start = i * hop
                if not events or start - events[-1] >= min_onset_gap:
                    events.append(start)

    rows: list[dict] = []
    attack_len = max(1, round(0.05 * samplerate))  # 50 ms attack window

    for index, start in enumerate(events):
        next_event = events[index + 1] if index + 1 < len(events) else dry.size
        # Allow adaptive sustain window if next note occurs before standard 250 ms
        end = min(start + round(0.25 * samplerate), next_event, dry.size)
        if end <= start + attack_len:
            continue

        sustain_start = start + min(round(0.10 * samplerate), (start + end) // 2)
        if sustain_start >= end:
            continue

        if np.sqrt(np.mean(dry[sustain_start:end] ** 2)) <= floor:
            continue

        values = []
        for tone in (tone_a, tone_b):
            signal = np.asarray(tone, dtype=float).reshape(-1)
            if start + attack_len > signal.size or end > signal.size:
                break
            attack = np.mean(signal[start : start + attack_len] ** 2)
            sustain = np.mean(signal[sustain_start:end] ** 2)
            if min(attack, sustain) <= 1e-16:
                break
            values.append(float(10.0 * np.log10(attack / sustain)))

        if len(values) == 2:
            rows.append({
                "start_sample": start,
                "end_sample": end,
                "a_db": round(values[0], 2),
                "b_db": round(values[1], 2),
                "b_minus_a_db": round(values[1] - values[0], 4),
            })

    return {
        "valid": bool(rows),
        "reason": None if rows else "no_isolated_di_attack",
        "attack_window_ms": [0, round(1000 * attack_len / samplerate)],
        "sustain_window_ms": [100, 250],
        "events": rows,
        "b_minus_a_db": float(round(float(np.median([r["b_minus_a_db"] for r in rows])), 4)) if rows else None,
    }
