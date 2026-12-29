"""Delay and Echo effect analyzer.

Quantifies time-based echo effects:
- Delay Time in milliseconds and estimated tempo (BPM)
- Feedback ratio (% decay between consecutive echo repeats)
- High-frequency damping / warmth (dB/octave decay across repeats)
- Mix ratio (Dry vs Wet echo level in dB and %)
"""
from __future__ import annotations

import math
from typing import TypedDict
import numpy as np


class EchoRepeat(TypedDict):
    repeat_index: int
    time_ms: float
    relative_gain_db: float
    high_cut_damping_db: float


class DelayAnalysisResult(TypedDict):
    valid: bool
    delay_time_ms: float | None
    estimated_bpm: float | None      # Assuming quarter-note or dotted-8th sync
    feedback_pct: float | None       # Decay ratio between repeats (0% to 100%)
    mix_pct: float | None            # First echo level relative to dry (0% to 100%)
    damping_db_per_repeat: float | None  # High-frequency loss per echo
    repeats_detected: list[EchoRepeat]
    character: str                   # "clean_digital", "analog_warm", "tape_vintage", "slapback"


def analyze_delay_echo(
    dry: np.ndarray,
    wet: np.ndarray,
    samplerate: int = 48000,
    min_delay_ms: float = 15.0,
    max_delay_ms: float = 2000.0,
) -> DelayAnalysisResult:
    """Analyze delay time, feedback, damping, and mix from dry input and wet output."""
    if samplerate <= 0:
        raise ValueError("samplerate must be positive")

    x = np.asarray(dry, dtype=np.float64).reshape(-1)
    y = np.asarray(wet, dtype=np.float64).reshape(-1)
    length = min(x.size, y.size)
    if length < samplerate * 0.2:
        return {
            "valid": False,
            "delay_time_ms": None,
            "estimated_bpm": None,
            "feedback_pct": None,
            "mix_pct": None,
            "damping_db_per_repeat": None,
            "repeats_detected": [],
            "character": "insufficient_audio",
        }

    x = x[:length]
    y = y[:length]

    # Envelope-based and waveform-based generalized cross-correlation
    hop = max(1, int(samplerate * 0.002))  # 2 ms envelope hop
    win = max(1, int(samplerate * 0.005))  # 5 ms window
    n_hops = (length - win) // hop + 1

    env_x = np.zeros(n_hops, dtype=np.float64)
    env_y = np.zeros(n_hops, dtype=np.float64)
    for i in range(n_hops):
        seg_x = x[i * hop : i * hop + win]
        seg_y = y[i * hop : i * hop + win]
        env_x[i] = np.sqrt(np.mean(seg_x * seg_x))
        env_y[i] = np.sqrt(np.mean(seg_y * seg_y))

    # Subtract baseline
    env_x -= np.mean(env_x)
    env_y -= np.mean(env_y)

    # FFT cross-correlation of envelopes
    size = 1 << (2 * n_hops - 1).bit_length()
    X = np.fft.rfft(env_x, size)
    Y = np.fft.rfft(env_y, size)
    corr = np.fft.irfft(Y * np.conj(X), size)[:n_hops]
    corr /= (np.max(corr) + 1e-12)

    min_hop = int(min_delay_ms * 0.001 * samplerate / hop)
    max_hop = min(n_hops - 1, int(max_delay_ms * 0.001 * samplerate / hop))

    if min_hop >= max_hop:
        return {
            "valid": False,
            "delay_time_ms": None,
            "estimated_bpm": None,
            "feedback_pct": None,
            "mix_pct": None,
            "damping_db_per_repeat": None,
            "repeats_detected": [],
            "character": "invalid_range",
        }

    # Search peaks in cross correlation
    peaks = []
    for i in range(min_hop, max_hop - 1):
        if corr[i] > 0.15 and corr[i] > corr[i - 1] and corr[i] >= corr[i + 1]:
            # Parabolic interpolation for peak
            y1, y2, y3 = corr[i - 1], corr[i], corr[i + 1]
            denom = 2.0 * (y1 - 2.0 * y2 + y3)
            delta = (y1 - y3) / denom if abs(denom) > 1e-9 else 0.0
            exact_hop = i + delta
            time_ms = (exact_hop * hop / samplerate) * 1000.0
            peaks.append((time_ms, float(y2), exact_hop))

    if not peaks:
        return {
            "valid": False,
            "delay_time_ms": None,
            "estimated_bpm": None,
            "feedback_pct": 0.0,
            "mix_pct": 0.0,
            "damping_db_per_repeat": None,
            "repeats_detected": [],
            "character": "no_echo_detected",
        }

    # First prominent peak is the base delay time
    base_time_ms, base_score, _ = peaks[0]

    # Find harmonic multiples (repeat 1, 2, 3...)
    repeats: list[EchoRepeat] = []
    base_hop_samples = int(round(base_time_ms * 0.001 * samplerate))

    # Evaluate spectral high-damping for each repeat
    # High-band (> 3 kHz) vs Low-band (< 1 kHz) energy
    def _hi_lo_ratio(seg: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
        f = np.fft.rfftfreq(len(seg), 1.0 / samplerate)
        lo = np.sum(spec[(f >= 100.0) & (f < 1000.0)]) + 1e-12
        hi = np.sum(spec[(f >= 3000.0) & (f < 10000.0)]) + 1e-12
        return float(10.0 * math.log10(hi / lo))

    # Reference dry high/low ratio
    ref_seg_len = min(len(x), base_hop_samples)
    ref_hilo = _hi_lo_ratio(x[:ref_seg_len]) if ref_seg_len >= 1024 else 0.0

    gains = []
    dampings = []
    for rep_idx in range(1, 6):
        target_sample = rep_idx * base_hop_samples
        if target_sample + ref_seg_len > len(y):
            break
        # Energy in this echo window
        echo_seg = y[target_sample : target_sample + ref_seg_len]
        dry_seg = x[:ref_seg_len]
        echo_rms = np.sqrt(np.mean(echo_seg * echo_seg)) + 1e-12
        dry_rms = np.sqrt(np.mean(dry_seg * dry_seg)) + 1e-12
        rel_gain_db = 20.0 * math.log10(echo_rms / dry_rms)
        gains.append(rel_gain_db)

        # High damping
        if len(echo_seg) >= 1024:
            rep_hilo = _hi_lo_ratio(echo_seg)
            damping = ref_hilo - rep_hilo
        else:
            damping = 0.0
        dampings.append(damping)

        repeats.append({
            "repeat_index": rep_idx,
            "time_ms": round(base_time_ms * rep_idx, 1),
            "relative_gain_db": round(rel_gain_db, 2),
            "high_cut_damping_db": round(damping, 2),
        })

    # Estimate feedback ratio between repeat 1 and repeat 2
    if len(gains) >= 2:
        # Linear amplitude ratio
        decay_db = gains[1] - gains[0]
        fb_ratio = math.pow(10.0, decay_db / 20.0)
        feedback_pct = round(max(0.0, min(100.0, fb_ratio * 100.0)), 1)
        mean_damping = round(dampings[1] - dampings[0], 2)
    else:
        feedback_pct = round(max(0.0, min(100.0, base_score * 70.0)), 1)
        mean_damping = round(dampings[0], 2) if dampings else 0.0

    # Mix percentage
    first_gain_db = gains[0] if gains else -20.0
    first_linear = math.pow(10.0, first_gain_db / 20.0)
    mix_pct = round(max(0.0, min(100.0, first_linear * 100.0)), 1)

    # Estimate musical BPM (Quarter note = 60000 / ms, Dotted 8th = 45000 / ms)
    bpm_quarter = 60000.0 / base_time_ms
    bpm_valid = bpm_quarter if (40.0 <= bpm_quarter <= 240.0) else (bpm_quarter / 2.0 if bpm_quarter > 240 else bpm_quarter * 2.0)
    bpm_valid = round(bpm_valid, 1)

    # Character classification
    if base_time_ms < 80.0:
        character = "slapback"
    elif mean_damping > 4.0:
        character = "tape_vintage"
    elif mean_damping > 1.5:
        character = "analog_warm"
    else:
        character = "clean_digital"

    return {
        "valid": True,
        "delay_time_ms": round(base_time_ms, 1),
        "estimated_bpm": bpm_valid if (40.0 <= bpm_valid <= 240.0) else None,
        "feedback_pct": feedback_pct,
        "mix_pct": mix_pct,
        "damping_db_per_repeat": mean_damping,
        "repeats_detected": repeats,
        "character": character,
    }


_SUBDIVISIONS: dict[str, float] = {
    "quarter": 1.0,
    "1/4": 1.0,
    "eighth": 0.5,
    "1/8": 0.5,
    "dotted_eighth": 0.75,
    "dotted_8th": 0.75,
    "1/8.": 0.75,
    "sixteenth": 0.25,
    "1/16": 0.25,
}


def target_delay_ms(bpm: float, subdivision: float | str = 0.75) -> float:
    """Compute target delay time (ms) from BPM and rhythmic subdivision q."""
    if float(bpm) <= 0:
        raise ValueError("bpm must be positive")
    if isinstance(subdivision, str):
        key = subdivision.strip().lower()
        if key not in _SUBDIVISIONS:
            raise ValueError(f"unknown subdivision: {subdivision!r}")
        q = _SUBDIVISIONS[key]
    else:
        q = float(subdivision)
        if q <= 0:
            raise ValueError("subdivision must be positive")
    return round((60000.0 / float(bpm)) * q, 2)


def _band_energy_db(seg: np.ndarray, samplerate: int, f_lo: float, f_hi: float) -> float | None:
    if seg.size < 64:
        return None
    spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size))) ** 2
    freqs = np.fft.rfftfreq(seg.size, 1.0 / float(samplerate))
    sel = (freqs >= f_lo) & (freqs < f_hi)
    if not np.any(sel):
        return None
    energy = float(np.mean(spec[sel]))
    return 10.0 * math.log10(energy) if energy > 0 and math.isfinite(energy) else None


def analyze_rhythmic_delay(
    dry_ref: np.ndarray,
    wet: np.ndarray,
    samplerate: int = 48000,
    *,
    bpm: float | None = None,
    subdivision: float | str = 0.75,
    target_ms: float | None = None,
    search_window_ms: float = 80.0,
    dry_attack_b_minus_a_db: float | None = None,
) -> dict:
    """TC-06 rhythmic delay analyzer: time error, first repeat, decay, spectrum, attack, and tail."""
    from scipy import signal as sp_signal

    if samplerate <= 0:
        raise ValueError("samplerate must be positive")
    x = np.asarray(dry_ref, dtype=np.float64).reshape(-1)
    y = np.asarray(wet, dtype=np.float64).reshape(-1)
    n = min(x.size, y.size)
    if n < int(0.25 * samplerate) or not (np.isfinite(x).all() and np.isfinite(y).all()):
        return {"valid": False, "reason": "insufficient_or_non_finite_audio"}
    x, y = x[:n], y[:n]
    dry_peak = float(np.max(np.abs(x)))
    if dry_peak <= 1e-6:
        return {"valid": False, "reason": "silent_dry_input"}

    resolved_target_ms = float(target_ms) if target_ms is not None else (
        target_delay_ms(bpm, subdivision) if bpm is not None else None
    )

    # 2 ms hop envelope cross-correlation via scipy.signal.correlate + find_peaks
    hop = max(1, int(round(0.002 * samplerate)))
    win = max(1, int(round(0.005 * samplerate)))
    n_frames = (n - win) // hop + 1
    if n_frames < 20:
        return {"valid": False, "reason": "insufficient_frames"}
    env_x = np.array([math.sqrt(float(np.mean(x[i * hop : i * hop + win] ** 2))) for i in range(n_frames)])
    env_y = np.array([math.sqrt(float(np.mean(y[i * hop : i * hop + win] ** 2))) for i in range(n_frames)])

    corr = sp_signal.correlate(env_y - np.mean(env_y), env_x - np.mean(env_x), mode="full")
    lags = sp_signal.correlation_lags(n_frames, n_frames, mode="full")
    pos_mask = lags >= 0
    corr = corr[pos_mask]
    lags = lags[pos_mask]
    norm = float(np.max(corr)) if corr.size else 0.0
    if norm <= 0.0:
        return {"valid": False, "reason": "zero_correlation"}
    corr = corr / norm

    min_lag_ms = 20.0
    max_lag_ms = min(2000.0, (n_frames * hop / float(samplerate)) * 1000.0 * 0.8)
    lag_ms_arr = (lags * hop / float(samplerate)) * 1000.0

    if resolved_target_ms is not None:
        lo_ms = max(min_lag_ms, resolved_target_ms - float(search_window_ms))
        hi_ms = min(max_lag_ms, resolved_target_ms + float(search_window_ms))
    else:
        lo_ms, hi_ms = min_lag_ms, max_lag_ms

    search_idx = np.flatnonzero((lag_ms_arr >= lo_ms) & (lag_ms_arr <= hi_ms))
    if search_idx.size < 3:
        return {"valid": False, "reason": "invalid_search_window"}
    sub_corr = corr[search_idx]
    peaks, _ = sp_signal.find_peaks(sub_corr, height=0.10, distance=max(1, int(round(0.020 / 0.002))))
    if peaks.size:
        best_local = int(peaks[int(np.argmax(sub_corr[peaks]))])
    else:
        best_local = int(np.argmax(sub_corr))
    best_idx = int(search_idx[best_local])
    delay_ms = float(lag_ms_arr[best_idx])
    delay_error_ms = round(delay_ms - resolved_target_ms, 2) if resolved_target_ms is not None else None

    # Locate primary active dry burst so repeat windows isolate echoes cleanly
    dry_on = np.flatnonzero(np.abs(x) >= 0.1 * dry_peak)
    t0 = int(dry_on[0]) if dry_on.size else 0
    burst_len = min(int(round(0.120 * samplerate)), max(64, int(round(0.5 * delay_ms * 1e-3 * samplerate))))
    if t0 + burst_len > n:
        burst_len = max(64, n - t0)
    dry_seg = x[t0 : t0 + burst_len]
    wet_direct_seg = y[t0 : t0 + burst_len]
    a_dry = float(np.sqrt(np.mean(dry_seg ** 2))) + 1e-12
    a_wet_direct = float(np.sqrt(np.mean(wet_direct_seg ** 2))) + 1e-12

    # Dry attack preservation (first 30 ms of direct onset)
    atk_len = min(burst_len, int(round(0.030 * samplerate)))
    atk_dry = float(np.sqrt(np.mean(x[t0 : t0 + atk_len] ** 2))) + 1e-12
    atk_wet = float(np.sqrt(np.mean(y[t0 : t0 + atk_len] ** 2))) + 1e-12
    attack_pres_db = (
        round(float(dry_attack_b_minus_a_db), 3)
        if dry_attack_b_minus_a_db is not None
        else round(20.0 * math.log10(atk_wet / atk_dry), 3)
    )

    delay_samples = int(round(delay_ms * 1e-3 * samplerate))
    repeat_amps: list[float] = []
    repeat_levels_db: list[float] = []
    first_echo_seg = np.zeros(0, dtype=np.float64)
    floor_amp = a_dry * 10.0 ** (-45.0 / 20.0)
    for k in range(1, 6):
        s_idx = t0 + k * delay_samples
        if s_idx + burst_len > n:
            break
        seg = y[s_idx : s_idx + burst_len]
        amp = float(np.sqrt(np.mean(seg ** 2))) + 1e-12
        if k > 1 and amp < floor_amp:
            break
        if k == 1:
            first_echo_seg = seg
        repeat_amps.append(amp)
        repeat_levels_db.append(round(20.0 * math.log10(amp / a_dry), 2))

    first_repeat_level_db = repeat_levels_db[0] if repeat_levels_db else None
    repeat_decays_db = [
        round(20.0 * math.log10(repeat_amps[i + 1] / repeat_amps[i]), 2)
        for i in range(len(repeat_amps) - 1)
    ]
    repeat_decay_db = round(float(np.mean(repeat_decays_db)), 2) if repeat_decays_db else None

    # Repeat spectrum delta (first echo minus dry) across low, vocal/lead (800-5kHz), and high
    repeat_spectrum = {}
    if first_echo_seg.size >= 64:
        for label, f_lo, f_hi in (
            ("low_100_400hz", 100.0, 400.0),
            ("vocal_lead_800_5000hz", 800.0, 5000.0),
            ("high_5000_12000hz", 5000.0, 12000.0),
        ):
            e_dry = _band_energy_db(dry_seg, samplerate, f_lo, f_hi)
            e_echo = _band_energy_db(first_echo_seg, samplerate, f_lo, f_hi)
            repeat_spectrum[label] = round(e_echo - e_dry, 2) if (e_dry is not None and e_echo is not None) else None

    # Echo-to-ambience ratio: energy at first echo vs mid-gap between direct and first echo
    echo_to_ambience_db = None
    if delay_samples > burst_len * 2 and t0 + delay_samples < n:
        gap_start = t0 + burst_len
        gap_end = min(n, t0 + delay_samples - burst_len // 2)
        if gap_end > gap_start + 32 and repeat_amps:
            gap_rms = float(np.sqrt(np.mean(y[gap_start:gap_end] ** 2))) + 1e-12
            echo_to_ambience_db = round(20.0 * math.log10(repeat_amps[0] / gap_rms), 2)

    # Tail duration after last active dry sample until wet drops below -40 dB of dry peak
    tail_duration_s = None
    if dry_on.size:
        last_dry = int(dry_on[-1])
        tail_sig = np.abs(y[last_dry:])
        thresh = dry_peak * 10.0 ** (-40.0 / 20.0)
        above = np.flatnonzero(tail_sig >= thresh)
        tail_duration_s = round(float(above[-1]) / float(samplerate), 3) if above.size else 0.0

    return {
        "valid": True,
        "target_delay_ms": resolved_target_ms,
        "delay_time_ms": round(delay_ms, 2),
        "delay_time_error_ms": delay_error_ms,
        "first_repeat_level_db": first_repeat_level_db,
        "repeat_decay_db": repeat_decay_db,
        "repeat_decays_db": repeat_decays_db,
        "repeat_levels_db": repeat_levels_db,
        "repeat_spectrum_delta_db": repeat_spectrum,
        "dry_attack_preservation_db": attack_pres_db,
        "echo_to_ambience_ratio_db": echo_to_ambience_db,
        "tail_duration_s": tail_duration_s,
    }
