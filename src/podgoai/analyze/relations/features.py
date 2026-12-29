"""Common features of one signal: level distribution, segment spectra, resonance peaks.

Invalid values are None with a reason. Metrics describe the signal only; they
never decide whether a tone is good.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, welch

from podgoai.analyze import ACTIVE_FLOOR_DB, N_FFT, TONE_BANDS, _frames_at, _starts_for, active_mask, centroid_hz
from podgoai.analyze.event_level import _voiced_end, di_onsets

LEVEL_WINDOW_MS = 10.0
MIN_LEVEL_WINDOWS = 10
ATTACK_MS = 50.0
MIN_SUSTAIN_MS = 50.0
SEGMENT_NFFT = 4096
RESONANCE_LOW_HZ = 80.0
RESONANCE_HIGH_HZ = 10000.0
RESONANCE_CELLS_PER_OCTAVE = 48
RESONANCE_BASELINE_OCTAVES = 1.0
RESONANCE_MIN_EXCESS_DB = 6.0
RESONANCE_MAX_PEAKS = 8
MIN_ACTIVE_FRAMES = 4
MIN_NOTE_COVERAGE = 3
MAX_INFORMATIVE_CHANCE = 0.4
MIN_DI_RELATIVE_EXCESS_DB = 3.0
POWER_REFERENCE = "mean-square power dB re 1.0 full scale squared; a full-scale sine is -3.01 dB"


def _signal(audio) -> np.ndarray:
    data = np.asarray(audio, dtype=np.float64)
    if data.ndim == 2:
        raise ValueError("pass one channel; take files hold DI and tone, not a stereo image")
    data = data.reshape(-1)
    if not np.isfinite(data).all():
        raise ValueError("non-finite audio")
    return data


def _db(power: float | None, digits: int = 2) -> float | None:
    if power is None or not math.isfinite(power) or power <= 0:
        return None
    return round(10.0 * math.log10(power), digits)


def _invalid(reason: str, **fields) -> dict:
    return {"valid": False, "reason": reason, **fields}


def window_levels_db(signal, rate: int, window_ms: float = LEVEL_WINDOW_MS) -> tuple[np.ndarray, int]:
    """RMS dBFS of consecutive windows including the final partial one; exact zero is -inf."""
    data = _signal(signal)
    size = max(1, round(rate * window_ms / 1000.0))
    if not data.size:
        return np.zeros(0), size
    padded = np.zeros(math.ceil(data.size / size) * size)
    padded[: data.size] = data * data
    counts = np.full(padded.size // size, size, dtype=np.float64)
    counts[-1] = data.size - size * (counts.size - 1)
    power = padded.reshape(-1, size).sum(axis=1) / counts
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(power), size


def level_distribution(signal, rate: int, *, reference=None, window_ms: float = LEVEL_WINDOW_MS,
                       floor_db: float = ACTIVE_FLOOR_DB) -> dict:
    """P10/P50/P90 of active 10 ms RMS windows and their P90-P10 spread.

    Active means within `floor_db` of the loudest window of the signal itself,
    or of `reference` when given: an output measured on its DI's active windows
    compares the same playing in both, instead of adding the output's own
    noise or tail windows. Exact digital zero (for example gated silence) is
    counted separately and never enters the percentiles.
    """
    if rate <= 0:
        raise ValueError("rate must be positive")
    levels, _size = window_levels_db(signal, rate, window_ms)
    selector = levels if reference is None else window_levels_db(reference, rate, window_ms)[0]
    n = min(levels.size, selector.size)
    levels, selector = levels[:n], selector[:n]
    base = {"window_ms": window_ms, "active_floor_db_below_peak": floor_db,
            "active_source": "own" if reference is None else "reference",
            "total_windows": int(n), "unit": "dBFS RMS",
            "p10_dbfs": None, "p50_dbfs": None, "p90_dbfs": None, "dynamic_range_db": None}
    finite = np.isfinite(levels)
    base["digital_zero_windows"] = int(n - finite.sum())
    chosen = np.isfinite(selector)
    if not chosen.any() or not finite.any():
        return {**base, "valid": False, "reason": "silent_signal" if not finite.any() else "silent_reference",
                "active_windows": 0, "peak_window_dbfs": None}
    window = chosen & (selector >= float(selector[chosen].max()) - floor_db)
    active = levels[window & finite]
    base.update(active_windows=int(active.size), peak_window_dbfs=round(float(levels[finite].max()), 2))
    if reference is not None:
        base["zero_windows_in_reference_active"] = int((window & ~finite).sum())
    if active.size < MIN_LEVEL_WINDOWS:
        return {**base, "valid": False, "reason": "too_few_active_windows"}
    p10, p50, p90 = (float(np.percentile(active, q)) for q in (10, 50, 90))
    return {**base, "valid": True, "reason": None, "p10_dbfs": round(p10, 2), "p50_dbfs": round(p50, 2),
            "p90_dbfs": round(p90, 2), "dynamic_range_db": round(p90 - p10, 2)}


def band_powers(freqs: np.ndarray, density: np.ndarray, df: float) -> dict[str, float | None]:
    """Mean-square power in each POD Go 10-band octave; bands above Nyquist are None."""
    nyquist = float(freqs[-1])
    result = {}
    for name, low, high in TONE_BANDS:
        mask = (freqs >= low) & (freqs < high)
        value = float(density[mask].sum() * df) if np.any(mask) and nyquist > math.sqrt(low * high) else None
        result[name] = value if value is not None and value > 0 else None
    return result


def _spectrum(pieces: list[np.ndarray], rate: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Length-weighted mean Welch density over segments, all on one FFT grid."""
    total = None
    weight = 0
    freqs = None
    for piece in pieces:
        if piece.size < 2:
            continue
        freqs, density = welch(piece, rate, window="hann", nperseg=min(piece.size, SEGMENT_NFFT),
                               nfft=SEGMENT_NFFT, scaling="density")
        total = density * piece.size if total is None else total + density * piece.size
        weight += piece.size
    if total is None or not weight:
        return None
    return freqs, total / weight


def unresolved_bands(window_ms: float) -> list[str]:
    """Octave bands narrower than a Hann main lobe (4/T) for this window length."""
    lobe = 4.0 / (window_ms / 1000.0)
    return [name for name, low, high in TONE_BANDS if high - low < lobe]


def _spectrum_summary(pieces: list[np.ndarray], rate: int, hide: list[str] = ()) -> dict:
    spectrum = _spectrum(pieces, rate)
    if spectrum is None:
        return {"graphic_eq_10_db": None, "shape_db": None, "total_db": None, "centroid_hz": None}
    freqs, density = spectrum
    bands = band_powers(freqs, density, float(freqs[1] - freqs[0]))
    bands = {k: None if k in hide else v for k, v in bands.items()}
    present = [v for v in bands.values() if v is not None]
    total = sum(present) if present else None
    center = centroid_hz(freqs, density)
    return {
        "graphic_eq_10_db": {k: _db(v) for k, v in bands.items()},
        "shape_db": {k: None if v is None or not total else _db(v / total) for k, v in bands.items()},
        "total_db": _db(total),
        "centroid_hz": None if center is None else round(center, 1),
    }


def event_segments(signals: list[np.ndarray], rate: int, onsets: list[int] | None = None,
                   attack_ms: float = ATTACK_MS) -> tuple[list[dict], list[dict]]:
    """Attack and common sustain windows per onset, shared by every signal given.

    Onsets default to the first signal's own. The sustain ends where the
    quietest signal's own event falls 30 dB below its first 30 ms, capped by
    the next onset, so paired signals use identical windows.
    """
    first = signals[0]
    events = di_onsets(first, rate) if onsets is None else list(onsets)
    hop = max(1, round(0.01 * rate))
    attack_len = max(1, round(attack_ms / 1000.0 * rate))
    minimum = max(1, round(MIN_SUSTAIN_MS / 1000.0 * rate))
    length = min(s.size for s in signals)
    rows, skipped = [], []
    for index, start in enumerate(events):
        limit = min(length, events[index + 1] if index + 1 < len(events) else length)
        attack_end = start + attack_len
        if limit < attack_end + minimum:
            skipped.append({"start_sample": int(start), "reason": "event_too_short"})
            continue
        ends = [_voiced_end(s, start, limit, round(0.03 * rate), hop) for s in signals]
        if any(end is None for end in ends):
            skipped.append({"start_sample": int(start), "reason": "silent_event"})
            continue
        end = min(ends)
        if end < attack_end + minimum:
            skipped.append({"start_sample": int(start), "reason": "insufficient_common_sustain"})
            continue
        rows.append({"start_sample": int(start), "attack_end_sample": int(attack_end), "sustain_end_sample": int(end)})
    return rows, skipped


def segment_spectra(signal, rate: int, onsets: list[int] | None = None, *, attack_ms: float = ATTACK_MS) -> dict:
    """10-band spectra of the attack window and of the sustain after it.

    Onsets default to the signal's own; pass DI onsets for a reamped output.
    sustain_minus_attack_shape_db compares level-normalised shapes, so it
    separates pick attack from body tone independent of loudness.
    """
    if rate <= 0:
        raise ValueError("rate must be positive")
    data = _signal(signal)
    rows, skipped = event_segments([data], rate, onsets, attack_ms)
    hide = unresolved_bands(attack_ms)
    base = {"attack_window_ms": attack_ms, "frequency_resolution_hz": round(1000.0 / attack_ms, 1),
            "unresolved_bands": hide, "events_used": len(rows), "events_skipped": len(skipped),
            "power_reference": POWER_REFERENCE, "attack": None, "sustain": None,
            "sustain_minus_attack_shape_db": None, "sustain_minus_attack_level_db": None}
    if not rows:
        return {**base, "valid": False, "reason": "no_valid_events"}
    attack = _spectrum_summary([data[r["start_sample"]:r["attack_end_sample"]] for r in rows], rate, hide)
    sustain = _spectrum_summary([data[r["attack_end_sample"]:r["sustain_end_sample"]] for r in rows], rate, hide)
    return {**base, "valid": True, "reason": None, "attack": attack, "sustain": sustain,
            "sustain_minus_attack_shape_db": shape_difference(sustain["shape_db"], attack["shape_db"]),
            "sustain_minus_attack_level_db": _minus(sustain["total_db"], attack["total_db"])}


def _minus(current, reference, digits: int = 2):
    if current is None or reference is None:
        return None
    return round(current - reference, digits)


def shape_difference(current: dict | None, reference: dict | None) -> dict | None:
    if current is None or reference is None:
        return None
    return {k: _minus(current.get(k), reference.get(k)) for k in current}


def _log_grid(freqs: np.ndarray, power: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean power per log-frequency cell; cells narrower than a bin are interpolated."""
    high = min(RESONANCE_HIGH_HZ, rate / 2 * 0.95)
    count = int(math.log2(high / RESONANCE_LOW_HZ) * RESONANCE_CELLS_PER_OCTAVE)
    edges = RESONANCE_LOW_HZ * 2 ** (np.arange(count + 1) / RESONANCE_CELLS_PER_OCTAVE)
    centers = np.sqrt(edges[:-1] * edges[1:])
    index = np.searchsorted(freqs, edges)
    rows = np.atleast_2d(power)
    cumulative = np.concatenate([np.zeros((rows.shape[0], 1)), np.cumsum(rows, axis=1)], axis=1)
    counts = index[1:] - index[:-1]
    sums = cumulative[:, index[1:]] - cumulative[:, index[:-1]]
    interp = np.stack([np.interp(centers, freqs, row) for row in rows])
    mean = np.where(counts > 0, sums / np.maximum(counts, 1), interp)
    return centers, mean.reshape(power.shape[:-1] + (centers.size,))


def _excess_db(cells: np.ndarray) -> np.ndarray:
    """Level above the running one-octave median, in dB."""
    width = int(RESONANCE_CELLS_PER_OCTAVE * RESONANCE_BASELINE_OCTAVES) | 1
    db = 10.0 * np.log10(np.maximum(cells, 1e-30))
    size = (1, width) if db.ndim == 2 else width
    return db - median_filter(db, size=size, mode="nearest")


def _frame_f0(track: dict | None, times: np.ndarray) -> np.ndarray | None:
    """Nearest f0 of the track at each time; NaN when unvoiced or more than one track hop away."""
    if not track or not track.get("valid"):
        return None
    t, f0 = np.asarray(track["times_s"]), np.asarray(track["f0_hz"], dtype=float)
    if not t.size:
        return None
    index = np.clip(np.searchsorted(t, times), 1, t.size - 1)
    index = np.where(np.abs(t[index - 1] - times) < np.abs(t[index] - times), index - 1, index)
    step = float(t[1] - t[0]) if t.size > 1 else 0.0
    return np.where(np.abs(t[index] - times) <= step, f0[index], np.nan)


def _note_relation(freq: float, near: np.ndarray, f0: np.ndarray, threshold: float) -> dict:
    """How a peak relates to the played notes in the frames where it stands out."""
    voiced = np.isfinite(f0)
    hit = near >= threshold
    played = {int(round(12 * math.log2(f / 440.0))) for f in f0[voiced]}
    frames = hit & voiced
    if not frames.any():
        return {"note_coverage": 0, "notes_played": len(played), "harmonic_overlap": None, "chance_overlap": None}
    pitches = f0[frames]
    k = np.maximum(np.round(freq / pitches), 1)
    tol = np.minimum(0.03 * freq, 0.25 * pitches)
    return {"note_coverage": len({int(round(12 * math.log2(f / 440.0))) for f in pitches}),
            "notes_played": len(played),
            "harmonic_overlap": round(float(np.mean(np.abs(freq - k * pitches) <= tol)), 3),
            "chance_overlap": round(float(np.median(np.minimum(1.0, 2 * tol / pitches))), 3)}


def _fixed_candidate(row: dict) -> bool | None:
    """True/False screening, or None when the pitch data cannot separate resonance from harmonics."""
    if not row["notes_played"]:
        return None
    spread = row["note_coverage"] >= MIN_NOTE_COVERAGE and row["persistence"] >= 0.5
    if row["di_relative_excess_db"] is not None:
        return bool(spread and row["di_relative_excess_db"] >= MIN_DI_RELATIVE_EXCESS_DB)
    overlap, chance = row["harmonic_overlap"], row["chance_overlap"]
    if overlap is None or chance is None or chance >= MAX_INFORMATIVE_CHANCE:
        return None
    return bool(spread and overlap <= chance + 0.5 * (1.0 - chance))


def resonance_peaks(signal, rate: int, *, min_excess_db: float = RESONANCE_MIN_EXCESS_DB,
                    max_peaks: int = RESONANCE_MAX_PEAKS, track: dict | None = None, reference=None) -> dict:
    """Frequencies standing out of the long-term spectrum and how often they persist.

    excess_db is the peak's level above the surrounding one-octave median of the
    active-frame mean spectrum. persistence is the share of active frames whose
    own spectrum shows the same cell (±1) at least min_excess_db above its
    surroundings; a fixed resonance persists across notes, a single note's
    harmonic does not.

    With an f0 track (timbre.f0_track, normally of the DI) each peak also gets
    note_coverage (distinct semitones played while it stands out), harmonic_overlap
    (share of those frames where it sits on a harmonic of the played f0) and
    chance_overlap (the share expected for an unrelated frequency). With the
    aligned DI as reference, di_relative_excess_db is the output excess minus the
    DI excess at that frequency on the same frames. fixed_resonance_candidate is
    a screening flag requiring at least 3 notes and persistence >= 0.5, plus:
    with a DI, at least 3 dB more excess than the DI (the processing raised
    it); without one, harmonic overlap closer to chance than to 1. A resonance
    boosts whichever harmonics fall into it, so overlap alone stays high in
    harmonic-rich playing. It is None when no played pitch was found or, without
    a DI, chance overlap is 0.4 or more.
    """
    if rate <= 0:
        raise ValueError("rate must be positive")
    data = _signal(signal)
    starts = _starts_for(data.size)
    power, levels = _frames_at(data, starts)
    mask = active_mask(levels)
    base = {"method": "one-octave running-median excess on 48 cells/octave", "fft_size": N_FFT,
            "min_excess_db": min_excess_db, "range_hz": [RESONANCE_LOW_HZ, RESONANCE_HIGH_HZ],
            "active_frames": int(mask.sum()), "peaks": []}
    if int(mask.sum()) < MIN_ACTIVE_FRAMES:
        return {**base, "valid": False, "reason": "too_few_active_frames"}
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / rate)
    centers, frames = _log_grid(freqs, power[mask], rate)
    mean = frames.mean(axis=0)
    excess = _excess_db(mean)
    frame_excess = _excess_db(frames)
    found, props = find_peaks(excess, height=min_excess_db, distance=RESONANCE_CELLS_PER_OCTAVE // 6)
    order = np.argsort(props["peak_heights"])[::-1][:max_peaks]
    db = 10.0 * np.log10(np.maximum(mean, 1e-30))
    times = (np.asarray(starts)[mask] + N_FFT / 2) / rate
    f0 = _frame_f0(track, times)
    di_excess = None
    if reference is not None:
        ref = _signal(reference)
        ref_power, _ = _frames_at(np.pad(ref, (0, max(0, data.size - ref.size)))[:data.size], starts)
        di_excess = _excess_db(_log_grid(freqs, ref_power[mask], rate)[1].mean(axis=0))
    peaks = []
    for i in sorted(found[order]):
        lo, hi = i, i
        while lo > 0 and db[lo - 1] > db[i] - 3.0:
            lo -= 1
        while hi < db.size - 1 and db[hi + 1] > db[i] - 3.0:
            hi += 1
        near = frame_excess[:, max(0, i - 1):i + 2].max(axis=1)
        row = {"freq_hz": round(float(centers[i]), 1), "excess_db": round(float(excess[i]), 2),
               "bandwidth_hz": round(float(centers[hi] * 2 ** (0.5 / RESONANCE_CELLS_PER_OCTAVE)
                                           - centers[lo] * 2 ** (-0.5 / RESONANCE_CELLS_PER_OCTAVE)), 1),
               "persistence": round(float(np.mean(near >= min_excess_db)), 3),
               "di_relative_excess_db": None if di_excess is None else round(float(excess[i] - di_excess[i]), 2)}
        if f0 is not None:
            row.update(_note_relation(float(centers[i]), near, f0, min_excess_db))
            row["fixed_resonance_candidate"] = _fixed_candidate(row)
        peaks.append(row)
    note_reason = None if f0 is not None else ("no_f0_track" if track is None else track.get("reason"))
    return {**base, "valid": True, "reason": None, "note_reason": note_reason, "peaks": peaks}
