"""Objective levels for one recording. This does not judge the tone."""

from __future__ import annotations

import math

import numpy as np

from podgoai.analyze.weighting import weighted_mae, metadata as weighting_metadata, k_spectral_db
from podgoai.analyze.note import note_report
from podgoai.analyze.attack import attack_sustain
from podgoai.analyze.transfer import (
    compute_transfer_function,
    detect_parametric_peaks,
    to_third_octave_bands,
    to_graphic_eq_10_bands,
    ISO_31_BANDS,
    ISO_10_BANDS,
)
from podgoai.analyze.distortion import analyze_harmonic_distortion, DistortionProfile
from podgoai.analyze.transient import analyze_transient_profile, TransientProfile
from podgoai.analyze.delay import analyze_delay_echo, DelayAnalysisResult
from podgoai.analyze.modulation import analyze_modulation, ModulationResult
from podgoai.analyze.tremolo import analyze_tremolo, TremoloResult
from podgoai.analyze.wah import analyze_wah_filter, WahAnalysisResult
from podgoai.analyze.pitch_shift import analyze_pitch_shift, PitchShiftResult

MEASUREMENT_VERSION = 13  # 13: waveform segment-consensus delay verification

GUITAR_BANDS = (
    ("80_250_hz", 80.0, 250.0),
    ("250_800_hz", 250.0, 800.0),
    ("800_2000_hz", 800.0, 2000.0),
    ("2000_5000_hz", 2000.0, 5000.0),
    ("5000_12000_hz", 5000.0, 12000.0),
)

# Exact POD Go 10 Band Graphic centers; octave analysis, not a filter emulation.
TONE_BANDS = tuple((str(fc).rstrip('0').rstrip('.').replace('.', 'p') + '_hz',
                    fc / math.sqrt(2), fc * math.sqrt(2)) for fc in ISO_10_BANDS)
SHAPE_SIZE = len(TONE_BANDS)
SPECTRAL_BASIS = 'podgo_graphic_10_weighted_v2'

BANDS = GUITAR_BANDS

SHAPE_EDGES = (200.0, 315.0, 500.0, 790.0, 1250.0, 2000.0, 3150.0, 5000.0)
SPECTRUM_LOW_HZ = 80.0
SPECTRUM_HIGH_HZ = 12000.0

N_FFT = 4096
HOP = 2048
ACTIVE_FLOOR_DB = 40.0
CLIP_LEVEL = 0.999


def _dbfs(amplitude: float) -> float | None:
    if amplitude <= 0:
        return None
    return round(20.0 * math.log10(amplitude), 2)


def _minus(current: float | None, reference: float | None, digits: int) -> float | None:
    if current is None or reference is None:
        return None
    return round(current - reference, digits)


def _starts_for(length: int) -> list[int]:
    if length <= 0:
        return []
    if length < N_FFT:
        return [0]
    return list(range(0, length - N_FFT + 1, HOP))


def _frames_at(data: np.ndarray, starts: list[int]) -> tuple[np.ndarray, np.ndarray]:
    window = np.hanning(N_FFT)
    specs = []
    levels = []
    for start in starts:
        frame = np.zeros(N_FFT, dtype=np.float64)
        if start < data.size:
            piece = data[start : start + N_FFT]
            frame[: piece.size] = piece
            levels.append(float(np.sqrt(np.mean(piece * piece))))
        else:
            levels.append(0.0)
        specs.append(np.abs(np.fft.rfft(frame * window)) ** 2)
    bins = N_FFT // 2 + 1
    if not specs:
        return np.zeros((0, bins), dtype=np.float64), np.zeros(0, dtype=np.float64)
    return np.stack(specs), np.asarray(levels, dtype=np.float64)


def active_mask(levels: np.ndarray) -> np.ndarray:
    """Frames within 40 dB of the peak frame. Silence keeps none."""
    loud = np.asarray(levels, dtype=np.float64).reshape(-1)
    if loud.size == 0:
        return np.zeros(0, dtype=bool)
    peak = float(loud.max())
    if peak <= 0:
        return np.zeros(loud.shape, dtype=bool)
    return loud >= peak * 10 ** (-ACTIVE_FLOOR_DB / 20.0)


def _mean_power(power: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    if power.shape[0] == 0 or not np.any(mask):
        return None
    return power[mask].mean(axis=0)


def frame_power(channel: np.ndarray, samplerate: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean power of this channel's own active frames. Silence returns zeros."""
    data = np.asarray(channel, dtype=np.float64).reshape(-1)
    freqs = np.fft.rfftfreq(N_FFT, d=1.0 / samplerate)
    power, levels = _frames_at(data, _starts_for(data.size))
    mean = _mean_power(power, active_mask(levels))
    if mean is None:
        return freqs, np.zeros(freqs.shape, dtype=np.float64)
    return freqs, mean


def centroid_hz(freqs: np.ndarray, power: np.ndarray) -> float | None:
    """Power-weighted centroid from 80 Hz to 12 kHz."""
    selected = (freqs >= SPECTRUM_LOW_HZ) & (freqs < SPECTRUM_HIGH_HZ)
    weights = np.asarray(power, dtype=np.float64)[selected]
    total = float(weights.sum())
    if total <= 0:
        return None
    return float(np.sum(freqs[selected] * weights) / total)


def centroid_log_hz(freqs: np.ndarray, power: np.ndarray) -> float | None:
    """Power-weighted log-frequency centroid from 80 Hz to 12 kHz (Octave-proportional perception)."""
    selected = (freqs >= SPECTRUM_LOW_HZ) & (freqs < SPECTRUM_HIGH_HZ)
    weights = np.asarray(power, dtype=np.float64)[selected]
    total = float(weights.sum())
    if total <= 0:
        return None
    f_sel = freqs[selected]
    log_f = np.log2(f_sel)
    mean_log = float(np.sum(log_f * weights) / total)
    return float(2.0 ** mean_log)


def tilt_db_per_octave(freqs: np.ndarray, power: np.ndarray) -> float | None:
    """Slope of band power versus log frequency, in dB per octave.

    Bins are summed on the log edges from 200 Hz to 5 kHz before the fit,
    so a dense high-frequency grid does not outweigh the lows.
    """
    centers = []
    decibels = []
    spectrum = np.asarray(power, dtype=np.float64)
    for low, high in zip(SHAPE_EDGES, SHAPE_EDGES[1:]):
        band = spectrum[(freqs >= low) & (freqs < high)]
        if band.size == 0 or float(band.sum()) <= 0:
            continue
        centers.append(math.sqrt(low * high))
        decibels.append(10.0 * math.log10(float(band.mean())))
    if len(centers) < 2:
        return None
    slope, _intercept = np.polyfit(np.log2(np.asarray(centers)), np.asarray(decibels), 1)
    return float(slope)


def band_shape_log(freqs: np.ndarray, power: np.ndarray) -> list[float] | None:
    """Seven log-band levels relative to their median. None when the band is silent."""
    energies = []
    spectrum = np.asarray(power, dtype=np.float64)
    for low, high in zip(SHAPE_EDGES, SHAPE_EDGES[1:]):
        energies.append(float(spectrum[(freqs >= low) & (freqs < high)].sum()))
    arr = np.asarray(energies)
    positive = arr[arr > 0]
    if positive.size == 0:
        return None
    ref = float(np.median(positive))
    return [float(np.log10((energy + 1e-12) / (ref + 1e-12))) for energy in arr]


def shape_distance(current: list[float] | None, reference: list[float] | None) -> float | None:
    """Common weighted ten-band distance. Legacy/missing vectors are not matches."""
    if current is None or reference is None:
        return None
    try:
        left=np.asarray(current,dtype=float);right=np.asarray(reference,dtype=float)
        if left.shape!=(SHAPE_SIZE,) or right.shape!=(SHAPE_SIZE,):return None
        result=weighted_mae(left-right)
    except (TypeError,ValueError):
        return None
    return None if result is None else round(result,4)


def _band_fractions(freqs: np.ndarray, power: np.ndarray | None) -> dict[str, float | None]:
    if power is None:
        return {name: None for name, _low, _high in BANDS}
    spectrum = np.asarray(power, dtype=np.float64)
    full = float(spectrum.sum())
    guitar = float(spectrum[(freqs >= SPECTRUM_LOW_HZ) & (freqs < SPECTRUM_HIGH_HZ)].sum())
    fractions: dict[str, float | None] = {}
    for name, low, high in GUITAR_BANDS:
        if guitar <= 0:
            fractions[name] = None
            continue
        energy = float(spectrum[(freqs >= low) & (freqs < high)].sum())
        fractions[name] = round(energy / guitar, 4)
    return fractions


def _active_rms(levels: np.ndarray, mask: np.ndarray) -> float | None:
    if levels.size == 0 or not np.any(mask):
        return None
    energy = float(np.mean(np.square(levels[mask])))
    return _dbfs(math.sqrt(energy))


def _file_levels(data: np.ndarray) -> dict:
    if data.size == 0:
        peak = 0.0
        rms = 0.0
        clips = 0
    else:
        peak = float(np.max(np.abs(data)))
        rms = float(np.sqrt(np.mean(data * data)))
        clips = int(np.count_nonzero(np.abs(data) >= CLIP_LEVEL))
    peak_dbfs = _dbfs(peak)
    rms_dbfs = _dbfs(rms)
    return {
        "samples": int(data.size),
        "peak_dbfs": peak_dbfs,
        "rms_dbfs": rms_dbfs,
        "crest_db": _minus(peak_dbfs, rms_dbfs, 2),
        "clip_samples": clips,
        "clip_ratio": 0.0 if data.size == 0 else round(clips / data.size, 6),
    }


def _graphic_10(freqs, power):
    # Require the center below Nyquist; clip the upper octave edge to the available
    # spectrum (notably 16 kHz at 44.1 kHz). Never extrapolate missing frequencies.
    result = {}
    nyquist = float(freqs[-1]) if len(freqs) else 0.
    for name, low, high in TONE_BANDS:
        mask = (freqs >= low) & (freqs < high)
        value = None if power is None or nyquist <= math.sqrt(low * high) or not np.any(mask) else float(power[mask].sum())
        result[name] = value if value is not None and value > 0 and math.isfinite(value) else None
    return result


def _spectrum_fields(freqs: np.ndarray, power: np.ndarray | None) -> dict:
    if power is None:
        center = None
        center_log = None
        tilt = None
        shape = None
    else:
        center = centroid_hz(freqs, power)
        center_log = centroid_log_hz(freqs, power)
        tilt = tilt_db_per_octave(freqs, power)
        shape = band_shape_log(freqs, power)
    graphic = _graphic_10(freqs, power)
    return {
        "spectral_basis": SPECTRAL_BASIS,
        "frequency_weighting": weighting_metadata(),
        "graphic_eq_10_centers_hz": list(ISO_10_BANDS),
        "graphic_eq_10_power": graphic,
        "k_weighted_spectral_db": k_spectral_db(freqs, power),
        "graphic_eq_10_limits_hz": {name: [low, min(high, float(freqs[-1]))]
                                    if float(freqs[-1]) > math.sqrt(low * high) else None
                                    for name, low, high in TONE_BANDS},
        "graphic_eq_10_db_reference": "FFT band power; not calibrated dBFS",
        "graphic_eq_10_db": {name: None if value is None else round(10 * math.log10(value), 4)
                             for name, value in graphic.items()},
        "centroid_hz": None if center is None else round(center, 2),
        "centroid_log_hz": None if center_log is None else round(center_log, 2),
        "band_power": {name: None if power is None else float(
            power[(freqs >= low) & (freqs < high)].sum())
            for name, low, high in GUITAR_BANDS},
        "tilt_db_per_oct": None if tilt is None else round(tilt, 2),
        "guitar_bands": _band_fractions(freqs, power),
        "bands": {name: None if value is None or not sum(v for v in graphic.values() if v is not None)
                  else round(value / sum(v for v in graphic.values() if v is not None), 4)
                  for name, value in graphic.items()},
        "shape_200_5000_log10": None if shape is None else [round(value, 4) for value in shape],
    }


def _report(
    data: np.ndarray,
    samplerate: int,
    starts: list[int],
    mask: np.ndarray,
) -> dict:
    power, levels = _frames_at(data, starts)
    if mask.shape != levels.shape:
        fitted = np.zeros(levels.shape, dtype=bool)
        count = min(mask.size, fitted.size)
        fitted[:count] = mask[:count]
        mask = fitted
    freqs = np.fft.rfftfreq(N_FFT, d=1.0 / samplerate)
    mean = _mean_power(power, mask)
    return _file_levels(data) | {
        "active_rms_dbfs": _active_rms(levels, mask),
    } | _spectrum_fields(freqs, mean)


def _shape_delta(current: dict, reference: dict) -> list[float] | None:
    """Ten octave-band B/A differences in dB with common active-RMS gain removed."""
    gain = _minus(current.get('active_rms_dbfs'), reference.get('active_rms_dbfs'), 2)
    if gain is None:
        return None
    result = []
    for name, _, _ in TONE_BANDS:
        a = reference.get('graphic_eq_10_power', {}).get(name)
        b = current.get('graphic_eq_10_power', {}).get(name)
        if a is None or b is None or a <= 0 or b <= 0:
            return None
        result.append(round(10 * math.log10(b / a) - gain, 4))
    return result


def _channel_delta(current: dict, reference: dict) -> dict:
    band_db = {}
    for name, _low, _high in GUITAR_BANDS:
        a = reference.get("band_power", {}).get(name)
        b = current.get("band_power", {}).get(name)
        band_db[name] = round(10 * math.log10(b / a), 4) if a and b and a > 0 and b > 0 else None
    gain = _minus(current["active_rms_dbfs"], reference["active_rms_dbfs"], 2)
    bands = {
        name: _minus(current["guitar_bands"][name], reference["guitar_bands"][name], 4)
        for name, _low, _high in GUITAR_BANDS
    }
    same_length = current.get("samples") == reference.get("samples")
    crest = _minus(current["crest_db"], reference["crest_db"], 2) if same_length else None
    ten_raw = {}
    for name, _, _ in TONE_BANDS:
        a = reference.get('graphic_eq_10_power', {}).get(name)
        b = current.get('graphic_eq_10_power', {}).get(name)
        ten_raw[name] = round(10 * math.log10(b / a), 4) if a and b else None
    ten_matched = {name: _minus(value, gain, 4) for name, value in ten_raw.items()}
    shape = _shape_delta(current, reference)
    return {
        "spectral_basis": SPECTRAL_BASIS,
        "frequency_weighting": weighting_metadata(),
        "graphic_eq_10_centers_hz": list(ISO_10_BANDS),
        "graphic_eq_10_delta_db": ten_raw,
        "graphic_eq_10_level_matched_db": ten_matched,
        "shape_distance_unit": "weighted_dB_MAE_10_bands",
        "k_weighted_spectral_delta_db": _minus(current.get("k_weighted_spectral_db"), reference.get("k_weighted_spectral_db"), 4),
        "measurement_version": MEASUREMENT_VERSION,
        "band_delta_db": band_db | ten_raw,
        "band_delta_level_matched_db": {name: _minus(value, gain, 4) for name, value in band_db.items()} | ten_matched,
        "rms_db": _minus(current["rms_dbfs"], reference["rms_dbfs"], 2),
        "active_rms_db": _minus(current["active_rms_dbfs"], reference["active_rms_dbfs"], 2),
        "crest_db": crest,
        "centroid_hz": _minus(current["centroid_hz"], reference["centroid_hz"], 2),
        "centroid_log_hz": _minus(current.get("centroid_log_hz"), reference.get("centroid_log_hz"), 2),
        "tilt_db_per_oct": _minus(current["tilt_db_per_oct"], reference["tilt_db_per_oct"], 2),
        "guitar_bands": bands,
        "bands": {name: _minus(current['bands'][name], reference['bands'][name], 4)
                  for name, _, _ in TONE_BANDS},
        "shape_delta": shape,
        "shape_distance": None if shape is None else round(weighted_mae(shape), 4),
        "shape_distance_unweighted": None if shape is None else round(float(np.mean(np.abs(shape))), 4),
    }


def _column(samples: np.ndarray) -> np.ndarray:
    return np.asarray(samples, dtype=np.float64).reshape(-1)


def analyze_channels(
    samples: np.ndarray,
    samplerate: int,
    previous_tone: dict | None = None,
) -> dict:
    """Levels for every channel. A two-channel file keeps the DI and tone names.

    previous_tone is accepted and ignored. A later live take is not the same
    performance, so tone_minus_previous stays null.
    """
    del previous_tone
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 2 or audio.shape[1] < 1:
        raise ValueError("expected one column per channel")
    if samplerate <= 0:
        raise ValueError("samplerate must be positive")
    if audio.shape[1] == 2:
        return analyze_stereo(audio, samplerate)
    channels = {}
    for index in range(audio.shape[1]):
        column = _column(audio[:, index])
        starts = _starts_for(column.size)
        _power, levels = _frames_at(column, starts)
        channels[str(index + 1)] = _report(column, samplerate, starts, active_mask(levels))
    return {
        "samplerate": samplerate,
        "duration_seconds": round(audio.shape[0] / samplerate, 3),
        "channels": channels,
    }


def analyze_stereo(
    samples: np.ndarray,
    samplerate: int,
    previous_tone: dict | None = None,
) -> dict:
    """Level, clipping, and band energy for DI (left) and tone (right).

    Spectral frames come from the DI. The tone uses that same mask.
    """
    del previous_tone
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 2 or audio.shape[1] != 2:
        raise ValueError("expected a stereo buffer with DI on the left and tone on the right")
    if samplerate <= 0:
        raise ValueError("samplerate must be positive")
    di = _column(audio[:, 0])
    tone = _column(audio[:, 1])
    starts = _starts_for(di.size)
    _power, levels = _frames_at(di, starts)
    mask = active_mask(levels)
    measured_di = _report(di, samplerate, starts, mask)
    measured_tone = _report(tone, samplerate, starts, mask)
    return {
        "samplerate": samplerate,
        "duration_seconds": round(audio.shape[0] / samplerate, 3),
        "channels": {"di": measured_di, "tone": measured_tone},
        "delta": {
            "tone_minus_di": _channel_delta(measured_tone, measured_di),
            "tone_minus_previous": None,
        },
    }


def compare_same_di(
    tone_a: np.ndarray,
    tone_b: np.ndarray,
    di: np.ndarray,
    samplerate: int,
    *,
    include_visqol: bool = True,
) -> dict:
    """Measure two renders of one DI. Both spectra use the DI's active frames."""
    if samplerate <= 0:
        raise ValueError("samplerate must be positive")
    dry = _column(di)
    left = _column(tone_a)
    right = _column(tone_b)
    valid = left.size == right.size and left.size >= dry.size
    if not all(np.isfinite(signal).all() for signal in (dry, left, right)):
        raise ValueError("non-finite audio")
    from podgoai.analyze.alignment import residual_delay
    initial={'a':residual_delay(dry,left,samplerate),'b':residual_delay(dry,right,samplerate)}
    shifts={key:int(row.get('lag_samples',0)) for key,row in initial.items()}
    # Correct only confident positive residual delays backed by captured tail.
    corrected=(valid and all(row['verified'] for row in initial.values()) and
               all(0 <= shift < min(left.size,right.size)-dry.size for shift in shifts.values()))
    if corrected:
        length=min(left.size-shifts['a'],right.size-shifts['b'])
        left=left[shifts['a']:shifts['a']+length]
        right=right[shifts['b']:shifts['b']+length]
    alignment={'method':'verified_envelope_delay_correction', 'before':initial,
               'correction_applied':corrected,'shift_samples':shifts if corrected else {'a':0,'b':0},
               'a':residual_delay(dry,left,samplerate),'b':residual_delay(dry,right,samplerate)}
    alignment['verified']=all(x['verified'] and abs(x.get('lag_ms',999))<=2 for x in (alignment['a'],alignment['b']))
    starts = _starts_for(dry.size)
    _power, levels = _frames_at(dry, starts)
    mask = active_mask(levels)
    measured_a = _report(left, samplerate, starts, mask)
    measured_b = _report(right, samplerate, starts, mask)
    delta = _channel_delta(measured_b, measured_a)
    attack = attack_sustain(dry, left, right, samplerate) if valid and alignment['verified'] else {
        "valid": False, "reason": "render_length_mismatch" if not valid else "signal_alignment_unverified", "events": [], "b_minus_a_db": None}
    delta["measurement_valid"] = valid
    delta["attack_sustain_db"] = attack["b_minus_a_db"]
    from podgoai.analyze.sustain_transfer import sustain_transfer
    transfer = (sustain_transfer(dry, left, right, samplerate)
                if valid and alignment["verified"] else
                {"valid": False, "reason": "alignment_or_length_unverified"})
    delta["sustain_transfer"] = transfer
    from podgoai.analyze.event_level import measure as event_level, FIELDS as EVENT_LEVEL_FIELDS
    delta['event_level'] = event_level(dry,left,right,samplerate,alignment_verified=valid and alignment['verified'])
    delta.update({name:delta['event_level'].get(name) for name in EVENT_LEVEL_FIELDS})
    delta['default_level_metric'] = 'attack_common_sustain'
    from podgoai.analyze.modal_level import window_stats
    delta['a_mode_level'] = (window_stats(left[:dry.size],right[:dry.size],samplerate)
                             if valid and alignment['verified'] else {'valid':False})
    from podgoai.analyze.perceptual import perceptual_report
    delta["perceptual"] = (
        perceptual_report(
            left,
            right,
            dry,
            samplerate,
            attack_b_minus_a_db=attack["b_minus_a_db"],
            include_visqol=include_visqol,
        )
        if valid
        else {"valid": False, "reason": "render_length_mismatch"}
    )
    if valid and min(left.size, right.size) >= 4096:
        try:
            delta['transfer_function'] = compute_transfer_function(left, right, samplerate)
        except Exception:
            delta['transfer_function'] = None
        try:
            delta['distortion'] = analyze_harmonic_distortion(right, samplerate)
        except Exception:
            delta['distortion'] = None
        try:
            delta['transient'] = analyze_transient_profile(right, samplerate)
        except Exception:
            delta['transient'] = None
        try:
            from podgoai.analyze.reverb import analyze_reverb
            delta['reverb'] = analyze_reverb(left, right, samplerate)
        except Exception:
            delta['reverb'] = None
    else:
        delta['transfer_function'] = None
        delta['distortion'] = None
        delta['transient'] = None
        delta['reverb'] = None
    return {
        "measurement_version": MEASUREMENT_VERSION,
        "alignment": alignment,
        "attack_sustain": attack,
        "tone_a": measured_a,
        "tone_b": measured_b,
        "note": note_report(dry, left, right, samplerate),
        "tone_b_minus_a": delta,
    }



def spectral_statistics(audio, samplerate):
    """Per-file spectral diagnostics on its own active FFT frames; no audio I/O."""
    data=np.asarray(audio,dtype=float).reshape(-1)
    if samplerate<=0 or not data.size or not np.isfinite(data).all():
        raise ValueError('invalid spectrum input')
    power,levels=_frames_at(data,_starts_for(data.size))
    mask=active_mask(levels)
    freqs=np.fft.rfftfreq(N_FFT,1./samplerate)
    return _spectrum_fields(freqs,_mean_power(power,mask)) | {
        'samplerate':samplerate, 'active_fft_frames':int(mask.sum()),
        'active_policy':'own FFT frames within 40dB of peak; not the 10ms active-RMS mask'}
