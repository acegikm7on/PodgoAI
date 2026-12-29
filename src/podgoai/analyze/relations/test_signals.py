"""Generated test inputs and their analysis: sweep, sine, two-tone, burst and impulse.

Each signal starts with LEAD_S of digital silence so the output's own noise
before the stimulus can be measured. Levels are peak dBFS of the generated
input. Analysis expects the output already aligned to the generated input (a
measured capture with its stored delay removed). Values describe the chain's
response to this stimulus; they do not judge tone quality.
"""
from __future__ import annotations

import math

import numpy as np

RATE = 48000
LEAD_S = 1.0
FADE_MS = 20.0
MAX_SECONDS = 60.0
MAX_HARMONIC = 10

# kind -> parameter -> (default, minimum, maximum); None bounds are filled from the rate.
SIGNALS = {
    "sweep": {"f0": (20.0, 10.0, 1000.0), "f1": (20000.0, 1000.0, None), "seconds": (8.0, 1.0, 30.0),
              "level_db": (-18.0, -60.0, -1.0)},
    "sine": {"freq": (1000.0, 20.0, None), "seconds": (3.0, 0.5, 30.0), "level_db": (-18.0, -60.0, -1.0)},
    "twotone": {"f1": (60.0, 20.0, None), "f2": (7000.0, 20.0, None), "ratio_db": (-12.0, -40.0, 0.0),
                "seconds": (3.0, 0.5, 30.0), "level_db": (-18.0, -60.0, -1.0)},
    "burst": {"freq": (1000.0, 20.0, None), "burst_ms": (10.0, 1.0, 200.0), "period_s": (1.5, 0.2, 10.0),
              "count": (4, 1, 32), "level_db": (-18.0, -60.0, -1.0)},
    "impulse": {"period_s": (1.5, 0.2, 10.0), "count": (4, 1, 32), "level_db": (-24.0, -60.0, -1.0)},
}
INTEGER_PARAMS = {"count"}


def _round(value, digits=2):
    return None if value is None or not math.isfinite(value) else round(float(value), digits) + 0.0


def _db(power):
    return 10.0 * math.log10(power) if power and power > 0 else None


def normalize(kind: str, params: dict | None = None, rate: int = RATE) -> dict:
    """Full parameter set with defaults; raises ValueError outside the bounds."""
    if kind not in SIGNALS:
        raise ValueError(f"test signal must be one of {', '.join(SIGNALS)}")
    params = dict(params or {})
    unknown = set(params) - set(SIGNALS[kind])
    if unknown:
        raise ValueError(f"{kind} does not take {', '.join(sorted(unknown))}")
    nyquist = 0.45 * rate
    out = {}
    for name, (default, low, high) in SIGNALS[kind].items():
        value = params.get(name, default)
        try:
            value = int(value) if name in INTEGER_PARAMS else float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{kind} {name} must be a number") from None
        if name in INTEGER_PARAMS and float(params.get(name, default)) != value:
            raise ValueError(f"{kind} {name} must be an integer")
        high = nyquist if high is None else high
        if not (math.isfinite(value) and low <= value <= high):
            raise ValueError(f"{kind} {name} must be within {low:g}..{high:g}")
        out[name] = value
    if kind == "sweep" and out["f1"] <= out["f0"] * 2:
        raise ValueError("sweep f1 must be more than twice f0")
    if kind == "twotone" and out["f1"] == out["f2"]:
        raise ValueError("twotone needs two different frequencies")
    if duration(kind, out) > MAX_SECONDS:
        raise ValueError(f"test signal longer than {MAX_SECONDS:g} s")
    return out


def duration(kind: str, p: dict) -> float:
    body = p["count"] * p["period_s"] if kind in ("burst", "impulse") else p["seconds"]
    return LEAD_S + body


def _fade(x: np.ndarray, rate: int) -> np.ndarray:
    n = min(int(FADE_MS / 1000.0 * rate), x.size // 2)
    if n > 0:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n))
        x[:n] *= ramp
        x[-n:] *= ramp[::-1]
    return x


def _sweep(p: dict, rate: int) -> np.ndarray:
    t = np.arange(int(p["seconds"] * rate)) / rate
    r = math.log(p["f1"] / p["f0"])
    return np.sin(2 * np.pi * p["f0"] * p["seconds"] / r * (np.exp(t * r / p["seconds"]) - 1.0))


def generate(kind: str, params: dict | None = None, rate: int = RATE) -> np.ndarray:
    """float32 mono input: LEAD_S silence, then the stimulus at level_db peak."""
    p = normalize(kind, params, rate)
    peak = 10 ** (p["level_db"] / 20.0)
    if kind == "sweep":
        body = _fade(_sweep(p, rate), rate)
    elif kind == "sine":
        t = np.arange(int(p["seconds"] * rate)) / rate
        body = _fade(np.sin(2 * np.pi * p["freq"] * t), rate)
    elif kind == "twotone":
        t = np.arange(int(p["seconds"] * rate)) / rate
        body = np.sin(2 * np.pi * p["f1"] * t) + 10 ** (p["ratio_db"] / 20.0) * np.sin(2 * np.pi * p["f2"] * t)
        body = _fade(body, rate)
    else:
        period = int(p["period_s"] * rate)
        body = np.zeros(period * p["count"])
        if kind == "impulse":
            body[::period] = 1.0
        else:
            n = max(1, int(p["burst_ms"] / 1000.0 * rate))
            tone = np.sin(2 * np.pi * p["freq"] * np.arange(n) / rate) * np.hanning(n)
            for start in range(0, body.size, period):
                body[start:start + n] = tone
    body = body / max(float(np.max(np.abs(body))), 1e-12) * peak
    return np.concatenate([np.zeros(int(LEAD_S * rate)), body]).astype(np.float32)


def _lead_noise(output: np.ndarray, rate: int) -> dict:
    """The chain's own noise during the silent lead (from 0.1 s): floor, 4-12 kHz hiss and mains hum."""
    from scipy.signal import welch
    from podgoai.analyze.relations.noise import HISS_BAND_HZ, WELCH_NFFT, _hum
    lead = output[int(0.1 * rate):int(LEAD_S * rate)]
    out = {"seconds": _round(lead.size / rate), "floor_dbfs": None, "hiss_dbfs": None, "hum": None,
           "digital_zero": bool(lead.size) and not np.any(lead)}
    if not lead.size or out["digital_zero"]:
        return out
    out["floor_dbfs"] = _round(_db(float(np.mean(lead * lead))))
    freqs, psd = welch(lead, rate, window="hann", nperseg=min(WELCH_NFFT, lead.size))
    band = (freqs >= HISS_BAND_HZ[0]) & (freqs < min(HISS_BAND_HZ[1], rate / 2))
    out["hiss_dbfs"] = _round(_db(float(np.sum(psd[band]) * (freqs[1] - freqs[0]))))
    out["hum"] = _hum(freqs, psd) if lead.size >= WELCH_NFFT else None
    return out


def _band_power(spectrum: np.ndarray, df: float, freq: float, half_bins: int = 4) -> float:
    centre = int(round(freq / df))
    return float(spectrum[max(centre - half_bins, 0):centre + half_bins + 1].sum())


def _steady_spectrum(x: np.ndarray, rate: int, p: dict) -> tuple[np.ndarray, float]:
    """One-sided power spectrum of the steady part, scaled so bins sum to mean power."""
    start = int((LEAD_S + 0.25) * rate)
    stop = int((LEAD_S + p["seconds"]) * rate) - int(FADE_MS / 1000.0 * rate)
    seg = x[start:stop]
    window = np.blackman(seg.size)
    spectrum = np.abs(np.fft.rfft(seg * window)) ** 2 * 2.0 / (seg.size * float(np.sum(window ** 2)))
    return spectrum, rate / seg.size


def analyze_sine(output, rate: int, params: dict | None = None) -> dict:
    """Gain at the test frequency, H1..H10 relative to H1, THD and THD+N."""
    p = normalize("sine", params, rate)
    x = np.asarray(output, dtype=np.float64).reshape(-1)
    if x.size < int(duration("sine", p) * rate):
        return {"valid": False, "reason": "output_shorter_than_stimulus"}
    spectrum, df = _steady_spectrum(x, rate, p)
    powers = [(_band_power(spectrum, df, k * p["freq"]) if k * p["freq"] < 0.45 * rate else None)
              for k in range(1, MAX_HARMONIC + 1)]
    h1 = powers[0]
    if not h1 or h1 <= 0:
        return {"valid": False, "reason": "no_output_at_test_frequency", "lead_noise": _lead_noise(x, rate)}
    harm = sum(v for v in powers[1:] if v)
    band = (np.arange(spectrum.size) * df >= 20.0) & (np.arange(spectrum.size) * df <= min(20000.0, 0.45 * rate))
    noise_and_harm = float(spectrum[band].sum()) - h1
    input_power = 10 ** (p["level_db"] / 10.0) / 2.0
    return {"valid": True, "reason": None, "freq_hz": p["freq"],
            "output_dbfs": _round(_db(h1 * 2.0)), "gain_db": _round(_db(h1 / input_power)),
            "harmonic_db": [None if v is None else _round(_db(v / h1)) for v in powers],
            "thd_percent": _round(100.0 * math.sqrt(harm / h1), 3),
            "thd_n_percent": _round(100.0 * math.sqrt(max(noise_and_harm, 0.0) / h1), 3),
            "lead_noise": _lead_noise(x, rate),
            "definitions": {"thd_percent": "sqrt(H2..H10 power / H1 power)",
                            "thd_n_percent": "sqrt(20 Hz-20 kHz power outside H1 / H1 power)"}}


def _products(f1: float, f2: float, rate: int) -> list[dict]:
    rows = []
    for order, label, freq in ((2, "f2-f1", f2 - f1), (2, "f1+f2", f1 + f2), (3, "2f1-f2", 2 * f1 - f2),
                               (3, "2f2-f1", 2 * f2 - f1), (3, "2f1+f2", 2 * f1 + f2), (3, "2f2+f1", 2 * f2 + f1),
                               (3, "f2-2f1", f2 - 2 * f1), (3, "f2+2f1", f2 + 2 * f1)):
        freq = abs(freq)
        if 10.0 < freq < 0.45 * rate:
            rows.append({"order": order, "label": label, "freq_hz": _round(freq, 1)})
    return rows


def analyze_twotone(output, rate: int, params: dict | None = None) -> dict:
    """Intermodulation products of orders 2 and 3 relative to the f2 tone; IMD percent over them.

    Products that fall within 4 bins of a tone or of a harmonic of either tone
    are reported as None, since their power cannot be separated.
    """
    p = normalize("twotone", params, rate)
    x = np.asarray(output, dtype=np.float64).reshape(-1)
    if x.size < int(duration("twotone", p) * rate):
        return {"valid": False, "reason": "output_shorter_than_stimulus"}
    spectrum, df = _steady_spectrum(x, rate, p)
    tone1, tone2 = _band_power(spectrum, df, p["f1"]), _band_power(spectrum, df, p["f2"])
    if tone2 <= 0 or tone1 <= 0:
        return {"valid": False, "reason": "no_output_at_test_frequencies"}
    occupied = [k * f for f in (p["f1"], p["f2"]) for k in range(1, MAX_HARMONIC + 1)]
    rows, total = [], 0.0
    for row in _products(p["f1"], p["f2"], rate):
        clash = any(abs(row["freq_hz"] - f) <= 4 * df for f in occupied)
        power = None if clash else _band_power(spectrum, df, row["freq_hz"])
        if power:
            total += power
        rows.append({**row, "level_db": None if not power else _round(_db(power / tone2))})
    return {"valid": True, "reason": None, "f1_hz": p["f1"], "f2_hz": p["f2"],
            "tone_ratio_db": _round(_db(tone2 / tone1)), "input_ratio_db": p["ratio_db"],
            "products": rows, "imd_percent": _round(100.0 * math.sqrt(total / tone2), 3),
            "lead_noise": _lead_noise(x, rate),
            "definitions": {"level_db": "product power over f2 tone power",
                            "imd_percent": "sqrt(sum of separable product powers / f2 power)"}}


OCTAVE_CENTERS = (31.25, 62.5, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0)


def _band_taper(freqs: np.ndarray, f0: float, f1: float) -> np.ndarray:
    """1 inside f0..f1, raised-cosine to 0 over half an octave outside; limits deconvolution ringing."""
    with np.errstate(divide="ignore"):
        octaves = np.log2(np.maximum(freqs, 1e-9))
    below = np.clip((octaves - (math.log2(f0) - 0.5)) / 0.5, 0.0, 1.0)
    above = np.clip(((math.log2(f1) + 0.5) - octaves) / 0.5, 0.0, 1.0)
    return (0.5 - 0.5 * np.cos(np.pi * below)) * (0.5 - 0.5 * np.cos(np.pi * above))


def _edge_taper(before: int, after: int) -> np.ndarray:
    taper = np.ones(before + after)
    if before:
        taper[:before] = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, before))
    fade = max(1, after // 10)
    taper[-fade:] = np.linspace(1.0, 0.0, fade)
    return taper


def analyze_sweep(output, rate: int, params: dict | None = None) -> dict:
    """Deconvolved linear response and harmonic distortion of an exponential sweep.

    The impulse response comes from regularised spectral division by the
    stimulus, band-limited to f0..f1 with half-octave raised-cosine edges. Its
    main peak gives the residual latency; the linear part (up to 50 ms before
    and 0.5 s after the peak, clear of the second harmonic's response) gives
    the gain per octave band fully inside f0..f1.
    Harmonic k appears ln(k)/ln(f1/f0) * seconds before the peak. harmonic_db
    gives, per input octave, the median of |H_k(k*f)| / |H_1(f)| in dB: the
    k-th harmonic relative to the fundamental for an input near that octave,
    comparable with a sine test there. Octaves whose input is below f0*sqrt(2)
    or whose k-th harmonic reaches f1/sqrt(2) are None, since the stimulus
    edges distort the division there.
    """
    p = normalize("sweep", params, rate)
    y = np.asarray(output, dtype=np.float64).reshape(-1)
    x = generate("sweep", p, rate).astype(np.float64)
    if y.size < x.size:
        return {"valid": False, "reason": "output_shorter_than_stimulus"}
    n = 1 << int(math.ceil(math.log2(y.size + x.size)))
    X, Y = np.fft.rfft(x, n), np.fft.rfft(y, n)
    freqs = np.fft.rfftfreq(n, 1.0 / rate)
    band = (freqs >= p["f0"]) & (freqs <= p["f1"])
    eps = 1e-6 * float(np.max(np.abs(X[band]) ** 2))
    H = Y * np.conj(X) / (np.abs(X) ** 2 + eps) * _band_taper(freqs, p["f0"], p["f1"])
    ir = np.fft.irfft(H, n)
    peak = int(np.argmax(np.abs(ir[:n // 2])))
    r = math.log(p["f1"] / p["f0"])
    delays = {k: int(round(p["seconds"] * math.log(k) / r * rate)) for k in range(2, 7)}
    pre = int(min(0.05 * rate, 0.3 * delays[2]))
    length = min(int(0.5 * rate), int(0.6 * delays[2]))
    linear = np.roll(ir, -(peak - pre))[:pre + length]
    taper = np.ones(linear.size)
    taper[:pre] = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, pre))
    fade = max(1, length // 10)
    taper[-fade:] = np.linspace(1.0, 0.0, fade)
    linear = linear * taper
    lin_energy = float(np.sum(linear * linear))
    if lin_energy <= 0:
        return {"valid": False, "reason": "no_linear_response"}
    spectrum = np.abs(np.fft.rfft(linear, n)) ** 2
    f = np.fft.rfftfreq(n, 1.0 / rate)
    gains = {}
    for centre in OCTAVE_CENTERS:
        lo, hi = centre / math.sqrt(2), centre * math.sqrt(2)
        inside = (f >= max(lo, p["f0"])) & (f < min(hi, p["f1"]))
        full = lo >= p["f0"] and hi <= p["f1"]
        gains[f"{centre:g}_hz"] = _round(_db(float(np.mean(spectrum[inside])))) if full and inside.any() else None
    linear_mag = np.abs(np.fft.rfft(linear, n))
    harmonics, medians = {}, {}
    delays[1] = 0
    for k in range(2, 6):
        before = min(pre, int(0.3 * (delays[k + 1] - delays[k])))
        after = min(length, int(0.6 * (delays[k] - delays[k - 1])))
        seg = np.roll(ir, -(peak - delays[k] - before))[:before + after] * _edge_taper(before, after)
        mag = np.abs(np.fft.rfft(seg, n))
        rows, values = {}, []
        for centre in OCTAVE_CENTERS:
            lo, hi = centre / math.sqrt(2), centre * math.sqrt(2)
            if lo < p["f0"] * math.sqrt(2) or hi * k > p["f1"] / math.sqrt(2):
                rows[f"{centre:g}_hz"] = None
                continue
            bins = np.nonzero((f >= lo) & (f < hi))[0]
            harmonic_bins = np.minimum(np.round(bins * k).astype(int), mag.size - 1)
            ratio = 20.0 * np.log10(np.maximum(mag[harmonic_bins], 1e-30) / np.maximum(linear_mag[bins], 1e-30))
            rows[f"{centre:g}_hz"] = _round(float(np.median(ratio)))
            values.append(float(np.median(ratio)))
        harmonics[f"h{k}"] = rows
        medians[f"h{k}"] = _round(float(np.median(values))) if values else None
    return {"valid": True, "reason": None, "f0_hz": p["f0"], "f1_hz": p["f1"],
            "residual_latency_ms": _round(1000.0 * (peak if peak < n // 2 else peak - n) / rate, 3),
            "octave_gain_db": gains, "harmonic_db": harmonics, "harmonic_median_db": medians,
            "linear_window_ms": _round(1000.0 * (pre + length) / rate, 1),
            "lead_noise": _lead_noise(y, rate),
            "note": "gain is output over input in dB; bands not fully inside f0..f1 are None"}


ECHO_FLOOR_DB = -40.0
ECHO_ABOVE_NOISE_DB = 10.0


def _impulse_rows(y: np.ndarray, rate: int, p: dict, kind: str) -> list[dict]:
    lead = y[int(0.1 * rate):int(LEAD_S * rate)]
    noise = math.sqrt(float(np.mean(lead * lead))) if lead.size else 0.0
    period = int(p["period_s"] * rate)
    hop = max(1, int(0.001 * rate))
    first = int(LEAD_S * rate)
    excite = 0 if kind == "impulse" else int(p["burst_ms"] / 1000.0 * rate)
    rows = []
    for index in range(p["count"]):
        seg = y[first + index * period:first + (index + 1) * period]
        frames = seg.size // hop
        if frames < 10:
            continue
        env = np.sqrt(np.mean(seg[:frames * hop].reshape(frames, hop) ** 2, axis=1))
        top = int(np.argmax(env))
        peak = float(env[top])
        if peak <= 0:
            rows.append(None)
            continue
        level = 20.0 * np.log10(np.maximum(env, 1e-12) / peak)
        after = level[top:]

        def reach(db):
            below = np.nonzero(after <= -db)[0]
            return None if not below.size else 1000.0 * (top + int(below[0])) * hop / rate

        from scipy.signal import find_peaks
        start = top + int((excite / rate + 0.02) * 1000.0)
        floor = ECHO_FLOOR_DB if noise <= 0 else max(ECHO_FLOOR_DB, 20.0 * math.log10(noise / peak) + ECHO_ABOVE_NOISE_DB)
        found, _props = find_peaks(level[start:], height=floor, prominence=6.0, distance=20)
        echoes = [{"ms": _round(1000.0 * (start + int(i)) * hop / rate, 1), "level_db": _round(level[start + int(i)])}
                  for i in found[:8]]
        rows.append({"peak_ms": 1000.0 * top * hop / rate, "to_minus30_ms": reach(30.0), "to_minus60_ms": reach(60.0),
                     "peak_dbfs": 20.0 * math.log10(peak), "echoes": echoes})
    return rows


def analyze_bursts(output, rate: int, kind: str, params: dict | None = None) -> dict:
    """Per burst (or impulse): response peak time, time to fall 30 and 60 dB, echo peaks.

    Times are from each stimulus onset with 1 ms resolution; echoes are envelope
    peaks at least 6 dB prominent, no more than 40 dB below the response peak
    and at least 10 dB above the lead noise, starting 20 ms after the
    excitation. A time is None when the level does not fall that far before the
    next stimulus (for example when the noise floor is within 60 dB).
    """
    p = normalize(kind, params, rate)
    y = np.asarray(output, dtype=np.float64).reshape(-1)
    if y.size < int(duration(kind, p) * rate):
        return {"valid": False, "reason": "output_shorter_than_stimulus"}
    rows = [r for r in _impulse_rows(y, rate, p, kind) if r is not None]
    if not rows:
        return {"valid": False, "reason": "no_response", "lead_noise": _lead_noise(y, rate)}

    def median(key):
        values = [r[key] for r in rows if r[key] is not None]
        return _round(float(np.median(values)), 1) if values else None
    return {"valid": True, "reason": None, "responses": len(rows), "peak_ms": median("peak_ms"),
            "peak_dbfs": median("peak_dbfs"), "to_minus30_ms": median("to_minus30_ms"),
            "to_minus60_ms": median("to_minus60_ms"), "echoes_first_response": rows[0]["echoes"],
            "lead_noise": _lead_noise(y, rate)}


def analyze(kind: str, output, rate: int, params: dict | None = None) -> dict:
    """Dispatch to the analysis for a generated signal kind."""
    if kind == "sweep":
        result = analyze_sweep(output, rate, params)
    elif kind == "sine":
        result = analyze_sine(output, rate, params)
    elif kind == "twotone":
        result = analyze_twotone(output, rate, params)
    else:
        result = analyze_bursts(output, rate, kind, params)
    return {"signal": kind, "params": normalize(kind, params, rate), **result}
