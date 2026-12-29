"""Deterministic matched patches from every selected input, with provenance."""
import hashlib
import json
import numpy as np
from podgoai.record.reamp import resample


def patches(audio, rate: int, seconds: float = 4.0) -> list[tuple[int, int]]:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = min(len(audio), round(rate * seconds))
    if n <= 0 or not np.isfinite(audio).all():
        raise ValueError('invalid montage input')

    starts = np.arange(0, len(audio) - n + 1, max(1, round(rate * 0.25)))
    energy = np.r_[0.0, np.cumsum(audio.astype(float) ** 2)]
    rms = np.sqrt((energy[starts + n] - energy[starts]) / n)
    active = np.flatnonzero(rms > 1e-6)
    if not len(active):
        raise ValueError('silent montage input')

    typical = active[np.argmin(abs(rms[active] - np.median(rms[active])))]
    chosen = [int(starts[typical])]
    others = [i for i in active if abs(int(starts[i]) - chosen[0]) >= n]
    if others:
        chosen.append(int(starts[max(others, key=lambda i: rms[i])]))
    return [(s, s + n) for s in sorted(chosen)]


def assemble(items: list[dict], rate: int = 48000) -> dict:
    """Identical source spans/order for DI, A, B. No per-patch normalization."""
    output = {key: [] for key in ('di', 'a', 'b')}
    spans = []
    cursor = 0

    for item in items:
        source_rate = item['samplerate']
        for start, end in patches(item['di'], source_rate):
            size = None
            for key in output:
                if key in item:
                    if len(item[key]) < end:
                        raise ValueError('truncated montage side')
                    piece = resample(item[key][start:end], source_rate, rate)
                    size = len(piece)
                    # Fade only the joined audio; the measurements use unfaded originals.
                    fade = min(round(rate * 0.01), len(piece) // 2)
                    piece = np.array(piece, copy=True)
                    if fade:
                        piece[:fade] *= np.linspace(0, 1, fade)
                        piece[-fade:] *= np.linspace(1, 0, fade)
                    output[key].append(piece)
            spans.append({
                'take_id': item['take_id'],
                'source_rate': source_rate,
                'start_sample': start,
                'end_sample': end,
                'montage_start': cursor,
                'montage_end': cursor + size,
            })
            cursor += size

    if not spans:
        raise ValueError('montage requires every selected file')

    return {
        **{key: np.concatenate(value) for key, value in output.items() if value},
        'samplerate': rate,
        'segments': spans,
    }


def input_montage(inputs: list[dict]) -> dict:
    mix = assemble(inputs)
    audio = mix['di']
    sha = hashlib.sha256(audio.tobytes()).hexdigest()
    identity = hashlib.sha256(json.dumps(mix['segments'], sort_keys=True).encode()).hexdigest()
    return {
        'di': audio,
        'samplerate': 48000,
        'take_id': 'montage:' + identity,
        'sha256': sha,
        'parent': 'montage',
        'input_db': 0.0,
        'segments': mix['segments'],
    }
