"""Send one DI into the POD Go and record the processed tone.

USB 3/4 is the reamp input. USB 1 is the processed output. The manual
names those channels from 1, so the device columns are 2, 3, and 0.
"""

from __future__ import annotations

import time

import numpy as np
from podgoai.record.performance import timed, span
from podgoai.record.prepared_audio import prepared

USB_TONE_IN = 0
USB_REAMP_OUT = (2, 3)
TAIL_SECONDS = 1.5
LATENCY_PAD_SECONDS = 1.0


def place_reamp(di: np.ndarray, outputs: int = 4) -> np.ndarray:
    """Mono DI on USB 3 and USB 4. The other outputs stay silent."""
    dry = np.asarray(di, dtype=np.float32).reshape(-1)
    if outputs < 4:
        raise ValueError("reamp needs four output channels")
    audio = np.zeros((dry.size, outputs), dtype=np.float32)
    audio[:, USB_REAMP_OUT[0]] = dry
    audio[:, USB_REAMP_OUT[1]] = dry
    return audio


@prepared
def resample(samples: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if from_rate <= 0 or to_rate <= 0:
        raise ValueError("samplerate must be positive")
    if from_rate == to_rate or audio.size == 0:
        return audio
    target = max(1, int(round(audio.size * to_rate / from_rate)))
    source_x = np.linspace(0.0, 1.0, audio.size, endpoint=False)
    target_x = np.linspace(0.0, 1.0, target, endpoint=False)
    return np.interp(target_x, source_x, audio).astype(np.float32)


def latency_samples(latency, samplerate: int) -> int:
    """Round-trip delay reported by the duplex stream, in samples."""
    if isinstance(latency, (tuple, list)):
        seconds = sum(float(part) for part in latency)
    else:
        seconds = float(latency)
    if seconds < 0 or samplerate <= 0:
        return 0
    return int(round(seconds * samplerate))


def _pair(latency):
    if isinstance(latency, (tuple, list)):
        return [float(part) for part in latency]
    return float(latency)


def aligned_tone(recorded: np.ndarray, di_samples: int, skip: int, tail: int) -> np.ndarray:
    """Drop the device delay and keep the phrase plus the same tail on every pass."""
    audio = np.asarray(recorded, dtype=np.float32).reshape(-1)
    want = max(0, di_samples) + max(0, tail)
    start = min(max(0, skip), audio.size)
    piece = audio[start:start + want]
    if piece.size < want:
        piece = np.pad(piece, (0, want - piece.size))
    return piece.astype(np.float32)


def di_from_take(take: dict, samples: np.ndarray) -> np.ndarray:
    """The dry column. A stereo take keeps it on the left."""
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 2 or audio.shape[1] < 1 or audio.shape[0] == 0:
        raise ValueError("take has no DI")
    if audio.shape[1] == 2:
        return audio[:, 0]
    index = int(take.get("di_channel") or 1) - 1
    index = min(max(index, 0), audio.shape[1] - 1)
    return audio[:, index]


def _note_time(timings: dict | None, key: str, seconds: float) -> None:
    if timings is None:
        return
    previous = timings.get(key)
    if isinstance(previous, (int, float)):
        timings[key] = float(previous) + float(seconds)
    else:
        timings[key] = float(seconds)


class _Playback:
    """One DI through an already chosen duplex callback."""

    def __init__(self, dry: np.ndarray, samplerate: int) -> None:
        audio = np.asarray(dry, dtype=np.float32).reshape(-1)
        if audio.size == 0 or samplerate <= 0:
            raise ValueError("DI is empty")
        self.played = place_reamp(audio)
        self.dry_size = int(audio.size)
        self.samplerate = int(samplerate)
        tail = int(round(samplerate * TAIL_SECONDS))
        pad = int(round(samplerate * LATENCY_PAD_SECONDS)) + tail
        self.recorded = np.zeros(self.played.shape[0] + pad, dtype=np.float32)
        self.cursor = {"play": 0, "rec": 0}
        self.status_errors=[]
        self.done_at = self.played.shape[0] + pad

    def note_time(self, time_info, frames: int) -> None:
        """Keep the host's own clock readings of the first callbacks.

        PortAudio reports when the first input block was captured and when the
        first output block will leave the host. These are driver claims about
        the host/driver path, not a measurement of the POD Go's internal delay.
        """
        self.timing = getattr(self, "timing", {"callbacks": 0, "frames": [int(frames), int(frames)]})
        self.timing["callbacks"] += 1
        self.timing["frames"] = [min(self.timing["frames"][0], int(frames)),
                                 max(self.timing["frames"][1], int(frames))]
        if "first" not in self.timing and time_info is not None:
            try:
                self.timing["first"] = {"input_adc_s": float(time_info.inputBufferAdcTime),
                    "output_dac_s": float(time_info.outputBufferDacTime),
                    "current_s": float(time_info.currentTime)}
            except (AttributeError, TypeError, ValueError):
                self.timing["first"] = None

    def callback(self, indata, outdata, frames, time_info=None) -> bool:
        """Write the next input frames. True means this phrase is finished."""
        self.note_time(time_info, frames)
        outdata.fill(0)
        start = self.cursor["play"]
        piece = self.played[start:start + frames]
        count = int(piece.shape[0])
        if count:
            outdata[:count, : piece.shape[1]] = piece
        self.cursor["play"] = start + frames
        rec = self.cursor["rec"]
        end = min(rec + frames, self.recorded.size)
        self.recorded[rec:end] = indata[: end - rec, USB_TONE_IN]
        self.cursor["rec"] = end
        return self.cursor["play"] >= self.done_at

    def result(self, skip: int) -> np.ndarray:
        tail = int(round(self.samplerate * TAIL_SECONDS))
        if self.status_errors:
            raise RuntimeError('audio callback error: '+';'.join(self.status_errors))
        if self.cursor['rec'] < self.dry_size+tail+max(0,skip):
            raise RuntimeError('truncated audio callback capture')
        return aligned_tone(self.recorded[: self.cursor["rec"]], self.dry_size, skip, tail)


def sync_markers(audio, rate):
    """Bracket the phrase with low-level chirps outside its analysis windows."""
    from scipy.signal import chirp

    t = np.arange(round(.08 * rate)) / rate
    window = np.hanning(len(t))
    first = (.025 * window * chirp(t, 240, t[-1], 1700)).astype(np.float32)
    last = (.025 * window * chirp(t, 1700, t[-1], 240)).astype(np.float32)
    guard = np.zeros(round(TAIL_SECONDS * rate), dtype=np.float32)
    lead = np.zeros(round(.15 * rate), dtype=np.float32)
    start = len(lead) + len(first) + len(guard)
    end = start + len(audio) + len(guard) + round(.15 * rate)
    return np.concatenate((lead, first, guard, audio, guard, lead, last)), start, (len(lead), end), (first, last)


def marker_alignment(recorded, rate, positions, markers):
    from scipy.signal import correlate

    search = round(.1 * rate)
    hits = []
    for position, marker in zip(positions, markers):
        lo = max(0, position - search)
        segment = np.asarray(recorded[lo:position + search + len(marker)], dtype=float)
        correlation = correlate(segment, marker, mode="valid")
        energy = np.r_[0., np.cumsum(segment * segment)]
        norm = np.linalg.norm(marker) * np.sqrt(np.maximum(0, energy[len(marker):] - energy[:-len(marker)]))
        usable = norm > max(float(np.max(norm, initial=0)) * .05, 1e-12)
        scores = np.divide(np.abs(correlation), norm, out=np.zeros_like(correlation), where=usable)
        peak = int(np.argmax(scores))
        competing = np.abs(np.arange(len(scores)) - peak) > round(.002 * rate)
        margin = float(scores[peak] - np.max(scores[competing], initial=0))
        hits.append({"lag_samples": lo + peak - position, "correlation": float(scores[peak]), "margin": margin})
    first, last = hits
    verified = (all(h["correlation"] >= .45 and h["margin"] >= .08 for h in hits)
                and abs(first["lag_samples"] - last["lag_samples"]) <= round(.001 * rate))
    return {"verified": verified, "method": "capture_sync_markers", "markers": hits,
            "lag_samples": first["lag_samples"] if verified else None,
            "reason": None if verified else "weak_ambiguous_or_inconsistent_markers"}


def reamp_di(
    di: np.ndarray,
    samplerate: int,
    input_device: int,
    output_device: int,
    timings: dict | None = None,
    *,
    timeout_seconds: float | None = None,
    route: dict | None = None,
) -> np.ndarray:
    """Play the DI into USB 3/4 and return the processed USB 1 signal.

    With a bound ``route`` the stream opens only on that host endpoint; a changed
    or different-host endpoint stops with route_unverified instead of falling back.
    """
    from podgoai.record.asio_driver_guard import (
        AsioDriverLatchedError,
        failure_message,
        latch_asio_driver_load_error,
        require_asio_open_allowed,
    )

    if route is not None:
        require_asio_open_allowed(route)
    import sounddevice as sd

    from podgoai.record.audio_sessions import before_open
    if route is not None:
        info = sd.query_devices(route["device"])
        host = sd.query_hostapis()[info["hostapi"]]["name"]
        if (host.casefold() != str(route.get("host", "")).casefold() or info["name"] != route.get("name")
                or min(info["max_input_channels"], info["max_output_channels"]) < route["channels"]):
            raise RuntimeError("route_unverified: bound audio endpoint changed")
        input_device = output_device = route["device"]
        if timings is not None:
            timings["route"] = {"host": host, "name": info["name"], "channels": route["channels"]}
    before_open()
    sync = timings is not None and timings.get("request_sync_markers")
    if sync:
        played, phrase_start, positions, markers = sync_markers(di, samplerate)
    else:
        played = di
    playback = _Playback(played, samplerate)
    opened = time.perf_counter()
    def callback(indata,outdata,frames,_time,status):
        if status: playback.status_errors.append(str(status))
        if playback.callback(indata,outdata,frames,_time): _raise_stop(sd)
    try:
        with span("audio.stream_open"):
            stream = sd.Stream(
                device=(input_device, output_device),
                samplerate=samplerate,
                channels=(4, 4),
                dtype="float32",
                callback=callback,
            )
    except Exception as exc:
        failure = latch_asio_driver_load_error(
            route, exc, phase=(timings or {}).get("phase")
        )
        if failure is not None:
            raise AsioDriverLatchedError(failure_message(failure)) from exc
        raise
    _note_time(timings, "stream_open_s", time.perf_counter() - opened)
    from podgoai.record.audio_resources import register, unregister
    register(stream)
    if timings is not None: timings['stream_opened'] = True
    try:
        actual_rate=float(getattr(stream,'samplerate',0))
        if abs(actual_rate-samplerate)>.01:
            raise RuntimeError('actual stream rate differs from requested 48kHz')
        if timings is not None:
            timings['actual_stream_rate']=actual_rate
            timings['stream_channels']=list(getattr(stream,'channels',(4,4)))
        with span("audio.playback_capture", di_seconds=len(di)/samplerate, tail_seconds=TAIL_SECONDS, pad_seconds=LATENCY_PAD_SECONDS):
            stream.start()
            skip = latency_samples(stream.latency, samplerate)
            deadline = time.monotonic() + timeout_seconds if timeout_seconds is not None else None
            while stream.active:
                if deadline is not None and time.monotonic() >= deadline:
                    raise RuntimeError('reamp stream exceeded its time limit')
                sd.sleep(40)
        if timings is not None:
            # Evidence stored with the capture; the DI/output delay itself is
            # verified later from the audio (analyze.alignment), not from these.
            timings['stream_latency_s'] = _pair(stream.latency)
            timings['latency_skip_samples'] = int(skip)
            timings['host_callbacks'] = getattr(playback, 'timing', None)
        output = playback.result(skip)
        if sync:
            alignment = marker_alignment(output, samplerate, positions, markers)
            if alignment["verified"]:
                phrase_start += alignment["lag_samples"]
            timings["sync_alignment"] = alignment
            return output[phrase_start:phrase_start + len(di) + round(TAIL_SECONDS * samplerate)]
        return output
    finally:
        closed = time.perf_counter()
        with span("audio.stream_close"):
            stream.close()
            unregister(stream)
            if timings is not None: timings['stream_closed'] = True
        _note_time(timings, "stream_close_s", time.perf_counter() - closed)


def _raise_stop(sd) -> None:
    raise sd.CallbackStop()


class ReampSession:
    """One duplex stream for several DI phrases. A single measure does not use this."""

    def __init__(self, input_device: int, output_device: int, samplerate: int) -> None:
        self.input_device = int(input_device)
        self.output_device = int(output_device)
        self.samplerate = int(samplerate)
        self.timings: dict = {}
        self._stream = None
        self._playback: _Playback | None = None
        self._skip = 0
        self._plays = 0
        self._sd = None

    def _callback(self, indata, outdata, frames, _time, _status) -> None:
        playback = self._playback
        if playback is not None and _status:
            playback.status_errors.append(str(_status))
        if playback is None or playback.callback(indata, outdata, frames, _time):
            raise self._sd.CallbackStop()

    def open(self) -> "ReampSession":
        import sounddevice as sd

        from podgoai.record.audio_sessions import before_open
        before_open()
        self._sd = sd
        opened = time.perf_counter()
        self._stream = sd.Stream(
            device=(self.input_device, self.output_device),
            samplerate=self.samplerate,
            channels=(4, 4),
            dtype="float32",
            callback=self._callback,
        )
        _note_time(self.timings, "stream_open_s", time.perf_counter() - opened)
        return self

    @timed("audio.playback_capture")
    def play(self, di: np.ndarray) -> np.ndarray:
        if self._stream is None or self._sd is None:
            raise RuntimeError("reamp session is not open")
        self._playback = _Playback(di, self.samplerate)
        self._stream.start()
        if self._plays == 0:
            self._skip = latency_samples(self._stream.latency, self.samplerate)
        self._plays += 1
        while self._stream.active:
            self._sd.sleep(40)
        return self._playback.result(self._skip)

    def close(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is None:
            return
        closed = time.perf_counter()
        stream.close()
        _note_time(self.timings, "stream_close_s", time.perf_counter() - closed)

    def __enter__(self) -> "ReampSession":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()
