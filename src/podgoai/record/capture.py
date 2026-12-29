"""Record DI and the processed tone on one clock, then play the tone."""

from __future__ import annotations

import threading

import numpy as np


def follow_level(previous: float, peak: float) -> float:
    """Rise quickly when the input gets louder and fall more slowly after it."""
    loud = min(1.0, max(0.0, peak))
    if loud >= previous:
        return previous * 0.4 + loud * 0.6
    return previous * 0.88 + loud * 0.12


def _chunk_peak(chunk: np.ndarray, di_channel: int, tone_channel: int) -> float:
    if chunk.ndim != 2 or chunk.size == 0:
        return 0.0
    width = chunk.shape[1]
    indexes = [index for index in (di_channel, tone_channel) if 0 <= index < width]
    if not indexes:
        return 0.0
    return float(np.max(np.abs(chunk[:, indexes])))


class Recorder:
    """DI and the processed tone from one device, stored as stereo."""

    def __init__(
        self,
        device: int,
        di_channel: int,
        tone_channel: int,
        samplerate: int = 48000,
        *,
        input_channels: int | None = None,
    ) -> None:
        if di_channel < 0 or tone_channel < 0:
            raise ValueError("channel numbers start at 0")
        if di_channel == tone_channel:
            raise ValueError("DI and tone must be different channels")
        self.device = device
        self.di_channel = di_channel
        self.tone_channel = tone_channel
        self.samplerate = samplerate
        self.input_channels = max(di_channel, tone_channel) + 1 if input_channels is None else input_channels
        if self.input_channels <= max(di_channel, tone_channel):
            raise ValueError('selected channel is outside the input stream')
        self.last_stop_error: str | None = None
        self._chunks: list[np.ndarray] = []
        self._level = 0.0
        self._lock = threading.Lock()
        self._stream = None

    @property
    def active(self) -> bool:
        return self._stream is not None

    @property
    def running(self) -> bool:
        if self._stream is None:
            return False
        try:
            return bool(self._stream.active)
        except Exception:
            return False

    @property
    def actual_samplerate(self) -> float:
        return float(self._stream.samplerate) if self._stream is not None else 0.0

    @property
    def level(self) -> float:
        """Recent input loudness, from 0 to 1, for the record light."""
        return self._level

    def start(self) -> None:
        import sounddevice as sd

        self._chunks = []
        self._level = 0.0

        def callback(indata, _frames, _time, _status) -> None:
            chunk = np.array(indata, dtype=np.float32, copy=True)
            peak = _chunk_peak(chunk, self.di_channel, self.tone_channel)
            with self._lock:
                self._chunks.append(chunk)
                self._level = follow_level(self._level, peak)

        self._stream = sd.InputStream(
            samplerate=self.samplerate,
            device=self.device,
            channels=self.input_channels,
            dtype="float32",
            callback=callback,
        )
        try:
            self._stream.start()
        except Exception:
            stream, self._stream = self._stream, None
            stream.close()
            raise

    def stop(self) -> tuple[np.ndarray, int]:
        stream = self._stream
        self._stream = None
        self.last_stop_error = None
        if stream is not None:
            try:
                stream.stop()
            except Exception as exc:
                self.last_stop_error = str(exc)
            finally:
                try:
                    stream.close()
                except Exception as exc:
                    self.last_stop_error = self.last_stop_error or str(exc)
        with self._lock:
            chunks = list(self._chunks)
            self._chunks = []
        if not chunks:
            return np.zeros((0, 2), dtype=np.float32), self.samplerate
        mixed = np.concatenate(chunks, axis=0)
        stereo = np.column_stack([
            mixed[:, self.di_channel],
            mixed[:, self.tone_channel],
        ])
        return stereo.astype(np.float32), self.samplerate

    def recent(self, seconds: float) -> np.ndarray:
        """The latest DI and tone, as two columns, without stopping the take."""
        with self._lock:
            chunks = list(self._chunks)
        if not chunks or seconds <= 0:
            return np.zeros((0, 2), dtype=np.float32)
        need = max(1, int(seconds * self.samplerate))
        picked: list[np.ndarray] = []
        count = 0
        for chunk in reversed(chunks):
            picked.append(chunk)
            count += int(chunk.shape[0])
            if count >= need:
                break
        picked.reverse()
        mixed = np.concatenate(picked, axis=0)
        if mixed.shape[0] > need:
            mixed = mixed[-need:]
        width = mixed.shape[1]
        silent = np.zeros(mixed.shape[0], dtype=np.float32)
        di = mixed[:, self.di_channel] if self.di_channel < width else silent
        tone = mixed[:, self.tone_channel] if self.tone_channel < width else silent
        return np.column_stack([di, tone]).astype(np.float32)


def play(samples: np.ndarray, samplerate: int, which: str = "both") -> None:
    """Play the stereo take, or one source through both speakers."""
    import sounddevice as sd

    audio = np.asarray(samples, dtype=np.float32)
    if which == "di":
        mono = audio[:, 0]
        audio = np.column_stack([mono, mono])
    elif which == "tone":
        mono = audio[:, 1]
        audio = np.column_stack([mono, mono])
    elif which != "both":
        raise ValueError("which must be both, di, or tone")
    sd.stop()
    sd.play(audio, samplerate)


class ChannelPlayer:
    """Play one channel of a take through both speakers. The channel can change live."""

    def __init__(self) -> None:
        self._samples: np.ndarray | None = None
        self._channel = 0
        self._pos = 0
        self._stream = None

    def start(self, samples: np.ndarray, samplerate: int, channel: int) -> None:
        self.stop()
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        if audio.ndim != 2 or channel < 0 or channel >= audio.shape[1]:
            raise ValueError("This recording does not have that channel.")
        self._samples = audio
        self._channel = int(channel)
        self._pos = 0
        import sounddevice as sd

        self._stream = sd.OutputStream(
            samplerate=samplerate,
            channels=2,
            dtype="float32",
            callback=self._on_frames,
        )
        try:
            self._stream.start()
        except Exception:
            stream, self._stream = self._stream, None
            stream.close()
            raise

    def set_channel(self, channel: int) -> None:
        samples = self._samples
        if samples is None or channel < 0 or channel >= samples.shape[1]:
            raise ValueError("This recording does not have that channel.")
        self._channel = int(channel)

    def stop(self) -> None:
        stream = self._stream
        self._stream = None
        self._samples = None
        self._pos = 0
        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()

    @property
    def active(self) -> bool:
        stream = self._stream
        return stream is not None and stream.active

    def _on_frames(self, outdata, frames, _time, _status) -> None:
        import sounddevice as sd

        samples = self._samples
        if samples is None:
            outdata.fill(0)
            raise sd.CallbackStop()
        start = self._pos
        channel = self._channel if self._channel < samples.shape[1] else 0
        piece = samples[start:start + frames, channel]
        outdata.fill(0)
        count = int(piece.shape[0])
        if count:
            outdata[:count, 0] = piece
            outdata[:count, 1] = piece
        self._pos = start + count
        if count < frames:
            raise sd.CallbackStop()
