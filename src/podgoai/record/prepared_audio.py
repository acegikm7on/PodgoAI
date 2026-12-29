"""Bounded, content-addressed resampling reuse for one job attempt."""
from collections import OrderedDict
from contextvars import ContextVar
from functools import wraps
import hashlib
import numpy as np
from podgoai.record.performance import count, span

CURRENT = ContextVar('prepared_audio', default=None)


class PreparedAudio:
    def __init__(self, max_bytes=64*1024*1024):
        self.max_bytes = max_bytes
        self.bytes = 0
        self.values = OrderedDict()

    def resample(self, function, samples, from_rate, to_rate):
        with span('input.hash'):
            audio = np.asarray(samples, dtype=np.float32).reshape(-1)
            key = (int(from_rate), int(to_rate), audio.size,
                   hashlib.sha256(audio.tobytes()).digest())
        if key in self.values:
            count('resample_cache_hits')
            self.values.move_to_end(key)
            return self.values[key]
        count('resample_cache_misses')
        with span('input.resample'):
            value = function(samples, from_rate, to_rate)
        if value.nbytes <= self.max_bytes:
            # No shared writable alias with a caller's input.
            value = np.array(value, dtype=np.float32, copy=True)
            value.flags.writeable = False
            while self.values and self.bytes+value.nbytes > self.max_bytes:
                _, old = self.values.popitem(last=False)
                self.bytes -= old.nbytes
            self.values[key] = value
            self.bytes += value.nbytes
        return value


def prepared(function):
    @wraps(function)
    def invoke(samples, from_rate, to_rate):
        cache = CURRENT.get()
        if cache is not None:
            return cache.resample(function, samples, from_rate, to_rate)
        with span('input.resample'):
            return function(samples, from_rate, to_rate)
    return invoke
