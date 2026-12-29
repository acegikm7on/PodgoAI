"""Bounded, best-effort diagnostic summaries; never a write/recovery authority."""
from collections import Counter, deque
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import itertools
import json
import logging
import queue
import re
import threading
import time
import uuid

SERVER = uuid.uuid4().hex[:12]
try:
    BUILD = version("podgoai")
except PackageNotFoundError:
    BUILD = "source"

_current = ContextVar("diagnostic_operation", default=None)
_pending = queue.Queue(maxsize=256)
_sequence = itertools.count(1)
_active = {}
_writer = None
_labels = {"channel", "reason", "phase", "command", "command_id", "source", "stage",
           "kind", "outcome", "status", "generation", "failure_kind", "direction"}
_detail_ops = {"send", "recv", "packet", "settle", "drain", "backoff", "request", "reset_probe"}


def job_key(job_id):
    return sha256(str(job_id).encode()).hexdigest()[:16]


def _fields(values):
    return {k: v for k, v in values.items()
            if re.fullmatch(r"[a-z_][a-z_0-9]{0,39}", k)
            and (type(v) in (int, float, bool) or
                 (k in _labels and isinstance(v, str) and re.fullmatch(r"[\w.:+-]{1,64}", v)))}


def _publish(data):
    if _writer is None:
        return
    try:
        _pending.put_nowait(dict(data, server=SERVER, build=BUILD, seq=next(_sequence),
                                 at=time.time()))
    except Exception:
        pass  # Sequence gaps are detected by the offline reader.


def _consume():
    logger = logging.getLogger("podgoai.trace")
    while True:
        item = _pending.get()
        try:
            logger.info("PODTRACE %s", json.dumps(item, separators=(",", ":"), allow_nan=False))
        except Exception:
            pass
        finally:
            _pending.task_done()


class _Disconnect(logging.Filter):
    def filter(self, record):
        try:
            if record.exc_info and getattr(record.exc_info[1], "winerror", None) == 10054:
                _publish({"op": "reset", "active": list(_active.values())[:12],
                          "active_count": len(_active)})
        except Exception:
            pass
        return True  # Never suppress the original exception.


def start():
    global _writer
    if _writer is None:
        worker = threading.Thread(target=_consume, daemon=True, name="podgo-trace")
        try:
            worker.start()
        except RuntimeError:
            return
        _writer = worker
        logging.getLogger("asyncio").addFilter(_Disconnect())
        _publish({"op": "startup"})


def event(name, **fields):
    try:
        frame = _current.get()
        if frame is not None:
            counts, recent, start_time, _ = frame[1:]
            counts[name] += 1
            if name == "drained":
                count = fields.get("count")
                if type(count) is int:
                    counts["drained_packets"] += count
            if name == "ack":
                frame[0].update(_fields(fields))
            recent.append(dict(_fields(fields), event=name,
                               ms=round((time.monotonic() - start_time) * 1000, 2)))
    except Exception:
        pass  # Tracing must not change USB or job outcomes.


@contextmanager
def operation(name, **fields):
    parent = _current.get()
    context = dict(parent[0]) if parent else {}
    if "job_id" in fields:
        context.update(job=job_key(fields.pop("job_id")), run=fields.pop("run_id"))
    local = _fields(fields)
    context.update(local)
    ident = uuid.uuid4().hex[:16]
    if parent:
        context["parent"] = context["id"]
    context.update(id=ident, op=name)
    started = time.monotonic()
    counts, recent, times = Counter(), deque(maxlen=12), Counter()
    token = _current.set((context, counts, recent, started, times))
    _active[ident] = context
    failed = True
    try:
        yield
        failed = False
    finally:
        _current.reset(token)
        _active.pop(ident, None)
        duration = round((time.monotonic() - started) * 1000, 2)
        if parent and name in _detail_ops:
            # Never log every USB packet. Roll child times into the enclosing
            # operation; they may overlap and are not a wall-time total.
            parent[1].update(counts)
            parent[4].update(times)
            parent[4][name] += duration
            parent[2].extend(recent)
            event(name, **local, elapsed_ms=duration, failed=failed)
            if failed and name == "packet":
                parent[0]["failed_packet"] = local["packet_index"]
                parent[0]["failed_attempt"] = local["attempt"]
        else:
            data = dict(context, ms=duration, failed=failed, counts=dict(counts))
            if times:
                data["timings_ms"] = {k: round(v, 2) for k, v in times.items()}
            if failed or duration >= 1000 or counts["attempt"] > 1 or any(
                    counts[k] for k in ("failure", "mismatch", "partial", "ack_timeout", "rejected")):
                data.update(recent=list(recent), omitted=sum(counts.values()) - len(recent))
            _publish(data)
