"""Track only streams opened on behalf of an explicitly identified job."""
from contextvars import ContextVar
import threading

JOB = ContextVar("podgo_audio_job", default=None)
_guard = threading.Lock()
_handles = {}


def register(stream):
    owner = JOB.get()
    if owner is not None:
        with _guard: _handles[id(stream)] = (owner, stream)


def unregister(stream):
    with _guard: _handles.pop(id(stream), None)


def release(job_id):
    with _guard:
        handles = [(key, stream) for key,(owner,stream) in _handles.items() if owner == job_id]
    rows = []
    for key, stream in handles:
        try:
            if getattr(stream, "active", False): stream.abort()
            stream.close()
            unregister(stream)
            rows.append({"handle": key, "released": True})
        except Exception as exc: rows.append({"handle": key, "released": False, "error": str(exc)})
    return {"job_id":job_id, "handles":rows, "all_registered_released": all(r["released"] for r in rows),
            "other_processes_affected":False, "device_recovered":False}


def has_registered_handles():
    with _guard: return bool(_handles)
