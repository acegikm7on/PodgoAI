"""HTTP client for MonitorState. Never opens USB."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

DEFAULT_URL = "http://127.0.0.1:8765/monitor/state"


def preflight_url(state_url: str = DEFAULT_URL) -> str:
    return state_url.rsplit("/", 1)[0] + "/preflight"


def fetch_preflight(url: str, timeout: float = 30.0) -> dict[str, Any]:
    """GET the local setup checklist. Never opens USB from the Monitor."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, dict):
            return data
        return {"ok": False, "error": "invalid preflight payload", "checks": []}
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return {"ok": False, "error": str(exc), "checks": []}


def fetch_state(url: str = DEFAULT_URL, timeout: float = 1.5) -> dict[str, Any]:
    """GET MonitorState JSON. On failure return a disconnected stub."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        if isinstance(data, dict):
            data.setdefault("ok", True)
            return data
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return {
            "ok": False,
            "revision": -1,
            "updated_at": 0.0,
            "device": {"connected": False, "identity": None},
            "preset": {},
            "chain": [],
            "focus": {
                "editing_slot": None,
                "editing_params": [],
                "inspector_slot": None,
            },
            "params": [],
            "persistence": {
                "stash_dirty": False,
                "last_save_ok": None,
                "freshness": "stale",
            },
            "activity": [],
            "agent_action": None,
            "job_busy": False,
            "error": str(exc),
        }
    return {
        "ok": False,
        "error": "invalid monitor payload",
        "persistence": {"freshness": "unknown"},
        "chain": [],
        "activity": [],
        "focus": {},
        "params": [],
        "preset": {},
        "device": {"connected": False},
    }
