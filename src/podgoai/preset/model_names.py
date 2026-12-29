"""POD Go display names and the real gear they are based on.

The mapping is read from the optional local `based_on.json`; none is bundled.
`podgo` shows the name printed on the pedal. `hardware` shows the gear
Line 6 cites, and leaves Line 6 originals on their pedal name.
CLI, MCP and the window share one setting.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

from . import catalog
from .local_data import device_data_path

STYLE_PODGO = "podgo"
STYLE_HARDWARE = "hardware"
_STYLES = (STYLE_PODGO, STYLE_HARDWARE)

_style: str | None = None


def _config_path() -> Path:
    root = os.environ.get("OPENPODGO_CONFIG")
    base = Path(root) if root else Path.home() / ".openpodgo"
    return base / "names.json"


def _norm(text: str) -> str:
    text = text.replace("®", "").replace("™", "")
    text = text.replace("’", "'").replace("×", "x")
    return re.sub(r"\s+", " ", text).strip().lower()


@lru_cache(maxsize=1)
def _records() -> tuple[dict, ...]:
    path = device_data_path("based_on.json")
    if not path.is_file():
        return ()
    doc = json.loads(path.read_text(encoding="utf-8"))
    return tuple(doc.get("models") or ())


@lru_cache(maxsize=1)
def _by_name() -> dict[str, tuple[dict, ...]]:
    grouped: dict[str, list[dict]] = {}
    for row in _records():
        grouped.setdefault(_norm(row["name"]), []).append(row)
    return {key: tuple(rows) for key, rows in grouped.items()}


def reload() -> None:
    """Drop caches. Tests use this after pointing OPENPODGO_CONFIG elsewhere."""
    global _style
    _style = None
    _records.cache_clear()
    _by_name.cache_clear()


def style() -> str:
    global _style
    if _style is None:
        _style = _read_style()
    return _style


def _read_style() -> str:
    path = _config_path()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return STYLE_PODGO
    value = raw.get("style", STYLE_PODGO)
    return value if value in _STYLES else STYLE_PODGO


def set_style(value: str) -> str:
    """Save podgo or hardware and return the style now in effect."""
    global _style
    if value not in _STYLES:
        raise ValueError(f"style must be one of {list(_STYLES)}")
    path = _config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"style": value}) + "\n", encoding="utf-8")
    _style = value
    return value


def _match(model_name: str) -> dict | None:
    info = catalog.model_info(model_name)
    display = info.display_name if info is not None and info.display_name else ""
    if not display:
        return None
    hits = list(_by_name().get(_norm(display), ()))
    if not hits:
        return None
    if "Preamp" in model_name:
        preferred = [
            row
            for row in hits
            if "preamp" in (row.get("subcategory") or "").lower()
        ]
        if preferred:
            hits = preferred
    elif model_name.startswith("HD2_Amp"):
        preferred = [
            row
            for row in hits
            if row.get("section") == "AMP MODELS"
            and "preamp" not in (row.get("subcategory") or "").lower()
        ]
        if preferred:
            hits = preferred
    elif "Cab" in model_name:
        preferred = [row for row in hits if row.get("section") == "CAB MODELS"]
        if preferred:
            hits = preferred
    return hits[0]


def based_on(model_name: str) -> str | None:
    """Real gear cited by Line 6, or None for a Line 6 original."""
    row = _match(model_name)
    if row is None:
        return None
    return row.get("based_on")


def podgo_name(model_name: str) -> str:
    info = catalog.model_info(model_name)
    if info is not None and info.display_name:
        return info.display_name
    return model_name


def label(model_name: str) -> str:
    """Name to show for the current style."""
    pedal = podgo_name(model_name)
    if style() != STYLE_HARDWARE:
        return pedal
    gear = based_on(model_name)
    return gear or pedal
