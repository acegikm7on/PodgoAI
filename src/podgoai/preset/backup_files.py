"""Backup files POD Go Edit reads and writes.

``.pgp`` is one preset (UTF-8 JSON, schema ``L6Preset``). ``.pgs`` is one
setlist: the ``L6Setlist`` document stored zlib-compressed, the same shape
as the setlist streams inside a ``.pgb``. ``.pgb`` is the full backup
(presets, IRs, model defaults, globals) in the AF6L container. Reading a
``.pgb`` lives in ``pgb.py``. Writing one the editor can restore needs the
IR library and the global settings, which are not available here, so this
module does not invent a ``.pgb``.
"""

from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

SETLIST_SCHEMA = "L6Setlist"
SETLIST_VERSION = 2

_UNSAFE_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def official_backup_dir() -> Path:
    """Folder POD Go Edit uses for Create Backup and exported presets."""
    return Path.home() / "Documents" / "Line 6" / "POD Go" / "Backups"


def safe_filename(name: str) -> str:
    cleaned = _UNSAFE_NAME.sub("_", name).strip(" .")
    return cleaned or "preset"


def preset_body(document: dict) -> dict:
    """Inner preset (``device`` / ``meta`` / ``tone``) from a .pgp or a setlist entry."""
    if "tone" in document:
        return document
    data = document.get("data")
    if isinstance(data, dict) and "tone" in data:
        return data
    raise ValueError("not a POD Go preset")


def save_setlist(path: str | Path, name: str, presets: list[dict]) -> None:
    """Write one setlist as a ``.pgs`` file (zlib-compressed L6Setlist JSON)."""
    bodies = [preset_body(item) for item in presets]
    document = {
        "data": {
            "meta": {"name": name},
            "presets": bodies,
        },
        "meta": {"application": "openpodgo", "name": name},
        "schema": SETLIST_SCHEMA,
        "version": SETLIST_VERSION,
    }
    raw = json.dumps(document, indent=1, ensure_ascii=False).encode("utf-8")
    Path(path).write_bytes(zlib.compress(raw))


def load_setlist(path: str | Path) -> dict:
    """Read a ``.pgs`` setlist, compressed or plain JSON."""
    data = Path(path).read_bytes()
    if data[:1] != b"{":
        data = zlib.decompress(data)
    document = json.loads(data)
    if document.get("schema") != SETLIST_SCHEMA:
        raise ValueError(f"{path}: not a POD Go setlist")
    return document
