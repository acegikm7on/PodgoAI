"""Read a POD Go Edit full backup (``.pgb``); writing one is not supported.

The file starts with the ``AF6L`` magic and the setlist names, followed by
zlib streams: global settings JSON, IR WAV files, the user model defaults
(``L6UMDArchive``) and one ``L6Setlist`` document per setlist (Factory, User).
Only the JSON documents are decoded; IR audio is skipped. Nothing here opens
USB or changes the pedal.
"""
from __future__ import annotations

import hashlib
import json
import zlib
from pathlib import Path

from podgoai.preset.backup_files import SETLIST_SCHEMA, preset_body

MAGIC = b"AF6L"
_ZLIB_SECOND = (0x01, 0x5E, 0x9C, 0xDA)


def _streams(data: bytes):
    position = 0
    while True:
        start = data.find(b"\x78", position)
        if start < 0 or start + 1 >= len(data):
            return
        if data[start + 1] not in _ZLIB_SECOND:
            position = start + 1
            continue
        decoder = zlib.decompressobj()
        try:
            raw = decoder.decompress(data[start:])
        except zlib.error:
            position = start + 1
            continue
        if not decoder.eof:
            position = start + 1
            continue
        yield raw
        position = len(data) - len(decoder.unused_data)


def read_documents(path: str | Path) -> list[dict]:
    """Every JSON document inside the backup, in file order."""
    data = Path(path).read_bytes()
    if data[:4] != MAGIC:
        raise ValueError(f"{path}: not a POD Go backup (missing AF6L header)")
    documents = []
    for raw in _streams(data):
        if raw[:1] != b"{":
            continue
        try:
            documents.append(json.loads(raw))
        except ValueError:
            continue
    return documents


def read_pgb(path: str | Path) -> dict[str, list[dict | None]]:
    """Setlist name -> 128 preset bodies (``device``/``meta``/``tone``); an empty slot is None."""
    setlists: dict[str, list[dict | None]] = {}
    for document in read_documents(path):
        if document.get("schema") != SETLIST_SCHEMA:
            continue
        data = document.get("data") or {}
        name = (data.get("meta") or {}).get("name") or (document.get("meta") or {}).get("name")
        presets = []
        for entry in data.get("presets") or []:
            try:
                presets.append(preset_body(entry) if entry else None)
            except ValueError:
                presets.append(None)
        setlists[str(name)] = presets
    if not setlists:
        raise ValueError(f"{path}: no setlist found in the backup")
    return setlists


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
