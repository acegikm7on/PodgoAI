"""Temporary clones of a User preset.

A work slot is a copy, not a preset of its own. Its name starts with
``WIP``, then the source label, then text for the test::

    WIP <source label> <test>

The label is the original slot. The text says what is being
tested and is unique among work slots. ``WIP <source label>`` with no text is an older
name: it still points at that slot, and it can be saved again, but a new clone
needs the text.

The recorder does not list these slots. A take keeps the source preset's tag.
"""

from __future__ import annotations

import re

from podgoai.tone.common import ControlError

WORK_PREFIX = "WIP "
MAX_PRESET_NAME = 64
_LABEL = re.compile(r"\d{2}[ABCD]")


def parse_work_name(name: str) -> dict | None:
    """Return the source label and test text, or None when this is not a clone."""
    text = " ".join(str(name or "").split())
    if not text.startswith(WORK_PREFIX):
        return None
    parts = text[len(WORK_PREFIX):].split(" ")
    label = parts[0].upper() if parts and _LABEL.fullmatch(parts[0].upper()) else ""
    subject = " ".join(parts[1:] if label else parts)
    return {"source_label": label, "subject": subject}


def is_work_name(name: str) -> bool:
    return parse_work_name(name) is not None


def work_name(source_label: str, subject: str, existing: list[str] | None = None) -> str:
    """Build a new clone name. The test text is required and must not already exist."""
    label = str(source_label or "").strip().upper()
    if not _LABEL.fullmatch(label):
        raise ControlError(f"a work slot needs a source label such as 01A, got {source_label!r}")
    text = " ".join(str(subject or "").split())
    if not text:
        raise ControlError(
            "a work slot needs text for what is being tested, after the source label"
        )
    name = f"{WORK_PREFIX}{label} {text}"
    if len(name) > MAX_PRESET_NAME:
        raise ControlError(
            f"work slot name is longer than {MAX_PRESET_NAME} characters"
        )
    taken = {" ".join(str(item).split()) for item in (existing or [])}
    if name in taken:
        raise ControlError(f"{name} is already a work slot")
    return name


def validate_work_name(name: str, presets, slot: int | None = None) -> str:
    """Accept a clone name before it is written.

    A name with test text must not already sit on another slot. A name with
    only the source label is kept when that exact name is already stored.
    """
    text = " ".join(str(name or "").split())
    parsed = parse_work_name(text)
    if parsed is None:
        return text
    if not parsed["source_label"]:
        raise ControlError(
            "a work slot name is WIP, the source label, and text for the test, "
            "in the form 'WIP <source label> <test>'"
        )
    matches = [
        item for item in presets or []
        if " ".join(str(item.get("name") or "").split()) == text
    ]
    if not parsed["subject"]:
        if slot is None or not any(int(item.get("slot")) == slot for item in matches):
            raise ControlError(
                "a new work slot needs text after the source label, "
                "in the form 'WIP <source label> <test>'"
            )
        return text
    if any(int(item.get("slot")) != slot for item in matches if slot is not None):
        raise ControlError(f"{text} is already on another slot")
    if slot is None and matches:
        raise ControlError(f"{text} is already a work slot")
    return text


def source_preset(presets, source_label: str) -> dict | None:
    """The original preset record for a clone. A clone is not its own source."""
    label = str(source_label or "").strip().upper()
    if not _LABEL.fullmatch(label):
        return None
    for item in presets or []:
        if str(item.get("slot_label") or "").strip().upper() != label:
            continue
        name = " ".join(str(item.get("name") or "").split())
        if not name or name == "New Preset" or is_work_name(name):
            continue
        return {
            "setlist": str(item.get("setlist") or "user"),
            "slot": int(item["slot"]),
            "slot_label": label,
            "name": name,
        }
    return None


MAX_NEW_PRESET_NAME_BYTES = 16


def validate_new_preset_name(name: str, existing_name: str = "") -> str:
    """Conservative supported-write limit; never silently truncate new names.

    Existing longer names can be saved unchanged. This is a safety envelope,
    not a claim about the firmware's universal maximum character count.
    """
    if name and name == existing_name:
        return name
    if (not isinstance(name,str) or not name.strip() or any(ord(c)<32 for c in name)
            or len(name.encode('utf-8')) > MAX_NEW_PRESET_NAME_BYTES):
        raise ControlError('new preset names must be nonempty and at most 16 UTF-8 bytes; no truncation is performed')
    return name
