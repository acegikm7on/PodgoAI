"""Paths and validation for device data supplied by the local user."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

# Fingerprint only: the template itself is intentionally not redistributed.
DEFAULT_TEMPLATE_SHA256 = "21ec121da41a1ac94772494ec303b9b341e9882fb6fe1bc1b253bf7b83e55556"


def device_data_dir() -> Path:
    """Return the local-only directory for catalogs and the default template."""
    override = os.environ.get("PODGOAI_DEVICE_DATA")
    if override:
        return Path(override).expanduser()
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        base = Path(local_app_data)
    elif os.name == "nt":
        base = Path.home() / "AppData" / "Local"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "PodgoAI" / "device-data"


def device_data_path(filename: str) -> Path:
    """Resolve a known local data filename without accepting path traversal."""
    if Path(filename).name != filename:
        raise ValueError("device-data filename must be a basename")
    return device_data_dir() / filename


def default_preset_path() -> Path:
    """Return the local template path; the file is never bundled."""
    return device_data_path("New Preset.pgp")


def require_default_preset(path: str | Path | None = None) -> Path:
    """Require the exact previously reviewed template before a write operation."""
    candidate = Path(path) if path is not None else default_preset_path()
    if not candidate.is_file():
        raise FileNotFoundError(
            f"approved default preset template is missing: {candidate}"
        )
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    if digest != DEFAULT_TEMPLATE_SHA256:
        raise ValueError(
            "default preset template does not match the reviewed template; "
            "refusing to use arbitrary user preset data"
        )
    return candidate
