"""Measured tone profile database (P2): configurations, measurements, features, feedback.

One SQLite file beside the other analysis records. Configurations come from
preset files (factory backup) and are identified by a content hash, so one
Amp+Cab setting shared by several presets is one configuration with several
sources. Measurements are unique per configuration, reference, replay input,
relation and analysis versions; inserting the same key again returns the
stored row. Features are stored one row per name: a missing value is NULL and
never zero. Listening feedback is kept apart from measurements. Audio stays in
the existing output caches; rows only point at them.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from podgoai.record.takes import takes_dir

FILE = "tone_profiles.sqlite3"
SCHEMA_VERSION = 1
PROFILE_TYPES = ("amp_cab", "effect", "eq_setting", "full_chain")
RELATIONS = ("io", "ab", "repeat")
CHOICES = ("a", "b", None)

_SCHEMA = """
CREATE TABLE configurations (
    config_id TEXT PRIMARY KEY,
    profile_type TEXT NOT NULL,
    source TEXT NOT NULL,
    preset_slot TEXT,
    snapshot INTEGER,
    category TEXT,
    model TEXT,
    display_name TEXT,
    position INTEGER,
    amp_model TEXT,
    cab_model TEXT,
    parameters_json TEXT NOT NULL,
    chain_json TEXT,
    config_hash TEXT NOT NULL UNIQUE,
    base_config_id TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE config_sources (
    config_id TEXT NOT NULL REFERENCES configurations(config_id),
    source TEXT NOT NULL,
    preset_slot TEXT,
    preset_name TEXT,
    snapshot INTEGER,
    position INTEGER,
    source_body_hash TEXT,
    PRIMARY KEY (config_id, source, position)
);
CREATE TABLE measurements (
    measurement_id TEXT PRIMARY KEY,
    config_id TEXT NOT NULL REFERENCES configurations(config_id),
    reference_id TEXT NOT NULL,
    input_id TEXT NOT NULL,
    input_name TEXT,
    relation TEXT NOT NULL,
    sample_rate INTEGER,
    firmware_version TEXT,
    features_version INTEGER NOT NULL,
    profile_vector_version INTEGER NOT NULL,
    measurement_version INTEGER NOT NULL,
    alignment_verified INTEGER,
    repeat_count INTEGER,
    result_json TEXT NOT NULL,
    capture_path TEXT,
    job_id TEXT,
    measured_at TEXT NOT NULL,
    UNIQUE (config_id, reference_id, input_id, relation,
            features_version, profile_vector_version, measurement_version)
);
CREATE TABLE features (
    measurement_id TEXT NOT NULL REFERENCES measurements(measurement_id),
    name TEXT NOT NULL,
    value REAL,
    unit TEXT,
    valid INTEGER NOT NULL,
    repeat_error REAL,
    PRIMARY KEY (measurement_id, name)
);
CREATE TABLE feedback (
    feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_json TEXT NOT NULL,
    candidate_config_id TEXT,
    choice TEXT,
    rating REAL,
    notes TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX measurements_config ON measurements(config_id);
CREATE INDEX features_name ON features(name);
CREATE INDEX configurations_type ON configurations(profile_type);
"""


def database_path() -> Path:
    folder = takes_dir() / "analysis"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / FILE


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def content_hash(value) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def config_id_for(profile_type: str, config_hash: str) -> str:
    return f"{profile_type}:{config_hash[:16]}"


def _finite(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


class ProfileStore:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else database_path()
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self._migrate()

    def close(self) -> None:
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _migrate(self) -> None:
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise RuntimeError(f"{self.path} has schema {version}; this code knows {SCHEMA_VERSION}")
        if version == 0:
            with self.db:
                self.db.executescript(_SCHEMA)
                self.db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    # configurations

    def upsert_configuration(self, row: dict) -> str:
        """Insert a configuration once per config_hash and record this source of it."""
        if row["profile_type"] not in PROFILE_TYPES:
            raise ValueError("profile_type must be one of " + ", ".join(PROFILE_TYPES))
        config_id = row.get("config_id") or config_id_for(row["profile_type"], row["config_hash"])
        with self.db:
            existing = self.db.execute("SELECT config_id FROM configurations WHERE config_hash=?",
                                       (row["config_hash"],)).fetchone()
            if existing is None:
                self.db.execute(
                    "INSERT INTO configurations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (config_id, row["profile_type"], row["source"], row.get("preset_slot"), row.get("snapshot"),
                     row.get("category"), row.get("model"), row.get("display_name"), row.get("position"),
                     row.get("amp_model"), row.get("cab_model"), canonical_json(row.get("parameters") or {}),
                     canonical_json(row["chain"]) if row.get("chain") is not None else None,
                     row["config_hash"], row.get("base_config_id"), _now()))
            else:
                config_id = existing["config_id"]
            self.db.execute("INSERT OR IGNORE INTO config_sources VALUES (?,?,?,?,?,?,?)",
                            (config_id, row["source"], row.get("preset_slot"), row.get("preset_name"),
                             row.get("snapshot"), row.get("position", -1) if row.get("position") is not None else -1,
                             row.get("source_body_hash")))
        return config_id

    def configuration(self, config_id: str) -> dict | None:
        row = self.db.execute("SELECT * FROM configurations WHERE config_id=?", (config_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["parameters"] = json.loads(result.pop("parameters_json"))
        chain = result.pop("chain_json")
        result["chain"] = json.loads(chain) if chain else None
        result["sources"] = [dict(r) for r in self.db.execute(
            "SELECT source, preset_slot, preset_name, snapshot, position, source_body_hash "
            "FROM config_sources WHERE config_id=? ORDER BY source, position", (config_id,))]
        return result

    def configurations(self, profile_type: str | None = None) -> list[dict]:
        query, args = "SELECT config_id FROM configurations", ()
        if profile_type is not None:
            query, args = query + " WHERE profile_type=?", (profile_type,)
        return [self.configuration(r["config_id"]) for r in self.db.execute(query + " ORDER BY config_id", args)]

    # measurements

    @staticmethod
    def measurement_key(config_id, reference_id, input_id, relation, versions: dict) -> str:
        return content_hash([config_id, reference_id, input_id, relation, versions["features_version"],
                             versions["profile_vector_version"], versions["measurement_version"]])[:24]

    def insert_measurement(self, *, config_id: str, reference_id: str, input_id: str, relation: str,
                           result: dict, versions: dict, input_name: str | None = None,
                           sample_rate: int | None = None, firmware_version: str | None = None,
                           alignment_verified: bool | None = None, repeat_count: int | None = None,
                           capture_path: str | None = None, job_id: str | None = None) -> tuple[str, bool]:
        """(measurement_id, inserted). An existing key returns its stored row unchanged."""
        if relation not in RELATIONS:
            raise ValueError("relation must be one of " + ", ".join(RELATIONS))
        if self.db.execute("SELECT 1 FROM configurations WHERE config_id=?", (config_id,)).fetchone() is None:
            raise ValueError(f"unknown configuration {config_id}")
        measurement_id = self.measurement_key(config_id, reference_id, input_id, relation, versions)
        with self.db:
            cursor = self.db.execute(
                "INSERT OR IGNORE INTO measurements VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (measurement_id, config_id, reference_id, input_id, input_name, relation, sample_rate,
                 firmware_version, versions["features_version"], versions["profile_vector_version"],
                 versions["measurement_version"],
                 None if alignment_verified is None else int(bool(alignment_verified)), repeat_count,
                 canonical_json(result), capture_path, job_id, _now()))
        return measurement_id, cursor.rowcount == 1

    def write_features(self, measurement_id: str, values: dict, units: dict | None = None,
                       repeat_errors: dict | None = None) -> int:
        """Store one row per feature; None stays NULL with valid=0."""
        units, repeat_errors = units or {}, repeat_errors or {}
        rows = []
        for name, value in values.items():
            number = _finite(value)
            rows.append((measurement_id, name, number, units.get(name), int(number is not None),
                         _finite(repeat_errors.get(name))))
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO features VALUES (?,?,?,?,?,?)", rows)
        return len(rows)

    def features_for(self, measurement_id: str) -> dict:
        return {r["name"]: {"value": r["value"], "unit": r["unit"], "valid": bool(r["valid"]),
                            "repeat_error": r["repeat_error"]}
                for r in self.db.execute("SELECT * FROM features WHERE measurement_id=?", (measurement_id,))}

    def measurements_for(self, config_id: str, relation: str | None = None, with_result: bool = False) -> list[dict]:
        query, args = "SELECT * FROM measurements WHERE config_id=?", [config_id]
        if relation is not None:
            query += " AND relation=?"
            args.append(relation)
        rows = []
        for r in self.db.execute(query + " ORDER BY input_name, measured_at", args):
            row = dict(r)
            result = row.pop("result_json")
            if with_result:
                row["result"] = json.loads(result)
            row["alignment_verified"] = None if row["alignment_verified"] is None else bool(row["alignment_verified"])
            row["features"] = self.features_for(row["measurement_id"])
            rows.append(row)
        return rows

    def existing_keys(self) -> set[tuple[str, str, str]]:
        """(config_id, input_id, relation) already measured, any reference or version."""
        return {(r["config_id"], r["input_id"], r["relation"])
                for r in self.db.execute("SELECT config_id, input_id, relation FROM measurements")}

    # feedback

    def record_feedback(self, request: dict, candidate_config_id: str | None, choice: str | None,
                        rating: float | None = None, notes: str = "") -> int:
        if choice not in CHOICES:
            raise ValueError("choice must be a, b or null")
        if rating is not None and _finite(rating) is None:
            raise ValueError("rating must be finite")
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO feedback (request_json, candidate_config_id, choice, rating, notes, created_at) "
                "VALUES (?,?,?,?,?,?)", (canonical_json(request), candidate_config_id, choice, rating, notes, _now()))
        return cursor.lastrowid

    def feedback(self, candidate_config_id: str | None = None) -> list[dict]:
        query, args = "SELECT * FROM feedback", ()
        if candidate_config_id is not None:
            query, args = query + " WHERE candidate_config_id=?", (candidate_config_id,)
        rows = []
        for r in self.db.execute(query + " ORDER BY feedback_id", args):
            row = dict(r)
            row["request"] = json.loads(row.pop("request_json"))
            rows.append(row)
        return rows
