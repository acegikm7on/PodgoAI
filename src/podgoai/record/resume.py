"""Atomic verified probe checkpoints, independent of pedal knob rollback."""
import copy
import hashlib
import json
import os
from podgoai.record.takes import takes_dir

VERSION = 1


def context_key(context):
    return hashlib.sha256(json.dumps(context, sort_keys=True, default=str).encode()).hexdigest()


class ProbeCheckpoint:
    def __init__(self, context):
        self.key = context_key(context)
        self.path = takes_dir() / "ab" / "resume" / (self.key + ".json")
        self.data = {"version": VERSION, "context": context, "probes": {}, "terminal": None}
        if self.path.exists():
            try:
                old = json.loads(self.path.read_text(encoding="utf-8"))
                if old.get("version") == VERSION and old.get("context") == context:
                    self.data = old
            except (OSError, ValueError):
                pass

    def _write(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.data, default=str), encoding="utf-8")
        os.replace(temporary, self.path)

    def get(self, tone, level):
        result = copy.deepcopy(self.data["probes"].get(context_key([round(tone, 4), round(level, 4)])))
        if result is not None:
            result["new_b_renders"] = 0
            for clip in result["clips"]:
                clip["reused_b"] = True
                clip["timings"] = {"checkpoint": "reused"}
        return result

    def put(self, tone, level, result):
        self.data["probes"][context_key([round(tone, 4), round(level, 4)])] = copy.deepcopy(result)
        self._write()

    def finish_without_candidate(self, result):
        self.data["terminal"] = copy.deepcopy(result)
        self._write()
