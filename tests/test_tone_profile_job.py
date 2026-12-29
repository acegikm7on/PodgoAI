"""tone_profile job against a fake pedal: Factory buffer only, no saves, verified discard and return.

No USB, audio or real backup: the .pgb is synthetic and rendering is faked.
"""
import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from podgoai.preset import editor
from podgoai.record import device_binding as binding
from podgoai.record import output_job as out
from podgoai.record import tone_profile_job as tpj
from podgoai.record.jobs import JobStore
from podgoai.record.tone_profiles import ProfileStore

from test_p2_tone_profiles import fixture_body, fixture_raw, write_pgb
from test_output_measurement import inventory


class Pedal:
    """Setlist-aware fake: Factory slots are read-only, the edit buffer is scalar-editable."""

    def __init__(self):
        from podgoai.preset.preset import load_pgp
        from podgoai.preset.local_data import default_preset_path
        blank, _ = editor.PresetEditor.from_pgp(load_pgp(default_preset_path()))
        self.stored = {(1, 0): ("Original", blank.preset), (0, 0): ("Fx A", fixture_raw()),
                       (0, 1): ("Fx B", fixture_raw())}
        self.setlist, self.slot = 1, 0
        self.name, self.raw = copy.deepcopy(self.stored[(1, 0)])
        self.calls, self.device = [], self
        self.info = SimpleNamespace(bus=1, address=2, product_id=0x4247)
        self.last_write_outcome = None
        self.fail_bypass = None

    def active_preset(self):
        return copy.deepcopy(self.raw)

    def status(self):
        from podgoai.tone.common import describe_preset
        return describe_preset(self.active_preset(), self.setlist, self.slot, self.name)

    def read_input_source(self):
        from podgoai.preset.catalog import input_source_name
        value = editor.PresetEditor(self.active_preset()).input_source()
        return {"source": input_source_name(value), "value": value}

    def _edit(self, change):
        ed = editor.PresetEditor(self.active_preset())
        change(ed)
        self.raw = ed.preset

    def set_input_source(self, source):
        from podgoai.preset.catalog import input_source_value
        self.calls.append(("input", source))
        self._edit(lambda ed: ed.set_input_source(input_source_value(source)))
        return {"ok": True}

    def set_gate(self, enabled=None, threshold=None, decay=None):
        self.calls.append(("gate", enabled))
        raise RuntimeError("pedal rejected input gate parameter 0")

    def set_tempo(self, bpm):
        from podgoai.preset import l6helix
        self.calls.append(("tempo", bpm))
        raw = self.active_preset()
        raw.body[l6helix.BODY_GLOBAL][l6helix.GLOBAL_TEMPO] = float(bpm)
        self.raw = raw
        return {"ok": True, "bpm": float(bpm)}

    def set_bypass(self, slot, on):
        self.calls.append(("bypass", self.setlist, self.slot, slot, on))
        if self.fail_bypass == (self.slot, slot):
            self.fail_bypass = None
            raise RuntimeError("bypass write outcome uncertain")
        self._edit(lambda ed: ed.set_bypass(slot, on))
        return {"ok": True}

    def set_snapshot(self, n):
        self.calls.append(("snapshot", n))
        self._edit(lambda ed: ed.recall_snapshot_locally(n))
        return {"ok": True}

    def recall(self, setlist, slot):
        from podgoai.tone.common import parse_setlist, parse_slot
        setlist, slot = parse_setlist(setlist), parse_slot(slot)
        self.calls.append(("recall", setlist, slot))
        if (setlist, slot) == (self.setlist, self.slot):
            return self.status()
        self.name, self.raw = copy.deepcopy(self.stored.get((setlist, slot)) or self.stored[(0, 0)])
        self.setlist, self.slot = setlist, slot
        return self.status()

    def save_preset(self, *args, **kwargs):
        self.calls.append(("save",))
        raise AssertionError("factory profiling must never save")

    def import_pgp(self, *args, **kwargs):
        self.calls.append(("import",))
        raise AssertionError("factory profiling must never import")


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))
    monkeypatch.setattr(binding, "inventory", inventory)
    from podgoai.record import ab_capture, audio_sessions, reamp
    rng = np.random.default_rng(7)

    def di(seconds, seed):
        signal = np.random.default_rng(seed).normal(0, 0.05, int(48000 * seconds)).astype("float32")
        envelope = np.repeat(rng.uniform(0.2, 1.0, int(seconds * 8) + 1), 6000)[:len(signal)]
        return signal * envelope.astype("float32")

    takes = {"metal": di(1.0, 1), "latin": di(1.2, 2)}
    monkeypatch.setattr(ab_capture, "load_di", lambda take: ({}, takes[take], 48000))
    monkeypatch.setattr(audio_sessions, "require_idle", lambda: {"query_complete": True})
    pedal = Pedal()
    renders = []

    def render(samples, rate, i, o, timings, **kwargs):
        enabled = sum(1 for b in pedal.status()["chain"] if b.get("enabled"))
        renders.append((pedal.setlist, pedal.slot, enabled))
        timings.update(actual_stream_rate=48000, stream_opened=True, stream_closed=True)
        return np.concatenate([samples * (0.3 + 0.1 * enabled), np.zeros(round(rate * 1.5), dtype="float32")])

    monkeypatch.setattr(reamp, "reamp_di", render)
    from podgoai.analyze import relations

    def fake_io(di_, output, rate_):
        level = float(20 * np.log10(np.std(output) / np.std(di_)))
        return {"relation": "input_output", "level_change_output_minus_di": {"valid": True, "p50_dbfs": level}}

    def fake_ab(a, b, rate_, di=None, repeat_a=None):
        level = float(20 * np.log10(np.std(b) / np.std(a)))
        return {"relation": "differential_ab", "level_change_b_minus_a": {"valid": True, "p50_db": level}}

    monkeypatch.setattr(relations, "analyze_io", fake_io)
    monkeypatch.setattr(relations, "analyze_ab", fake_ab)
    pgb = write_pgb(tmp_path / "backup.pgb", [fixture_body("Fx A"), fixture_body("Fx B")])
    store = JobStore(tmp_path / "queue.sqlite")
    yield SimpleNamespace(store=store, pedal=pedal, renders=renders, pgb=pgb, path=tmp_path)
    store.close()


def create(setup, job_id="profile123", **kw):
    d = tpj.validate({"kind": "tone_profile", "takes": ["metal", "latin"], "external_token": "fixed-rig",
                      "pgb_path": str(setup.pgb), "preflight": False, **kw})
    setup.store.create(job_id, d, tpj.plan(d))
    return job_id, tpj.ToneProfileAdapter(setup.pedal, setup.store, job_id, d)


def profile_db(setup):
    return ProfileStore(setup.path / "analysis" / "tone_profiles.sqlite3")


def test_validate_maps_job_block_and_plan_order(setup):
    d = tpj.validate({"kind": "tone_profile", "takes": ["metal", "latin"], "external_token": "rig",
                      "pgb_path": str(setup.pgb), "presets": ["01A"]})
    assert d["job"]["scope"]["wip_policy"] == "none" and d["job"]["scope"]["save_scope"] == "none"
    assert d["job"]["target"]["setlist"] == 0 and d["job"]["purpose"] == "preset_output"
    assert [p["slot_label"] for p in d["profile"]["presets"]] == ["01A"]
    kinds = [t["kind"] for t in tpj.plan(d)]
    assert kinds[:4] == ["output_prepare", "profile_load", "profile_configure", "output_preflight"]
    assert kinds[-3:] == ["profile_discard", "profile_restore", "profile_analyze"]
    assert kinds.count("profile_capture") == 4 * 2
    with pytest.raises(ValueError, match="empty factory slots"):
        tpj.validate({"kind": "tone_profile", "takes": ["metal"], "external_token": "rig",
                      "pgb_path": str(setup.pgb), "presets": ["03A"]})
    with pytest.raises(ValueError, match="unsupported"):
        tpj.validate({"kind": "tone_profile", "takes": ["metal"], "external_token": "rig",
                      "pgb_path": str(setup.pgb), "save": True})


def test_shared_intake_dispatches_tone_profile(setup):
    from podgoai.record.experiments import intake
    d, planner = intake({"kind": "tone_profile", "takes": ["metal"], "external_token": "rig",
                         "pgb_path": str(setup.pgb), "presets": ["01B"]})
    assert planner is tpj.plan and d["job"]["same_di_required"] is False
    assert d["max_render_attempts"] == 2 * 4 + 4


def test_dry_run_counts_and_existing_rows(setup):
    plan = tpj.dry_run(str(setup.pgb), ["metal", "latin"], store_path=setup.path / "p.sqlite3")
    assert plan["renders"] == 2 * 4 * 2 and plan["unique_renders"] == 4 * 2
    assert plan["analyses"] == plan["missing_measurements"] == 2 * (1 + 3 * 2) * 2
    assert plan["summary"]["effect_placements"] == 6
    assert plan["playback_seconds_lower_bound"] == pytest.approx(4 * (1.0 + 1.5 + 1.2 + 1.5))


def test_full_run_never_saves_discards_verified_and_returns_to_origin(setup):
    origin = out.native_id(setup.pedal.raw)
    job, adapter = create(setup)
    result = tpj.run(setup.store, job, adapter)
    assert result["state"] == "completed", [(t["id"], t["error"]) for t in result["tasks"] if t["error"]]
    assert (setup.pedal.setlist, setup.pedal.slot) == (1, 0) and out.native_id(setup.pedal.raw) == origin
    assert not any(c[0] in ("save", "import", "gate") for c in setup.pedal.calls)
    assert all(c[1] == 0 for c in setup.pedal.calls if c[0] == "bypass")
    assert len(setup.renders) == 8 and all(r[0] == 0 for r in setup.renders)
    load = next(t for t in result["tasks"] if t["id"] == "load-01A")["result"]
    assert set(load["input_gate_as_stored"]) == {"noiseGate", "threshold", "decay"}
    discards = {t["id"]: t["result"] for t in result["tasks"] if t["kind"] == "profile_discard"}
    assert discards["discard-01A"]["left_for"] == "01B" and discards["discard-01B"]["left_for"] == "01C"
    assert ("recall", 0, 2) in setup.pedal.calls
    report = tpj.summary(result, setup.store)
    assert report["factory_discards_verified"] == 2 and report["original_return_verified"]
    assert report["captures_completed"] == 16 and report["new_renders"] == 8
    assert report["wip_used"] is False and report["factory_preset_saved"] is False
    analysis = report["analysis"]
    assert analysis["complete"] and analysis["presets_ingested"] == 2
    assert analysis["measurements_inserted"] == 14 and analysis["measurements_existing"] == 14
    with profile_db(setup) as db:
        amp_cab = db.configurations("amp_cab")
        assert len(amp_cab) == 1 and len(amp_cab[0]["sources"]) == 2
        rows = db.measurements_for(amp_cab[0]["config_id"], "io")
        assert len(rows) == 2 and rows[0]["features"]["level_p50_db"]["valid"]
        assert rows[0]["features"]["band_1k_db"]["value"] is None
        effects = db.configurations("effect")
        assert len(effects) == 3 and all(len(db.measurements_for(e["config_id"], "ab")) == 2 for e in effects)
        combos = [m for e in effects for m in db.measurements_for(e["config_id"], "io")]
        assert len(combos) == 6 and all(m["reference_id"] == "di" for m in combos)
        assert all(m["features"]["level_p50_db"]["valid"] for m in combos)
        assert db.configurations("eq_setting") and not db.measurements_for(db.configurations("eq_setting")[0]["config_id"])


def test_effect_io_is_stored_when_its_base_capture_is_invalid(setup):
    from podgoai.record.tone_profile_ingest import ingest_job
    job, adapter = create(setup, presets=["01A"])
    assert tpj.run(setup.store, job, adapter)["state"] == "completed"
    snapshot = setup.store.snapshot(job)
    next(t for t in snapshot["tasks"] if t["id"] == "capture-01A-base-0")["result"]["error_code"] = "alignment_failed"
    fresh = setup.path / "fresh.sqlite3"
    report = ingest_job(snapshot, lambda *a, **k: None, lambda key: None, store_path=fresh)
    assert report["invalid_captures"] == ["base:metal"]
    assert len(report["effects_without_valid_base"]) == 3
    assert all(item.endswith(":metal") for item in report["effects_without_valid_base"])
    assert report["measurements_inserted"] == 1 + 3 + 3 * 2
    with ProfileStore(fresh) as db:
        effects = db.configurations("effect")
        assert sum(len(db.measurements_for(e["config_id"], "io")) for e in effects) == 6
        assert sum(len(db.measurements_for(e["config_id"], "ab")) for e in effects) == 3


def test_unsaved_tap_tempo_of_the_original_is_restored_after_recall(setup):
    from podgoai.preset import l6helix
    stored = setup.pedal.raw.body[l6helix.BODY_GLOBAL][l6helix.GLOBAL_TEMPO]
    setup.pedal.set_tempo(60.25)
    assert stored != 60.25
    origin = out.native_id(setup.pedal.raw)
    job, adapter = create(setup, presets=["01A"])
    result = tpj.run(setup.store, job, adapter)
    assert result["state"] == "completed", [(t["id"], t["error"]) for t in result["tasks"] if t["error"]]
    assert (setup.pedal.setlist, setup.pedal.slot) == (1, 0) and out.native_id(setup.pedal.raw) == origin
    assert setup.pedal.calls[-1] == ("tempo", 60.25)
    restore = next(t for t in result["tasks"] if t["id"] == "restore")["result"]
    assert restore["attempted"] and restore["readback_verified"]
    assert adapter.receipt("source-buffer-repair")["readback_verified"]


def test_repeat_noise_of_the_same_input_fills_feature_repeat_error(setup, monkeypatch):
    from podgoai.record import repeat_noise
    seen = []

    def summary(take="", input_id=""):
        seen.append(input_id)
        return {"pairs": 3, "octave_10_abs_db": {"1000_hz": {"pairs": 3, "p90_abs_db": 0.4, "max_abs_db": 0.6}},
                "segment_abs_db": {"sustain_level_db": {"pairs": 3, "p90_abs_db": 0.2, "max_abs_db": 0.3}}}

    monkeypatch.setattr(repeat_noise, "summary", summary)
    job, adapter = create(setup, presets=["01A"])
    assert tpj.run(setup.store, job, adapter)["state"] == "completed"
    assert set(seen) == set(adapter.receipt("inputs").values())
    with profile_db(setup) as db:
        row = db.measurements_for(db.configurations("amp_cab")[0]["config_id"], "io")[0]
        assert row["repeat_count"] == 3
        assert row["features"]["band_1k_db"]["repeat_error"] == 0.4
        assert row["features"]["sustain_level_db"]["repeat_error"] == 0.2
        assert row["features"]["hiss_db"]["repeat_error"] is None


def test_save_and_structural_commands_are_refused(setup):
    job, adapter = create(setup)
    for command in ("save_preset", "import_pgp", "set_model", "reset_work_slot"):
        with pytest.raises(RuntimeError, match="refused"):
            adapter.call(command, "x")
    with pytest.raises(RuntimeError, match="only to return"):
        adapter.call("recall", "user", 5)
    assert not any(c[0] in ("save", "import") for c in setup.pedal.calls)


def test_foreign_edit_in_factory_buffer_is_never_discarded(setup, monkeypatch):
    job, adapter = create(setup)
    original_discard = adapter.discard

    def edited_then_discard(task, job_):
        setup.pedal._edit(lambda ed: ed.set_bypass(5, False))
        return original_discard(task, job_)

    monkeypatch.setattr(adapter, "discard", edited_then_discard)
    result = tpj.run(setup.store, job, adapter)
    assert result["state"] == "recovery_required"
    assert (setup.pedal.setlist, setup.pedal.slot) == (0, 0)
    assert not any(c[0] in ("save", "import") for c in setup.pedal.calls)
    assert not tpj.summary(result, setup.store)["original_return_verified"]


def test_uncertain_write_is_recovery_only_until_explicit_retry(setup):
    setup.pedal.fail_bypass = (0, 3)
    job, adapter = create(setup)
    first = tpj.run(setup.store, job, adapter)
    assert first["state"] == "blocked_device"
    assert (setup.pedal.setlist, setup.pedal.slot) == (1, 0)
    assert len(setup.renders) == 4
    calls = len(setup.pedal.calls)
    adapter = tpj.ToneProfileAdapter(setup.pedal, setup.store, job, first["definition"])
    second = tpj.run(setup.store, job, adapter)
    assert second["state"] == "blocked_device" and len(setup.renders) == 4
    assert adapter.receipt("failure")["error"] == "communication_unstable_recovery_only"
    assert not any(c[0] in ("bypass", "input", "gate") for c in setup.pedal.calls[calls:])
    assert tpj.reset_for_retry(setup.store, job)["ok"]
    adapter = tpj.ToneProfileAdapter(setup.pedal, setup.store, job, first["definition"])
    third = tpj.run(setup.store, job, adapter)
    assert third["state"] == "completed", [(t["id"], t["error"]) for t in third["tasks"] if t["error"]]
    assert len(setup.renders) == 8
    assert (setup.pedal.setlist, setup.pedal.slot) == (1, 0)
    assert not any(c[0] in ("save", "import") for c in setup.pedal.calls)


def test_paused_job_resumes_where_it_stopped(setup, monkeypatch):
    job, adapter = create(setup)
    original_discard = adapter.discard

    def pause_after_first_discard(task, job_):
        result = original_discard(task, job_)
        with setup.store.db:
            setup.store.db.execute("UPDATE jobs SET state='paused' WHERE id=?", (job,))
        return result

    monkeypatch.setattr(adapter, "discard", pause_after_first_discard)
    first = tpj.run(setup.store, job, adapter)
    assert first["state"] == "paused" and (setup.pedal.setlist, setup.pedal.slot) == (1, 0)
    assert tpj.summary(first, setup.store)["analysis"]["presets_ingested"] == 1
    setup.store.control(job, "ready")
    adapter = tpj.ToneProfileAdapter(setup.pedal, setup.store, job, first["definition"])
    second = tpj.run(setup.store, job, adapter)
    assert second["state"] == "completed"
    assert len(setup.renders) == 8


def test_uncertain_capture_without_cache_requires_approval(setup, monkeypatch):
    from podgoai.record import reamp
    job, adapter = create(setup)
    calls = {"n": 0}
    real = reamp.reamp_di

    def failing(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("stream dropped")
        return real(*args, **kwargs)

    monkeypatch.setattr(reamp, "reamp_di", failing)
    first = tpj.run(setup.store, job, adapter)
    assert first["state"] == "blocked_device"
    before = len(setup.renders)
    adapter = tpj.ToneProfileAdapter(setup.pedal, setup.store, job, first["definition"])
    second = tpj.run(setup.store, job, adapter)
    assert second["state"] == "blocked_device" and len(setup.renders) == before
    assert adapter.receipt("failure")["error"] == "capture_uncertain_audio_retry_requires_approval"
    assert (setup.pedal.setlist, setup.pedal.slot) == (1, 0)


def test_same_model_different_knob_is_skipped_and_never_stored(setup):
    body = fixture_body("Fx B")
    key, block = next((k, b) for k, b in body["tone"]["dsp0"].items()
                      if isinstance(b, dict) and b.get("@model") == "HD2_DM4TubeDrive")
    knob = next(p for p, v in block.items() if not p.startswith("@") and isinstance(v, float))
    block[knob] = 0.123 if abs(block[knob] - 0.123) > 0.01 else 0.9
    changed, _ = editor.PresetEditor.from_pgp({"data": body})
    setup.pedal.stored[(0, 1)] = ("Fx B", changed.preset)
    job, adapter = create(setup)
    result = tpj.run(setup.store, job, adapter)
    assert result["state"] == "completed", [(t["id"], t["error"]) for t in result["tasks"] if t["error"]]
    load = next(t for t in result["tasks"] if t["id"] == "load-01B")
    assert load["result"]["skipped"] == "device_differs_from_backup"
    assert load["result"]["differences"] == [{"reason": "value_differs", "slot": 2, "param": knob,
                                              "backup": pytest.approx(fixture_body()["tone"]["dsp0"][key][knob]),
                                              "device": pytest.approx(block[knob])}]
    assert not any(c[0] == "bypass" and c[2] == 1 for c in setup.pedal.calls)
    assert all(r[1] == 0 for r in setup.renders)
    with profile_db(setup) as db:
        sources = {s["preset_slot"] for c in db.configurations() for s in c["sources"]}
        assert sources == {"01A"}
    assert (setup.pedal.setlist, setup.pedal.slot) == (1, 0)


def test_device_chain_differing_from_backup_skips_preset(setup):
    other = fixture_body("Fx B")
    block = next(b for b in other["tone"]["dsp0"].values()
                 if isinstance(b, dict) and b.get("@model") == "HD2_DM4TubeDrive")
    block["@model"] = "HD2_DistScream808Mono"
    write_pgb(setup.pgb, [fixture_body("Fx A"), other])
    job, adapter = create(setup)
    result = tpj.run(setup.store, job, adapter)
    assert result["state"] == "completed", [(t["id"], t["error"]) for t in result["tasks"] if t["error"]]
    report = tpj.summary(result, setup.store)
    assert report["skipped_presets"] and report["skipped_presets"][0]["skipped"] == "device_differs_from_backup"
    assert report["analysis"]["skipped"][0]["slot"] == "01B"
