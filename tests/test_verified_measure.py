import numpy as np
from podgoai.record import ab_capture as ab
from podgoai.record import trials
from podgoai.analyze import MEASUREMENT_VERSION
from podgoai.record.jacobian_history import analysis_signature


class Pedal:
    def __init__(self):
        self.snapshots = []
    def status(self):
        raise AssertionError("redundant status read")
    def set_snapshot(self, index):
        self.snapshots.append(index)


def test_verified_trial_cache_never_opens_usb_or_audio(monkeypatch):
    delta = {"analysis_signature": analysis_signature(), "measurement_version": MEASUREMENT_VERSION, "shape_delta": [0.1] * 10, "active_rms_db": -0.45}
    monkeypatch.setattr(trials, "find_trial", lambda *a: {"tone_b_minus_a": delta})
    monkeypatch.setattr(trials, "suggest_level", lambda *a: {})
    def forbidden(*a, **k):
        raise AssertionError("device or audio was opened for a cached trial")
    monkeypatch.setattr(ab, "_with_reamp", forbidden)
    p = Pedal()
    result = ab.measure_pair(p, np.ones(100), 48000, "take", 0, 1,
                             verified_sides=({}, {}))
    assert result["tone_b_minus_a"] == delta
    assert result["reused_a"] and result["reused_b"]
    assert p.snapshots == []


def test_refresh_bypasses_verified_trial_shortcut(monkeypatch):
    monkeypatch.setattr(ab, "_with_reamp", lambda *a: "live-path")
    assert ab.measure_pair(Pedal(), np.ones(100), 48000, "take", 0, 1,
                           refresh=True, verified_sides=({}, {})) == "live-path"


def test_fresh_verified_render_switches_snapshot_without_status_read(monkeypatch):
    monkeypatch.setattr(ab, "_load_cached_tone", lambda *a: None)
    monkeypatch.setattr(ab, "_cache_file", lambda *a: None)
    monkeypatch.setattr(ab, "_store_cached_tone", lambda *a: None)
    monkeypatch.setattr(ab, "reamp_di", lambda *a: np.ones(10))
    p = Pedal()
    preset = {"chain": []}
    tone, got, reused = ab._cached_render(p, np.ones(10), 48000,
        {"index": 0}, {"index": 1}, "take", 1, False, {}, "render_b_s",
        verified_preset=preset)
    assert p.snapshots == [1]
    assert got is preset and not reused
    assert len(tone) == 10


def test_stale_measurement_is_not_accepted_as_current_cache(monkeypatch):
    stale={"measurement_version":MEASUREMENT_VERSION-1,"shape_delta":[.1]*10,"active_rms_db":-.45}
    monkeypatch.setattr(trials,"find_trial",lambda *a:{"tone_b_minus_a":stale})
    monkeypatch.setattr(ab,"_load_cached_tone",lambda *a:None)
    monkeypatch.setattr(ab,"_with_reamp",lambda *a:"fresh-measurement-required")
    assert ab.measure_pair(Pedal(),np.ones(100),48000,"take",0,1,
                           verified_sides=({},{}))=="fresh-measurement-required"
