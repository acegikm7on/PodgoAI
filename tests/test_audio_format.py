import pytest

from podgoai.record import audio_format as af

PCM = af._PCM


class FakeCore:
    def __init__(self, formats, fail=False, ignore=False):
        self.formats = dict(formats)
        self.fail, self.ignore = fail, ignore
        self.writes = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def endpoints(self):
        return [{"id": "play", "name": "Speaker (2- Line 6 POD Go)", "flow": "playback"},
                {"id": "rec", "name": "Digital Audio Interface (2- Line 6 POD Go)", "flow": "recording"},
                {"id": "other", "name": "Realtek", "flow": "playback"}]

    def device_format(self, device_id):
        return self.formats[device_id]

    def set_format(self, device_id, endpoint, mix):
        self.writes.append((device_id, af.parse(endpoint), af.parse(mix)))
        if self.fail:
            raise OSError("E_ACCESSDENIED")
        if not self.ignore:
            self.formats[device_id] = endpoint


@pytest.fixture(autouse=True)
def _takes(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))


def test_parse_round_trips_extensible_format():
    raw = af.build(2, 48000, 24, 24, 0x3, PCM)
    fmt = af.parse(raw)
    assert fmt == {"tag": 0xFFFE, "channels": 2, "rate": 48000, "bits": 24, "block_align": 6,
                   "valid_bits": 24, "channel_mask": 0x3, "subformat": PCM}
    assert af.meets_target(fmt)
    assert not af.meets_target(af.parse(af.build(2, 44100, 24, 24, 0x3, PCM)))
    assert not af.meets_target(af.parse(af.build(2, 48000, 16, 16, 0x3, PCM)))


def test_status_reads_only_podgo_endpoints_without_writes():
    core = FakeCore({"play": af.build(2, 48000, 24, 24, 3, PCM), "rec": af.build(1, 44100, 16, 16, 4, PCM)})
    result = af.status(core)
    assert [r["id"] for r in result["endpoints"]] == ["play", "rec"]
    assert result["all_meet_target"] is False and result["audio_stream_opened"] is False
    assert core.writes == []


def test_set_target_changes_only_differing_endpoint_and_restores():
    core = FakeCore({"play": af.build(2, 48000, 24, 24, 3, PCM), "rec": af.build(1, 44100, 16, 16, 4, PCM)})
    result = af.set_target(core)
    assert result["ok"] and result["readback_verified"]
    (device, endpoint, mix), = core.writes
    assert device == "rec" and endpoint["rate"] == 48000 and endpoint["valid_bits"] == 24
    assert mix["subformat"] == af._FLOAT and mix["bits"] == 32
    assert af.set_target(core)["changed"] is False
    restored = af.restore(core)
    assert restored["ok"] and af.parse(core.formats["rec"])["rate"] == 44100


@pytest.mark.parametrize("kwargs", [{"fail": True}, {"ignore": True}])
def test_unverified_change_is_reported_once_with_manual_step(kwargs):
    core = FakeCore({"play": af.build(2, 44100, 24, 24, 3, PCM), "rec": af.build(1, 48000, 24, 24, 4, PCM)},
                    **kwargs)
    result = af.set_target(core)
    assert result["ok"] is False and result["readback_verified"] is False
    assert len(core.writes) == 1 and "Sound settings" in result["next"]
