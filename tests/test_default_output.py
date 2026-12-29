"""Moving the Windows default output off POD Go; fake Core Audio, no device or stream."""
import pytest

from podgoai.record import default_output as do

PODGO = {"id": "{0.0.0.00000000}.{podgo}", "name": "Speakers (POD Go)"}
REALTEK = {"id": "{0.0.0.00000000}.{realtek}", "name": "Speakers (Realtek(R) Audio)"}
HDMI = {"id": "{0.0.0.00000000}.{hdmi}", "name": "LG Monitor (NVIDIA High Definition Audio)"}


class FakeCore:
    def __init__(self, endpoints, defaults, fail=()):
        self._endpoints, self.defaults, self.fail, self.sets = endpoints, dict(defaults), fail, []
    def __enter__(self): return self
    def __exit__(self, *exc): pass
    def endpoints(self): return [dict(e) for e in self._endpoints]
    def default(self, role): return self.defaults.get(role)
    def set_default(self, device_id, role):
        self.sets.append((device_id, role))
        if role in self.fail:
            raise OSError("SetDefaultEndpoint failed")
        self.defaults[role] = device_id


@pytest.fixture(autouse=True)
def takes(tmp_path, monkeypatch):
    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))


def all_roles(device):
    return {role: device["id"] for role in do.ROLES}


def test_status_reads_endpoint_ids_and_default_roles():
    core = FakeCore([PODGO, REALTEK], {**all_roles(REALTEK), "multimedia": PODGO["id"]})
    report = do.status(core)
    assert [e["id"] for e in report["endpoints"]] == [PODGO["id"], REALTEK["id"]]
    assert report["defaults"]["multimedia"]["podgo"] and not report["defaults"]["console"]["podgo"]
    assert report["podgo_is_default"] and core.sets == []


def test_moves_only_podgo_roles_to_the_single_other_output_and_restores():
    core = FakeCore([PODGO, REALTEK], {**all_roles(PODGO), "communications": REALTEK["id"]})
    result = do.move_off_podgo(api=core)
    assert result["ok"] and result["readback_verified"] and result["roles"] == ["console", "multimedia"]
    assert core.defaults == all_roles(REALTEK) and not result["audio_stream_opened"]
    back = do.restore(api=core)
    assert back["ok"] and core.defaults["console"] == PODGO["id"]
    assert core.defaults["communications"] == REALTEK["id"]


def test_no_change_when_podgo_is_not_default():
    core = FakeCore([PODGO, REALTEK], all_roles(REALTEK))
    assert do.move_off_podgo(api=core)["changed"] is False and core.sets == []


def test_several_candidates_need_a_choice_then_remember_it():
    core = FakeCore([PODGO, REALTEK, HDMI], all_roles(PODGO))
    result = do.move_off_podgo(api=core)
    assert result["state"] == "selection_required" and core.sets == []
    assert {c["id"] for c in result["candidates"]} == {REALTEK["id"], HDMI["id"]}
    assert do.move_off_podgo(HDMI["id"], api=core)["ok"]
    core.defaults = all_roles(PODGO)
    assert do.move_off_podgo(api=core)["target"]["id"] == HDMI["id"]


def test_communications_role_follows_the_output_used_for_other_roles():
    core = FakeCore([PODGO, REALTEK, HDMI], {**all_roles(REALTEK), "communications": PODGO["id"]})
    result = do.move_off_podgo(api=core)
    assert result["ok"] and result["roles"] == ["communications"] and result["target"]["id"] == REALTEK["id"]
    assert core.sets == [(REALTEK["id"], "communications")]


def test_podgo_or_unknown_device_id_is_refused():
    core = FakeCore([PODGO, REALTEK], all_roles(PODGO))
    assert not do.move_off_podgo(PODGO["id"], api=core)["ok"] and core.sets == []
    assert not do.move_off_podgo("{missing}", api=core)["ok"]


def test_failed_set_is_reported_unverified():
    core = FakeCore([PODGO, REALTEK], all_roles(PODGO), fail=("communications",))
    result = do.move_off_podgo(api=core)
    assert not result["ok"] and result["errors"] == {"communications": "SetDefaultEndpoint failed"}
    assert result["after"]["communications"]["podgo"]
