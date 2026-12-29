"""Session stash restores the first value, not a preset backup."""

from podgoai.tone.common import ControlError
from podgoai.tone.stash import SessionStash, restore_session


class _State:
    def __init__(self, setlist=1, slot=4):
        self.setlist = setlist
        self.slot = slot


class FakePedal:
    def __init__(self):
        self.device = self
        self.state = _State()
        self.writes = []

    def active_state(self):
        return self.state

    def set_param(self, slot, name, value):
        self.writes.append(("param", slot, name, value))
        return {"ok": True, "slot": slot, "param": name, "value": value}

    def set_bypass(self, slot, enabled):
        self.writes.append(("bypass", slot, enabled))
        return {"ok": True, "slot": slot, "enabled": enabled}

    def set_input_source(self, source):
        self.writes.append(("input", source))
        return {"ok": True, "source": source}


def test_restore_writes_the_original_values_in_reverse():
    stash = SessionStash()
    stash.bind_preset(1, 4)
    stash.remember("param:0:Drive", {"kind": "param", "slot": 0, "name": "Drive", "value": 4.5})
    stash.remember("param:0:Drive", {"kind": "param", "slot": 0, "name": "Drive", "value": 9})
    stash.remember("bypass:0", {"kind": "bypass", "slot": 0, "enabled": True})
    pedal = FakePedal()
    result = restore_session(stash, pedal)
    assert result["restored"] == 2
    assert pedal.writes == [
        ("bypass", 0, True),
        ("param", 0, "Drive", 4.5),
    ]
    assert stash.entries() == []


def test_restore_refuses_a_different_preset():
    stash = SessionStash()
    stash.bind_preset(1, 4)
    stash.remember("bypass:0", {"kind": "bypass", "slot": 0, "enabled": False})
    pedal = FakePedal()
    pedal.state = _State(1, 5)
    try:
        restore_session(stash, pedal)
    except ControlError as exc:
        assert "different preset" in str(exc)
    else:
        raise AssertionError("expected ControlError")
    assert pedal.writes == []
    assert stash.entries()


def test_instructions_keep_recording_analysis_and_control_on_one_server():
    from podgoai.mcp import INSTRUCTIONS

    assert "one server" in INSTRUCTIONS
    assert "podgo_restore_session" in INSTRUCTIONS
    assert "does not decide if the tone is good" in INSTRUCTIONS


def test_unlabeled_input_source_is_not_rewritten():
    stash = SessionStash()
    stash.bind_preset(1, 4)
    stash.remember("input", {"kind": "input", "source": None, "value": 7})
    pedal = FakePedal()
    try:
        restore_session(stash, pedal)
    except ControlError as exc:
        assert "no label" in str(exc)
    else:
        raise AssertionError("expected ControlError")
    assert pedal.writes == []
