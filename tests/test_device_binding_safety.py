import pytest

from podgoai.pedal import usb_transport
from podgoai.record import device_binding, devices


def test_unrelated_audio_endpoint_keeps_inventory_and_is_not_selectable(monkeypatch):
    control = usb_transport.DeviceInfo(
        0x0E41, 0x4247, "POD Go", 0, 1, 129, bus=1, address=3
    )
    pedal = {
        "name": "ASIO POD Go", "host": "ASIO", "hostapi": 0, "index": 4,
        "inputs": 4, "outputs": 4,
    }
    other = {**pedal, "name": "Virtual Audio", "index": 5, "inputs": 8, "outputs": 8}
    endpoints = [pedal]
    monkeypatch.setattr(usb_transport, "list_devices", lambda: [control])
    monkeypatch.setattr(devices, "list_input_devices", lambda: list(endpoints))
    monkeypatch.setattr(devices, "list_output_devices", lambda: list(endpoints))

    before = device_binding.inventory("asio")
    selected = device_binding.select(before)
    endpoints.append(other)
    after = device_binding.inventory("asio")
    assert after == before
    assert device_binding.resolve(selected, after) == selected
    choice = {
        "inventory_id": after["inventory_id"], "bus": 1, "address": 3,
        "input": 5, "output": 5, "physical_pair_confirmed": True,
    }
    with pytest.raises(ValueError):
        device_binding.select(after, choice)
