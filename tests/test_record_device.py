"""The recorder uses the one POD Go endpoint that carries the dry DI."""

from podgoai.record.devices import find_podgo_input, podgo_inputs


def _device(name, inputs, hostapi, host, index=0):
    return {
        "index": index,
        "name": name,
        "inputs": inputs,
        "hostapi": hostapi,
        "host": host,
        "default_samplerate": 44100,
    }


def test_wdm_ks_is_the_podgo_input_not_the_repeated_windows_names():
    devices = [
        _device("Microsoft Sound Mapper - Input", 2, 0, "MME", 0),
        _device("Digital Audio Interface (Line 6 POD Go)", 1, 2, "Windows WASAPI", 1),
        _device("Digital Audio Interface(2- Line 6 POD Go)", 4, 1, "Windows DirectSound", 2),
        _device("Digital Audio Interface (Line 6 POD Go)", 4, 3, "Windows WDM-KS", 3),
        _device("마이크(Realtek Audio)", 2, 0, "MME", 4),
    ]
    matches = podgo_inputs(devices)
    assert [info["index"] for info in matches] == [3]
    assert find_podgo_input(devices)["index"] == 3


def test_two_multichannel_podgos_both_remain_choices():
    devices = [
        _device("POD Go", 4, 3, "Windows WDM-KS", 1),
        _device("POD Go Wireless", 4, 3, "Windows WDM-KS", 2),
    ]
    assert [info["index"] for info in podgo_inputs(devices)] == [1, 2]


def test_missing_podgo_is_not_replaced_with_another_input():
    devices = [_device("Microsoft Sound Mapper - Input", 2, 0, "MME")]
    assert find_podgo_input(devices) is None
