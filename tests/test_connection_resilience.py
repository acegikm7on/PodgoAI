"""Offline reconnection, ambiguity and stream ownership regressions."""
from types import SimpleNamespace
import sys

from podgoai.record import devices, gui, catalog


def endpoint(index=1, name='POD Go'):
    return dict(index=index, name=name, host='Windows WDM-KS', hostapi=3,
                inputs=4, default_samplerate=44100)


def window(tmp_path, monkeypatch):
    monkeypatch.setenv('PODGOAI_SKIP_PRESET_USB', '1')
    monkeypatch.setenv('PODGOAI_TAKES', str(tmp_path / 'takes'))
    monkeypatch.setenv('PODGOAI_SETTINGS', str(tmp_path / 'settings.json'))
    monkeypatch.setattr(gui, 'list_input_devices', lambda: [])
    return gui.RecorderWindow()


def test_headless_discovery_never_guesses_between_two_pedals():
    assert devices.find_podgo_input([endpoint(1), endpoint(2)]) is None


def test_unique_name_rebinds_after_index_change():
    selected = devices.select_input([endpoint(8)], endpoint(1))
    assert selected['index'] == 8


def test_duplicate_names_require_selection():
    assert devices.select_input([endpoint(1), endpoint(2)], endpoint(1)) is None


def test_selected_device_missing_never_falls_back_to_other_pedal():
    assert devices.select_input([endpoint(2, 'POD Go Wireless')],
                                endpoint(1), require_choice=True) is None


def test_backend_refresh_closes_and_initializes_before_enumeration(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, 'sounddevice', SimpleNamespace(
        _terminate=lambda: calls.append('terminate'),
        _initialize=lambda: calls.append('initialize')))
    monkeypatch.setattr(devices, 'list_input_devices', lambda: calls.append('list') or [])
    devices.refresh_input_devices()
    assert calls == ['terminate', 'initialize', 'list']


def test_recording_or_playback_defers_refresh(tmp_path, monkeypatch, app):
    w = window(tmp_path, monkeypatch)
    monkeypatch.setattr(gui, 'refresh_input_devices', lambda: (_ for _ in ()).throw(AssertionError()))
    for mode in ('recording', 'playing'):
        w.transport.set_mode(mode)
        w._refresh_audio()
        assert not w._audio_busy
    w.close()


def test_busy_refresh_blocks_recording(tmp_path, monkeypatch, app):
    w = window(tmp_path, monkeypatch)
    w._device = endpoint()
    w._audio_busy = True
    monkeypatch.setattr(gui, 'Recorder', lambda *a, **kw: (_ for _ in ()).throw(AssertionError()))
    w._begin_recording()
    assert w._recorder is None
    assert w.transport.mode == 'idle'
    w.close()


def test_missing_then_connected_recovers_without_catalog_usb(tmp_path, monkeypatch, app):
    w = window(tmp_path, monkeypatch)
    w._audio_received({'devices': []})
    assert w._device is None
    assert w._audio_timer.interval() == 4000
    w._audio_received({'devices': [endpoint(9)]})
    assert w._device['index'] == 9
    assert w._audio_timer.interval() == 30000
    assert 'recognized' in w.audio_status.text()
    w.close()


def test_duplicate_choice_invalidated_when_topology_changes(tmp_path, monkeypatch, app):
    w = window(tmp_path, monkeypatch)
    w._apply_audio_devices([endpoint(1), endpoint(2)])
    assert w._device is None
    w._choose_audio(2)
    assert w._device['index'] == 2
    w._apply_audio_devices([endpoint(1), endpoint(2)])
    assert w._device['index'] == 2
    w._apply_audio_devices([endpoint(1)])
    assert w._device is None
    w.close()


def test_stream_failure_closes_resource_latches_and_does_not_retry(tmp_path, monkeypatch, app):
    w = window(tmp_path, monkeypatch)
    w._device = endpoint()
    calls = []
    class BadRecorder:
        def __init__(self, *args, **kw):
            assert kw['samplerate'] == 48000
            calls.append('created')
        def start(self):
            raise RuntimeError('device busy')
        def stop(self):
            calls.append('closed')
    monkeypatch.setattr(gui, 'Recorder', BadRecorder)
    w._begin_recording()
    assert calls == ['created', 'closed']
    assert w._audio_fault
    w._begin_recording()
    w._refresh_audio()
    assert calls == ['created', 'closed']
    assert not w._audio_busy
    w.close()


def test_multiple_usb_pedals_do_not_open_or_reuse_cached_catalog(tmp_path, monkeypatch):
    monkeypatch.setenv('PODGOAI_TAKES', str(tmp_path))
    monkeypatch.delenv('PODGOAI_SKIP_PRESET_USB', raising=False)
    monkeypatch.setattr(catalog, 'edit_is_running', lambda: False)
    from podgoai.pedal import usb_transport
    from podgoai.tone import control
    monkeypatch.setattr(usb_transport, 'list_devices', lambda: [object(), object()])
    monkeypatch.setattr(control, 'PodGoControl', lambda: (_ for _ in ()).throw(AssertionError()))
    assert catalog.read_user_presets_result()['status'] == 'selection_required'


def test_usb_without_explicit_target_refuses_ambiguity(monkeypatch):
    from podgoai.pedal import usb_transport as usb
    import pytest
    pedals = [SimpleNamespace(bus=1, address=2), SimpleNamespace(bus=1, address=3)]
    monkeypatch.setattr(usb, '_vendor_devices', lambda: pedals)
    monkeypatch.setattr(usb, '_find_vendor_interface', lambda d: (0, 1, 129))
    t = usb.UsbTransport()
    with pytest.raises(usb.TransportError, match='Multiple'):
        t._locate()
    assert t._locate(bus=1, address=3) is pedals[1]


def test_refresh_preserves_saved_take_tags(tmp_path, monkeypatch, app):
    import numpy as np
    from podgoai.record.takes import find_take
    w = window(tmp_path, monkeypatch)
    preset = dict(setlist='user', slot=0, slot_label='01A', name='My tone')
    w._apply_catalog([preset])
    w._pills[0].setChecked(True)
    take = w.finish_take(np.zeros((800, 2), dtype=np.float32), 800)
    w._select(take['id'])
    w._apply_audio_devices([endpoint(1)])
    w._apply_audio_devices([endpoint(2)])
    w._choose_audio(1)
    assert find_take(take['id'])['presets'] == [preset]
    w.close()


def test_failed_stream_start_always_closes_handle(monkeypatch):
    from podgoai.record.capture import Recorder
    import pytest
    calls = []
    class Stream:
        def start(self):
            raise RuntimeError('busy')
        def close(self):
            calls.append('closed')
    monkeypatch.setitem(sys.modules, 'sounddevice', SimpleNamespace(InputStream=lambda **kw: Stream()))
    r = Recorder(1, 2, 0)
    with pytest.raises(RuntimeError, match='busy'):
        r.start()
    assert not r.active
    assert calls == ['closed']


def test_failed_stream_stop_still_closes_handle():
    from podgoai.record.capture import Recorder
    import pytest
    calls = []
    class Stream:
        def stop(self):
            raise RuntimeError('disconnected')
        def close(self):
            calls.append('closed')
    r = Recorder(1, 2, 0)
    r._stream = Stream()
    import numpy as np
    r._chunks = [np.ones((20, 3), dtype=np.float32)]
    audio, rate = r.stop()
    assert audio.shape == (20, 2)
    assert rate == 48000
    assert r.last_stop_error == 'disconnected'
    assert calls == ['closed']
    assert not r.active
