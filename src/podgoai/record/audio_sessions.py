"""Read Core Audio sessions before experimental WDM-KS stream opens."""
import os
import sys
from contextvars import ContextVar

BEFORE_OPEN = ContextVar('podgo_audio_before_open', default=None)


def before_open():
    guard = BEFORE_OPEN.get()
    if guard is not None:
        return guard()


def inspect_sessions():
    if sys.platform != 'win32':
        return {'applicable': False, 'query_complete': True, 'endpoints': [], 'errors': []}
    import comtypes
    from pycaw.pycaw import AudioUtilities
    from pycaw.api.audiopolicy import IAudioSessionControl2
    from pycaw.utils import AudioSession

    co_init = False
    try:
        comtypes.CoInitialize()
        co_init = True
    except (WindowsError, OSError):
        pass

    try:
        endpoints = []
        errors = []
        try:
            default = AudioUtilities.GetSpeakers()
            default_id = getattr(default, 'id', None)
        except Exception:
            default_id = None

        for device in AudioUtilities.GetAllDevices(device_state=1):
            name = getattr(device, 'FriendlyName', '') or ''
            if 'podgo' not in name.lower().replace(' ', ''):
                continue
            item = {'id': device.id, 'name': name, 'default_output': device.id == default_id, 'sessions': []}
            endpoints.append(item)
            try:
                enumerator = device.AudioSessionManager.GetSessionEnumerator()
                for i in range(enumerator.GetCount()):
                    try:
                        session = AudioSession(enumerator.GetSession(i).QueryInterface(IAudioSessionControl2))
                        pid = session.ProcessId
                        process = session.Process
                        proc_name = 'System Sounds'
                        if process:
                            try:
                                proc_name = process.name()
                            except Exception:
                                proc_name = f'pid:{pid}'
                        item['sessions'].append({
                            'pid': pid,
                            'process': proc_name,
                            'state': session.State,
                            'active': session.State == 1,
                            'own_process': pid == os.getpid(),
                        })
                    except Exception as sess_exc:
                        errors.append({'endpoint': device.id, 'session_index': i, 'error': str(sess_exc)})
            except Exception as exc:
                errors.append({'endpoint': device.id, 'error': str(exc)})
        return {
            'applicable': True,
            'query_complete': bool(endpoints) and not errors,
            'endpoints': endpoints,
            'errors': errors,
            'stream_opened': False,
        }
    finally:
        if co_init:
            try:
                comtypes.CoUninitialize()
            except Exception:
                pass


def require_idle(report=None):
    report = inspect_sessions() if report is None else report
    if not report.get('query_complete'):
        raise RuntimeError('audio_session_inspection_failed: cannot verify POD Go playback users')
    conflicts = [
        (e['name'], s)
        for e in report.get('endpoints', [])
        for s in e.get('sessions', [])
        if s.get('active') and not s.get('own_process')
    ]
    if conflicts:
        names = ', '.join(sorted({s['process'] for _, s in conflicts}))
        raise RuntimeError(
            'audio_session_conflict: POD Go is in use by '
            + names
            + '; stop playback or use another Windows output before resuming'
        )
    return report
