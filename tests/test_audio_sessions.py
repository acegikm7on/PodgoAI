import sys
from types import SimpleNamespace
import numpy as np
import pytest
from podgoai.record import audio_sessions as a
from podgoai.record.reamp import reamp_di,ReampSession


def report(*sessions):
    return {'query_complete':True,'endpoints':[{'name':'Line 6 POD Go','sessions':list(sessions)}]}


def test_inactive_sessions_and_our_process_are_not_conflicts():
    r=report({'active':False,'process':'Cursor.exe'},
             {'active':True,'own_process':True,'process':'pythonw.exe'})
    assert a.require_idle(r) is r


def test_active_other_apps_and_system_sounds_block_with_names():
    for name in ('Cursor.exe','System Sounds'):
        with pytest.raises(RuntimeError,match='audio_session_conflict.*'+name):
            a.require_idle(report({'active':True,'process':name}))


def test_missing_inspection_is_not_reported_as_idle():
    with pytest.raises(RuntimeError,match='audio_session_inspection_failed'):
        a.require_idle({'query_complete':False})


@pytest.mark.parametrize('persistent',[False,True])
def test_conflict_stops_before_opening_any_audio_stream(monkeypatch,persistent):
    calls=[]
    monkeypatch.setitem(sys.modules,'sounddevice',SimpleNamespace(Stream=lambda **kw:calls.append(kw)))
    def conflict(): a.require_idle(report({'active':True,'process':'other.exe'}))
    token=a.BEFORE_OPEN.set(conflict)
    try:
        with pytest.raises(RuntimeError,match='audio_session_conflict'):
            if persistent: ReampSession(1,2,48000).open()
            else: reamp_di(np.ones(100),48000,1,2)
        assert calls==[]
    finally: a.BEFORE_OPEN.reset(token)


def test_guard_checks_again_for_every_new_open():
    calls=[]
    token=a.BEFORE_OPEN.set(lambda:calls.append(True))
    try: a.before_open();a.before_open()
    finally:a.BEFORE_OPEN.reset(token)
    a.before_open()
    assert calls==[True,True]
