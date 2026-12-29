import pytest
from podgoai.record import audio_review as a


def test_review_required_before_audio_and_invalidated_by_driver_change(tmp_path,monkeypatch):
    monkeypatch.setenv('PODGOAI_TAKES',str(tmp_path))
    report={'fingerprint':'driver-a','drivers':[{'name':'podgo'}]}
    monkeypatch.setattr(a,'inventory',lambda:report)
    with pytest.raises(RuntimeError,match='audio_review_required'): a.require_review()
    with pytest.raises(ValueError):
        a.review(report,confirmed_48k=True,driver_path_reviewed=False,dump_reviewed=True,notes='not reviewed')
    a.review(report,confirmed_48k=True,driver_path_reviewed=True,dump_reviewed=True,notes='explicit user review')
    assert a.require_review()['fingerprint']=='driver-a'
    report['fingerprint']='driver-b'
    with pytest.raises(RuntimeError,match='driver_changed'): a.require_review()


def test_review_expires_instead_of_reusing_old_rate_confirmation(tmp_path,monkeypatch):
    monkeypatch.setenv('PODGOAI_TAKES',str(tmp_path))
    report={'fingerprint':'driver-a','drivers':[{}]}
    monkeypatch.setattr(a,'inventory',lambda:report)
    monkeypatch.setattr(a.time,'time',lambda:0)
    a.review(report,confirmed_48k=True,driver_path_reviewed=True,dump_reviewed=True,notes='explicit review')
    monkeypatch.setattr(a.time,'time',lambda:86401)
    with pytest.raises(RuntimeError,match='expired'): a.require_review()


def test_limited_route_confirmation_does_not_unlock_optimization(tmp_path,monkeypatch):
    monkeypatch.setenv('PODGOAI_TAKES',str(tmp_path))
    report={'fingerprint':'driver-a','drivers':[{}]}
    monkeypatch.setattr(a,'inventory',lambda:report)
    a.confirm_route_check(report,True,True,'user confirmed current 48k and closed apps')
    assert a.require_route_confirmation()['scope']=='route_check_only'
    with pytest.raises(RuntimeError,match='audio_review_required'): a.require_review()


def test_format_toggle_guide_does_not_reset_or_retry_audio():
    report=a.recovery_guide()
    assert report['error_code']==-9996
    assert report['manual_action_required']
    assert not report['automatically_changes_windows_settings']
    assert not report['retry_automatically']
    assert '48kHz' in ' '.join(report['steps'])


def test_experiment_consent_is_explicit_and_does_not_claim_crash_review(tmp_path,monkeypatch):
    monkeypatch.setenv('PODGOAI_TAKES',str(tmp_path))
    monkeypatch.setattr(a,'inventory',lambda:{'fingerprint':'x','drivers':[{}]})
    with pytest.raises(ValueError): a.confirm_experiment_consent(False,'')
    entry=a.confirm_experiment_consent(True,'user explicitly requested experiment')
    assert a.require_review()['scope']=='user_authorized_experiment'
    assert not entry['dump_reviewed'] and not entry['safe_driver_proven']
