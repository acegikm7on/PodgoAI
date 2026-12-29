import threading
import numpy as np
import pytest
from podgoai.record.performance import PerformanceTrace, CURRENT, summarize
from podgoai.record.analysis_pipeline import measure_batch
from podgoai.record.prepared_audio import PreparedAudio


def test_timing_unions_overlap_instead_of_double_counting():
    now=[0.]
    trace=PerformanceTrace(clock=lambda:now[0])
    with trace.span('audio.playback_capture'):
        now[0]=1
        with trace.span('analysis.compare'):
            now[0]=4
        now[0]=5
    now[0]=8
    report=trace.report(True)
    assert report['playback_capture_s']==5
    assert report['non_playback_s']==3
    assert report['analysis_playback_overlap_s']==3
    assert report['elapsed_s']==8
    assert summarize([report,report])['elapsed_s']==16
    assert report['ai']['scope'].startswith('deterministic worker only')


def test_pipeline_actually_overlaps_and_commits_on_owner_thread():
    second_capture=threading.Event()
    analysis_started=threading.Event()
    owner=threading.get_ident(); commits=[]; threads=[]
    trace=PerformanceTrace(); token=CURRENT.set(trace)
    def capture(item,pool):
        if item==2:
            assert analysis_started.wait(2)
            second_capture.set()
        def compare():
            threads.append(threading.get_ident())
            with CURRENT.get().span('analysis.compare'):
                if item==1:
                    analysis_started.set()
                    assert second_capture.wait(2), 'analysis serialized before next capture'
                return item*10
        return pool.submit(compare,lambda result:result+1)
    def consume(item,result):
        assert threading.get_ident()==owner
        commits.append((item,result))
    try: measure_batch([1,2,3],capture,consume)
    finally: CURRENT.reset(token)
    assert commits==[(1,11),(2,21),(3,31)]
    assert all(thread!=owner for thread in threads)
    assert trace.report()['counters']['analysis_submitted']==3


def test_serial_path_stops_before_next_capture():
    captures=[]
    def capture(item,pool):
        assert pool is None
        captures.append(item)
        return {'valid':False}
    def consume(*args): raise ValueError('invalid measurement')
    with pytest.raises(ValueError,match='invalid'):
        measure_batch([1,2],capture,consume,enabled=False)
    assert captures==[1]


def test_capture_failure_drains_prior_result_without_masking_error():
    release=threading.Event(); commits=[]
    def capture(item,pool):
        if item==2:
            release.set()
            raise ValueError('audio failed')
        def compare():
            assert release.wait(2)
            return 42
        return pool.submit(compare,lambda x:x)
    with pytest.raises(ValueError,match='audio failed'):
        measure_batch([1,2],capture,lambda item,result:commits.append((item,result)))
    assert commits==[(1,42)]


def test_analysis_exception_propagates_and_worker_is_joined():
    def capture(item,pool):
        def compare(): raise ValueError('bad alignment')
        return pool.submit(compare,lambda x:x)
    with pytest.raises(ValueError,match='bad alignment'):
        measure_batch([1],capture,lambda *a:None)


def test_resampling_cache_is_content_bound_and_memory_bounded():
    cache=PreparedAudio(max_bytes=32); calls=[]
    def convert(samples,a,b):
        calls.append(True)
        return np.asarray(samples,dtype=np.float32)*2
    audio=np.arange(4,dtype=np.float32)
    first=cache.resample(convert,audio,44100,48000)
    assert cache.resample(convert,audio.copy(),44100,48000) is first
    assert not first.flags.writeable
    audio[0]=9
    assert cache.resample(convert,audio,44100,48000)[0]==18
    cache.resample(convert,audio,48000,44100)
    assert cache.bytes<=32 and len(calls)==3


def test_service_timing_survives_new_store_instance(tmp_path):
    from podgoai.record.jobs import JobStore
    from podgoai.record.experiment_service import ExperimentService
    path=tmp_path/'jobs.sqlite'
    store=JobStore(path); store.create('job',{},[])
    trace=PerformanceTrace(writer=lambda report:store.write_receipt('performance:'+report['run_id'],'job','measured',report))
    with trace.span('device.command'): pass
    trace.checkpoint(True); store.close()
    service=ExperimentService(None,None,None,None,None,None,path=path)
    report=service.status('job')['performance']
    assert report['totals']['attempts']==1
    assert report['runs'][0]['complete']
    assert report['runs'][0]['categories']['device.command']['count']==1


def test_measure_pair_deferred_analysis_has_same_result(monkeypatch):
    from podgoai.record import ab_capture as ab, trials
    from podgoai.record.analysis_pipeline import AnalysisPool, DeferredMeasurement
    delta={'active_rms_db':-.45,'shape_delta':[.1]*10}
    monkeypatch.setattr(trials,'find_trial',lambda *a:None)
    monkeypatch.setattr(trials,'suggest_level',lambda *a:{})
    owners=[]
    monkeypatch.setattr(trials,'record_trial',lambda *a:owners.append(threading.get_ident()))
    monkeypatch.setattr(ab,'_cached_render',lambda *a:(np.ones(100,dtype=np.float32),{},False))
    monkeypatch.setattr(ab,'_with_reamp',lambda pedal,di,rate,body,timings:body(di,rate,None,None))
    monkeypatch.setattr(ab,'_tone_delta',lambda compared:delta)
    monkeypatch.setattr(ab,'compare_same_di',lambda *a:{'note':None})
    monkeypatch.setattr(ab,'_load_cached_tone',lambda *a:None)
    monkeypatch.setattr(ab,'_cache_file',lambda *a:None)
    audio=np.ones(100,dtype=np.float32)
    serial=ab.measure_pair(None,audio,48000,'one',0,1,verified_sides=({},{}))
    pool=AnalysisPool()
    try:
        pending=ab.measure_pair(None,audio,48000,'one',0,1,verified_sides=({},{}),analysis_pool=pool)
        assert isinstance(pending,DeferredMeasurement)
        result=pending.resolve()
    finally: pool.close()
    assert result['tone_b_minus_a']==serial['tone_b_minus_a']
    assert owners==[threading.get_ident()]*2


def test_informational_events_do_not_request_attention(tmp_path):
    from podgoai.record.jobs import JobStore
    from podgoai.record.experiment_service import ExperimentService
    path=tmp_path/'jobs.sqlite'; store=JobStore(path)
    store.event('job','save_reconciled:receipt',{})
    store.event('job','awaiting_listen',{})
    store.close(); calls=[]
    service=ExperimentService(None,None,None,None,None,None,notifier=calls.append,path=path)
    service.deliver_notifications(); service.deliver_notifications()
    assert [event['kind'] for event in calls]==['awaiting_listen']
