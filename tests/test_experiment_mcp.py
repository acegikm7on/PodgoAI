def test_mcp_registers_durable_endpoints_without_opening_usb(tmp_path,monkeypatch):
    from podgoai import mcp
    import mcp.server.mcpserver as sdk
    from podgoai.record.experiment_service import ExperimentService
    monkeypatch.setenv('PODGOAI_TAKES',str(tmp_path))
    registered={}
    class Server:
        def __init__(self,*a,**k): pass
        def tool(self):
            def register(f): registered[f.__name__]=f; return f
            return register
        def run(self,**k): pass
    monkeypatch.setattr(sdk,'MCPServer',Server)
    monkeypatch.setattr(mcp,'configure_logging',lambda:None)
    monkeypatch.setattr(mcp,'claim_server_slot',lambda:True)
    monkeypatch.setattr(mcp,'ensure_startup_shortcut',lambda:None)
    monkeypatch.setattr(mcp,'ensure_monitor_process',lambda:False)
    monkeypatch.setattr(mcp,'start_idle_watch',lambda:None)
    monkeypatch.setattr(mcp,'_run_mcp_with_monitor',lambda server:None)
    monkeypatch.setattr(ExperimentService,'recover',lambda self:None)
    starts=[]
    monkeypatch.setattr(ExperimentService,'start',lambda self,definition,job_id=None:
        starts.append((definition,job_id)) or {'state':'blocked_audio_review','job_id':'synthetic'})
    def forbidden(): raise AssertionError('USB must not open')
    monkeypatch.setattr(mcp,'_session',forbidden)
    mcp.main()
    assert {'podgo_measure_output','podgo_abort_measurement','podgo_resume_measurement',
            'podgo_device_pairs','podgo_measurement_recover'} <= registered.keys()
    assert {'podgo_experiment_start','podgo_experiment_status','podgo_experiment_control',
            'podgo_experiment_events','podgo_audio_audit','podgo_audio_review'} <= registered.keys()
    result=registered['podgo_experiment_start']({'tc':'tc1','purpose':'calibration','takes':['take'],
        'work_slot':'02B','fixed_gain':.2,'external_token':'fixed'})
    assert result['state']=='blocked_audio_review'
    assert starts[-1][0]['work_slot']=='02B'

    import inspect
    assert inspect.signature(registered['podgo_optimize']).parameters['fixed_gain'].default is None
    assert inspect.signature(registered['podgo_optimize']).parameters['work_slot'].default is inspect.Parameter.empty
    legacy=registered['podgo_optimize']('take',work_slot='02B',fixed_gain=.2,external_token='fixed',target_confirmed=True,
            target={'feature_ranges':{'crest_db':[-1,1]}})
    assert legacy['state']=='blocked_audio_review'
    assert starts[-1][0]['work_slot']=='02B' and starts[-1][0]['fixed_gain']==.2

    assert {'podgo_abc_listen','podgo_abc_result','podgo_abc_feedback'} <= registered.keys()
    from podgoai.analyze.event_level import ATTACK_WEIGHT,SUSTAIN_WEIGHT
    assert registered['podgo_measurement_standard']()['weights']=={
        'attack':ATTACK_WEIGHT,'common_sustain':SUSTAIN_WEIGHT}

    assert 'podgo_measurement_plan' in registered
    denied=registered['podgo_ab_measure'](refresh=True)
    assert not denied['ok'] and not denied['audio_opened']
    assert 'refresh_reason' in denied['error']
