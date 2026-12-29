import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from podgoai.record import abc_listen as abc
from podgoai.record.abc import ABCPlayer,ABCWindow,load_session


def test_player_three_sides_keep_one_position_and_fast_retarget_continuity():
    p=ABCPlayer();p.set_buffers_many({'a':np.ones(200),'b':np.zeros(200),'c':np.full(200,-1.)},1000)
    assert p._render(3).tolist()==[1.,1.,1.]
    p._side='b';fade=p._render(4)
    assert fade.tolist()==pytest.approx([.9,.8,.7,.6])
    p._side='c';retarget=p._render(1)
    assert retarget[0]==pytest.approx(.44)
    assert p.position==8
    p._render(10);assert p._render(2).tolist()==[-1.,-1.]


def test_player_constant_identical_audio_has_no_crossfade_gain_jump():
    p=ABCPlayer();p.set_buffers_many({k:np.full(300,.2) for k in 'abc'},1000)
    for side in 'abcacbc':
        p._side=side
        assert p._render(3)==pytest.approx(np.full(3,.2))
    with pytest.raises(ValueError):p.set_buffers_many({'a':[1],'b':[1],'c':[1,2]},48000)
    with pytest.raises(ValueError):p.set_buffers_many({'a':[1],'b':[1],'c':[np.nan]},48000)


def test_window_playing_side_is_not_rating_or_adoption(tmp_path,app):
    record={'session_id':'a'*32,'level_match':True}
    path=tmp_path/'choice.json'
    w=ABCWindow({k:np.full(100,.1) for k in 'abc'},48000,path,record)
    assert list(w._buttons)==list('abc')
    w._write('c')
    value=json.loads(path.read_text(encoding='utf-8'))
    assert value['playing_side']=='c' and value['closer_to_a'] is None
    assert value['preset_adopted'] is False
    w.close()
    w=ABCWindow({k:np.full(100,.1) for k in 'abc'},48000,tmp_path/'rated.json',record)
    w._rating.setCurrentIndex(1);w._notes.setText('C가 더 뭉뚝함');w._write('c')
    value=json.loads((tmp_path/'rated.json').read_text(encoding='utf-8'))
    assert value['closer_to_a']=='b' and value['playing_side']=='c'
    w.close()


@pytest.fixture
def offline(tmp_path,monkeypatch):
    from podgoai.record.experiments import DeviceAdapter
    from podgoai.record import ab_capture
    monkeypatch.setenv('PODGOAI_TAKES',str(tmp_path/'takes'))
    database=tmp_path/'jobs.sqlite';sqlite3.connect(database).close()
    takes=['one','two','three'];dry=np.sin(np.arange(4800)*.1).astype('float32')*.1
    inputs=[{'take_id':t,'parent':t,'di':dry,'samplerate':48000} for t in takes]
    monkeypatch.setattr(DeviceAdapter,'inputs',lambda self:iter(inputs))
    definition={'takes':takes,'external_token':'rig','slot':0,'input_db':[0]}
    a={'chain':[{'slot':0,'model':'Tube','enabled':False,'params':{'Drive':.5}}]}
    def make(job):
        b={'chain':[{'slot':0,'model':'Tube','enabled':True,'params':{'Drive':.5 if job=='B' else .3}}]}
        pairs={t:{'preset_a':a,'preset_b':b,'job':job} for t in takes}
        return dict(definition),'round-0',{},pairs
    monkeypatch.setattr(abc,'_round',lambda db,job,task:make(job))
    def aligned(item,pair,definition):
        ratio=.5 if pair['job']=='B' else .25
        return dry,[dry,dry*ratio],{'level_db':20*np.log10(ratio),'parameters':pair['preset_b']['chain'][0]['params']}
    monkeypatch.setattr(abc,'_aligned',aligned)
    def forbidden(*a,**k):raise AssertionError('no audio render or USB')
    monkeypatch.setattr(ab_capture,'measure_pair',forbidden)
    return database,make,aligned


def test_cached_prepare_all_takes_matching_and_provenance(offline):
    db,_,_=offline
    r=abc.prepare('B','C',path=db,prior_feedback='B가 살짝 뭉뚝함')
    record,buffers,rate=load_session(abc.session_path(r['session_id']))
    assert rate==48000 and r['takes']==['one','two','three']
    assert len(r['segments'])==3 and r['new_recordings']==0 and not r['preset_changed']
    assert buffers['a']==pytest.approx(buffers['b'])
    assert buffers['a']==pytest.approx(buffers['c'])
    assert record['prior_feedback']=='B가 살짝 뭉뚝함'
    bmeta=record['provenance'][0]['b']
    assert bmeta['gain_db']==pytest.approx(6.020599913)


def test_context_and_reference_changes_refused(offline,monkeypatch):
    db,make,aligned=offline
    def wrong_context(db,job,task):
        result=make(job)
        if job=='C':result[0]['external_token']='other-rig'
        return result
    monkeypatch.setattr(abc,'_round',wrong_context)
    with pytest.raises(ValueError,match='physical context'):abc.prepare('B','C',path=db)
    monkeypatch.setattr(abc,'_round',lambda db,job,task:make(job))
    def wrong_a(item,pair,d):
        dry,tones,meta=aligned(item,pair,d)
        if pair['job']=='C':tones[0]=tones[0]*.9
        return dry,tones,meta
    monkeypatch.setattr(abc,'_aligned',wrong_a)
    with pytest.raises(ValueError,match='waveform'):abc.prepare('B','C',path=db)


def test_unmatched_mode_blind_mapping_and_bundle_integrity(offline,monkeypatch):
    db,_,_=offline
    monkeypatch.setattr(abc.secrets,'randbelow',lambda n:1)
    r=abc.prepare('B','C',path=db,level_match=False,blind=True)
    _,buffers,_=load_session(abc.session_path(r['session_id']))
    assert r['mapping']=={'b':'c','c':'b'}
    assert buffers['b']==pytest.approx(buffers['a']*.25)
    assert abc.result(r['session_id'])['mapping'] is None
    answer=abc.feedback(r['session_id'],notes='B가 살짝 뭉뚝함')
    assert answer['chat_feedback']['closer_to_a'] is None and not answer['preset_adopted']
    Path(r['bundle']).write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):load_session(abc.session_path(r['session_id']))
    with pytest.raises(ValueError):abc.result('../wrong')


def test_missing_raw_cache_never_records(monkeypatch):
    from podgoai.analyze.event_level import MODEL
    from podgoai.record import measurement_cache
    monkeypatch.setattr(measurement_cache,'load_render',lambda *a:(None,None))
    item={'di':np.ones(20)*.1,'samplerate':48000,'take_id':'x'}
    pair={'tone_b_minus_a':{'measurement_valid':True,'alignment':{'verified':True},
                           'event_level':{'valid':True,'model':MODEL,'attack_common_sustain_db':0}},
          'preset_a':{'chain':[]},'preset_b':{'chain':[]}}
    with pytest.raises(FileNotFoundError,match='no recording'):
        abc._aligned(item,pair,{'external_token':'rig'})
    pair['tone_b_minus_a']['event_level']['valid']=False
    with pytest.raises(ValueError,match='evidence'):abc._aligned(item,pair,{'external_token':'rig'})


def test_round_selection_and_receipt_parameter_scope():
    with sqlite3.connect(':memory:') as db:
        db.executescript('CREATE TABLE jobs(id,definition);CREATE TABLE tasks(job_id,id,state,kind,result);CREATE TABLE receipts(job_id,state,payload);')
        db.execute('INSERT INTO jobs VALUES(?,?)',('j',json.dumps({'slot':0,'input_db':[0]})))
        for i,value in enumerate((.4,.5)):
            result={'measurement_scope':'full_inputs','clips':[{'id':'take'}],'parameters':{'Output':value}}
            db.execute('INSERT INTO tasks VALUES(?,?,?,?,?)',('j',f'round-{i}','completed','round',json.dumps(result)))
            pair={'source':{'clip_id':'take'},'preset_b':{'chain':[{'params':{'Output':value}}]}}
            db.execute('INSERT INTO receipts VALUES(?,?,?)',('j','measured',json.dumps(pair)))
        with pytest.raises(ValueError,match='explicitly'):abc._round(db,'j','')
        _,task,result,pairs=abc._round(db,'j','round-1')
        assert task=='round-1' and pairs['take']['preset_b']['chain'][0]['params']['Output']==.5


def test_repeat_listen_reuses_prepared_audio_and_active_window(tmp_path,monkeypatch):
    monkeypatch.setenv('PODGOAI_TAKES',str(tmp_path))
    monkeypatch.setattr(abc,'_active',None);monkeypatch.setattr(abc,'_prepared',{})
    session='a'*32;bundle=abc.folder()/(session+'.npz');bundle.write_bytes(b'fixed')
    import hashlib
    r={'session_id':session,'bundle':str(bundle),'bundle_sha256':hashlib.sha256(b'fixed').hexdigest(),
       'seconds':1,'takes':['one'],'level_match':True,'blind':False,'new_recordings':0,
       'preset_changed':False,'output':'POD Go shared USB 1/2'}
    calls=[]
    def prepare(*a,**k):calls.append('prepare');abc._write(abc.session_path(session),r);return r
    monkeypatch.setattr(abc,'prepare',prepare)
    class Process:
        def poll(self):return None
    monkeypatch.setattr(abc.subprocess,'Popen',lambda *a,**k:Process())
    first=abc.listen('b','c',launch=False)
    second=abc.listen('b','c',launch=True)
    again=abc.listen('b','c',launch=True)
    assert len(calls)==1 and second['reused_prepared_audio']
    assert again['ok'] and again['reused_session'] and again['session_id']==first['session_id']
    assert abc.listen('other','c')['state']=='listening_active'
