"""Freeze one representative DI attack by note-size percentile, never output level."""
import hashlib
import math
import numpy as np


def content_hash(di):
    return hashlib.sha256(np.asarray(di,dtype=np.float32).reshape(-1).tobytes()).hexdigest()


def select_note(takes,percentile=80):
    if not math.isfinite(percentile) or not 0<=percentile<=100:
        raise ValueError('note percentile must be 0..100')
    candidates=[]
    for take in takes:
        dry=np.asarray(take['di'],dtype=np.float32).reshape(-1);rate=int(take['samplerate'])
        if rate<=0 or not np.all(np.isfinite(dry)): raise ValueError('invalid DI')
        hop=max(1,round(.01*rate));n=len(dry)//hop
        if not n: continue
        env=np.sqrt(np.mean(dry[:n*hop].reshape(n,hop).astype(float)**2,axis=1))
        floor=max(1e-6,float(env.max())*10**(-30/20));events=[]
        for i,value in enumerate(env):
            previous=float(env[max(0,i-3):i].mean()) if i else 0.
            if value>floor and value>2*previous and (not events or i*hop-events[-1]>=round(.20*rate)):
                events.append(i*hop)
        for i,onset in enumerate(events):
            next_onset=events[i+1] if i+1<len(events) else len(dry)
            end=min(next_onset,onset+round(.65*rate))
            if end-onset<round(.30*rate): continue
            attack=dry[onset:onset+round(.08*rate)]
            size=float(np.sqrt(np.mean(attack.astype(float)**2)))
            if size<=floor: continue
            start=max(0,onset-round(.02*rate))
            candidates.append({'parent':str(take['take_id']),'start_sample':start,'end_sample':end,
                'onset_sample':onset,'samplerate':rate,'size_rms':size,
                'parent_sha256':content_hash(dry),'sha256':content_hash(dry[start:end])})
    if not candidates: raise ValueError('no isolated DI notes with at least 300 ms available')
    candidates.sort(key=lambda x:(x['size_rms'],x['parent'],x['onset_sample']))
    rank=max(1,math.ceil(percentile/100*len(candidates)))
    selected=dict(candidates[rank-1])
    selected.update(percentile=percentile,rank=rank,candidate_count=len(candidates),
        metric='first_80ms_rms',method='nearest_rank',detector_version=1)
    selected['id']=f"{selected['parent']}:note-p{percentile:g}:{selected['start_sample']}-{selected['end_sample']}:{selected['sha256'][:12]}"
    return selected


def selected_audio(selection,dry,rate):
    dry=np.asarray(dry,dtype=np.float32).reshape(-1)
    start,end=selection['start_sample'],selection['end_sample']
    if (int(rate)!=selection['samplerate'] or not 0<=start<end<=len(dry)
            or content_hash(dry)!=selection['parent_sha256']):
        raise ValueError('selected note parent contents, rate or bounds changed')
    piece=dry[start:end].copy()
    if content_hash(piece)!=selection['sha256']: raise ValueError('selected note contents changed')
    return piece
