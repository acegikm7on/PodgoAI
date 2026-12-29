"""Continuous duplex loop with bounded ring storage; never owns vendor USB."""
import threading,time
import numpy as np
from podgoai.record.reamp import place_reamp,latency_samples
from podgoai.record.audio_resources import register,unregister
from podgoai.record.performance import span


class LoopAudio:
    def __init__(self,di,rate=48000,stream_factory=None,route=None):
        self.rate=rate;self.di=np.asarray(di,dtype=np.float32).reshape(-1)
        if not len(self.di) or not np.isfinite(self.di).all():raise ValueError('invalid live DI')
        self.play=place_reamp(self.di);self.capacity=max(8*rate,2*len(self.di))
        self.ring=np.zeros(self.capacity,dtype=np.float32);self.count=0
        self.lock=threading.Lock();self.errors=[];self.stream=None;self.factory=stream_factory;self.route=route
    def callback(self,indata,outdata,frames,_time,status):
        outdata.fill(0)
        with self.lock:
            count=self.count
            if status:self.errors.append(str(status))
            sent=0
            while sent<frames:
                pos=(count+sent)%len(self.di);n=min(frames-sent,len(self.di)-pos)
                outdata[sent:sent+n,:4]=self.play[pos:pos+n];sent+=n
            copied=0
            while copied<frames:
                pos=(count+copied)%self.capacity;n=min(frames-copied,self.capacity-pos)
                self.ring[pos:pos+n]=indata[copied:copied+n,0];copied+=n
            self.count+=frames
    def position(self):
        with self.lock:return self.count
    def read(self,start,end):
        with self.lock:
            if end>self.count or start<max(0,self.count-self.capacity) or start<0:raise RuntimeError('live ring window unavailable')
            out=np.empty(end-start,dtype=np.float32);copied=0
            while copied<len(out):
                pos=(start+copied)%self.capacity;n=min(len(out)-copied,self.capacity-pos)
                out[copied:copied+n]=self.ring[pos:pos+n];copied+=n
            return out
    def wait_to(self,position,check=lambda:None):
        deadline=time.monotonic()+max(3.,(position-self.position())/self.rate+3.)
        while self.position()<position:
            check()
            if self.errors:raise RuntimeError('live callback status: '+';'.join(self.errors))
            if not self.stream.active:raise RuntimeError('live stream stopped unexpectedly')
            if time.monotonic()>deadline:raise RuntimeError('live callback made no progress')
            time.sleep(.02)
    def open(self):
        from podgoai.record.audio_sessions import before_open
        before_open()
        if self.route is None:
            import sounddevice as sd
            hosts=sd.query_hostapis()
            matches=[i for i,d in enumerate(sd.query_devices()) if 'podgo' in d['name'].lower().replace(' ','')
                     and d['max_input_channels']>=4 and d['max_output_channels']>=4 and 'ASIO' in hosts[d['hostapi']]['name']]
            if len(matches)>1:raise ValueError('multiple ASIO POD Go devices; explicit route required')
            if matches:self.route=({'index':matches[0],'host':'ASIO'},{'index':matches[0],'host':'ASIO'})
            else:
                from podgoai.record.ab_capture import _reamp_route
                self.route=_reamp_route()
        if self.factory is None:
            import sounddevice as sd
            self.factory=sd.Stream
        with span('audio.stream_open'):
            self.stream=self.factory(device=(self.route[0]['index'],self.route[1]['index']),samplerate=self.rate,
                channels=(4,4),dtype='float32',blocksize=0,callback=self.callback)
        register(self.stream)
        try:
            if abs(float(self.stream.samplerate)-self.rate)>.01:raise RuntimeError('live stream rate mismatch')
            self.stream.start()
            self.delay_samples=latency_samples(self.stream.latency,self.rate)
        except BaseException:self.close();raise
        return self
    def close(self):
        stream=self.stream
        if stream is None:return
        try:
            if stream.active:stream.stop()
        finally:
            try:stream.close()
            finally:unregister(stream);self.stream=None


class LevelController:
    """Bounded online root finding; input error is phase-matched LU, target zero."""
    def __init__(self,value,low,high,max_step=.02,tolerance=.2):
        self.value=value;self.low=low;self.high=high;self.step=max_step;self.tolerance=tolerance
        self.slope=20.;self.previous=None
    def next(self,error):
        if not np.isfinite(error):raise ValueError('invalid live level error')
        if self.previous:
            old_value,old_error=self.previous;delta=self.value-old_value
            if abs(delta)>=.009:
                slope=(error-old_error)/delta
                if 2.<slope<100.:self.slope=.6*self.slope+.4*slope
        self.previous=(self.value,error)
        if abs(error)<=self.tolerance:return self.value
        delta=float(np.clip(-error/self.slope,-self.step,self.step))
        self.value=round(float(np.clip(self.value+delta,self.low,self.high)),2)
        return self.value
