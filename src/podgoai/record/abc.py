"""One shared playhead and stream for A/reference and B/C candidates."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication,QComboBox,QLabel,QLineEdit,QPushButton
from podgoai.record.ab import PairPlayer,CompareWindow,fill_loop,FADE_SECONDS


class ABCPlayer(PairPlayer):
    def set_buffers_many(self,buffers,rate):
        if set(buffers) != {'a','b','c'} or not isinstance(rate,int) or rate<=0:
            raise ValueError('three sides and a positive integer sample rate are required')
        arrays={k:np.ascontiguousarray(v,dtype=np.float32) for k,v in buffers.items()}
        if (any(v.ndim!=1 or not len(v) or not np.isfinite(v).all() for v in arrays.values())
                or len({len(v) for v in arrays.values()})!=1):
            raise ValueError('ABC requires equal nonempty finite mono buffers')
        self.halt();self._samples=arrays;self._rate=rate;self._pos=0;self._side='a'
        self._weights=np.array([1.,0.,0.],dtype=np.float32)
        self._fade_start=self._weights.copy();self._target='a';self._remaining=0

    def press(self,side):
        if side not in self._samples:raise ValueError('side must be a, b or c')
        if not self.active:
            with self._lock:
                self._weights=np.eye(3,dtype=np.float32)[('a','b','c').index(side)]
                self._fade_start=self._weights.copy();self._target=side;self._remaining=0
        return super().press(side)

    def _render(self,frames):
        if not self._samples:return np.zeros(frames,dtype=np.float32)
        target=np.eye(3,dtype=np.float32)[('a','b','c').index(self._side)]
        fade=max(1,round(self._rate*FADE_SECONDS))
        if self._side != self._target:
            # Retarget from the current mix, including an interrupted fade.
            self._fade_start=self._weights.copy();self._remaining=fade;self._target=self._side
        if self._remaining:
            progress=np.clip((fade-self._remaining+np.arange(1,frames+1))/fade,0,1)
            weights=self._fade_start[:,None]*(1-progress)+target[:,None]*progress
            self._remaining=max(0,self._remaining-frames)
        else:
            weights=np.repeat(target[:,None],frames,axis=1)
        pieces=[];position=self._pos
        for side in ('a','b','c'):
            piece,position=fill_loop(self._samples[side],self._pos,frames);pieces.append(piece)
        self._pos=position
        if frames:self._weights=weights[:,-1].astype(np.float32)
        return np.sum(np.vstack(pieces)*weights,axis=0).astype(np.float32)


def load_session(path):
    record=json.loads(path.read_text(encoding='utf-8'))
    bundle=Path(record['bundle'])
    if bundle.parent.resolve()!=path.parent.resolve():raise ValueError('bundle must belong to session directory')
    if hashlib.sha256(bundle.read_bytes()).hexdigest()!=record['bundle_sha256']:
        raise ValueError('ABC audio bundle changed')
    with np.load(bundle,allow_pickle=False) as data:
        buffers={k:data[k] for k in ('a','b','c')};rate=int(data['samplerate'])
    return record,buffers,rate


class ABCWindow(CompareWindow):
    def __init__(self,buffers,rate,choice_path,record):
        super().__init__(buffers['a'],buffers['b'],rate,choice_path)
        self._player=ABCPlayer();self._player.set_buffers_many(buffers,rate)
        self.setWindowTitle('A/B/C · Tone comparison')
        self.setFixedSize(360,248)
        self._record=record
        row=self.layout().itemAt(0).layout()
        button=QPushButton('C');button.setFixedHeight(64)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(lambda _checked=False:self._press('c'))
        self._buttons['c']=button;row.addWidget(button)
        # Letter keys are handled only outside text/rating editors below.
        layout=self.layout()
        label=QLabel('A: Reference · B/C: Candidates  |  '+('Level matched' if record['level_match'] else 'Measured levels'))
        layout.insertWidget(0,label)
        self._rating=QComboBox()
        self._rating.addItems(['Closer to A: No selection','B','C','Tie','Neither'])
        layout.insertWidget(2,self._rating)
        self._notes=QLineEdit();self._notes.setPlaceholderText('Listening notes (optional)')
        layout.insertWidget(3,self._notes)
        self._next_button.setText('Finish comparison')
        self._paint()

    def keyPressEvent(self,event):
        if not isinstance(self.focusWidget(),(QLineEdit,QComboBox)) and event.text().lower() in ('a','b','c'):
            self._press(event.text().lower());event.accept();return
        super().keyPressEvent(event)

    def _next(self):
        # A playing button is never interpreted as the user's rating/adoption.
        self._write(self._preference())
        self._player.halt();self.close()

    def _write(self,playing):
        if self._wrote:return
        self._wrote=True
        from podgoai.record.abc_listen import _write
        _write(self._choice_path,{'session_id':self._record['session_id'],
            'playing_side':playing,
            'closer_to_a':{0:None,1:'b',2:'c',3:'tie',4:'neither'}[self._rating.currentIndex()],
            'notes':self._notes.text(),'preset_adopted':False,'purpose':'tone_similarity_calibration'})


def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if len(args)!=1:raise ValueError('usage: python -m podgoai.record.abc SESSION.json')
    path=Path(args[0]);record,buffers,rate=load_session(path)
    app=QApplication.instance() or QApplication(sys.argv)
    window=ABCWindow(buffers,rate,path.with_suffix('.choice.json'),record)
    window.show();return app.exec()


if __name__=='__main__':raise SystemExit(main())
