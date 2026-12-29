"""Job-local timing. Overlapping work is unioned, never added to wall time."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import threading
import time
import uuid
from podgoai import diagnostics

CURRENT = ContextVar('performance_trace', default=None)


def union_seconds(intervals):
    end = None
    total = 0.
    for start, stop in sorted(intervals):
        total += max(0., stop - max(start, end if end is not None else start))
        end = max(stop, end if end is not None else stop)
    return total


class PerformanceTrace:
    def __init__(self, writer=None, clock=time.perf_counter):
        self.clock, self.writer = clock, writer
        self.origin = clock()
        self.started_at = time.time()
        self.run_id = uuid.uuid4().hex
        self.spans, self.counters = [], {}
        self.lock = threading.Lock()

    @contextmanager
    def span(self, category, **details):
        start = self.clock() - self.origin
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            stop = self.clock() - self.origin
            with self.lock:
                self.spans.append(dict(category=category, start_s=start, end_s=stop,
                                       failed=failed, thread=threading.current_thread().name,
                                       **details))

    def count(self, name, amount=1):
        with self.lock:
            self.counters[name] = self.counters.get(name, 0) + amount

    def report(self, complete=False):
        elapsed = self.clock() - self.origin
        with self.lock:
            spans, counters = list(self.spans), dict(self.counters)
        by_category = {}
        for span in spans:
            by_category.setdefault(span['category'], []).append((span['start_s'], span['end_s']))
        playback = union_seconds(by_category.get('audio.playback_capture', []))
        analysis = union_seconds(by_category.get('analysis.compare', []))
        combined = union_seconds(by_category.get('audio.playback_capture', []) + by_category.get('analysis.compare', []))
        windows = sorted(by_category.get('audio.playback_capture', []))
        gaps = [max(0., right[0]-left[1]) for left,right in zip(windows, windows[1:])]
        # Categories can be nested or parallel. They are diagnostic, not additive.
        return dict(version=1, run_id=self.run_id, started_at=self.started_at,
                    server=diagnostics.SERVER, build=diagnostics.BUILD,
                    complete=complete, elapsed_s=elapsed, playback_capture_s=playback,
                    non_playback_s=max(0., elapsed-playback),
                    analysis_playback_overlap_s=max(0., playback+analysis-combined),
                    playback_gaps_s=gaps,
                    before_first_playback_s=windows[0][0] if windows else None,
                    after_last_playback_s=max(0., elapsed-windows[-1][1]) if windows else None,
                    categories={k:dict(count=len(v), wall_union_s=union_seconds(v),
                                       work_s=sum(b-a for a,b in v)) for k,v in by_category.items()},
                    counters=counters, spans=spans,
                    ai=dict(worker_direct_calls=0, worker_wait_s=0.,
                            scope='deterministic worker only; chat/client calls are not observed'))

    def checkpoint(self, complete=False):
        if self.writer:
            self.writer(self.report(complete))


@contextmanager
def span(category, **details):
    trace = CURRENT.get()
    if trace is None:
        yield
    else:
        with trace.span(category, **details):
            yield


def count(name, amount=1):
    trace = CURRENT.get()
    if trace: trace.count(name, amount)


def timed(category):
    def decorate(function):
        @wraps(function)
        def invoke(*args, **kwargs):
            with span(category):
                return function(*args, **kwargs)
        return invoke
    return decorate


@contextmanager
def timed_lock(lock):
    with span('worker.device_lock_wait'):
        lock.acquire()
    try:
        yield
    finally:
        lock.release()


def summarize(reports):
    keys = ('elapsed_s', 'playback_capture_s', 'non_playback_s', 'analysis_playback_overlap_s')
    totals = {key:sum(r.get(key, 0.) for r in reports) for key in keys}
    counters = {}
    device_control_s = 0.0
    for report in reports:
        for key, value in report.get('counters', {}).items():
            counters[key] = counters.get(key, 0) + value
        spans=report.get('spans') or []
        if spans:
            # Union nested device spans. device.command often contains subcategories.
            device_control_s+=union_seconds([(s['start_s'],s['end_s']) for s in spans
                                              if str(s.get('category','')).startswith('device.')])
        else:
            cats=report.get('categories') or {}
            def wall(value):
                return float(value.get('wall_union_s',value.get('wall_s',0.))) if isinstance(value,dict) else float(value)
            if 'device.command' in cats:
                device_control_s+=wall(cats['device.command'])
            else:
                device_control_s+=sum(wall(v) for k,v in cats.items() if str(k).startswith('device.'))
    # Counts are attempts and cache operations, not unique audio files.
    reuse_count = sum(v for k, v in counters.items() if 'cache_hit' in k or 'reused' in k)
    new_recordings = 0
    for report in reports:
        c=report.get('counters') or {}
        if 'render_attempts' in c: new_recordings+=c['render_attempts']
        else: new_recordings+=c.get('new_renders',c.get('renders_captured',c.get('new_b_renders',0)))
    totals.update(attempts=len(reports), counters=counters,
                  reuse_count=reuse_count,
                  new_recordings=new_recordings,
                  new_recordings_scope='capture attempts; may include failures',
                  reuse_count_scope='cache operations; not unique renders',
                  device_control_scope='union of device spans; category-only fallback is approximate',
                  device_control_s=round(device_control_s, 6),
                  excludes_server_downtime=True,
                  ai_scope='worker only; total conversational AI calls unknown')
    return totals
