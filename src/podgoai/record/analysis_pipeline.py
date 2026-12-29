"""One bounded analysis worker; device control and persistence stay on owner."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from podgoai.record.performance import span, count, CURRENT


class DeferredMeasurement:
    def __init__(self, future, finish):
        self.future, self.finish = future, finish

    def resolve(self):
        with span('analysis.wait'):
            compared = self.future.result()
        return self.finish(compared)


class AnalysisPool:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='podgo-analysis')

    def submit(self, compare, finish):
        count('analysis_submitted')
        context = copy_context()
        return DeferredMeasurement(self.executor.submit(context.run, compare), finish)

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)


def measure_batch(items, capture, consume, *, enabled=True):
    """At most two captures resident, one comparison in flight, ordered commits.

    A capture failure still commits the preceding valid result. It never allows
    a background worker to issue USB calls or write SQLite/trials files.
    """
    pool = AnalysisPool() if enabled else None
    pending = None
    def commit(pair):
        item, result = pair
        if isinstance(result, DeferredMeasurement): result = result.resolve()
        try:
            consume(item, result)
        finally:
            trace = CURRENT.get()
            if trace: trace.checkpoint()
    try:
        for item in items:
            if pending is not None and isinstance(pending[1], DeferredMeasurement) and pending[1].future.done():
                commit(pending)
                pending = None
            try:
                current = capture(item, pool)
            except BaseException:
                if pending is not None:
                    try: commit(pending)
                    except Exception: count('analysis_drain_failures')
                raise
            if pending is not None:
                try:
                    commit(pending)
                except BaseException:
                    try: commit((item, current))
                    except Exception: count('analysis_drain_failures')
                    raise
            pending = (item, current)
            if not isinstance(current, DeferredMeasurement):
                commit(pending)
                pending = None
        if pending is not None: commit(pending)
    finally:
        if pool: pool.close()
