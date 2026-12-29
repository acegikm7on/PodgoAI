"""Reserve hardware render attempts before dispatch, including final validation."""
from contextvars import ContextVar
from functools import wraps

CURRENT = ContextVar('podgo_render_budget', default=None)


class RenderLimit(RuntimeError): pass


class RenderBudget:
    def __init__(self, limits, initial=None, writer=None):
        self.max_b=int(limits.get('max_new_b_renders',24))
        self.max_total=int(limits.get('max_new_renders',self.max_b*2))
        self.used=dict((initial or {}).get('reserved_attempts',{'a':0,'b':0}))
        self.phases=dict((initial or {}).get('phases',{}))
        self.writer=writer
        self.phase='search'
    def reserve(self,side):
        if sum(self.used.values())>=self.max_total or (side=='b' and self.used['b']>=self.max_b):
            raise RenderLimit('strict render budget exhausted before dispatch')
        self.used[side]+=1
        self.phases.setdefault(self.phase,{'a':0,'b':0})[side]+=1
        if self.writer is not None:
            self.writer(self.report())
    def report(self):
        return {'reserved_attempts':dict(self.used),'phases':self.phases,
                'max_new_b_renders':self.max_b,'max_new_renders':self.max_total}


def limited(function):
    @wraps(function)
    def run(*args,**kwargs):
        existing=CURRENT.get()
        budget=existing or RenderBudget(kwargs.get('budgets') or {})
        token=CURRENT.set(budget)
        try:
            result=function(*args,**kwargs)
            result['render_budget']=budget.report()
            return result
        finally:
            CURRENT.reset(token)
    return run
