"""Durable TC1 caller's measured 0.01 Tone/Level neighborhood search.

No model-predicted coordinates: each ranked point must pass the existing
measurement/objective. The incumbent wins ties and every new neighborhood
is exhausted before it may be called a local optimum.
"""
from podgoai.record.engine import Budget,History


def search_grid_01(start_tone,start_level,probe,budgets,*,target=None,context=None):
    from podgoai.record.optimize import LevelShapeObjective,_candidate
    target=target or {};context=context or {};budget=Budget(budgets);history=History()
    minimum_improvement=float(budgets.get('min_score_improvement',0.0 if target.get('tone_metric')=='visqol_nsim' else .0005))
    import math
    if not math.isfinite(minimum_improvement) or minimum_improvement<0: raise ValueError('invalid min_score_improvement')
    center=(round(start_tone*100),round(start_level*100));measured={};best=None
    termination='budget_exhausted';complete=False
    while not budget.stopped():
        budget.iterations+=1
        points=sorted({(t,l) for t in range(max(0,center[0]-1),min(100,center[0]+1)+1)
                      for l in range(max(0,center[1]-1),min(100,center[1]+1)+1)},
                      key=lambda p:(abs(p[0]-center[0])+abs(p[1]-center[1]),p))
        complete=True
        for point in points:
            if point in measured:continue
            # max_iterations limits neighborhoods, not points within a neighborhood.
            if (budget.evaluations>=budget.max_evaluations or budget.renders>=budget.max_renders
                or budget.max_renders-budget.renders<int(budgets.get('grid_renders_per_point',1))):
                complete=False;break
            values={'tone':point[0]/100,'level':point[1]/100}
            metrics=probe(values['tone'],values['level'])
            budget.evaluations+=1;budget.renders+=int((metrics or {}).get('new_b_renders') or 0)
            assessment=LevelShapeObjective(target).evaluate(metrics or {})
            trial=history.record(target,context,values,metrics or {},assessment);measured[point]=trial
            if (trial['feasible'] and trial['loss'] is not None and
                    (best is None or trial['loss']<best['loss']-minimum_improvement)):
                best=trial
        if not complete:break
        if best is None:termination='no_feasible_measured_point';break
        next_center=(round(best['parameters']['tone']*100),round(best['parameters']['level']*100))
        if next_center==center:
            termination='measured_0.01_neighborhood_verified';break
        center=next_center
    return {'best':None if best is None else _candidate(best),
            'candidates':[_candidate(t) for t in history.trials], 'trials':history.trials,
            'parameter_evaluations':budget.evaluations,'new_b_renders':budget.renders,
            'iterations':budget.iterations,'termination':termination,
            'error':None if best else 'no feasible measured grid point',
            'grid':{'step':.01,'selection_min_score_improvement':minimum_improvement,
                    'threshold_scope':'numerical selection threshold in reported loss_unit; not a hearing threshold','measured_points':len(measured),'last_neighborhood_complete':complete,
                    'scope':'local measured neighborhoods, not exhaustive 0..1 search'}}
