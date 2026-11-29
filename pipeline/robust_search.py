"""Paired budgets, feasible incumbents and independent per-slot enumeration."""
import json
from time import perf_counter
import numpy as np
from pipeline.robust_design import CRITERIA
from pipeline.simulated_annealing import optimize, cooling_factor, estimate_initial_temperature

SEEDS=[11,23,37,53,71]
METHODS=['sa','calibrado','azar']


def design():
    for scenario in ['B','C']:
        for tol in [0,25,50,np.inf]:
            yield scenario,0,tol, METHODS if tol==25 else ['calibrado']
    for k in [1,2,3,4,5]:
        yield ('D' if k<=3 else 'E' if k==4 else '34-historico'),k,25,METHODS if k in (1,4) else ['calibrado']
    # Additional initialization sensitivity; results are reported as a distinct method.
    yield 'E',4,25,['sa-reparacion-amplia']
    yield 'D',1,np.inf,['calibrado']
    yield 'C-sin-respaldo',0,25,['calibrado']
    yield 'C-exploratorio',0,np.inf,['calibrado']
    yield 'C',0,25,['calibrado-desde-B']


def move(state,r,positions):
    i=int(r.integers(len(state)))
    j=i if positions or r.random()<.30 else int(r.integers(len(state)))
    a=int(r.integers(len(state[i])));b=int(r.integers(len(state[j])))
    left=list(state[i]);right=left if i==j else list(state[j])
    if i!=j and len(left)>3 and len(right)<5 and r.random()<.35:
        right.insert(b,left.pop(a))
    else:left[a],right[b]=right[b],left[a]
    s=list(state);s[i]=tuple(left);s[j]=tuple(right)
    return tuple(s)


def trial(inv,number,scenario,k,tol,method,seed,budget):
    started=perf_counter();miss=inv.slot.cache_info().misses
    original=inv.original; comp=scenario not in ('C-sin-respaldo','C-exploratorio')
    rng=np.random.default_rng(seed+10000);best=None;best_h=np.inf;first=None
    trace=[];pilot=0;accepted=np.nan;prep=0;prep_sec=0.;temperature=np.nan
    tag=f'I{number}-{scenario}-{CRITERIA[k]}-{tol:g}-{method}-{seed}-{budget}'
    def score(s):
        nonlocal best,best_h,first
        inv.check_inventory(s)
        info=inv.stats(s,k,tol,comp)
        h,bad,geo,compatible,ordered,inversion,energy=info
        ok=geo and (compatible or not comp) and ordered and bad==0
        if ok:
            if first is None:first=(len(trace)+1,h)
            if h<best_h:best,best_h=s,h
        trace.append([tag,len(trace)+1,h,bad,geo,compatible,ordered,inversion,energy,
                      best_h if best is not None else np.nan,' '.join(str(inv.catalog[i,o][0]) for i,o in enumerate(s)),np.nan,None])
        return energy
    base_energy=score(original)
    start=original
    if method=='exacto' or method=='calibrado-desde-B':
        before=perf_counter();start,prep=inv.exact(tol);prep_sec=perf_counter()-before
    elif not trace[0][6]:
        start=tuple(o if inv.slot(i,o).inversion<=tol+1e-9 and method!='sa-reparacion-amplia' else
                    tuple(sorted(o,key=lambda j:-inv.coils[j]['outer_diameter'])) for i,o in enumerate(original))
    initial_energy=score(start) if start!=original else base_energy
    initial_label='historico' if start==original else 'exacto_B' if 'desde-B' in method or method=='exacto' else 'reparacion_orden'
    if method=='sa-reparacion-amplia' and start!=original:initial_label='reparacion_amplia'
    neighbor=lambda s,r:move(s,r,scenario=='B')
    if method not in ('exacto','historico'):
        if method.startswith('calibrado'):
            pilot=min(18,budget//5)
            increments=[score(neighbor(start,rng))-initial_energy for _ in range(pilot)]
            temperature=estimate_initial_temperature(increments) if any(d>0 for d in increments) else 1.
        if method=='azar':
            for _ in range(budget-len(trace)):
                s=start
                for j in range(int(rng.integers(1,5))):s=neighbor(s,rng)
                score(s)
        else:
            n=budget-len(trace);offset=len(trace);initial=True
            def objective(s):
                nonlocal initial
                if initial:
                    initial=False
                    return initial_energy
                return score(s)
            if method.startswith('sa'):temperature=1.
            alpha=.95 if method.startswith('sa') else cooling_factor(temperature,temperature*.001,n)
            result=optimize(objective=objective,x0=start,neighbor=neighbor,T0=temperature,alpha=alpha,n_iter=n,seed=seed)
            accepted=result['acceptance_rate']
            for row,step in zip(trace[offset:],result['history']):
                row[-2:]=[step['T'],step['accepted']]
        assert len(trace)==budget
    base=trace[0]
    state=best if best is not None else original
    details=inv.detail(state,k,tol)
    h,bad,geo,compatible,ordered,inversion,_=inv.stats(state,k,tol,comp)
    ok=best is not None
    qclass=('sin_criterio' if k==0 else 'sin_solucion' if not ok else 'condicionada' if inv.unknown else 'integral')
    info=dict(run=tag,inventory=number,scenario=scenario,criterion=CRITERIA[k],tolerance=tol,method=method,seed=seed,budget=budget,
              loads=len(original),coils=len(inv.coils),mass_t=inv.mass,before_h=inv.original_h,after_h=h if ok else np.nan,
              saved_h=inv.original_h-h if ok else np.nan,saved_pct=100*(1-h/inv.original_h) if ok else np.nan,
              productivity_before=inv.mass/inv.original_h,productivity_after=inv.mass/h if ok else np.nan,
              evaluable=len(inv.coils)-inv.unknown,unknown=inv.unknown,passed=len(inv.coils)-inv.unknown-bad if k and ok else np.nan,
              failed=bad if k and ok else np.nan,geometry=geo if ok else None,composition=compatible if ok else None,
              order=ordered if ok else None,max_inversion=inversion if ok else np.nan,quality_class=qclass,
              conditional=ok,integral=bool(k and ok and not inv.unknown),quality_active=bool(k),composition_active=comp,
              original_geometry=base[4],original_composition=base[5],original_order=base[6],original_failures=base[3],
              original_max_inversion=base[7],initialization=initial_label,first_eval=first[0] if first else np.nan,
              first_h=first[1] if first else np.nan,repair_cost_h=first[1]-inv.original_h if first else np.nan,
              saved_after_first=first[1]-h if first else np.nan,proposals_ok=sum(np.isfinite(r[9]) and r[3]==0 and r[4] and (r[5] or not comp) and r[6] for r in trace),
              evaluations=len(trace),pilot=pilot,enumerated_slots=prep,enumeration_seconds=prep_sec,
              cache_misses=inv.slot.cache_info().misses-miss,seconds=perf_counter()-started,acceptance=accepted,T0=temperature,
              max_quality_drop=max([0.]+[r['original_q']-r['pred_q'] for r in details if r['quality']!='no_evaluable']) if ok else np.nan)
    if ok:
        for d in details:d.update(run=tag,inventory=number)
    return info,trace,details if ok else []

HISTORY=['run','evaluation','h','failed','geometry','composition','order','inversion','energy','best_h','tower_ids','temperature','accepted']
