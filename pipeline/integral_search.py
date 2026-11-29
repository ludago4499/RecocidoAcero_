"""Search over complete, fixed inventories; report only feasible incumbents."""
from collections import Counter
from itertools import combinations, permutations, islice
from time import perf_counter
import numpy as np
import pandas as pd
from bell_furnace.cases import check_stack
from bell_furnace.furnace_parameters import FURNACE_TERNIUM
from pipeline.constraints import BOUNDS
from pipeline.integral_models import features
from pipeline.simulated_annealing import optimize, cooling_factor, estimate_initial_temperature


def pairs(cs,k):
    return {tuple(sorted(p)) for p in combinations(set(str(c[k]) for c in cs),2)}


def search(data,out,count,budget,seeds,seed):
    towers,equip,test,train,timepack,qpack,support,audit=data
    rng=np.random.default_rng(seed)
    def geometry(cs):
        return (3<=len(cs)<=5 and BOUNDS['load_mass'][0]<=sum(c['mass'] for c in cs)<=BOUNDS['load_mass'][1]
            and not check_stack(coils=cs,furnace=FURNACE_TERNIUM,strict=False))
    eligible=[i for i in test if geometry(towers[i])]
    # Systematic sample across the distribution of historical tower masses.
    ranked=sorted(eligible,key=lambda i:sum(c['mass'] for c in towers[i]))
    ids=[rng.choice(block) for block in np.array_split(ranked,count)]
    inventory={c['coil_id']:c for i in ids for c in towers[i]}
    start=tuple(tuple(c['coil_id'] for c in towers[i]) for i in ids)
    totalmass=sum(c['mass'] for c in inventory.values())/1000
    # Original configurations are known at decision time. Their own pairs are
    # observed without consulting holdout outcomes or other test charges.
    observed={k:set().union(*(pairs(towers[i],k) for i in set(train)|set(ids))) for k in ('steel_code','family')}
    baseline={}; cache={}; calc=0
    def evaluate_slot(i,order):
        nonlocal calc
        key=(i,order)
        if key not in cache:
            cs=[inventory[j] for j in order]; a,q=features(cs,equip[ids[i]])
            tp,tc=timepack; qp,qc=qpack
            h=float(tp.predict(pd.DataFrame([a])[tc])[0])
            q=qp.predict(pd.DataFrame(q)[qc]); calc+=1
            cache[key]=(h,q,geometry(cs) and h>0,max(np.diff([c['outer_diameter']*1000 for c in cs]),default=0),
                        all(pairs(cs,k)<=observed[k] for k in observed))
        return cache[key]
    for i,o in enumerate(start):baseline.update(zip(o,evaluate_slot(i,o)[1]))
    h0=sum(evaluate_slot(i,o)[0] for i,o in enumerate(start))
    def assess(state,crit,tol,historical):
        flat=[j for o in state for j in o]
        assert len(state)==len(start) and Counter(flat)==Counter(inventory.keys())
        assert abs(sum(inventory[j]['mass'] for j in flat)/1000-totalmass)<1e-8
        hh=0.; violations=0; quality_bad=0; unknown=0; deficit=0.; geo=True; comp=True; ordered=True
        details=[]
        for i,o in enumerate(state):
            h,q,g,inversion,seen=evaluate_slot(i,o)
            hh+=h; geo &= bool(g); comp &= seen; ordered &= bool(inversion<=tol)
            violations+=int(not g)+int(inversion>tol)+int(historical and not seen)
            for pos,(j,p) in enumerate(zip(o,q),1):
                tx=str(inventory[j]['steel_code'])
                # A minimal trust screen for the fallback; not a calibration guarantee.
                known=tx in support.index and support.at[tx,'coils']>=5 and support.at[tx,'loads']>=3
                ref=np.nan
                if crit=='34':ref=34.
                if crit in ('preserve','tol1','P25'):
                    ref=baseline[j]-(1 if crit=='tol1' else 0)
                    if crit=='P25' and tx in support.index and support.at[tx,'supported']:ref=support.at[tx,'P25']
                active=np.isfinite(ref)
                fail=bool(active and p+1e-9<ref)
                unknown+=int(active and not known);quality_bad+=int(fail);deficit+=max(0.,ref-p) if active else 0.
                details.append(dict(slot=i+1,lid=ids[i],position=pos,material=j,tx=tx,family=inventory[j]['family'],
                    diameter_mm=inventory[j]['outer_diameter']*1000,mass_kg=inventory[j]['mass'],width_m=inventory[j]['width'],
                    original_q=baseline[j],pred_q=p,reference=ref,quality_pass=(not fail if known and active else None),
                    supported_prediction=known,time_h=h,geometry=g,observed_pairs=seen,**equip[ids[i]]))
        pq=50*(quality_bad+unknown)+10*deficit; pg=100*violations
        return dict(h=hh,pq=pq,pg=pg,ok=not (pq or pg),quality_bad=quality_bad,unknown=unknown,
            geometry=geo,order_ok=ordered,observed=comp), details
    def move(state,r,order_only):
        s=[list(o) for o in state]; i=int(r.integers(len(s))); j=int(r.integers(len(s)))
        if order_only:j=i
        a=int(r.integers(len(s[i]))); b=int(r.integers(len(s[j])))
        if i!=j and len(s[i])>3 and len(s[j])<5 and r.random()<.35:
            s[j].insert(b,s[i].pop(a))
        else:s[i][a],s[j][b]=s[j][b],s[i][a]
        return tuple(map(tuple,s))
    rows=[]; histories=[]; all_detail=[]; trials=[]
    scenarios=[('A','none',np.inf),('B','none',np.inf),('C','none',np.inf),
        ('D','preserve',np.inf),('D','tol1',np.inf),('D','P25',np.inf),('D','34',np.inf),
        *(('D','preserve',v) for v in (0,25,50)),('C-exploratorio','none',np.inf)]
    for scenario,crit,tol in scenarios:
        methods=['original'] if scenario=='A' else ['sa','calibrated','random']
        if scenario=='B':methods+=['enumerate_one']
        for method in methods:
            for sd in (seeds[:1] if method in ('original','enumerate_one') else seeds):
                label=f'{scenario}/{crit}/{tol}/{method}/{sd}'; t=perf_counter(); before=calc
                best=None; best_h=np.inf; calls=0; feasible_n=0
                hist=[]; r=np.random.default_rng(sd)
                def score(s):
                    nonlocal calls,best,best_h,feasible_n
                    info,_=assess(s,crit,tol,scenario not in ('A','C-exploratorio'))
                    calls+=1
                    if info['ok']:
                        feasible_n+=1
                        if info['h']<best_h:best,best_h=s,info['h']
                    hist.append(dict(run=label,evaluation=calls,best_h=best_h if best else np.nan,**info))
                    return info['h']+info['pg']+info['pq']
                def neighbor(s,rng):return move(s,rng,scenario=='B')
                T=1.; alpha=.95; acc=np.nan
                if method in ('sa','calibrated'):
                    n=budget-1
                    if method=='calibrated':
                        base=score(start); k=min(10,budget//5)
                        ds=[abs(score(neighbor(start,r))-base) for _ in range(k)]
                        if any(ds):T=estimate_initial_temperature(ds)
                        n-=k+1; alpha=cooling_factor(T,T*.001,n)
                    idx=len(hist)
                    res=optimize(objective=score,x0=start,neighbor=neighbor,T0=T,alpha=alpha,n_iter=n,seed=sd)
                    acc=res['acceptance_rate']
                    for h,step in zip(hist[idx+1:],res['history']): h.update(T=step['T'],accepted=step['accepted'],acceptance=step['acceptance_rate'])
                elif method=='enumerate_one':
                    i=min(range(len(start)),key=lambda i:len(start[i]))
                    for p in permutations(start[i]):score(start[:i]+(p,)+start[i+1:])
                else:
                    score(start)
                    if method=='random':
                        for _ in range(budget-1):
                            if scenario=='B': s=tuple(tuple(r.permutation(o)) for o in start)
                            else:
                                flat=r.permutation(list(inventory)); sizes=list(map(len,start))
                                if min(sizes)<5 and max(sizes)>3:
                                    i,j=r.choice(len(sizes),2,replace=False)
                                    if sizes[i]>3 and sizes[j]<5:sizes[i]-=1;sizes[j]+=1
                                s=tuple(tuple(o) for o in np.split(flat,np.cumsum(sizes)[:-1]))
                            score(s)
                base,original=assess(start,crit,tol,scenario not in ('A','C-exploratorio'))
                info,details=assess(best,crit,tol,scenario not in ('A','C-exploratorio')) if best else ({},[])
                for status,ds in [('original',original),('optimized',details)]:
                    all_detail.extend(dict(run=label,state=status,**d) for d in ds)
                rows.append(dict(run=label,scenario=scenario,criterion=crit,diam_tol=tol,method=method,seed=sd,
                    loads=len(ids),coils=len(inventory),mass_t=totalmass,before_h=h0,after_h=best_h if best else np.nan,
                    saved_h=h0-best_h if best else np.nan,saved_pct=100*(1-best_h/h0) if best else np.nan,
                    before_tph=totalmass/h0,after_tph=totalmass/best_h if best else np.nan,feasible=bool(best),
                    baseline_feasible=base['ok'],geometry=info.get('geometry'),quality_checked=crit!='none',
                    quality_fail=info.get('quality_bad'),quality_pass=len(inventory) if best and crit!='none' else np.nan,
                    feasible_trials=feasible_n,seconds=perf_counter()-t,evaluations=calls,new_tower_predictions=calc-before,acceptance=acc,T0=T,alpha=alpha))
                histories+=hist
    pd.DataFrame(rows).to_csv(out/'escenarios.csv',index=False);pd.DataFrame(histories).to_csv(out/'historial.csv',index=False)
    pd.DataFrame(all_detail).to_csv(out/'torres.csv',index=False)
    assert all(r['evaluations']==budget for r in rows if r['method'] in ('sa','calibrated','random'))
    return pd.DataFrame(rows)
