"""Fixed-inventory design and fast inference of the unchanged fitted sklearn forests."""
from functools import lru_cache
from itertools import permutations
from typing import NamedTuple
import numpy as np
import pandas as pd
from numba import njit
from pipeline.integral_models import features
from pipeline.integral_search import pairs
from pipeline.constraints import BOUNDS
from bell_furnace.cases import check_stack
from bell_furnace.furnace_parameters import FURNACE_TERNIUM


@njit
def forest_value(x, offsets, left, right, field, limit, value):
    y=0.
    for off in offsets:
        j=off
        while left[j]>=0:
            j=off+(left[j] if x[field[j]]<=limit[j] else right[j])
        y+=value[j]
    return y/len(offsets)


class Forest:
    """Same imputation, standardization, one-hot columns and float32 tree inputs."""
    def __init__(self,pack):
        self.model,self.cols=pack
        prep,rf=self.model.steps[0][1],self.model.steps[-1][1]
        self.num=prep.transformers_[0][2]
        pipeline=prep.transformers_[0][1]
        self.median=pipeline.steps[0][1].statistics_
        self.mean=pipeline.steps[-1][1].mean_
        self.scale=pipeline.steps[-1][1].scale_
        self.cat=[]; off=len(self.num)
        for name,enc,cols in prep.transformers_[1:]:
            for c,vs in zip(cols,enc.categories_):
                self.cat.append((c,{v:off+i for i,v in enumerate(vs)}));off+=len(vs)
        self.size=off
        trees=[t.tree_ for t in rf.estimators_]
        self.args=(np.cumsum([0]+[t.node_count for t in trees[:-1]]),
                   *[np.concatenate([getattr(t,k).reshape(-1) for t in trees]) for k in ('children_left','children_right','feature','threshold','value')])

    def predict(self,row):
        x=np.zeros(self.size,dtype=np.float32)
        v=np.array([row[c] for c in self.num],dtype=float)
        x[:len(v)]=(np.where(np.isnan(v),self.median,v)-self.mean)/self.scale
        for c,lookup in self.cat:
            j=lookup.get(row[c])
            if j is not None:x[j]=1
        return forest_value(x,*self.args)

    def verify(self,rows):
        real=self.model.predict(pd.DataFrame(rows)[self.cols])
        np.testing.assert_allclose([self.predict(row) for row in rows],real,rtol=1e-11,atol=1e-11)


def geometry(cs):
    return 3<=len(cs)<=5 and BOUNDS['load_mass'][0]<=sum(c['mass'] for c in cs)<=BOUNDS['load_mass'][1] and not check_stack(coils=cs,furnace=FURNACE_TERNIUM,strict=False)


def evaluable(tx,support):
    return tx in support.index and support.at[tx,'coils']>=5 and support.at[tx,'loads']>=3


def quality_state(known,pred,ref):
    if not known:return 'no_evaluable'
    return 'cumple' if pred>=ref-1e-9 else 'incumple'


def inventories(data,small=False):
    towers,_,test,_,_,_,support,_=data
    rest=[i for i in test if geometry(towers[i])]
    chosen=[]
    for ix,(count,screen) in enumerate([(8,False),(8,True),(10,True),(9,False),(10,False)]):
        pool=[i for i in rest if not screen or all(evaluable(str(c['steel_code']),support) for c in towers[i])]
        ranked=sorted(pool,key=lambda i:sum(c['mass'] for c in towers[i]))
        rng=np.random.default_rng(42+ix)
        if len(ranked)<count: raise ValueError('Insufficient disjoint eligible charges')
        ids=[int(rng.choice(b)) for b in np.array_split(ranked,count)]
        chosen.append((ids,'evaluabilidad' if screen else 'representativo',42+ix))
        rest=[i for i in rest if i not in ids]
        if small:break
    return chosen


class Slot(NamedTuple):
    h:float
    q:tuple
    geom:bool
    comp:bool
    inversion:float
    inversions:int
    # per criterion: number of failures and total deficit, for evaluable coils
    failure:tuple
    deficit:tuple


CRITERIA=('none','preserve','half','one','p25','34')


class Inventory:
    def __init__(self,data,ids):
        towers,self.equip,_,train,tp,qp,self.support,_=data
        self.ids=ids
        self.coils=[c for lid in ids for c in towers[lid]]
        assert len({c['coil_id'] for c in self.coils})==len(self.coils)
        self.mass=sum(c['mass'] for c in self.coils)/1000
        lengths=[len(towers[lid]) for lid in ids]; edge=np.cumsum([0]+lengths)
        self.original=tuple(tuple(range(a,b)) for a,b in zip(edge,edge[1:]))
        self.t,self.q=Forest(tp),Forest(qp)
        self.known=[evaluable(str(c['steel_code']),self.support) for c in self.coils]
        self.unknown=self.known.count(False)
        self.observed={k:set().union(*(pairs(towers[i],k) for i in set(train)|set(ids))) for k in ('family','steel_code')}
        self.base={}; self.refs={}
        for i,o in enumerate(self.original):
            a,q=features([self.coils[j] for j in o],self.equip[ids[i]])
            self.t.verify([a]);self.q.verify(q)
            for j,row in zip(o,q):
                b=self.q.predict(row);tx=row['tx'];self.base[j]=b
                self.refs[j]=(np.nan,b,b-.5,b-1,self.support.at[tx,'P25'] if tx in self.support.index and self.support.at[tx,'supported'] else b,34.)
        self.catalog={}
        self.slot=lru_cache(maxsize=80000)(self._slot)
        self.original_h=sum(self.slot(i,o).h for i,o in enumerate(self.original))
        self.exact_states={}

    def _slot(self,i,o):
        cs=[self.coils[j] for j in o]
        a,rows=features(cs,self.equip[self.ids[i]])
        h=self.t.predict(a);q=tuple(self.q.predict(row) for row in rows)
        delta=np.diff([c['outer_diameter']*1000 for c in cs])
        fs=[0]*6;ds=[0.]*6
        for j,p in zip(o,q):
            if self.known[j]:
                for k,ref in enumerate(self.refs[j][1:],1):
                    d=ref-p
                    if d>1e-9:fs[k]+=1;ds[k]+=d
        result=Slot(h,q,geometry(cs) and h>0,all(pairs(cs,k)<=v for k,v in self.observed.items()),
                    max(0.,float(max(delta))),int((delta>0).sum()),tuple(fs),tuple(ds))
        if (i,o) not in self.catalog:self.catalog[i,o]=(len(self.catalog),result)
        return result

    def stats(self,state,k,tol,compat=True):
        slots=[self.slot(i,o) for i,o in enumerate(state)]
        h=sum(s.h for s in slots); bad=sum(s.failure[k] for s in slots)
        geo=all(s.geom for s in slots);comp=all(s.comp for s in slots)
        inv=max(s.inversion for s in slots); order=inv<=tol+1e-9
        penalty=sum(100*(not s.geom)+100*(compat and not s.comp)+max(0.,s.inversion-tol)*.1 for s in slots)
        return h,bad,geo,comp,order,inv,h+penalty+50*bad+10*sum(s.deficit[k] for s in slots)

    def check_inventory(self,state):
        flat=sorted(j for o in state for j in o)
        assert flat==list(range(len(self.coils))) and len(state)==len(self.original)
        assert abs(sum(self.coils[j]['mass'] for j in flat)/1000-self.mass)<1e-8

    def exact(self,tol):
        if tol not in self.exact_states:
            best=[];n=0
            for i,o in enumerate(self.original):
                valid=[]
                for p in permutations(o):
                    s=self.slot(i,p);n+=1
                    if s.geom and s.comp and s.inversion<=tol+1e-9:valid.append((s.h,p))
                if not valid:raise ValueError('No admissible permutation in tower')
                best.append(min(valid)[1])
            self.exact_states[tol]=(tuple(best),n)
        return self.exact_states[tol]

    def detail(self,state,k,tol):
        self.check_inventory(state)
        rows=[]
        for i,o in enumerate(state):
            s=self.slot(i,o);cs=[self.coils[j] for j in o];height=sum(c['width'] for c in cs)
            for p,(j,v) in enumerate(zip(o,s.q),1):
                c=self.coils[j];ref=self.refs[j][k]
                rows.append(dict(slot=i+1,lid=self.ids[i],position=p,material=c['coil_id'],tx=c['steel_code'],family=c['family'],
                    mass_kg=c['mass'],diameter_mm=c['outer_diameter']*1000,height_m=height,tower_mass_t=sum(x['mass'] for x in cs)/1000,
                    original_q=self.base[j],pred_q=v,reference=ref if self.known[j] else np.nan,quality=quality_state(self.known[j],v,ref) if k else ('sin_criterio' if self.known[j] else 'no_evaluable'),
                    hours=s.h,geometry=s.geom,composition=s.comp,max_inversion=s.inversion,inversions=s.inversions,**self.equip[self.ids[i]]))
        return rows
