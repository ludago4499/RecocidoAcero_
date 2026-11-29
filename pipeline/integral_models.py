"""Shared feature construction and charge-disjoint statistical evaluation."""
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
from pipeline import data_processing as dp

SAT=['temp_C','soak_h']
BASIC=['mass_t','n','thick_mean','thick_max','width_max']
QBASE=['tx','family','mass','width','thickness','diameter']


def features(tower, equipment):
    """Identical constructor for historical and hypothetical towers, bottom first."""
    m=np.array([c['mass'] for c in tower]); w=np.array([c['width'] for c in tower])
    t=np.array([c['thickness'] for c in tower]); d=np.array([c['outer_diameter'] for c in tower])
    n=len(m)
    a=dict(mass_t=m.sum()/1000,n=n,thick_mean=t.mean(),thick_max=t.max(),width_max=w.max(),
           thick_sd=t.std(),width_sd=w.std(),height=w.sum(),diam_max=d.max(),diam_sd=d.std(),
           n_tx=len({c['steel_code'] for c in tower}),**equipment)
    for field in ('family','steel_code'):
        tags=[str(c[field]) for c in tower]
        a[field+'_mix']='|'.join(sorted(set(tags)))
        for k,c in enumerate(tags,1): a[f'{field}_{k}']=c
    for k in range(5):
        for col,z in [('mass',m),('width',w),('thick',t),('diam',d)]:
            a[f'{col}_{k+1}']=z[k] if k<n else 0.
        for col in ('family','steel_code'): a.setdefault(f'{col}_{k+1}','<empty>')
    q=[dict(**{k:a[k] for k in ['mass_t','n','height','n_tx','family_mix','steel_code_mix',*equipment]},
        family=str(c['family']),tx=str(c['steel_code']),mass=m[i],width=w[i],thickness=t[i],
        diameter=d[i],position=i+1,relative=(i+1)/n,mass_above=m[i+1:].sum(),
        neighbor_up=d[i+1] if i+1<n else 0.,neighbor_down=d[i-1] if i else 0.) for i,c in enumerate(tower)]
    return a,q


def metrics(y,p):
    return dict(MAE=mean_absolute_error(y,p),RMSE=mean_squared_error(y,p)**.5,R2=r2_score(y,p) if len(y)>1 else np.nan)


def estimator(x,cols,kind,trees,seed):
    cat=[c for c in cols if not pd.api.types.is_numeric_dtype(x[c])]
    num=[c for c in cols if c not in cat]
    transforms=[('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),num)]
    if cat: transforms.append(('cat',OneHotEncoder(handle_unknown='ignore'),cat))
    reg={'linear':LinearRegression(),'ridge':Ridge(alpha=10)}.get(kind)
    if reg is None: reg=RandomForestRegressor(n_estimators=trees,min_samples_leaf=3,max_depth=10,random_state=seed,n_jobs=1)
    return make_pipeline(ColumnTransformer(transforms),reg)


def prepare(excel):
    raw=dp.read_raw(path=excel); coils=dp.build_coils(raw=raw); loads=dp.build_loads(raw=raw,coils=coils)
    coils['outer_diameter']=np.sqrt(.508**2+4*coils.mass/(np.pi*7850*coils.width))
    sample='LAB_CHU_PM - ID Muestra NCA'; lab='Tensión L - Elongación'
    r=raw.dropna(subset=[sample]); amb=r.groupby(sample).agg(n=('Material','nunique'),v=(lab,'nunique'))
    ambiguous=amb.index[(amb.n!=1)|(amb.v>1)]
    labs=r[~r[sample].isin(ambiguous)].dropna(subset=[lab]).drop_duplicates(sample)
    labs=labs.loc[labs[lab].between(0,100)&labs[lab].gt(0),[sample,'Material',lab]].rename(columns={lab:'q',sample:'sample'})
    yq=labs.groupby('Material').q.median()
    A=[]; Q=[]; towers={}; equipment={}; flags=[]
    for lid,g in coils.groupby('load_id'):
        row=loads.loc[lid]; g=g.sort_values('position')
        geom=bool(row.geometry_ok and 3<=len(g)<=5)
        pos=np.array_equal(g.position,np.arange(1,len(g)+1))
        sat=bool(row.T_sat_ok and row.t_sat_ok)
        time=bool(row.t_net_ok and row.t_net>0 and (not sat or row.t_net>=row.t_sat))
        flags.append(dict(lid=lid,geometry_count_ok=geom,positions_ok=pos,saturation_ok=sat,time_ok=time,n=len(g)))
        if not (geom and pos): continue
        e={k:(str(row[k]) if pd.notna(row[k]) else '<unknown>') for k in ('base_id','furnace_id','cooler_id')}
        e.update(temp_C=row.T_sat-273.15 if sat else np.nan,soak_h=row.t_sat/3600 if sat else np.nan)
        tower=g.to_dict('records'); a,q=features(tower,e)
        A.append(dict(**a,lid=lid,y=row.t_net/3600 if time else np.nan,date=row.date))
        for c,b in zip(tower,q): Q.append(dict(**b,lid=lid,coil=c['coil_id'],y=yq.get(c['coil_id'],np.nan)))
        towers[lid]=tower; equipment[lid]=e
    return pd.DataFrame(A),pd.DataFrame(Q),towers,equipment,labs,pd.DataFrame(flags),dict(raw=len(raw),coils=len(coils),loads=len(loads),legacy_valid=int(loads.valid.sum()),samples=r[sample].nunique(),ambiguous=len(ambiguous))


def fit_all(excel,out,trees,seed):
    A,Q,towers,equipment,labs,flags,audit=prepare(excel)
    flags.to_csv(out/'banderas.csv',index=False)
    common=A.dropna(subset=['y',*SAT]); train,test=train_test_split(common.lid,test_size=.25,random_state=seed)
    extra=set(A.lid)-set(common.lid)
    extra_train,extra_test=train_test_split(sorted(extra),test_size=.25,random_state=seed)
    dev=set(train)|set(extra_train); testall=set(test)|set(extra_test)
    assert dev.isdisjoint(testall)
    tr_inner,va_inner=train_test_split(sorted(train),test_size=.22,random_state=seed+1)
    logs=[]; residual=[]; imps=[]; packs={}; cohorts=[]
    def fit(tag,df,cols,kind,tr,te,level):
        a=df[df.lid.isin(tr)].dropna(subset=['y']); b=df[df.lid.isin(te)].dropna(subset=['y'])
        if any(c in cols for c in SAT):
            a=a.dropna(subset=SAT);b=b.dropna(subset=SAT)
        assert set(a.lid).isdisjoint(b.lid) and not {'y','lid','coil','date'}.intersection(cols)
        est=estimator(a,cols,kind,trees,seed).fit(a[cols],a.y); p=est.predict(b[cols])
        # Select model complexity only on development charges.
        u=a[~a.lid.isin(va_inner)]; v=a[a.lid.isin(va_inner)]
        inner=estimator(u,cols,kind,trees,seed).fit(u[cols],u.y)
        val=mean_absolute_error(v.y,inner.predict(v[cols]))
        logs.append(dict(model=tag,level=level,train=len(a),test=len(b),validation_MAE=val,**metrics(b.y,p)))
        for part,z in [('train',a),('test',b)]:
            ids=set(z.coil) if 'coil' in z else {c['coil_id'] for lid in z.lid.unique() for c in towers[lid]}
            cohorts.append(dict(model=tag,split=part,loads=z.lid.nunique(),coils=len(ids),samples=labs.Material.isin(ids).sum()))
        residual.extend(dict(model=tag,lid=lid,coil=coil,tx=tx,y=y,pred=pp,residual=y-pp) for lid,coil,tx,y,pp in zip(b.lid,b.get('coil',['']*len(b)),b.get('tx',['']*len(b)),b.y,p))
        importance=permutation_importance(est,b[cols],b.y,n_repeats=2,random_state=seed,scoring='neg_mean_absolute_error')
        imps.extend(dict(model=tag,variable=c,increase_MAE=s) for c,s in zip(cols,importance.importances_mean))
        packs[tag]=(est,cols)
    for rich,kind in [('linear','linear'),('basic','rf'),('expanded','rf')]:
        cols=BASIC if rich!='expanded' else [k for k in A if k not in ['lid','y','date',*SAT]]
        for sat in (False,True):
            fit(f'{rich}_{"sat" if sat else "nosat"}',A,cols+(SAT if sat else []),kind,train,test,'time')
        fit(rich+'_extra',A,cols,kind,dev,test,'time')
    for rich in ('basic','expanded'):
        cols=QBASE if rich=='basic' else [k for k in Q if k not in ['lid','coil','y',*SAT]]
        for sat in (False,True): fit(f'q_{rich}_{sat}',Q,cols+(SAT if sat else []),'rf',dev,test,'coil')
    # Paul's different target: mean elongation per charge; units coincide, granularity differs.
    lookup=Q.set_index('coil').lid
    ridge=A.copy(); ridge['y']=ridge.lid.map(labs.assign(lid=labs.Material.map(lookup)).groupby('lid').q.mean())
    fit('ridge_charge',ridge,BASIC+SAT,'ridge',train,test,'charge_quality')
    tab=pd.DataFrame(logs)
    def choose(names):
        z=tab[tab.model.isin(names)].sort_values('validation_MAE')
        return z.iloc[0].model
    time_tag=choose(['basic_extra','expanded_extra','linear_extra'])
    qual_tag=choose(['q_basic_False','q_expanded_False'])
    # A context-free model cannot test sensitivity to rearrangement. Prefer context
    # within an experimental 0.15-point development MAE margin, never using holdout.
    val=tab.set_index('model').validation_MAE
    if val['q_expanded_False']<=val['q_basic_False']+.15: qual_tag='q_expanded_False'
    # Temporal sensitivity on the selected time specification, chronological whole dates.
    z=A.dropna(subset=['y']).sort_values('date'); dates=pd.to_datetime(z.date).dt.normalize()
    cut=sorted(dates.unique())[int(.75*dates.nunique())]; left,right=z[dates<cut],z[dates>=cut]
    from sklearn.base import clone
    est,cols=packs[time_tag]; temp=clone(est).fit(left[cols],left.y)
    pd.DataFrame([dict(model=time_tag,split_date=str(cut),**metrics(right.y,temp.predict(right[cols])))]).to_csv(out/'temporal.csv',index=False)
    rr=pd.DataFrame(residual); rr.to_csv(out/'residuos.csv',index=False)
    bytx=[]
    for code,g in rr[rr.model==qual_tag].groupby('tx'):
        bytx.append(dict(tx=code,n=len(g),loads=g.lid.nunique(),**metrics(g.y,g.pred)))
    pd.DataFrame(bytx).to_csv(out/'error_TX.csv',index=False)
    pd.DataFrame(cohorts).to_csv(out/'cohortes.csv',index=False)
    pd.DataFrame(imps).to_csv(out/'importancia.csv',index=False); tab.to_csv(out/'metricas.csv',index=False)
    trq=Q[Q.lid.isin(dev)].dropna(subset=['y']); sample=labs.merge(trq[['coil','tx','lid']],left_on='Material',right_on='coil')
    support=sample.groupby('tx').agg(samples=('sample','size'),coils=('coil','nunique'),loads=('lid','nunique'),P25=('q',lambda s:s.quantile(.25)))
    support['supported']=(support.samples>=30)&(support.coils>=15)&(support.loads>=5)
    support.to_csv(out/'referencias_entrenamiento.csv')
    pd.DataFrame({'lid':sorted(dev|testall)}).assign(split=lambda d:np.where(d.lid.isin(dev),'train','test')).to_csv(out/'particion.csv',index=False)
    return towers,equipment,sorted(test),dev,packs[time_tag],packs[qual_tag],support,dict(**audit,time_model=time_tag,quality_model=qual_tag)
