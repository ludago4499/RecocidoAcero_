"""Controlled heating of the frozen statistical finalists."""
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from importlib.metadata import version
import numpy as np
import pandas as pd
from bell_furnace.cases import build_stack_case,check_stack,load_schedule
from bell_furnace.metrics import run_case,stack_metrics
from bell_furnace.solver import flow_report
from bell_furnace.furnace_parameters import SCHEDULE_TERNIUM,FURNACE_TERNIUM,CONTACT_TERNIUM,COLD_SPOT_MARGIN
from pipeline.data_processing import build_coils,read_raw

SCHEDULE=load_schedule(T_sat=SCHEDULE_TERNIUM['T_hold'],t_sat=0)
CASES=[(2,'A','none'),(2,'D','preserve'),(2,'D','half'),(3,'A','none'),(3,'E','p25'),(2,'C','none')]


def _version(name):
    try:return version(name)
    except Exception:return None  # package not installed (CoolProp is only needed to rebuild the H2 table)


def simulate(job):
    key,coils,mesh,folder=job
    path=folder/(key+'.json')
    if path.exists():return
    t=perf_counter()
    problems=check_stack(coils=coils,furnace=FURNACE_TERNIUM,strict=False)
    result=dict(valid=not problems,problems=problems,reached=False)
    if not problems:
        case=build_stack_case(coils=coils,schedule=SCHEDULE,n_r=mesh[0],n_z=mesh[1])
        rs=run_case(case=case,heating_only=True,dt_max=300,save_interval=600)
        m=stack_metrics(case=case,results=rs)
        time=rs[0]['time'];times=[r['time'] for r in rs]
        assert all(np.array_equal(time,tt) for tt in times)
        lo=np.min([r['T_min'] for r in rs],axis=0);hi=np.max([r['T_max'] for r in rs],axis=0)
        mean=np.average([r['T_mean'] for r in rs],axis=0,weights=[c['mass'] for c in coils])
        stop=m['t_heat_cold'];sample=np.searchsorted(time,stop) if m['reached'] else len(time)-1
        sample=min(int(sample),len(time)-1)
        fields=np.array([r['T'][sample] for r in rs]);j,z,x=np.unravel_index(fields.argmin(),fields.shape)
        np.savez_compressed(folder/(key+'.npz'),time=time,lo=lo,hi=hi,mean=mean,individual=[r['T_min'] for r in rs],field=fields[j],r=case['meshes'][j]['r'],z=case['meshes'][j]['z'],sample=sample)
        result.update(reached=m['reached'],cold_h=stop/3600,mean_h=m['t_heat_mean']/3600,individual_h=(np.array(m['t_heat_coils'])/3600).tolist(),
            slow_material=coils[m['slowest_coil']-1]['coil_id'] if m['reached'] else None,
            field_material=coils[j]['coil_id'],field_time_h=time[sample]/3600,peak_K=m['dT_max'],end_K=np.interp(stop,time,hi-lo) if m['reached'] else np.nan,
            steel_GJ=m['energy']/1e9,flow=flow_report(meshes=case['meshes'],furnace=case['furnace'],T_g=case['T_hold']))
    result['seconds']=perf_counter()-t
    path.write_text(json.dumps(result,default=lambda v:v.item()),encoding='utf8')


def run(excel,stats,out):
    started=perf_counter();out=Path(out);out.mkdir(exist_ok=True,parents=True)
    cache=out/'cache';cache.mkdir(exist_ok=True)
    stats=Path(stats);best=pd.read_csv(stats/'mejores.csv');details=pd.read_csv(stats/'torres_optimizadas.csv.gz')
    physical=build_coils(raw=read_raw(path=excel)).set_index('coil_id',verify_integrity=True)
    rows=[];jobs={};configs=[];base={};summ=[]
    for i,sc,k in CASES:
        match=best[(best.inventory==i)&(best.scenario==sc)&(best.criterion==k)&(best.tolerance==(np.inf if sc=='A' else 25))]
        assert len(match)==1
        w=match.iloc[0];group=details[details.run==w.run];assert group.material.is_unique and len(group)==w.coils
        if sc=='A':base[i]=set(group.material)
        assert base[i]==set(group.material) and np.isclose(group.mass_kg.sum()/1000,w.mass_t)
        summ.append(w.to_dict())
        for slot,g in group.groupby('slot'):
            coils=[]
            for pos,v in enumerate(g.sort_values('position').itertuples(),1):
                c=physical.loc[v.material].to_dict();c['coil_id']=v.material
                assert pos==v.position and c['steel_code']==v.tx and c['family']==v.family and c['mass']==v.mass_kg
                c['outer_diameter']=v.diameter_mm/1000
                volume=np.pi/4*(c['outer_diameter']**2-c['inner_diameter']**2)*c['width']
                assert np.isclose(volume*7850,c['mass'])
                coils.append(c)
                configs.append(dict(run=w.run,slot=slot,position=pos,material=v.material,tx=v.tx,family=v.family,grade=c['grade'],width_m=c['width'],thickness_m=c['thickness'],inner_m=c['inner_diameter'],outer_m=c['outer_diameter'],mass_kg=c['mass'],density_geometry=c['mass']/volume,density_property=c['density'],pred_q=v.pred_q,quality=v.quality))
            for mesh in ([(11,15),(15,21)] if slot==1 else [(11,15)]):
                key=hashlib.sha256(repr((mesh,SCHEDULE,[(c['coil_id'],c['width'],c['outer_diameter'],c['thickness'],c['grade'],c['mass']) for c in coils])).encode()).hexdigest()[:20]
                jobs[key]=(key,coils,mesh,cache);rows.append(dict(run=w.run,inventory=i,scenario=sc,criterion=k,slot=slot,rf_h=g.hours.iloc[0],key=key,nr=mesh[0]))
    # Include a genuinely changed tower for each finalist and its historical counterpart.
    main=[r for r in rows if r['nr']==11]
    fine={(r['run'],r['slot']) for r in rows if r['nr']==15}
    originals={(r['inventory'],r['slot']):r for r in main if r['scenario']=='A'}
    for w in summ:
        changed=[r for r in main if r['run']==w['run'] and r['key']!=originals[r['inventory'],r['slot']]['key']]
        if not changed:continue
        r=changed[0]
        for item in (r,originals[r['inventory'],r['slot']]):
            loc=(item['run'],item['slot'])
            if loc in fine:continue
            _,cs,_,_=jobs[item['key']]
            mesh=(15,21)
            key=hashlib.sha256(repr((mesh,SCHEDULE,[(c['coil_id'],c['width'],c['outer_diameter'],c['thickness'],c['grade'],c['mass']) for c in cs])).encode()).hexdigest()[:20]
            jobs[key]=(key,cs,mesh,cache);rows.append(dict(item,key=key,nr=15));fine.add(loc)
    pd.DataFrame(configs).to_csv(out/'configuraciones.csv',index=False)
    tasks=list(jobs.values());simulate(tasks[0])
    with ProcessPoolExecutor(max_workers=min(5,os.cpu_count() or 1)) as pool:list(pool.map(simulate,tasks[1:]))
    flow=[];individual=[]
    for row in rows:
        res=json.loads((cache/(row['key']+'.json')).read_text())
        for f in res.pop('flow',[]):flow.append(dict(**row,**f))
        for j,h in enumerate(res.pop('individual_h',[]),1):individual.append(dict(**row,position=j,cold_h=h))
        row.update(res)
    towers=pd.DataFrame(rows);main=towers[towers.nr==11].copy()
    for col in ['cold_h','mean_h','peak_K','end_K','rf_h']:
        ref=main[main.scenario=='A'].set_index(['inventory','slot'])[col]
        towers['delta_'+col]=towers[col]-towers.set_index(['inventory','slot', 'nr']).index.map(towers[towers.scenario=='A'].set_index(['inventory','slot','nr'])[col]).to_numpy()
    towers.to_csv(out/'torres.csv',index=False);pd.DataFrame(flow).to_csv(out/'flujo.csv',index=False);pd.DataFrame(individual).to_csv(out/'calentamiento_individual.csv',index=False)
    s=pd.DataFrame(summ).set_index('run')
    for run,g in main.groupby('run'):
        s.loc[run,'calentamiento_h']=g.cold_h.sum() if g.reached.all() else np.nan
        s.loc[run,'dispersion_final_K']=g.end_K.mean()
        s.loc[run,'elongacion_media']=np.mean([c['pred_q'] for c in configs if c['run']==run])
    before=s[s.scenario=='A'].set_index('inventory').calentamiento_h
    s['ahorro_termico_pct']=100*(1-s.calentamiento_h/s.inventory.map(before))
    s['clasificacion']=['histórica' if a=='A' else 'inconcluso' if not np.isfinite(b) else 'coincidencia favorable' if b>0 and c>0 else 'mejora exclusivamente estadística' if c>0 else 'mejora exclusivamente térmica' if b>0 else 'inconcluso' for a,b,c in zip(s.scenario,s.ahorro_termico_pct,s.saved_pct)]
    s.to_csv(out/'comparacion.csv')
    meta=dict(revision='9ac163dc14221a6b014148ba8fe5c7e8d99f7fb5',schedule=SCHEDULE,margin_K=COLD_SPOT_MARGIN,furnace=FURNACE_TERNIUM,contact=CONTACT_TERNIUM,dt_max_s=300,save_s=600,meshes=[[11,15],[15,21]],seconds=perf_counter()-started,unique_jobs=len(tasks),packages={n:_version(n) for n in ['numpy','pandas','matplotlib','CoolProp']})
    (out/'manifest.json').write_text(json.dumps(meta,indent=2,default=str),encoding='utf8')
    return out
