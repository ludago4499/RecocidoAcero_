"""Private, reproducible industrial experiment. A trial budget counts complete plans."""
import csv
import gzip
import hashlib
import json
import platform
import shutil
from pathlib import Path
from time import perf_counter
from importlib.metadata import version
import numpy as np
import pandas as pd
from sklearn.base import clone
from pipeline import industrial_review
from pipeline.integral_models import fit_all,prepare,features
from pipeline.robust_design import inventories,Inventory
from pipeline.robust_search import design,trial,SEEDS,HISTORY

PROFILES={'rapido':(48,1,1),'estandar':(500,5,5),'extenso':(1000,5,5)}
CHAR_FILES=['HALLAZGOS.md','pearson.csv','spearman.csv','scree.png','varianza_con.csv','varianza_sin.csv',
            'contribucion_pct_con.csv','contribucion_pct_sin.csv','referencias_TX.csv','total_pureza_steel_code.csv','orden_resumen.csv']


def experiment(excel,private,profile):
    t=perf_counter();excel,private=Path(excel),Path(private)
    budget,nseeds,ninv=PROFILES[profile]
    package=Path(__file__).parent
    source=hashlib.sha256()
    for file in ('industrial_review','data_processing','integral_models','integral_search','simulated_annealing','constraints','robust_design','robust_search','robust_experiment','experiment_tools'):
        source.update((package/(file+'.py')).read_bytes().replace(b'\r\n',b'\n'))
    for f in sorted((package.parent/'bell_furnace').glob('*.py')):source.update(f.read_bytes().replace(b'\r\n',b'\n'))
    meta=dict(profile=profile,budget=budget,seeds=SEEDS[:nseeds],selection_seeds=list(range(42,42+ninv)),trees=64,
        model_seed=42,alternative_model_seeds=[77,99],code_sha=source.hexdigest(),data_sha=hashlib.sha256(excel.read_bytes()).hexdigest(),
        python=platform.python_version(),packages={k:version(k) for k in ('numpy','pandas','scikit-learn','scipy','openpyxl','matplotlib','numba')})
    key=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()[:12]
    out=private/'robustez'/f'{profile}-{key}';out.mkdir(parents=True,exist_ok=True)
    if (out/'experimento.json').exists():return out
    char=industrial_review.run(excel,private,'rapida',42)
    for f in CHAR_FILES:shutil.copy2(char/f,out/('previo_'+f))
    tm=perf_counter();data=fit_all(excel,out,64,42);meta.update(model_seconds=perf_counter()-tm,audit=data[-1],characterization=char.name)
    ts=perf_counter();idrows=[];records=[];convergence=[];quality=[];originals=[];pilot=[]
    groups=inventories(data)[:ninv]
    for n,(ids,kind,seed) in enumerate(groups,1):
        assert not set(ids)&data[3] and not any(set(ids)&set(x[0]) for x in groups[:n-1])
        inv=Inventory(data,ids)
        for lid in ids:idrows.append(dict(inventory=n,category=kind,selection_seed=seed,lid=lid))
        if n==1:
            for sc,k,method in [('B',0,'sa'),('C',0,'azar'),('D',1,'calibrado')]:
                info,history,_=trial(inv,n,sc,k,25,method,SEEDS[0],48)
                _,again,_=trial(inv,n,sc,k,25,method,SEEDS[0],48)
                assert pd.DataFrame(history).equals(pd.DataFrame(again))
                pilot.append(info)
        for k in range(6):
            for d in inv.detail(inv.original,k,np.inf):originals.append(dict(inventory=n,criterion_id=k,**d))
        with gzip.open(out/f'historial_I{n}.csv.gz','wt',encoding='utf8',newline='') as hfile:
            writer=csv.writer(hfile);writer.writerow(HISTORY)
            def execute(sc,k,tol,method,sd,limit):
                rec,hist,details=trial(inv,n,sc,k,tol,method,sd,limit)
                writer.writerows(hist);records.append(rec);quality.extend(details)
                for pt in (48,100,250,500,1000,2000):
                    if pt<=len(hist):
                        h=hist[pt-1][9]
                        convergence.append(dict(run=rec['run'],inventory=n,scenario=sc,method=method,criterion=rec['criterion'],
                            tolerance=tol,seed=sd,budget=limit,evaluation=pt,best_h=h,saved_h=inv.original_h-h))
                return rec
            execute('A',0,np.inf,'historico',0,1)
            for tol in [0,25,50,np.inf]:execute('B',0,tol,'exacto',0,1)
            for sc,k,tol,methods in design():
                for m in methods:
                    for sd in SEEDS[:nseeds]:execute(sc,k,tol,m,sd,budget)
            # Predeclared tail check: absolute median paired improvement > 0.2% of baseline.
            # Extend one representative seed for each triggering principal cell.
            if budget==500:
                frame=pd.DataFrame(convergence)
                z=frame[(frame.inventory==n)&(frame.tolerance==25)&(frame.method=='calibrado')&(frame.budget==500)]
                for (sc,criterion),g in z.groupby(['scenario','criterion']):
                    if (sc,criterion) not in [('B','none'),('C','none'),('D','preserve'),('E','p25')]:continue
                    p=g.pivot(index='seed',columns='evaluation',values='saved_h')
                    if (p[500]-p[250]).median()>.002*inv.original_h:
                        k={'none':0,'preserve':1,'p25':4}[criterion]
                        execute(sc,k,25,'calibrado',SEEDS[0],1000)
        # Every assessed plan (including rejected plans) can be reconstructed without a fitted model.
        with gzip.open(out/f'torres_evaluadas_I{n}.csv.gz','wt',newline='',encoding='utf8') as stream:
            catalog=csv.writer(stream);catalog.writerow(['tower_id','slot','lid','materials','diameters_mm','masses_kg','widths_m',
                'predicted_quality','time_h','geometry','composition','max_inversion_mm','inversions'])
            for (i,o),(idx,s) in inv.catalog.items():
                cs=[inv.coils[j] for j in o]
                catalog.writerow([idx,i+1,ids[i],json.dumps([str(c['coil_id']) for c in cs]),json.dumps([c['outer_diameter']*1000 for c in cs]),
                    json.dumps([c['mass'] for c in cs]),json.dumps([c['width'] for c in cs]),json.dumps(s.q),s.h,s.geom,s.comp,s.inversion,s.inversions])
        inv.slot.cache_clear()
        inv.catalog.clear()
        print(f'Inventario {n}/{ninv} terminado · {perf_counter()-ts:.1f} s',flush=True)
    meta.update(search_seconds=perf_counter()-ts)
    for name,rows in [('inventarios',idrows),('corridas',records),('convergencia',convergence),('calidad_individual',quality),
                      ('configuraciones_historicas',originals),('piloto',pilot)]:
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    sensitivity(excel,data,pd.DataFrame(records),pd.DataFrame(quality),out)
    meta.update(seconds=perf_counter()-t)
    (out/'experimento.json').write_text(json.dumps(meta,indent=2,default=str),encoding='utf8')
    return out


def sensitivity(excel,data,results,details,out):
    ok=results[results.conditional & results.tolerance.eq(25) & results.scenario.isin(['B','C','D','E'])]
    winners=ok.sort_values('after_h').drop_duplicates(['inventory','scenario','criterion'])
    towers,equip,_,train,pack,_,_,_=data
    A=prepare(excel)[0];a=A[A.lid.isin(train)].dropna(subset=['y'])
    model,cols=pack;models={42:model}
    for seed in (77,99):
        models[seed]=clone(model).set_params(**{model.steps[-1][0]+'__random_state':seed}).fit(a[cols],a.y)
    rowmap={str(c['coil_id']):c for cs in towers.values() for c in cs}
    rows=[]
    for w in winners.itertuples():
        records=details[details.run==w.run];before=[];after=[]
        for lid,g in records.groupby('lid'):
            before.append(features(towers[lid],equip[lid])[0])
            ordered=g.sort_values('position')
            arow,qrows=features([rowmap[str(x)] for x in ordered.material],equip[lid])
            qmodel,qcols=data[5]
            np.testing.assert_allclose(qmodel.predict(pd.DataFrame(qrows)[qcols]),ordered.pred_q,atol=1e-10)
            after.append(arow)
        x=pd.DataFrame(before+after)[cols]
        for sd,m in models.items():
            y=m.predict(x);h0=y[:len(before)].sum();h1=y[len(before):].sum()
            if sd==42:np.testing.assert_allclose(h0-h1,w.saved_h,atol=1e-8)
            rows.append(dict(run=w.run,inventory=w.inventory,scenario=w.scenario,criterion=w.criterion,model_seed=sd,
                             before_h=h0,after_h=h1,saved_h=h0-h1,saved_pct=100*(1-h1/h0)))
    pd.DataFrame(rows).to_csv(out/'sensibilidad_modelos.csv',index=False)
