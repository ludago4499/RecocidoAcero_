"""Descriptive industrial review. All artifacts stay in the chosen private directory."""
import hashlib
import json
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from pipeline import data_processing as dp
from pipeline.experiment_tools import PROFILES

SAMPLE = 'LAB_CHU_PM - ID Muestra NCA'
LAB = list(dp.LAB_COLUMNS.values())[:3]
STAGES = ('auditoria','composicion','orden','laboratorio','asociaciones','recomendaciones')
XCOL = ['Peso_Carga_t','num_rollos','espesor_max','espesor_mean','ancho_max','Temp_Sat_C','Tiempo_Sat_h']
Y = 'Tiempo_Neto_h'


def describe_lab(frame, groups):
    rows = []
    for key, g in frame.groupby(groups, observed=True):
        for prop in LAB:
            s = g[prop].dropna()
            out = dict(grupo=str(key), propiedad=prop, muestras=len(s),
                       rollos=g.loc[s.index,'Material'].nunique(), cargas=g.loc[s.index,'load_id'].nunique(),
                       media=s.mean(), mediana=s.median(), sd=s.std(),
                       fraccion_menor34=(s < 34).mean() if prop==LAB[0] else np.nan)
            out.update({f'P{p}':s.quantile(p/100) for p in (5,10,25,75,90)})
            rows.append(out)
    return pd.DataFrame(rows)


def adjusted(frame, exposure, outcome):
    """Descriptive difference at fixed mass and coil count, with support counts."""
    t = frame[[exposure,outcome,'Peso_Carga_t','num_rollos']].dropna()
    counts=t[exposure].value_counts()
    if len(counts)!=2 or len(t)<5: return {}
    A=t[[exposure,'Peso_Carga_t','num_rollos']].astype(float)
    if np.linalg.matrix_rank(np.column_stack([np.ones(len(t)),A]))<4: return {}
    fit=LinearRegression().fit(A,t[outcome])
    return dict(variable=exposure, resultado=outcome,n=len(t),n_0=counts.get(0,0),
                n_1=counts.get(1,0),diferencia_ajustada=fit.coef_[0])


def run(excel, private, profile='rapida', seed=42, stage='todo'):
    from importlib.metadata import version
    if stage not in ('todo',*STAGES): raise ValueError(stage)
    if profile not in PROFILES: raise ValueError(profile)
    excel=Path(excel)
    h=hashlib.sha256()
    for f in [excel,Path(__file__),Path(dp.__file__),Path(__file__).with_name('experiment_tools.py'),
              *sorted((dp.ROOT/'bell_furnace').glob('*.py')), *sorted((dp.ROOT/'bell_furnace/data').glob('*.csv'))]:
        h.update(hashlib.sha256(f.read_bytes()).digest())
    h.update(str((profile,seed,[version(k) for k in ['numpy','pandas','scikit-learn','openpyxl','matplotlib']])).encode())
    folder=Path(private)/'caracterizacion'/h.hexdigest()[:16]
    folder.mkdir(exist_ok=True,parents=True)
    active=set(STAGES if stage=='todo' else [stage])
    if 'recomendaciones' in active: active.update(STAGES)
    active={s for s in active if not (folder/(s+'.ok')).exists()}
    if not active: return folder
    def save(name, obj):
        obj.to_csv(folder/(name+'.csv'),encoding='utf-8-sig')
    def fig(name):
        plt.tight_layout(); plt.savefig(folder/(name+'.png'),dpi=130,bbox_inches='tight'); plt.close()
    raw=dp.read_raw(path=excel)
    coils=dp.build_coils(raw=raw)
    loads=dp.build_loads(raw=raw,coils=coils)
    f=dp.load_features(loads=loads,only_valid=False)
    coils['D_mm']=1000*np.sqrt(.508**2+4*coils.mass/(np.pi*7850*coils.width))
    records=raw.loc[raw[SAMPLE].notna()].rename(columns=dp.LAB_COLUMNS)
    counts=records.groupby(SAMPLE).Material.nunique()
    ambiguous=counts[counts.ne(1)].index
    lab=records.drop_duplicates(SAMPLE).copy()
    linked=lab.loc[~lab[SAMPLE].isin(ambiguous),[SAMPLE,'Material',*LAB]].merge(
        coils, left_on='Material',right_on='coil_id',validate='many_to_one')
    linked=linked.join(f[['Temp_Sat_C','Tiempo_Sat_h']],on='load_id')
    f['elongacion']=linked.groupby('load_id')[LAB[0]].mean()
    if 'auditoria' in active:
        retained=raw.drop_duplicates('Material')[SAMPLE].dropna().nunique()
        audit=dict(registros=len(raw),rollos=len(coils),cargas=len(f),validas=int(loads.valid.sum()),
                   filas_con_muestra=len(records),muestras=lab[SAMPLE].nunique(),muestras_ambiguas=len(ambiguous),
                   muestras_perdidas_si_dedup_material=len(lab)-retained,
                   materiales_multicarga=int((raw.groupby('Material')['RH- Carga'].nunique()>1).sum()),
                   rollos_geometria_atipica=int((~coils.geometry_ok).sum()))
        save('auditoria',pd.Series(audit,name='n'))
        save('ausencias',raw.isna().sum().to_frame('ausentes').assign(fraccion=raw.isna().mean()))
        geo=coils[['load_id','coil_id','mass','width','thickness','length','apparent_density','geometry_ok']].copy()
        geo['masa_estimada_kg']=7850*geo.width*geo.thickness*geo.length
        geo['error_relativo']=(geo.masa_estimada_kg-geo.mass)/geo.mass
        save('geometria',geo)
        save('banderas',loads[['geometry_ok','t_net_ok','T_sat_ok','t_sat_ok','valid']])
        save('cohortes',f.groupby('valid')[XCOL+[Y,'elongacion']].agg(['count','mean','median']))
        q=f[XCOL+[Y]].quantile([.25,.75]); d=q.iloc[1]-q.iloc[0]
        save('atipicos_IQR',(f[XCOL+[Y]].lt(q.iloc[0]-1.5*d)|f[XCOL+[Y]].gt(q.iloc[1]+1.5*d)).sum().to_frame('n'))
    if 'composicion' in active:
        for field in ('family','steel_code'):
            p=pd.crosstab(coils.load_id,coils[field]).gt(0).astype(int)
            save('coexistencia_'+field,p.T@p)
            g=coils.groupby('load_id')[field]
            count=g.nunique()
            mix=count.gt(1).astype(float).mask(g.count()!=g.size())
            group=f.assign(mixta=mix)
            save('pureza_'+field,group.groupby(['valid','mixta'],dropna=False).size().to_frame('n'))
            freq=group.mixta.value_counts(dropna=False); save('total_pureza_'+field,pd.DataFrame({'n':freq,'pct':100*freq/len(f)}))
            save('diversidad_'+field,count.value_counts().sort_index().to_frame('cargas'))
            save('combinaciones_'+field,g.apply(lambda s:' + '.join(sorted(set(s.dropna().astype(str))))).value_counts().to_frame('cargas'))
            save('descriptiva_'+field,group.groupby('mixta')[[Y,'Peso_Carga_t','num_rollos','elongacion']].agg(['count','mean','median']))
            save('ajuste_'+field,pd.DataFrame([adjusted(group,'mixta',v) for v in (Y,'elongacion')]))
            save('ajuste_validas_'+field,pd.DataFrame([adjusted(group.loc[group.valid],'mixta',v) for v in (Y,'elongacion')]))
    if 'orden' in active:
        rows=[]; pairs=[]
        for lid,g in coils.sort_values(['load_id','position']).groupby('load_id'):
            pos=g.position.to_numpy()
            row={'load_id':lid,'posiciones_completas':len(pos)>1 and np.array_equal(pos,np.arange(1,len(pos)+1))}
            for col in ('D_mm','mass','width','thickness'):
                a=g[col].to_numpy(); dif=np.diff(a)
                if row['posiciones_completas'] and np.isfinite(a).all():
                    for lo,dx in zip(pos,dif):
                        pairs.append((lid,lo,col,dx))
                    for tol in ((0,10,25,50) if col=='D_mm' else (0,)):
                        row[f'{col}_{tol}']=float((dif<=tol).all())
            rows.append(row)
        o=pd.DataFrame(rows).set_index('load_id')
        save('orden_por_carga',o.join(f[[Y,'num_rollos','Peso_Carga_t','valid']]))
        v=o.drop(columns='posiciones_completas'); save('orden_resumen',pd.DataFrame({'evaluables':v.count(),'descendentes':v.sum(),'pct':100*v.mean()}))
        adj=pd.DataFrame(pairs,columns=['load_id','posicion_inferior','variable','incremento'])
        freq=[]
        for col, block in adj.groupby('variable'):
            for tol in ((0,10,25,50) if col=='D_mm' else (0,)):
                inc=block.incremento[block.incremento>tol]
                freq.append(dict(variable=col,tolerancia=tol,pares=len(block),inversiones=len(inc),
                                 porcentaje=100*len(inc)/len(block),mediana_magnitud=inc.median(),maximo=inc.max()))
        save('frecuencia_inversiones',pd.DataFrame(freq))
        save('inversiones',adj); save('magnitud_inversiones',adj[adj.incremento>0].groupby('variable').incremento.describe())
        g=f.join(v);save('excepciones',g.groupby('D_mm_25')[XCOL+[Y]].agg(['count','mean','median']))
        save('orden_ajustado',pd.DataFrame([adjusted(g,k,Y) for k in v]))
        save('orden_ajustado_validas',pd.DataFrame([adjusted(g.loc[g.valid],k,Y) for k in v]))
        (100*v.mean()).plot.bar(ylabel='% de cargas evaluables',title='Orden descendente desde la base');fig('orden')
    if 'laboratorio' in active:
        save('trazabilidad',records[[SAMPLE,'Material','LAB_CHU_PM - Material Muestreado','RH- Carga',*LAB]].drop_duplicates())
        for k in ('family','steel_code','position'):
            save('lab_'+k,describe_lab(linked,k))
        stats=describe_lab(linked,'steel_code'); ref=stats[stats.propiedad==LAB[0]].copy()
        ref=ref.set_index('grupo').reindex(sorted(coils.steel_code.dropna().astype(str).unique())).rename_axis('grupo').reset_index()
        ref[['muestras','rollos','cargas']]=ref[['muestras','rollos','cargas']].fillna(0)
        ref['soporte_exploratorio']=(ref.muestras>=30)&(ref.rollos>=15)&(ref.cargas>=5)
        save('referencias_TX',ref)
        s=lab[LAB[0]].dropna()
        save('lab_global',pd.Series(dict(muestras_con_elongacion=len(s),porcentaje_inferior_34=100*(s<34).mean(),
             rollos_con_elongacion_vinculada=linked.loc[linked[LAB[0]].notna(),'Material'].nunique(),
             codigos_con_soporte=int(ref.soporte_exploratorio.sum()),codigos_descriptos=len(ref)),name='valor'))
        for k in ('width','thickness','D_mm','Temp_Sat_C','Tiempo_Sat_h'):
            bins=pd.qcut(linked[k],4,duplicates='drop');save('elongacion_'+k,linked.groupby(bins,observed=True)[LAB[0]].agg(['count','mean','median','std']))
        measured=set(linked.loc[linked[LAB[0]].notna(),'Material'])
        coverage=coils.assign(medido=coils.coil_id.isin(measured)).join(loads.valid,on='load_id')
        for k in ('family','steel_code','position','valid'):
            save('cobertura_'+k,coverage.groupby(k).medido.agg(['size','sum','mean']))
        linked[LAB].hist(bins=25,figsize=(10,5));fig('laboratorio')
    if 'asociaciones' in active:
        data=f.loc[f.valid,XCOL+[Y]].replace([np.inf,-np.inf],np.nan).dropna()
        for met in ('pearson','spearman'): save(met,data.corr(method=met))
        corr=data[XCOL].corr().abs()
        save('redundancias',pd.DataFrame([(a,b,corr.loc[a,b]) for a,b in combinations(XCOL,2) if corr.loc[a,b]>=.8],columns=['a','b','abs_r']))
        train,test=train_test_split(data,test_size=.25,random_state=seed)
        diagnostics=[]
        for label,cols in [('sin',XCOL[:-2]),('con',XCOL)]:
            model=PCA().fit(StandardScaler().fit_transform(data[cols]))
            var=model.explained_variance_ratio_
            save('varianza_'+label,pd.DataFrame({'proporcion':var,'acumulada':var.cumsum()},index=np.arange(1,len(var)+1)))
            save('contribucion_pct_'+label,pd.DataFrame(100*model.components_.T**2,index=cols,columns=[f'PC{i+1}' for i in range(len(cols))]))
            plt.plot(np.arange(1,len(var)+1),var,'o-',label=label+' saturación')
            pred=LinearRegression().fit(train[cols],train[Y]).predict(test[cols])
            diagnostics.append(dict(escenario=label,n_train=len(train),n_test=len(test),MAE_h=mean_absolute_error(test[Y],pred),
                                    MAE_base_h=mean_absolute_error(test[Y],np.full(len(test),train[Y].median()))))
        plt.xlabel('Componente');plt.ylabel('Fracción de varianza');plt.legend();fig('scree')
        save('prediccion_auxiliar',pd.DataFrame(diagnostics))
        from sklearn.inspection import permutation_importance
        base=LinearRegression().fit(train[XCOL],train[Y])
        imp=permutation_importance(base,test[XCOL],test[Y],scoring='neg_mean_absolute_error',random_state=seed,n_repeats=8)
        save('relevancia',pd.DataFrame({'MI_entrenamiento':mutual_info_regression(train[XCOL],train[Y],random_state=seed),
             'incremento_MAE_prueba_h':imp.importances_mean,'spearman':data.corr(method='spearman')[Y].reindex(XCOL)},index=XCOL))
    if 'recomendaciones' in active:
        rel=pd.read_csv(folder/'relevancia.csv',index_col=0)
        desc=[]
        def add(name,level,when,roles,physics,change,decision,restriction,unknown):
            r=rel.loc[name] if name in rel.index else {}
            desc.append(dict(variable=name,nivel=level,disponible=when,clases=roles,asociacion_spearman=r.get('spearman'),
              importancia_predictiva_MAE_h=r.get('incremento_MAE_prueba_h'),fisica=physics,modificable=change,
              decision=decision,restriccion=restriction,pendiente=unknown))
        for x in XCOL:
            thermal=x in XCOL[-2:]; add(x,'carga','durante / verificar consigna previa' if thermal else 'antes',
                'A B F' if thermal else 'A C D','balance térmico / geometría','por receta' if thermal else 'por agrupación',
                'solo si control confirmado' if thermal else 'selección de rollos','rango histórico exploratorio','disponibilidad y controles')
        for x in ('masa','longitud','ancho','espesor','diámetro estimado','familia','TX'):
            add(x,'rollo','antes','A C D F','material y geometría','no','seleccionar rollo completo','evaluar compatibilidad','validar límites')
        add('posición vertical','rollo','antes','A B F','flujo y transferencia','por acomodo','permutación','orden histórico blando','confirmar maniobra')
        for x in ('elongación','cedencia','resistencia'):
            add(x,'muestra','después','E F G','calidad','no directamente','no','referencia experimental','especificación por producto')
        for x in ('horno','base','enfriador','práctica'):
            add(x,'carga','antes / confirmar','A B','condición de proceso','asignación','si disponible','disponibilidad','codificar como categoría')
        for x in ('RH-Eficiencia','tiempo neto','tiempo estándar'):
            add(x,'carga','después / verificar','G','resultado o referencia','no','no','no','excluir del PCA predictor')
        save('clasificacion_variables',pd.DataFrame(desc))
        save('recomendaciones',pd.DataFrame([
            ('Acomodo','Contrastar SA libre y orden con tolerancia; conservar excepciones.','orden_resumen / orden_ajustado'),
            ('Agrupación','Usar coexistencia como referencia histórica; validar incompatibilidades con planta.','coexistencia_steel_code'),
            ('Calidad','Comparar P10/P25 solo con soporte; evaluar preservar elongación predicha por rollo frente a su original, con incertidumbre.','referencias_TX'),
            ('RF','Comparar con/sin saturación en validación temporal; controlar redundancia y disponibilidad real.','prediccion_auxiliar / relevancia')
        ],columns=['decisión','propuesta posterior','evidencia']))
        parts=['# Revisión industrial · resultados privados',
               'Una muestra con vínculos a varios rollos se conserva en el total y se aparta de los desgloses por rollo. P10/P25 son exploratorios: mínimo 30 muestras, 15 rollos y 5 cargas. Las cohortes usan las banderas históricas. El ajuste descriptivo compara grupos a igual masa y número de rollos mediante regresión aditiva.',
               'El PCA estandarizado describe varianza; sus contribuciones son 100 veces el cuadrado de cada coeficiente del autovector. MI y las correlaciones describen asociación. La permutación mide cambio de MAE en cargas de prueba. Ninguna de estas medidas identifica causalidad.']
        for name in ('auditoria','total_pureza_family','total_pureza_steel_code','orden_resumen','orden_ajustado','lab_global','prediccion_auxiliar','recomendaciones'):
            parts.extend(['## '+name,'```',pd.read_csv(folder/(name+'.csv'),index_col=0).round(3).to_string(),'```'])
        (folder/'HALLAZGOS.md').write_text('\n\n'.join(parts),encoding='utf8')
    for s in active: (folder/(s+'.ok')).write_text('ok',encoding='utf8')
    return folder
