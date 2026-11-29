"""Validate, summarize and display the private fixed-inventory benchmark."""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display,Image
from bell_furnace.furnace_parameters import FURNACE_TERNIUM
from pipeline.robust_experiment import experiment,PROFILES
from pipeline.robust_design import CRITERIA

def read(out,name):return pd.read_csv(out/(name+'.csv'))

def tower_columns(d):
    n=d.groupby(['run','slot']).position.transform('size')
    d['stack_height_m']=d.height_m+(n-1)*FURNACE_TERNIUM['plate_gap']+FURNACE_TERNIUM['top_gap']
    return d


def validate(out,r,d,original):
    groups=dict(tuple(d.groupby('run')))
    base=original.query('criterion_id==0')
    support=read(out,'referencias_entrenamiento').set_index('tx')
    split=read(out,'particion')
    ids=read(out,'inventarios')
    assert split.lid.is_unique and ids.lid.is_unique and set(ids.lid)<=set(split.query('split=="test"').lid)
    checks=[]
    for w in r.itertuples():
        hist=base[base.inventory==w.inventory]
        assert hist.material.is_unique and hist.material.size==w.coils and np.isclose(hist.mass_kg.sum()/1000,w.mass_t)
        assert w.conditional==(w.run in groups)
        if w.criterion=='preserve':assert w.original_failures==0
        if w.method not in ('exacto','historico'):assert w.evaluations==w.budget
        if w.conditional:
            g=groups[w.run].sort_values(['slot','position']);inv=g.groupby('slot').diameter_mm.diff().clip(lower=0).fillna(0)
            assert g.material.is_unique and set(hist.material)==set(g.material) and g.slot.nunique()==w.loads
            assert np.isclose(g.mass_kg.sum()/1000,w.mass_t) and np.isclose(g.groupby('slot').hours.first().sum(),w.after_h)
            assert np.isclose(w.before_h-w.after_h,w.saved_h) and g.geometry.all()
            assert inv.max()<=w.tolerance+1e-9 and np.isclose(inv.max(),w.max_inversion)
            assert np.allclose(inv.groupby(g.slot).max(),g.groupby('slot').max_inversion.first())
            assert np.array_equal((inv>0).groupby(g.slot).sum(),g.groupby('slot').inversions.first())
            assert not w.composition_active or g.composition.all()
            known=(g.tx.map(support.coils).fillna(0)>=5)&(g.tx.map(support.loads).fillna(0)>=3)
            assert (g.quality=='no_evaluable').equals(~known)
            if w.quality_active:
                vals=g[known]; assert len(vals)==w.passed and w.failed==0
                if w.criterion=='p25':
                    p=vals.tx.map(support.P25); backed=vals.tx.map(support.supported)
                    ref=np.where(backed,p,vals.original_q)
                elif w.criterion=='34':ref=34.
                else:ref=vals.original_q-{'preserve':0,'half':.5,'one':1}[w.criterion]
                assert np.allclose(vals.reference,ref) and (vals.pred_q+1e-9>=ref).all()
                assert w.integral==(w.unknown==0) and (vals.quality=='cumple').all()
            if w.method=='exacto':
                sampled=r[(r.inventory==w.inventory)&(r.scenario=='B')&(r.tolerance==w.tolerance)&r.conditional]
                assert (sampled.after_h>=w.after_h-1e-9).all()
        checks.append(dict(run=w.run,verified=True,found=w.conditional,integral=w.integral))
    for i in ids.inventory.unique():
        trace=pd.read_csv(out/f'historial_I{i}.csv.gz')
        rr=r[r.inventory==i].set_index('run')
        catalog=pd.read_csv(out/f'torres_evaluadas_I{i}.csv.gz').set_index('tower_id')
        assert catalog.index.is_unique
        plan_ids=np.array([np.fromstring(s,sep=' ',dtype=int) for s in trace.tower_ids],dtype=int)
        assert plan_ids.shape[1]==rr.loads.iloc[0]
        np.testing.assert_allclose(catalog.time_h.to_numpy()[plan_ids].sum(axis=1),trace.h)
        np.testing.assert_allclose(catalog.max_inversion_mm.to_numpy()[plan_ids].max(axis=1),trace.inversion)
        assert np.array_equal(catalog.geometry.to_numpy()[plan_ids].all(axis=1),trace.geometry)
        assert np.array_equal(catalog.composition.to_numpy()[plan_ids].all(axis=1),trace.composition)
        assert trace.groupby('run').size().sort_index().equals(rr.evaluations.sort_index())
        assert (trace.groupby('run').best_h.diff().dropna()<=1e-9).all()
        fail=trace[trace.failed>0]
        if len(fail):assert (fail.energy>fail.h).all()
        ok=trace.geometry & trace.order & (trace.composition | ~trace.run.map(rr.composition_active)) & trace.failed.eq(0)
        best=trace[ok].groupby('run').h.min().reindex(rr.index)
        assert np.allclose(best,rr.after_h,equal_nan=True)
    assert not base.query('inventory==1 and tx=="TX2146"').empty
    if ids.inventory.max()>=3:
        assert (r[r.inventory.isin([2,3])].unknown==0).all()
    pd.DataFrame(checks).to_csv(out/'verificacion.csv',index=False)


def summaries(r,keys):
    return r.assign(improves=r.saved_h.gt(1e-9)).groupby(keys,dropna=False).agg(
        runs=('run','size'),eligible=('conditional','sum'),rate_eligible=('conditional','mean'),rate_integral=('integral','mean'),
        rate_improves=('improves','mean'),best_h_saved=('saved_h','max'),mean_h_saved=('saved_h','mean'),median_h_saved=('saved_h','median'),
        sd_h=('saved_h','std'),q25_h=('saved_h',lambda v:v.quantile(.25)),q75_h=('saved_h',lambda v:v.quantile(.75)),
        worst_h_saved=('saved_h','min'),mean_seconds=('seconds','mean'),mean_calls=('evaluations','mean'),
        mean_cache_misses=('cache_misses','mean'),acceptance=('acceptance','mean')).reset_index().assign(iqr_h=lambda v:v.q75_h-v.q25_h)


def figures(out,r,c,models):
    fig,axes=plt.subplots(3,4,figsize=(18,12),layout='constrained')
    ax=axes.ravel()
    sel=r[r.tolerance.eq(25)&r.scenario.eq('D')&r.criterion.eq('half')&r.method.eq('calibrado')]
    best=sel[sel.conditional].sort_values('after_h').drop_duplicates('inventory').set_index('inventory')
    def bar(data,a,title,unit):
        if not data.empty:data.plot.bar(ax=a,rot=0)
        a.set_title(title);a.set_ylabel(unit);a.set_xlabel('Inventario')
    bar(best[['before_h','after_h']],ax[0],'Horas-horno con margen de 0,5 pp','h')
    groups=r[r.method.isin(['sa','calibrado','azar'])&r.tolerance.eq(25)&r.criterion.eq('none')]
    vals=[g.saved_pct.dropna().values for _,g in groups.groupby('scenario')]
    if vals:ax[1].boxplot(vals,tick_labels=sorted(groups.scenario.unique()))
    ax[1].set(title='Distribución de ahorro a 25 mm',ylabel='%')
    bar(groups.pivot_table(index='inventory',columns='scenario',values='saved_pct',aggfunc='median'),ax[2],'Ahorro mediano por inventario','%')
    bar(groups.pivot_table(index='inventory',columns='method',values='saved_h',aggfunc='median'),ax[3],'Métodos en B y C a 25 mm','horas ahorradas')
    for method,g in c[c.scenario.eq('C')&c.tolerance.eq(25)].groupby('method'):
        curve=g.groupby('evaluation').saved_h.median()
        ax[4].plot(curve.index,curve,marker='o',label=method)
    ax[4].set(title='Convergencia en reagrupación',xlabel='evaluaciones',ylabel='mediana de ahorro (h)');ax[4].legend(fontsize=7,loc='upper left')
    b=c[c.method.eq('calibrado')&c.tolerance.eq(25)&c.criterion.isin(['none','preserve','p25'])]
    for sc,g in b.groupby('scenario'):
        s=g.groupby('evaluation').saved_h.mean();ax[5].plot(s.index,s.values,marker='.',label=sc)
    ax[5].set(title='Sensibilidad al presupuesto',xlabel='evaluaciones',ylabel='media de ahorro (h)');ax[5].legend(fontsize=7,loc='upper left')
    z=r[r.scenario.isin(['B','C'])&r.method.eq('calibrado')]
    p=z.pivot_table(index='tolerance',columns='scenario',values='saved_h',aggfunc='median')
    p.index=['libre' if np.isinf(v) else str(int(v)) for v in p.index];p.plot.bar(ax=ax[6],rot=0)
    ax[6].set(title='Diámetro y ahorro mediano',xlabel='inversión permitida (mm)',ylabel='h')
    q=r[r.quality_active&r.method.eq('calibrado')]
    q.groupby('criterion').conditional.mean().plot.bar(ax=ax[7]);ax[7].set(title='Corridas con solución admisible',ylabel='fracción',xlabel='criterio')
    bar(best[['passed','failed','unknown']],ax[8],'Calidad individual en solución D','rollos')
    bar(best[['productivity_before','productivity_after']],ax[9],'Productividad predicha en D','t/h-horno')
    for sd,g in models[models.scenario=='C'].groupby('model_seed'):
        ax[10].plot(g.inventory,g.saved_pct,marker='o',label=str(sd))
    ax[10].set(title='Modelo alternativo · planes C fijos',xlabel='inventario',ylabel='ahorro (%)');ax[10].legend(fontsize=8,loc='upper left')
    for i,g in r[r.conditional&r.tolerance.eq(25)].groupby('inventory'):
        ax[11].scatter(g.max_quality_drop,g.saved_h,s=6,alpha=.4,label=str(i))
    ax[11].set(title='Compromiso experimental a 25 mm',xlabel='máxima caída predicha evaluable (pp)',ylabel='ahorro (h)')
    fig.savefig(out/'comparaciones.png',dpi=135);plt.close(fig)


def run(excel,private,profile='estandar'):
    out=experiment(excel,private,profile);start=perf_counter()
    meta=json.loads((out/'experimento.json').read_text(encoding='utf8'))
    r=read(out,'corridas');d=read(out,'calidad_individual');orig=read(out,'configuraciones_historicas')
    validate(out,r,d,orig)
    from pipeline.data_processing import read_raw
    raw=read_raw(path=Path(excel))
    mid='LAB_CHU_PM - ID Muestra NCA';y='Tensión L - Elongación'
    samples=raw.dropna(subset=[mid]);mapping=samples.groupby(mid).agg(ids=('Material','nunique'),values=(y,'nunique'))
    clean=samples[samples[mid].isin(mapping.query('ids==1 and values<=1').index)&samples[y].between(0,100)&samples[y].gt(0)].drop_duplicates(mid)
    dev=set(read(out,'particion').query('split=="train"').lid)&set(read(out,'banderas').query('geometry_count_ok and positions_ok').lid)
    expected=clean[clean['RH- Carga'].isin(dev)].groupby('RH-Acero')[y].quantile(.25).sort_index()
    ref=read(out,'referencias_entrenamiento').set_index('tx').sort_index()
    assert list(ref.index)==list(expected.index)
    np.testing.assert_allclose(expected,ref.P25)
    residual=read(out,'residuos');hist=orig.query('criterion_id==0')
    time_hat=residual[residual.model.eq(meta['audit']['time_model'])].set_index('lid').pred
    qual_hat=residual[residual.model.eq(meta['audit']['quality_model'])].set_index('coil').pred
    np.testing.assert_allclose(hist.hours,hist.lid.map(time_hat))
    lab=hist[hist.material.isin(qual_hat.index)]
    assert len(lab)>0
    np.testing.assert_allclose(lab.pred_q,lab.material.map(qual_hat))
    meta['reconstruction_checks']=dict(P25_training_codes=len(expected),holdout_loads=hist.lid.nunique(),labelled_holdout_coils=len(lab))

    orig['run']='A-I'+orig.inventory.astype(str)+'-'+orig.criterion_id.astype(str)
    tower_columns(orig).to_csv(out/'torres_originales.csv.gz',index=False)
    tower_columns(d).to_csv(out/'torres_optimizadas.csv.gz',index=False)
    base=r[r.budget.eq(meta['budget'])]
    keys=['inventory','scenario','criterion','tolerance','method']
    for name,cols in [('algoritmos',keys),('escenarios',keys[:-1]),('metodos',['scenario','criterion','tolerance','method'])]:
        summaries(base,cols).to_csv(out/('comparacion_'+name+'.csv'),index=False)
    good=r[r.conditional].sort_values('after_h')
    best=good.drop_duplicates(['inventory','scenario','criterion','tolerance'])
    best.to_csv(out/'mejores.csv',index=False)
    ranked=good[good.tolerance.eq(25)&good.scenario.isin(['B','C','D','E'])].copy()
    ranked['evaluable_fraction']=ranked.evaluable/ranked.coils
    def efficient(g):
        vals=g[['after_h','max_quality_drop']].to_numpy()
        return [not ((vals<=v).all(axis=1)&(vals<v).any(axis=1)).any() for v in vals]
    ranked['pareto']=False
    for _,g in ranked.groupby('inventory'):ranked.loc[g.index,'pareto']=efficient(g)
    ranked.to_csv(out/'frente_experimental.csv',index=False)
    cv=read(out,'convergencia');models=read(out,'sensibilidad_modelos')
    figures(out,base,cv,models)
    previous=Path(private)/'integral'/'estandar-33baba85bf33'
    if (previous/'escenarios.csv').exists():
        prev=read(previous,'escenarios');det=read(previous,'torres')
        assert set(det.query('state=="original"').material)==set(orig.query('inventory==1').material)
        assert np.isclose(prev.iloc[0].before_h,r.iloc[0].before_h)
        prev.groupby('scenario').agg(runs=('run','size'),feasible=('feasible','sum'),best_h=('after_h','min'),saved=('saved_h','max')).to_csv(out/'referencia_anterior.csv')
    meta.update(report_seconds=perf_counter()-start,selection='Cargas completas del holdout admisibles en estratos de masa. Se sorteó una por estrato; sin reemplazo entre inventarios. I2/I3 exigen soporte individual; I1/I4/I5 sin ese filtro.',
                convergence_extension='Semilla 11 a 1000 si mediana pareada 250 a 500 supera 0.2% de horas originales en B/C/D exacta/E a 25 mm, calibrado.',
                calibration='Hasta 18 vecinos del inicio; mediana de incrementos positivos para P=0.8, T final=0.001 T0. Convencional T0=1, alpha=0.95.',
                random='1 a 4 movimientos aleatorios desde el mismo inicio, sin aceptación adaptativa. Todas las propuestas y la reparación inicial consumen presupuesto.',
                exact='Todas las permutaciones por espacio con equipos fijos; óptimo global exclusivamente en B, objetivo aditivo y restricciones locales. enumerated_slots cuenta coste incluso al reutilizar caché.')
    (out/'manifest.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf8')
    dq=best.query('scenario=="D" and criterion=="preserve" and tolerance==25')
    lines=['# Reagrupación y posiciones · resultados privados',meta['selection'],
        'Modelos seleccionados en desarrollo y evaluados por carga en holdout. Las referencias P25 proceden de entrenamiento (30 muestras, 15 rollos y 5 cargas); si P25 carece de soporte se conserva la predicción histórica de cada rollo evaluable. Menos de 5 rollos o 3 cargas implica calidad desconocida. Las predicciones de esos rollos no entran en la penalización.',
        read(out,'metricas').query('model in ["expanded_extra","q_expanded_False"]').round(3).to_string(index=False),
        'Mejores planes D con conservación individual, inversión máxima de 25 mm y pares históricos.',
        dq[['inventory','loads','coils','unknown','before_h','after_h','saved_pct','method','quality_class']].round(3).to_string(index=False),
        'En A/B/C no se exige elongación. En D/E/34, conditional exige geometría, orden, composición y cumplimiento de los evaluables; integral requiere además cero desconocidos. Sin candidato admisible, se conservan la corrida y su historial y se deja el ahorro vacío. Los porcentajes de éxito usan todas las corridas. Las estadísticas de ahorro solo usan incumbentes admisibles. Las proporciones se refieren a semillas, no a la población industrial.',
        'Geometría mediante check_stack y masa histórica. La altura de rollos y la altura con separadores y espacio superior se exportan por separado. Las tolerancias 25 y 50 mm son empíricas. Las asignaciones de base, horno y enfriador pertenecen a los espacios históricos aun al reagrupar. Las recetas no son variables de decisión. El orden libre y las composiciones sin respaldo son exploratorios. La compatibilidad verifica pares de entrenamiento y pares conocidos de las cargas originales del mismo inventario.',
        'Para cada corrida: first_eval y repair_cost_h miden la llegada al primer plan admisible y su costo frente al histórico; saved_after_first mide la mejora posterior. El orden inicial solo se repara una vez. La incertidumbre constante se informa como unknown. En los historiales se conserva cada propuesta más el mejor tiempo admisible acumulado.',
        meta['exact'],meta['calibration'],meta['random'],meta['convergence_extension'],
        'La caché por espacio se comparte. Los tiempos por método dependen del orden de ejecución. Un plan completo puede reutilizar varios espacios; las enumeraciones contabilizan permutaciones de un espacio y se informan aparte. La tasa de aceptación solo tiene sentido en recocido. Los niveles de presupuesto se leen de la misma trayectoria. Las corridas de extensión tienen su propio calendario térmico.',
        'Los bosques de sensibilidad reevalúan los mismos planes sin cambiar características ni partición. El MAE de tiempo absoluto no cuantifica el error del ahorro pareado. Comparar semillas no aporta intervalos de confianza, validación causal, certificación metalúrgica ni garantía de producción. Las horas-horno predichas se suman sobre las cargas y no representan horas de calendario.',
        f"Duración del experimento industrial {meta['seconds']:.2f} s, búsqueda y piloto {meta['search_seconds']:.2f} s. Corridas {len(r)}, evaluaciones completas {r.evaluations.sum()}, permutaciones por espacio acreditadas {r.enumerated_slots.sum()}.",
        'Sensibilidad de los planes fijos a la semilla del modelo, rango del ahorro en horas por escenario y criterio.',
        models.groupby(['scenario','criterion','model_seed']).saved_h.agg(['min','median','max']).round(3).to_string()]
    exact=best.query('scenario=="B"').pivot(index='inventory',columns='tolerance',values='saved_pct')
    practical=best[best.tolerance.eq(25)&(best.scenario.isin(['B','C','D','E']))]
    lines.extend(['## Potencial bajo restricciones', 'Comparación complementaria de inicialización en E: ante una infracción histórica, sa-reparacion-amplia ordena inicialmente todas las torres. Los demás métodos reparan solo las torres que exceden la tolerancia. Se conservan las posiciones como variables de búsqueda. Esta sensibilidad se añadió tras observar una solución P25 en la prueba de la reparación amplia. Sus cinco semillas por inventario se informan por separado.', 'Óptimo de posiciones por inventario, porcentaje frente al histórico. Columnas en milímetros; inf corresponde al orden libre.',exact.round(3).to_string(),
        'Mejores ahorros observados a 25 mm. Celda vacía indica ausencia de solución con el presupuesto estudiado.',
        practical.pivot_table(index='inventory',columns=['scenario','criterion'],values='saved_h').round(3).to_string(),
        'Calidad integral y admisible por corrida, incluyendo búsquedas que terminan sin solución. Solo presupuesto principal.',
        base[base.quality_active & base.tolerance.eq(25)].groupby(['scenario','criterion']).agg(corridas=('run','size'),admisibles=('conditional','sum'),integrales=('integral','sum')).to_string(),
        'Para reconstruir cualquier propuesta, incluso rechazada, leer tower_ids en historial_I*.csv.gz y consultar los identificadores en torres_evaluadas_I*.csv.gz del mismo inventario. Los arreglos de rollos, diámetros, masas, anchos y predicciones siguen el orden de base a cima. Equipos y referencias se unen por lid y material con torres_originales.csv.gz.',
        'El frente a 25 mm compara los incumbentes admisibles de todas las corridas B/C/D/E dentro de cada inventario. La fracción evaluable es constante dentro del inventario. Los objetivos son tiempo y mayor caída entre los rollos evaluables.'])
    extensions=r[(r.budget>meta['budget']) & (r.method=='calibrado')]
    if len(extensions):
        lines.extend(['Extensiones activadas por la mejora cerca de 500 evaluaciones; el programa ejecuta una sola semilla por celda seleccionada.',
                      extensions[['inventory','scenario','criterion','seed','evaluations','saved_h']].round(3).to_string(index=False)])
    (out/'RESUMEN_EJECUTIVO.md').write_text('\n\n'.join(lines),encoding='utf8')
    return out


def show(out):
    from IPython.display import HTML
    def heading(s):print('='*50,s,'='*50,sep='\n')
    def panel(label,df):
        return '<details><summary>'+label+'</summary>'+df.round(3).to_html(index=False,escape=True)+'</details>'
    meta=json.loads((out/'manifest.json').read_text(encoding='utf8'))
    heading('RESULTADOS DE LOS MODELOS PREDICTIVOS')
    m=read(out,'metricas')
    tags=[meta['audit']['time_model'],meta['audit']['quality_model']]
    display(m[m.model.isin(tags)].round(3))
    display(HTML(panel('Todos los modelos y tamaños de cohorte',m)+panel('Características industriales y orden de diámetro',read(out,'previo_orden_resumen'))))
    display(Image(filename=str(out/'previo_scree.png'),width=640))
    print('PCA estandarizado. Correlaciones, contribuciones, cohortes y residuos están en los archivos privados.')
    heading('RESULTADOS POR INVENTARIO')
    r=read(out,'corridas');best=read(out,'mejores')
    originals=read(out,'inventarios').drop_duplicates('inventory').set_index('inventory')
    fields=['inventory','loads','coils','mass_t','before_h','after_h','saved_h','saved_pct','productivity_before','productivity_after',
            'scenario','method','seed','tolerance','criterion','passed','failed','unknown','geometry','quality_class','integral']
    plans=best[best.tolerance.eq(25)&best.scenario.eq('D')&best.criterion.eq('half')]
    print('Mejor configuración admisible observada por inventario a 25 mm, con margen individual de 0,5 puntos. I2 e I3 fueron seleccionados por evaluabilidad.')
    display(plans[fields].sort_values('inventory').round(3))
    for c,label in [('integral','Calidad completamente evaluable'),('condicionada','Calidad pendiente de validación')]:
        g=best[best.quality_class.eq(c)&best.tolerance.eq(25)]
        display(HTML(panel(label,g[fields].sort_values(['inventory','criterion']))))
    heading('CONFIGURACIONES ORIGINALES Y OPTIMIZADAS')
    print('Despliega cada inventario para consultar todas sus torres. Altura con separadores y holgura superior en metros. La calidad no evaluable conserva su etiqueta aun cuando el modelo devuelve un número.')
    d=pd.read_csv(out/'torres_optimizadas.csv.gz');o=pd.read_csv(out/'torres_originales.csv.gz')
    blocks=[]
    for w in plans.sort_values('inventory').itertuples():
        hist=o[(o.inventory==w.inventory)&o.criterion_id.eq(CRITERIA.index(w.criterion))].copy()
        opt=d[d.run==w.run].copy()
        hist['estado']='histórico';opt['estado']='optimizado'
        both=pd.concat([hist,opt])
        towers=both.groupby(['slot','estado'],sort=False).agg(base=('base_id','first'),horno=('furnace_id','first'),
            enfriador=('cooler_id','first'),horas=('hours','first'),masa_t=('tower_mass_t','first'),altura_m=('stack_height_m','first'),
            familias=('family',lambda s:' / '.join(map(str,s.unique()))),TX=('tx',lambda s:' / '.join(map(str,s.unique()))),
            geometria=('geometry','all'),inversion_mm=('max_inversion','first'),inversiones=('inversions','first')).sort_index().reset_index()
        cols=['slot','estado','position','material','tx','diameter_mm','mass_kg','original_q','pred_q','reference','quality']
        label=f'Inventario {w.inventory} · {w.loads} torres · {w.quality_class}'
        blocks.append('<details><summary>'+label+'</summary>'+towers.round(3).to_html(index=False)+
            panel('Posiciones y calidad individual de cada torre',both[cols].sort_values(['slot','estado','position']))+'</details>')
    display(HTML(''.join(blocks)))
    heading('COMPARACIÓN GENERAL')
    comp=read(out,'comparacion_metodos')
    display(comp[(comp.tolerance==25)&comp.scenario.isin(['B','C','D','E'])][['scenario','criterion','method','runs',
            'eligible','rate_integral','rate_improves','median_h_saved','iqr_h','acceptance']].round(3))
    display(HTML(panel('Diámetro y elongación por inventario y escenario',read(out,'comparacion_escenarios'))+
                 panel('Resultados completos por método, inventario y restricción',read(out,'comparacion_algoritmos'))+
                 panel('Frente experimental de los incumbentes a 25 mm',read(out,'frente_experimental').query('pareto')[['inventory','scenario','criterion','after_h','max_quality_drop','evaluable_fraction','geometry']].drop_duplicates())))

    print('Exacto enumera B por espacio. C desde B acredita por separado todas esas permutaciones. Los resultados sin solución permanecen en las proporciones de éxito.')
    display(Image(filename=str(out/'comparaciones.png'),width=1500))
    print('El error absoluto del modelo y el error del ahorro pareado son cantidades distintas. Los resultados son predicciones experimentales.')

