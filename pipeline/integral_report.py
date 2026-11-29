"""End-to-end industrial experiment, private reports and notebook display."""
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image
from pipeline import industrial_review
from pipeline.integral_models import fit_all
from pipeline.integral_search import search

PROFILES={'rapido':(3,12,[42],16),'estandar':(8,48,[42,43,44],64),'extenso':(16,240,[42,43,44,45,46],150)}


def plots(out, chosen):
    runs=pd.read_csv(out/'escenarios.csv'); histories=pd.read_csv(out/'historial.csv')
    det=pd.read_csv(out/'torres.csv'); res=pd.read_csv(out/'residuos.csv'); imp=pd.read_csv(out/'importancia.csv')
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    main=runs[(runs.criterion.isin(['preserve','none'])) & (runs.diam_tol==np.inf)]
    labels=main.scenario.unique().tolist()
    for method,g in main.dropna(subset=['saved_h']).groupby('method'):
        axes[0,0].scatter([labels.index(s) for s in g.scenario],g.saved_h,label=method,alpha=.55)
    axes[0,0].set_xticks(range(len(labels)),labels,rotation=15)
    axes[0,0].legend(fontsize=7,loc='upper left'); axes[0,0].set(ylabel='Ahorro predicho (h)',title='Métodos y escenarios')
    best=main[main.feasible].sort_values('after_h').groupby('scenario').head(1)
    best.set_index('scenario')[['before_h','after_h']].plot.bar(ax=axes[0,1],rot=0,title='Horas-horno predichas')
    best.set_index('scenario')[['before_tph','after_tph']].plot.bar(ax=axes[0,2],rot=0,title='Productividad (t/h-horno)')
    g=runs[(runs.scenario=='D') & (runs.method=='calibrated')]
    for k,v in g.groupby('criterion'):
        axes[1,0].scatter(v.diam_tol.replace(np.inf,100),v.feasible.astype(int),label=k,alpha=.65)
    axes[1,0].set(title='Factibilidad final',xlabel='Tolerancia (mm; 100 = libre)',yticks=[0,1]);axes[1,0].legend(fontsize=7,loc='upper left')
    for key in main.loc[main.scenario=='C','run']:
        v=histories[histories.run==key]; axes[1,1].plot(v.evaluation,v.best_h,alpha=.65)
    axes[1,1].set(title='Convergencia en C',xlabel='Evaluaciones',ylabel='Mejor factible (h)')
    chosen_run=best.iloc[-1].run
    for name,v in det[det.run==chosen_run].groupby('state'): axes[1,2].hist(v.pred_q,bins=10,alpha=.5,label=name)
    axes[1,2].set(title='Elongación predicha (%)');axes[1,2].legend(loc='upper left')
    fig.savefig(out/'optimizacion.png',dpi=125);plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for ax,tag in zip(axs,chosen):
        v=res[res.model==tag];ax[0].scatter(v.y,v.pred,s=8); ax[0].plot([v.y.min(),v.y.max()],[v.y.min(),v.y.max()],'k:')
        ax[0].set(xlabel='Observado',ylabel='Predicción',title=tag)
        ax[1].scatter(v.pred,v.residual,s=8);ax[1].axhline(0,color='black');ax[1].set(xlabel='Predicho',ylabel='Residual')
        imp[imp.model==tag].nlargest(7,'increase_MAE').set_index('variable').increase_MAE.sort_values().plot.barh(ax=ax[2],title='Importancia por permutación')
    fig.savefig(out/'modelos.png',dpi=125);plt.close(fig)


def run(excel,private,profile='estandar',characterization=None):
    start=perf_counter();excel=Path(excel);private=Path(private)
    root=Path(__file__).resolve().parents[1]
    source=hashlib.sha256()
    for f in sorted([*root.glob('pipeline/*.py'),*root.glob('bell_furnace/*.py'),*root.glob('bell_furnace/data/*.csv')]):
        if f.stem not in ['comparison','sensitivity','review_runner','experimental_search','evaluators','objective_function','random_forest']:
            source.update(f.read_bytes().replace(b'\r\n',b'\n'))
    meta=dict(profile=profile,parameters=PROFILES[profile],data_sha=hashlib.sha256(excel.read_bytes()).hexdigest(),
              code_sha=source.hexdigest(),python=platform.python_version(),
              packages={k:version(k) for k in ('numpy','pandas','scikit-learn','scipy','openpyxl','matplotlib')})
    key=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()[:12]
    out=private/'integral'/f'{profile}-{key}';out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():return out
    if characterization is None: characterization=industrial_review.run(excel,private,'rapida',42)
    import shutil
    char=Path(characterization)
    for file in ['HALLAZGOS.md','pearson.csv','spearman.csv','scree.png','varianza_con.csv','varianza_sin.csv',
                 'contribucion_pct_con.csv','contribucion_pct_sin.csv','referencias_TX.csv','total_pureza_steel_code.csv','orden_resumen.csv']:
        shutil.copy2(char/file,out/('previo_'+file))
    count,budget,seeds,trees=PROFILES[profile]; data=fit_all(excel,out,trees,42)
    audit=data[-1]; results=search(data,out,count,budget,seeds,42)
    plots(out,[audit['time_model'],audit['quality_model']])
    detail=pd.read_csv(out/'torres.csv'); checks=[]
    for label,g in detail.groupby('run'):
        ori=g[g.state=='original'];opt=g[g.state=='optimized']; row=results[results.run==label].iloc[0]
        assert ori.material.is_unique and len(ori)==row.coils
        if row.feasible:
            assert sorted(ori.material)==sorted(opt.material) and opt.material.is_unique
            assert np.isclose(opt.mass_kg.sum(),ori.mass_kg.sum()) and opt.geometry.all()
            assert np.isclose(opt.groupby('slot').time_h.first().sum(),row.after_h)
            assert np.isclose(row.saved_h,row.before_h-row.after_h)
            if row.criterion!='none':assert (opt.pred_q+1e-9>=opt.reference).all() and opt.supported_prediction.all()
            assert opt.groupby('slot').diameter_mm.diff().max()<=row.diam_tol+1e-9
        else: assert opt.empty
        checks.append(dict(run=label,verified=True,found_feasible=row.feasible))
    pd.DataFrame(checks).to_csv(out/'verificacion.csv',index=False)
    meta.update(audit=audit,seconds=perf_counter()-start,characterization_source=char.name)
    metrics=pd.read_csv(out/'metricas.csv').set_index('model')
    summary=results.groupby(['scenario','criterion','diam_tol'],dropna=False).agg(runs=('run','count'),feasible=('feasible','sum'),median_saved_h=('saved_h','median'),best_saved_h=('saved_h','max'))
    summary.to_csv(out/'comparacion.csv')
    text=['# Resultado privado · '+profile,str(audit),metrics.loc[[audit['time_model'],audit['quality_model']],['MAE','RMSE','R2']].to_string(),summary.round(3).to_string(),
        'Las medianas de ahorro utilizan solo corridas factibles; runs y feasible muestran el denominador completo. Sin candidato factible no se reporta ahorro. El original puede incumplir el criterio solicitado.',
        'Criterios experimentales: conservación estricta, tolerancia de 1 punto, P25 de entrenamiento con respaldo 30 muestras/15 rollos/5 cargas y conservación como respaldo. Menos de 5 rollos o 3 cargas de entrenamiento impide declarar la calidad evaluable. Son umbrales de análisis, no certificación.',
        'La calidad individual usa mediana de muestras únicas por rollo. Ridge predice la media por carga y su error no es directamente comparable. La reducción de laminación no se usa al no haberse confirmado un espesor previo trazable.',
        'Densidad supuesta 7850 kg/m³ y diámetro interior 508 mm. Límites registrados en furnace_parameters.TERNIUM: exterior 1829 mm, altura de operación 5250 mm, ancho 720–1320 mm, espesor 0.30–3.49 mm. check_stack usa su tolerancia numérica y separadores supuestos. Masa histórica 45.4–87 t y 3–5 rollos. Los registros del repositorio no sustituyen una autorización mecánica.',
        'Respaldo de composición: pares de entrenamiento y de las configuraciones originales conocidas del propio inventario, sin consultar sus resultados. No equivale a autorización; no se suministró una lista de prohibiciones. Los equipos y recetas se mantienen fijos. El orden libre es exploratorio.',
        'La selección usa MAE interno en desarrollo. Se prefiere la calidad con contexto si su MAE queda a 0.15 puntos o menos del básico: el básico intrínseco no responde al acomodo. Este margen experimental no es una tolerancia de calidad. Revisar la diferencia en el holdout antes de usarlo.',
        'Se eligieron torres completas por estratos de masa del holdout geométricamente admisible. Un inventario por perfil. Las semillas miden variación de búsqueda, no incertidumbre poblacional. La comparación dual continua se omite porque la codificación previa mantiene tamaños fijos y no representa el mismo espacio con traslados.',
        'SA usa una penalización separada para explorar (historial: pg incluye geometría, orden y composición; pq calidad). Se retiene el menor tiempo de un plan factible. El cache compartido por perfil evita repetir predicciones; tiempos por algoritmo dependen del orden de ejecución. La enumeración cubre una sola torre pequeña, con las restantes fijas.',
        'Horas-horno son suma de predicciones. No son tiempo calendario, energía ni evidencia de ahorro real. Requiere validación operativa y metalúrgica.']
    (out/'RESUMEN.md').write_text('\n\n'.join(text),encoding='utf8')
    (out/'manifest.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf8')
    return out


def show(out):
    meta=json.loads((out/'manifest.json').read_text(encoding='utf8')); a=meta['audit']
    print('='*50,'RESULTADOS DE LOS MODELOS PREDICTIVOS','='*50,sep='\n')
    print('Cargas, rollos y muestras originales:',a['loads'],a['coils'],a['samples'],'· ambiguas:',a['ambiguous'])
    display(pd.read_csv(out/'cohortes.csv').query('model in @tags',local_dict={'tags':[a['time_model'],a['quality_model']]}))
    display(pd.read_csv(out/'metricas.csv').round(3))
    print('='*50,'RESULTADO DE OPTIMIZACIÓN','='*50,sep='\n')
    display(pd.read_csv(out/'comparacion.csv').round(3))
    rows=pd.read_csv(out/'escenarios.csv'); valid=rows[rows.feasible & rows.scenario.eq('D')]
    if valid.empty:valid=rows[rows.feasible]
    if valid.empty: print('Sin solución factible');return
    ref=valid.sort_values('after_h').iloc[0];display(ref.to_frame('resultado'))
    d=pd.read_csv(out/'torres.csv');d=d[d.run==ref.run]
    for slot,g in d.groupby('slot'):
        a=g.iloc[0];print(f"Torre {slot} [Base {a.base_id} | Horno {a.furnace_id} | Enfriador {a.cooler_id}]")
        display(g.groupby('state').agg(horas=('time_h','first'),masa_kg=('mass_kg','sum'),altura_rollos_m=('width_m','sum'),
            rollos=('material','size'),familias=('family','unique'),TX=('tx','unique'),elongacion_min=('pred_q','min'),geometria=('geometry','all')))
        display(g[['state','position','material','tx','diameter_mm','mass_kg','original_q','pred_q','reference','quality_pass']].round(2))
    for f in ('previo_scree.png','modelos.png','optimizacion.png'):display(Image(filename=str(out/f)))
    print('Resultados privados:',out,'· segundos de cálculo:',round(meta['seconds'],1))
