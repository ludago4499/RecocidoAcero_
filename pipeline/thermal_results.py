"""Presentation of controlled heating results."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display,Image

def report(out):
    out=Path(out); s=pd.read_csv(out/'comparacion.csv');t=pd.read_csv(out/'torres.csv')
    cols=['run','after_h','saved_pct','calentamiento_h','ahorro_termico_pct','dispersion_final_K','elongacion_media','quality_class','clasificacion']
    main=t[t.nr==11];h=main[(main.inventory==3)&(main.scenario=='A')].set_index('slot')
    p=main[main.scenario=='E'].set_index('slot')
    slot=next((i for i in h.index if h.at[i,'key']!=p.at[i,'key']),h.index[0])
    a,b=[np.load(out/'cache'/(x.at[slot,'key']+'.npz')) for x in (h,p)]
    fig,ax=plt.subplots(2,3,figsize=(14,7),layout='constrained')
    for i,(z,label) in enumerate([(a,'Histórica'),(b,'P25')]):
        time=z['time']/3600
        for k,name in [('lo','mínima'),('mean','media'),('hi','máxima')]:ax[i,0].plot(time,z[k]-273.15,label=name)
        for j,v in enumerate(z['individual']):ax[i,1].plot(time,v-273.15,label=str(j+1))
        for j in [0,1]:
            ax[i,j].set(xlabel='Tiempo (h)',ylabel='Temperatura (°C)',title=label+(' · torre' if j==0 else ' · mínima por rollo'));ax[i,j].legend(fontsize=7)
        f=z['field']-273.15;iz,ir=np.unravel_index(np.argmin(f),f.shape)
        im=ax[i,2].pcolormesh(z['r'],z['z'],f,shading='auto',vmin=min(a['field'].min(),b['field'].min())-273.15,vmax=max(a['field'].max(),b['field'].max())-273.15)
        ax[i,2].plot(z['r'][ir],z['z'][iz],'kx');ax[i,2].set(title=f"{label} · {time[int(z['sample'])]:.2f} h",xlabel='Radio (m)',ylabel='Altura local (m)')
    fig.colorbar(im,ax=ax[:,2],label='°C');fig.suptitle(f'I3 · torre {slot} · campo del rollo más frío al primer registro tras el umbral')
    fig.savefig(out/'temperaturas.png',dpi=130);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    labels=['I'+str(i)+' '+(k if k!='none' else sc) for i,k,sc in zip(s.inventory,s.criterion,s.scenario)]
    for axis,columns,title in zip(ax,[['calentamiento_h'],['dispersion_final_K'],['saved_pct','ahorro_termico_pct']],['Horas-horno de calentamiento','Dispersión media al umbral (K)','Reducción respecto al histórico (%)']):
        s.set_axis(labels)[columns].plot.bar(ax=axis,rot=35);axis.set_title(title,fontsize=10)
    fig.savefig(out/'contraste.png',dpi=130);plt.close(fig)
    fine=t[t.nr==15].merge(main,on=['run','slot'],suffixes=('_fina','_base'))
    fine['diferencia_malla_h']=fine.cold_h_fina-fine.cold_h_base
    fine.to_csv(out/'malla.csv',index=False)
    meta=json.loads((out/'manifest.json').read_text())
    report='\n\n'.join(['# Contraste estadístico y termodinámico',s[cols].round(4).to_string(index=False),
        'La historia común empieza a 303,15 K, sube linealmente durante 8 h hasta 958,15 K y mantiene esa temperatura durante 60 h. Objetivo del acero: 938,15 K. El paso máximo es 300 s, limitado por estabilidad, con registros cada 600 s e interpolación para el cruce.',
        'El modelo de Luis usa canales scaled, convector de base y caudal efectivo 0,33 × 24,54 m³/s. El reparto de flujo, el contacto entre espiras, la rampa y el margen de 20 K son aproximaciones. La familia determina propiedades aproximadas SAE1006, SAE1010 o IF. El código TX conserva su identidad. El diámetro estadístico usa 7850 kg/m³; las masas medidas se conservan y se exporta la densidad de la tabla física.',
        'El bosque predice tiempo neto industrial. El solver suma horas-horno hasta el umbral del punto más frío, con una misma historia del gas. El pico de dispersión es el máximo registrado antes del cruce. energy de Luis (steel_GJ) integra el calor específico hasta la consigna uniforme; expresa calor sensible teórico del acero. Para inferir combustible harían falta pérdidas y eficiencia. Faltan curvas medidas del gas y del acero para validar en planta.',
        'Malla de contraste en el espacio 1 y en la primera torre modificada de cada finalista frente a su histórico. Es una comprobación parcial de discretización.',
        fine[['run','cold_h_base','cold_h_fina','delta_cold_h_base','delta_cold_h_fina','diferencia_malla_h']].round(4).to_string(index=False),
        f"Tiempo de ejecución registrado: {meta['seconds']:.1f} s. Simulaciones únicas: {meta['unique_jobs']}."])
    (out/'RESUMEN.md').write_text(report,encoding='utf8')
    print('RESULTADOS TERMODINÁMICOS');display(s[cols].round(4))
    display(main[['run','slot','rf_h','delta_rf_h','cold_h','delta_cold_h','mean_h','peak_K','end_K','delta_end_K','slow_material','steel_GJ']].round(3))
    for f in ['temperaturas.png','contraste.png']:display(Image(filename=str(out/f)))
