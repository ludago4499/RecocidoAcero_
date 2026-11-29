'''
Numbers and LaTeX for Section VIII (impact) and Appendices B (simulated annealing verification) and C
(physical model parameters) of the report.

Inputs: the Excel (plant rate), results/comparison_final/tabla_V.csv (scripts/make_comparison_results.py)
and results/sa_verification/runs.csv (feature/simulated-annealing). Writes results/report_final/
impacto.csv and the LaTeX pieces impacto.tex, apendice_B.tex and apendice_C.tex.

Assumptions of the impact estimate (all ESTIMATE, stated in the output):
    - the plant rate of the data period (825 charges in 121 days) holds over a year
    - steel sensible heat from 30 C to the median T_sat, fuel = heat / ETA (furnace efficiency)
    - only the physical heating saving reduces fuel; the Random Forest saving frees furnace hours
    - CO2 of natural gas: 56.1 kg per GJ (IPCC 2006 default for stationary combustion)

Usage, from the project root:
    python scripts/make_impact_and_appendices.py
'''

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bell_furnace.furnace_parameters import FURNACE_TERNIUM, HOUR  # noqa: E402
from bell_furnace.properties import steel_properties  # noqa: E402
from pipeline.data_processing import load_data  # noqa: E402

OUTPUT = ROOT / 'results' / 'report_final'
TABLE_V = ROOT / 'results' / 'comparison_final' / 'tabla_V.csv'
SA_RUNS = ROOT / 'results' / 'sa_verification' / 'runs.csv'
ETA = 0.5            # ESTIMATE: share of the burner heat that ends in the steel
CO2_PER_GJ = 56.1    # kg CO2 per GJ of natural gas, IPCC 2006 default
T_START = 303.15     # K, charge at 30 C


def plant_rate(*, loads: pd.DataFrame) -> dict:
    '''
    Charges per year, mean net time and mean mass of the data period.

    Args:
        loads:  loads table from data_processing.load_data

    Returns:
        Dict with days, charges, charges_per_year, bases, mean_t_net_h, mean_mass_t and median T_sat (K)
        of the valid charges.
    '''
    dates = pd.to_datetime(loads['date'])
    days = (dates.max() - dates.min()).days + 1
    valid = loads[loads['valid']]
    return {'days': days, 'charges': len(loads), 'charges_per_year': len(loads) / days * 365.0, 'bases': loads['base_id'].nunique(),
            'mean_t_net_h': valid['t_net'].mean() / HOUR, 'mean_mass_t': valid['load_mass'].mean() / 1000.0, 'T_sat_K': valid['T_sat'].median()}


def steel_heat_per_tonne(*, T_end: float, grade: str = 'SAE1006') -> float:
    '''
    Sensible heat of one tonne of steel from T_START to T_end.

    Args:
        T_end:  final temperature in K
        grade:  steel grade of properties.steel_properties

    Returns:
        Heat in GJ per tonne.
    '''
    T = np.linspace(T_START, T_end, 2000)
    rho, cp, _ = steel_properties(T, grade=grade)
    return float(np.trapezoid(cp, T)) * 1000.0 / 1e9


def impact(*, rate: dict, table_v: pd.DataFrame) -> pd.DataFrame:
    '''
    Annual impact of the confirmed regrouping and, as a ceiling, of the largest statistical saving.

    Args:
        rate:       output of plant_rate
        table_v:    tabla_V.csv

    Returns:
        Data frame with one row per scenario and the hours, charges, fuel and CO2 per year.
    '''
    q = steel_heat_per_tonne(T_end=rate['T_sat_K'])
    fuel_per_charge = q * rate['mean_mass_t'] / ETA
    rows = []
    cases = {'Confirmado (I2, D conserva calidad)': table_v[(table_v['inventory'] == 'I2') & (table_v['criterion'] == 'preserve')].iloc[0],
             'Techo estadístico (I2, C sin regla de calidad)': table_v[(table_v['inventory'] == 'I2') & (table_v['scenario'] == 'C')].iloc[0]}
    for name, r in cases.items():
        saved_h = r['rf_saved_h'] / r['loads']
        hours = saved_h * rate['charges_per_year']
        fuel = max(r['physical_saved_pct'], 0.0) / 100.0 * fuel_per_charge * rate['charges_per_year']
        rows.append({'scenario': name, 'saved_h_per_charge': saved_h, 'saved_pct': r['rf_saved_pct'], 'furnace_hours_per_year': hours,
                     'extra_charges_per_year': hours / rate['mean_t_net_h'], 'physical_saved_pct': r['physical_saved_pct'],
                     'fuel_GJ_per_year': fuel, 'co2_t_per_year': fuel * CO2_PER_GJ / 1000.0})
    out = pd.DataFrame(rows)
    out.attrs.update({'steel_GJ_per_t': q, 'fuel_GJ_per_charge': fuel_per_charge})
    return out


def latex_impact(*, table: pd.DataFrame, rate: dict) -> str:
    '''
    LaTeX table of the impact.

    Args:
        table:  output of impact
        rate:   output of plant_rate

    Returns:
        LaTeX source.
    '''
    rows = '\n'.join(f"{r['scenario']} & {r['saved_h_per_charge']:.2f} & {r['furnace_hours_per_year']:.0f} & {r['extra_charges_per_year']:.0f} & {r['fuel_GJ_per_year']:.0f} & {r['co2_t_per_year']:.1f} \\\\" for _, r in table.iterrows())
    return ('\\begin{table}[t]\n\\centering\n\\caption{Impacto anual estimado. Ritmo de planta del periodo de datos: '
            f"{rate['charges']} cargas en {rate['days']} días, {rate['charges_per_year']:.0f} cargas al año en {rate['bases']} bases; "
            f"ciclo medio {rate['mean_t_net_h']:.1f} h. Combustible: calor sensible del acero ({table.attrs['steel_GJ_per_t']:.2f} GJ/t) entre una eficiencia de {ETA:.1f} (ESTIMACIÓN), "
            f"solo sobre el ahorro de calentamiento confirmado por el modelo físico; CO$_2$ con {CO2_PER_GJ} kg/GJ de gas natural (IPCC 2006).}}\n"
            '\\label{tab:impacto}\n\\begin{tabular}{p{2.6cm}ccccc}\n\\toprule\n'
            'Escenario & h/carga & h-horno/año & Cargas extra/año & GJ/año & t CO$_2$/año \\\\\n\\midrule\n'
            f'{rows}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n')


def latex_appendix_b(*, runs: pd.DataFrame) -> str:
    '''
    LaTeX table of the simulated annealing verification: median best cost and range over seeds.

    Args:
        runs:   results/sa_verification/runs.csv

    Returns:
        LaTeX source.
    '''
    lines = []
    for problem, g in runs.groupby('problem', sort=False):
        cells = []
        for method in ('Convencional', 'Calibrado', 'Aleatorio'):
            b = g[g['method'] == method]['best']
            fmt = (lambda v: f'{v:.0f}') if problem == 'Ruta' else (lambda v: f'{v:.2g}')
            cells.append(f'{fmt(b.median())} [{fmt(b.min())}, {fmt(b.max())}]')
        lines.append(f"{problem} & {g['optimum'].iloc[0]:g} & " + ' & '.join(cells) + ' \\\\')
    route = runs[runs['problem'] == 'Ruta']
    hits = {m: int((route[route['method'] == m]['gap'] == 0).sum()) for m in ('Convencional', 'Calibrado', 'Aleatorio')}
    n = runs.groupby(['problem', 'method']).size().max()
    return ('\\begin{table}[t]\n\\centering\n\\caption{Verificación del recocido simulado: mediana del mejor costo y [mínimo, máximo] en '
            f'{n} semillas, {int(runs["evaluations"].iloc[0])} evaluaciones por corrida. En la ruta el óptimo exacto apareció en {hits["Convencional"]}/{n} corridas convencionales, '
            f'{hits["Calibrado"]}/{n} calibradas y {hits["Aleatorio"]}/{n} aleatorias.}}\n\\label{{tab:sa_verificacion}}\n'
            '\\begin{tabular}{lcccc}\n\\toprule\nProblema & Óptimo & Convencional & Calibrado & Aleatorio \\\\\n\\midrule\n'
            + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')


def latex_appendix_c() -> str:
    '''
    LaTeX table of the physical model parameters with their source.

    Returns:
        LaTeX source.
    '''
    f = FURNACE_TERNIUM
    rows = [
        ('Diámetro de campana', f"{f['cover_diameter']:.3f} m", 'Ternium'),
        ('Diámetro interior de rollo', '0.508 m', 'Ternium'),
        ('Caudal nominal del ventilador', '24.54 m$^3$/s', 'Ternium'),
        ('Altura útil de pila', '5.25 m', 'Ternium'),
        ('Reparto entre placas, $1/\\zeta$', '0.909', 'Yang et al. \\cite{yang2025}'),
        ('Correlación de $h$ (Ec.~7) y corrección radiativa (Ec.~8)', '', 'Yang et al. \\cite{yang2025}'),
        ('Conductividad radial (Ecs.~9 a 17) y contacto', '', 'Yang et al. \\cite{yang2025}'),
        ('Propiedades del acero', 'SAE 1006/1010, IF', 'EN 1993-1-2, MatWeb'),
        ('Propiedades del H$_2$', '', 'CoolProp'),
        ('$\\psi$', f"{f['psi']:.2f}", 'Calibrado (nave A)'),
        ('$\\xi$', f"{f['xi']:.2f}", 'Calibrado (nave A)'),
        ('Multiplicador de placas', f"{f['psi_groups'].get('plates', 1.0):.2f}", 'Calibrado (nave A)'),
        ('Caudal efectivo', f"{100 * f['flow_scale']:.0f}\\% del nominal", 'ESTIMACIÓN'),
        ('Convector en la base', 'sí', 'ESTIMACIÓN'),
        ('Altura de placa convectora', f"{f['plate_gap']:.2f} m", 'ESTIMACIÓN'),
        ('Holgura superior', f"{f['top_gap']:.2f} m", 'ESTIMACIÓN'),
        ('Paso del convector de base', f"{f['base_gap']:.2f} m", 'ESTIMACIÓN'),
        ('Fracción de calentamiento $\\phi$', '0.7', 'ESTIMACIÓN'),
        ('Margen del punto frío', '20 K', 'ESTIMACIÓN'),
        ('Rampa del gas', '8 h', 'ESTIMACIÓN'),
    ]
    body = '\n'.join(f'{a} & {b} & {c} \\\\' for a, b, c in rows)
    return ('\\begin{table}[t]\n\\centering\n\\caption{Parámetros del modelo físico y su origen.}\n\\label{tab:parametros}\n'
            '\\begin{tabular}{p{3.6cm}p{1.8cm}p{2.2cm}}\n\\toprule\nParámetro & Valor & Origen \\\\\n\\midrule\n' + body + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')


def main() -> None:
    '''
    Write the impact numbers and the three LaTeX pieces.
    '''
    OUTPUT.mkdir(parents=True, exist_ok=True)
    _, loads = load_data()
    rate = plant_rate(loads=loads)
    table = impact(rate=rate, table_v=pd.read_csv(TABLE_V))
    table.to_csv(OUTPUT / 'impacto.csv', index=False)
    print(rate)
    print(f"steel heat {table.attrs['steel_GJ_per_t']:.3f} GJ/t, fuel {table.attrs['fuel_GJ_per_charge']:.1f} GJ per charge")
    print(table.round(2).to_string(index=False))
    (OUTPUT / 'impacto.tex').write_text(latex_impact(table=table, rate=rate), encoding='utf-8')
    if SA_RUNS.exists():
        (OUTPUT / 'apendice_B.tex').write_text(latex_appendix_b(runs=pd.read_csv(SA_RUNS)), encoding='utf-8')
    (OUTPUT / 'apendice_C.tex').write_text(latex_appendix_c(), encoding='utf-8')
    print('written to', OUTPUT)


if __name__ == '__main__':
    main()
