'''
Comparison and optimization results of the report (Sections VI and VII), with the calibrated model.

Steps:
    1. every valid charge with the calibrated physical model (FURNACE_TERNIUM, D18): heating time of
       the cold spot (cold control, D14), cycle estimate (heating plus the real soak) and soak check
    2. physical vs Random Forest vs plant per charge (comparison.compare_predictions), on the test
       charges of the predictive models, summarized by bay and mass range
    3. the inventory finalists of the notebook rerun with the calibrated model (thermal_final) and
       Table V, current against optimized configuration

Needs results/predictive/residuos.csv (scripts/make_predictive_results.py) and the standard-profile
output folder of Recocido_Ternium_Integral.ipynb (--stats, it has mejores.csv and
torres_optimizadas.csv.gz). Writes to results/comparison_final/ (ignored by git, derived from the
confidential Excel).

Usage, from the project root:
    python scripts/make_comparison_results.py --stats path/to/estandar-f823030ce4fd
'''

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bell_furnace.cases import build_load_case  # noqa: E402
from bell_furnace.furnace_parameters import HOUR  # noqa: E402
from bell_furnace.metrics import run_case, soak_check, stack_metrics  # noqa: E402
from pipeline.comparison import compare_predictions, summarize  # noqa: E402
from pipeline.data_processing import EXCEL_PATH, load_data  # noqa: E402

OUTPUT = ROOT / 'results' / 'comparison_final'
PREDICTIVE = ROOT / 'results' / 'predictive'
BLUE, ORANGE, INK, GRID = '#2a6fb0', '#d9822b', '#222222', '#dddddd'
LOADS_PER_INVENTORY = {2: 8, 3: 10}

_COILS = None
_LOADS = None


def _init() -> None:
    '''
    Read the Excel once per worker process.
    '''
    global _COILS, _LOADS
    _COILS, _LOADS = load_data()


def _simulate(load_id: int) -> dict:
    '''
    Heating, cycle estimate and soak check of one real charge with the calibrated model.

    Args:
        load_id:    charge id

    Returns:
        Dict with load_id, model_t_heat_cold_h, t_sat_h, soak_ok and error (empty if it ran).
    '''
    row = {'load_id': load_id, 't_sat_h': float(_LOADS.loc[load_id, 't_sat']) / HOUR}
    try:
        case = build_load_case(load_id=load_id, coils_table=_COILS, loads_table=_LOADS, n_r=11, n_z=15)
        results = run_case(case=case, heating_only=True, dt_max=120.0)
        m = stack_metrics(case=case, results=results)
        check = soak_check(case=case, results=results, t_start=m['t_cold'], t_soak=float(case['load']['t_sat']))
        row.update({'model_t_heat_cold_h': m['t_cold'] / HOUR, 'soak_ok': check['ok'], 'gap_K': check['gap'], 'error': ''})
    except Exception as error:
        row.update({'model_t_heat_cold_h': np.nan, 'soak_ok': False, 'gap_K': np.nan, 'error': f'{type(error).__name__}: {error}'})
    return row


def style(ax: plt.Axes) -> None:
    '''
    Recessive axes: no top or right spines, light grid.

    Args:
        ax:     axes to style
    '''
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=7, colors=INK)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def comparison_figure(*, everything: pd.DataFrame, test: pd.DataFrame) -> plt.Figure:
    '''
    Plant net time against the physical cycle (all charges, by bay) and the Random Forest (test).

    Args:
        everything: compare_predictions on all simulated charges (rf_h may be nan)
        test:       compare_predictions on the test charges

    Returns:
        Figure with two panels.
    '''
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    ax = axes[0]
    for bay, color, marker in (('A', BLUE, 'o'), ('B', ORANGE, 's')):
        d = everything[everything['bay'] == bay]
        ax.scatter(d['physical_cycle_h'], d['plant_h'], s=10, color=color, marker=marker, edgecolor='white', linewidth=0.4, label=f'Nave {bay} (n = {len(d)})')
    ax.set_xlabel('Ciclo del modelo físico: calentamiento + remojo (h)', fontsize=7, color=INK)
    ax.set_ylabel('Tiempo neto de planta (h)', fontsize=7, color=INK)
    ax.legend(fontsize=6.5, frameon=False, loc='lower right')
    rho = everything['physical_cycle_h'].corr(everything['plant_h'], method='spearman')
    ax.text(0.04, 0.96, f'Spearman = {rho:.2f}\nbrecha mediana = {everything["physical_gap_h"].median():.1f} h', transform=ax.transAxes, va='top', fontsize=7, color=INK)
    style(ax)
    ax = axes[1]
    low, high = test[['rf_h', 'plant_h']].min().min() - 1, test[['rf_h', 'plant_h']].max().max() + 1
    ax.plot([low, high], [low, high], color='#888888', linewidth=1, linestyle='--')
    ax.scatter(test['rf_h'], test['plant_h'], s=12, color=BLUE, edgecolor='white', linewidth=0.4)
    rho = test['rf_h'].corr(test['plant_h'], method='spearman')
    ax.text(0.04, 0.96, f'Random Forest, prueba (n = {len(test)})\nSpearman = {rho:.2f}\nMAE = {test["rf_error_h"].abs().mean():.2f} h', transform=ax.transAxes, va='top', fontsize=7, color=INK)
    ax.set_xlabel('Tiempo neto predicho (h)', fontsize=7, color=INK)
    style(ax)
    fig.tight_layout()
    return fig


def table_v(*, comparison: pd.DataFrame) -> pd.DataFrame:
    '''
    Current against optimized configuration for each inventory finalist (Table V).

    Args:
        comparison: comparacion.csv of thermal_final

    Returns:
        Data frame with one row per finalist: inventory, scenario, loads, Random Forest total and per
        charge (h), saving (h and %), physical heating total and per charge (h), physical saving (%),
        mean predicted elongation (%) and the classification of thermal_final.
    '''
    rows = []
    for _, r in comparison.iterrows():
        n = LOADS_PER_INVENTORY.get(int(r['inventory']), np.nan)
        rows.append({'inventory': f"I{int(r['inventory'])}", 'scenario': r['scenario'], 'criterion': r['criterion'], 'loads': n,
                     'rf_total_h': r['after_h'], 'rf_per_load_h': r['after_h'] / n, 'rf_saved_h': r['saved_h'], 'rf_saved_pct': r['saved_pct'],
                     'physical_total_h': r['calentamiento_h'], 'physical_per_load_h': r['calentamiento_h'] / n, 'physical_saved_pct': r['ahorro_termico_pct'],
                     'elongation_pct': r['elongacion_media'], 'classification': r['clasificacion']})
    return pd.DataFrame(rows)


def main() -> None:
    '''
    Simulate the charges, compare the three sources and rerun the finalists.
    '''
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stats', required=True, help='standard-profile output folder of the notebook')
    parser.add_argument('--skip-loads', action='store_true', help='reuse physical_loads.csv')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    _, loads = load_data()
    if args.skip_loads and (OUTPUT / 'physical_loads.csv').exists():
        physical = pd.read_csv(OUTPUT / 'physical_loads.csv')
    else:
        ids = [int(i) for i in loads.index[loads['valid']]]
        with ProcessPoolExecutor(max_workers=os.cpu_count(), initializer=_init) as pool:
            physical = pd.DataFrame(list(pool.map(_simulate, ids, chunksize=4)))
        physical.to_csv(OUTPUT / 'physical_loads.csv', index=False)
    ok = physical[physical['error'].fillna('') == '']
    print(f"physical model: {len(ok)} of {len(physical)} charges, soak check passed in {ok['soak_ok'].mean():.1%}")

    residuals = pd.read_csv(PREDICTIVE / 'residuos.csv')
    rf = residuals[residuals['model'] == 'expanded_extra'].set_index('lid')['pred']
    everything = compare_predictions(physical=ok, predicted=pd.Series(np.nan, index=ok['load_id']).combine_first(rf), loads=loads)
    test = everything.dropna(subset=['rf_h'])
    everything.to_csv(OUTPUT / 'por_carga.csv')
    summary = summarize(table=test)
    summary.to_csv(OUTPUT / 'resumen_nave_masa.csv', index=False)
    print(summary.round(2).to_string(index=False))
    fig = comparison_figure(everything=everything, test=test)
    for ext in ('pdf', 'png'):
        fig.savefig(OUTPUT / f'comparacion_fisico_rf_planta.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)

    from pipeline.thermal_final import run as thermal  # noqa: E402
    out = thermal(EXCEL_PATH, Path(args.stats), OUTPUT / 'termica')
    table = table_v(comparison=pd.read_csv(out / 'comparacion.csv'))
    table.to_csv(OUTPUT / 'tabla_V.csv', index=False)
    print(table.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
