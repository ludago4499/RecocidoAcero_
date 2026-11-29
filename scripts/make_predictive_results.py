'''
Predictive results of the report: Table I, variable importance (Section V-D) and predicted vs real time.

Trains every model of pipeline.integral_models through pipeline.random_forest (same charges and
seed as Recocido_Ternium_Integral.ipynb, standard profile) and writes, in results/predictive/
(ignored by git, derived from the confidential Excel):
    metricas.csv, residuos.csv, importancia.csv ...   tables of integral_models.fit_all
    tabla_I.csv, tabla_I.tex                          Table I (R2, RMSE, MAE, train and test)
    importancia_variables.pdf/.png                    permutation importance, time and elongation
    tiempo_predicho_vs_real.pdf/.png                  linear regression and Random Forest, test charges

Usage, from the project root:
    python scripts/make_predictive_results.py
'''

import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.data_processing import EXCEL_PATH  # noqa: E402
from pipeline.random_forest import TABLE_MODELS, fit, train_test_table  # noqa: E402

OUTPUT = ROOT / 'results' / 'predictive'
BLUE, ORANGE, INK, GRID = '#2a6fb0', '#d9822b', '#222222', '#dddddd'

LABELS = {
    'mass_t': 'Masa de la carga', 'n': 'Número de rollos', 'height': 'Altura de la pila', 'diam_max': 'Diámetro máximo',
    'thick_mean': 'Espesor medio', 'thick_max': 'Espesor máximo', 'width_max': 'Ancho máximo', 'width_sd': 'Dispersión de ancho',
    'base_id': 'Base', 'furnace_id': 'Campana calefactora', 'cooler_id': 'Enfriador', 'tx': 'Grado TX', 'family': 'Familia de acero',
    'thickness': 'Espesor del rollo', 'width': 'Ancho del rollo', 'mass': 'Masa del rollo', 'diameter': 'Diámetro del rollo',
    'position': 'Posición en la pila',
}


def label(name: str) -> str:
    '''
    Spanish label of a feature, with the coil position for per position features.

    Args:
        name:   feature name of integral_models

    Returns:
        Label for the figure.
    '''
    if name in LABELS:
        return LABELS[name]
    base, _, pos = name.rpartition('_')
    names = {'mass': 'Masa', 'thick': 'Espesor', 'diam': 'Diámetro', 'width': 'Ancho', 'family': 'Familia', 'steel_code': 'Grado TX'}
    if pos.isdigit() and base in names:
        return f'{names[base]}, rollo {pos}'
    return name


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


def importance_figure(*, importances: pd.DataFrame, time_model: str, quality_model: str) -> plt.Figure:
    '''
    Horizontal bars of the permutation importance of the selected time and elongation models.

    Args:
        importances:    importancia.csv of fit_all
        time_model:     tag of the selected time model
        quality_model:  tag of the selected elongation model

    Returns:
        Figure with two panels.
    '''
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    panels = [(time_model, 10, 'Tiempo neto por carga', 'Aumento del MAE (h)'), (quality_model, 8, 'Elongación por rollo', 'Aumento del MAE (pp)')]
    for ax, (tag, top, title, xlabel) in zip(axes, panels):
        d = importances[importances['model'] == tag].sort_values('increase_MAE', ascending=False).head(top).iloc[::-1]
        ax.barh([label(v) for v in d['variable']], d['increase_MAE'], color=BLUE, height=0.6)
        for y, v in enumerate(d['increase_MAE']):
            ax.text(v, y, f' {v:.2f}', va='center', fontsize=6.5, color=INK)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel(xlabel, fontsize=7, color=INK)
        style(ax)
        ax.grid(axis='y', visible=False)
    fig.tight_layout()
    return fig


def scatter_figure(*, residuals: pd.DataFrame, table: pd.DataFrame) -> plt.Figure:
    '''
    Predicted against real net time on the test charges, one panel per model of TABLE_MODELS.

    Args:
        residuals:  residuos.csv of fit_all
        table:      output of train_test_table, for the panel annotations

    Returns:
        Figure with two panels.
    '''
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharex=True, sharey=True)
    for ax, ((tag, name), color) in zip(axes, zip(TABLE_MODELS.items(), (BLUE, ORANGE))):
        d = residuals[residuals['model'] == tag]
        low, high = min(d['y'].min(), d['pred'].min()) - 1, max(d['y'].max(), d['pred'].max()) + 1
        ax.plot([low, high], [low, high], color='#888888', linewidth=1, linestyle='--', label='Ideal')
        ax.scatter(d['y'], d['pred'], s=14, color=color, edgecolor='white', linewidth=0.5, label=name)
        row = table[(table['model'] == name) & (table['set'] == 'Prueba')].iloc[0]
        ax.text(0.04, 0.96, f"{name}\n$R^2$ = {row['R2']:.3f}\nMAE = {row['MAE']:.2f} h\nRMSE = {row['RMSE']:.2f} h", transform=ax.transAxes, va='top', fontsize=7, color=INK)
        ax.set_xlabel('Tiempo neto real (h)', fontsize=7, color=INK)
        style(ax)
    axes[0].set_ylabel('Tiempo neto predicho (h)', fontsize=7, color=INK)
    fig.tight_layout()
    return fig


def latex_table(*, table: pd.DataFrame) -> str:
    '''
    Rows of Table I in LaTeX, to paste between the toprule and bottomrule of the report.

    Args:
        table:  output of train_test_table

    Returns:
        LaTeX rows, one per model and set.
    '''
    lines = [f"{r['model']} & {r['set']} & {r['R2']:.3f} & {r['RMSE']:.2f} & {r['MAE']:.2f} \\\\" for _, r in table.iterrows()]
    return '\n'.join(lines) + '\n'


def main() -> None:
    '''
    Train the models, write Table I and the two figures.
    '''
    out = fit(out_dir=OUTPUT, excel_path=EXCEL_PATH)
    table = train_test_table(out_dir=OUTPUT, excel_path=EXCEL_PATH)
    table.to_csv(OUTPUT / 'tabla_I.csv', index=False)
    (OUTPUT / 'tabla_I.tex').write_text(latex_table(table=table), encoding='utf-8')
    print(table.round(3).to_string(index=False))

    importances = pd.read_csv(OUTPUT / 'importancia.csv')
    residuals = pd.read_csv(OUTPUT / 'residuos.csv')
    figures = {
        'importancia_variables': importance_figure(importances=importances, time_model=out['audit']['time_model'], quality_model=out['audit']['quality_model']),
        'tiempo_predicho_vs_real': scatter_figure(residuals=residuals, table=table),
    }
    for name, fig in figures.items():
        for ext in ('pdf', 'png'):
            fig.savefig(OUTPUT / f'{name}.{ext}', dpi=300, bbox_inches='tight')
        plt.close(fig)
    print('selected models:', out['audit']['time_model'], out['audit']['quality_model'])
    print('written to', OUTPUT)


if __name__ == '__main__':
    main()
