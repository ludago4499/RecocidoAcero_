'''
Figures and checks of the physical model for Section IV of the report, with the calibrated model.

Writes to results/physical_final/ (ignored by git, derived from the confidential Excel):
    historia_carga_tipica.pdf/.png      gas, Ternium probe, coil 1 surface and cold spot of one typical
                                        charge, with the start and end of the soak (cold control, D14)
    campo_rz_inicio_remojo.pdf/.png     r-z temperature field of every coil when the soak starts
    modelo_vs_planta_nave.pdf/.png      model heating time against the heating target phi (t_net - t_sat)
                                        of the plant, by bay (all valid charges)
    malla.csv                           mesh and time step independence of the typical charge
    balance_energia.csv                 heat entering each coil through its surfaces against the change
                                        of stored enthalpy, at the start of the soak

Needs results/comparison_final/physical_loads.csv (scripts/make_comparison_results.py).

Usage, from the project root:
    python scripts/make_physical_figures.py
'''

import sys
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bell_furnace.cases import build_load_case  # noqa: E402
from bell_furnace.furnace_parameters import COLD_SPOT_MARGIN, HOUR, TERNIUM  # noqa: E402
from bell_furnace.metrics import run_case, stack_metrics  # noqa: E402
from bell_furnace.properties import steel_properties  # noqa: E402
from bell_furnace.solver import SURFACES, make_h_function  # noqa: E402
from pipeline.calibration import PHI, bay_of  # noqa: E402
from pipeline.data_processing import load_data  # noqa: E402

OUTPUT = ROOT / 'results' / 'physical_final'
COMPARISON = ROOT / 'results' / 'comparison_final' / 'physical_loads.csv'
BLUE, ORANGE, GREEN, GRAY, INK, GRID = '#2a6fb0', '#d9822b', '#3a8a4f', '#888888', '#222222', '#dddddd'
MESHES = [(7, 9, 240.0), (11, 15, 120.0), (21, 31, 60.0), (41, 61, 30.0)]   # n_r, n_z, dt_max (s)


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


def typical_load(*, loads: pd.DataFrame) -> int:
    '''
    Valid bay A charge of 4 coils whose mass is closest to the median of those charges.

    Args:
        loads:  loads table from data_processing.load_data

    Returns:
        Load id.
    '''
    v = loads[loads['valid'] & (loads['n_coils'] == 4) & (loads['base_id'] <= 20)]
    return int((v['load_mass'] - v['load_mass'].median()).abs().idxmin())


def point(*, mesh: dict, result: dict, r: float) -> np.ndarray:
    '''
    Temperature history at radius r and mid height of one coil.

    Args:
        mesh:   mesh dict of the coil
        result: result dict of the coil
        r:      radius in m, clipped to the coil

    Returns:
        Temperatures in K, one per saved time.
    '''
    r = float(np.clip(r, mesh['r'][0], mesh['r'][-1]))
    T = result['T'][:, result['T'].shape[1] // 2, :]
    return np.array([np.interp(r, mesh['r'], row) for row in T])


def history_figure(*, case: dict, results: list[dict], metrics: dict) -> plt.Figure:
    '''
    Gas, probe, surface and cold spot of the stack against time, with the soak marked.

    Args:
        case:       case dict of the charge
        results:    result dicts of run_case
        metrics:    stack_metrics of the run

    Returns:
        Figure.
    '''
    t = results[0]['time'] / HOUR
    mesh = case['meshes'][0]
    cold = np.min([r['T_min'] for r in results], axis=0)
    start = metrics['t_cold'] / HOUR
    end = start + case['load']['t_sat'] / HOUR
    stop = min(end + 2.0, t[-1])
    keep = t <= stop
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.axvspan(start, end, color='#eeeeee', zorder=0)
    ax.text((start + end) / 2, 300, 'remojo', ha='center', fontsize=7, color=INK)
    probe_r = mesh['r'][0] + TERNIUM['probe_offset']
    probe_label = 'Sonda = superficie (rollo 1)' if probe_r >= mesh['r'][-1] else 'Sonda (rollo 1)'
    series = [(results[0]['T_gas'], GRAY, '--', 'Gas'), (cold, BLUE, '-', 'Punto frío de la pila')]
    if probe_r < mesh['r'][-1]:
        series.insert(1, (point(mesh=mesh, result=results[0], r=probe_r), ORANGE, '-', probe_label))
        series.insert(2, (point(mesh=mesh, result=results[0], r=mesh['r'][-1]), GREEN, '-', 'Superficie (rollo 1)'))
    else:
        series.insert(1, (point(mesh=mesh, result=results[0], r=mesh['r'][-1]), GREEN, '-', probe_label))
    for T, color, ls, name in series:
        ax.plot(t[keep], T[keep] - 273.15, color=color, linestyle=ls, linewidth=1.4, label=name)
    t_probe = metrics['t_probe'] / HOUR
    ax.plot([t_probe], [min(TERNIUM['T_contact'], case['T_hold'] - 5.0) - 273.15], marker='o', color=ORANGE, markersize=4, linestyle='none', label='Sonda llega a 635 °C')
    ax.axhline(case['T_hold'] - 273.15 - COLD_SPOT_MARGIN, color=BLUE, linewidth=0.6, linestyle=':')
    ax.set_xlabel('Tiempo (h)', fontsize=7, color=INK)
    ax.set_ylabel('Temperatura (°C)', fontsize=7, color=INK)
    ax.legend(fontsize=6, frameon=False, loc='lower left', bbox_to_anchor=(0.30, 0.02))
    style(ax)
    fig.tight_layout()
    return fig


def field_figure(*, case: dict, results: list[dict], metrics: dict) -> plt.Figure:
    '''
    r-z temperature field of every coil when the soak starts, bottom coil first, shared color scale.

    Args:
        case:       case dict of the charge
        results:    result dicts of run_case
        metrics:    stack_metrics of the run

    Returns:
        Figure.
    '''
    k = int(np.searchsorted(results[0]['time'], metrics['t_cold']))
    k = min(k, len(results[0]['time']) - 1)
    fields = [r['T'][k] - 273.15 for r in results]
    low, high = min(f.min() for f in fields), max(f.max() for f in fields)
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(7.0, 2.4), sharey=True)
    for i, (ax, mesh, f) in enumerate(zip(np.atleast_1d(axes), case['meshes'], fields)):
        im = ax.pcolormesh(mesh['r'], mesh['z'], f, shading='gouraud', cmap='viridis', vmin=low, vmax=high)
        j, m = np.unravel_index(f.argmin(), f.shape)
        ax.plot(mesh['r'][m], mesh['z'][j], marker='x', color='white', markersize=6)
        ax.set_title(f'Rollo {i + 1}', fontsize=7, color=INK)
        ax.set_xlabel('r (m)', fontsize=7, color=INK)
        ax.tick_params(labelsize=6)
    np.atleast_1d(axes)[0].set_ylabel('z (m)', fontsize=7, color=INK)
    cbar = fig.colorbar(im, ax=axes, shrink=0.9)
    cbar.set_label('Temperatura (°C)', fontsize=7)
    cbar.ax.tick_params(labelsize=6)
    return fig


def model_vs_plant_figure(*, physical: pd.DataFrame, loads: pd.DataFrame, phi: float = PHI) -> plt.Figure:
    '''
    Model heating time against the plant heating target, by bay.

    Args:
        physical:   physical_loads.csv of make_comparison_results
        loads:      loads table from data_processing.load_data
        phi:        heating share of t_net - t_sat (D11, D18)

    Returns:
        Figure.
    '''
    d = physical.set_index('load_id').join(loads[['t_net', 't_sat', 'base_id']])
    d['target_h'] = phi * (d['t_net'] - d['t_sat']) / HOUR
    d['bay'] = [bay_of(base_id=b) for b in d['base_id']]
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    low, high = d[['target_h', 'model_t_heat_cold_h']].min().min() - 1, d[['target_h', 'model_t_heat_cold_h']].max().max() + 1
    ax.plot([low, high], [low, high], color=GRAY, linewidth=1, linestyle='--')
    lines = []
    for bay, color, marker in (('A', BLUE, 'o'), ('B', ORANGE, 's')):
        g = d[d['bay'] == bay]
        ax.scatter(g['target_h'], g['model_t_heat_cold_h'], s=10, color=color, marker=marker, edgecolor='white', linewidth=0.4, label=f'Nave {bay} (n = {len(g)})')
        rho = g['target_h'].corr(g['model_t_heat_cold_h'], method='spearman')
        lines.append(f'Nave {bay}: mediana {g["model_t_heat_cold_h"].median():.1f} h vs {g["target_h"].median():.1f} h, Spearman {rho:.2f}')
    ax.text(0.03, 0.97, '\n'.join(lines), transform=ax.transAxes, va='top', fontsize=6, color=INK)
    ax.set_xlabel(f'Calentamiento de planta, {phi:.1f} (t_neto − t_sat) (h)', fontsize=7, color=INK)
    ax.set_ylabel('Calentamiento del modelo, punto frío (h)', fontsize=7, color=INK)
    ax.legend(fontsize=6, frameon=False, loc='lower right')
    style(ax)
    fig.tight_layout()
    return fig


def mesh_study(*, coils_table: pd.DataFrame, loads_table: pd.DataFrame, load_id: int) -> pd.DataFrame:
    '''
    Heating time of the typical charge for several meshes and time steps.

    Args:
        coils_table:    coils table
        loads_table:    loads table
        load_id:        charge to simulate

    Returns:
        Data frame with n_r, n_z, dt_max (s), t_cold (h), difference to the finest mesh (%) and run time (s).
    '''
    rows = []
    for n_r, n_z, dt in MESHES:
        case = build_load_case(load_id=load_id, coils_table=coils_table, loads_table=loads_table, n_r=n_r, n_z=n_z)
        start = perf_counter()
        m = stack_metrics(case=case, results=run_case(case=case, heating_only=True, dt_max=dt, save_interval=300.0))
        rows.append({'n_r': n_r, 'n_z': n_z, 'dt_max_s': dt, 't_cold_h': m['t_cold'] / HOUR, 'seconds': perf_counter() - start})
    out = pd.DataFrame(rows)
    out['difference_pct'] = 100.0 * (out['t_cold_h'] / out['t_cold_h'].iloc[-1] - 1.0)
    return out


def energy_balance(*, case: dict, results: list[dict], t_end: float) -> pd.DataFrame:
    '''
    Heat entering each coil through its surfaces against its change of stored enthalpy.

    Q = 2 pi integral of h_s(T_g) sum(A_s (T_g - T)) dt over the four surfaces, with the per radian
    areas of the mesh; stored = 2 pi sum(V (H(T_end) - H(T_0))) with H = integral of rho cp dT.

    Args:
        case:       case dict of the charge
        results:    result dicts of run_case
        t_end:      end of the integration in s

    Returns:
        Data frame with coil, heat in through each surface (MJ), total, stored (MJ) and relative error (%).
    '''
    h_function = make_h_function(meshes=case['meshes'], furnace=case['furnace'])
    T_grid = np.linspace(293.15, 1300.0, 3000)
    rows = []
    for i, (mesh, res) in enumerate(zip(case['meshes'], results)):
        rho, cp, _ = steel_properties(T_grid, grade=res['grade'])
        H_grid = np.concatenate([[0.0], np.cumsum(0.5 * (rho[1:] * cp[1:] + rho[:-1] * cp[:-1]) * np.diff(T_grid))])
        t = res['time']
        k_end = int(np.searchsorted(t, t_end))
        rates = np.zeros((k_end + 1, len(SURFACES)))
        for k in range(k_end + 1):
            h = h_function(coil=i, T_g=float(res['T_gas'][k]), time=float(t[k]))
            for j, s in enumerate(SURFACES):
                rates[k, j] = h[s] * np.sum(mesh[f'area_{s}'] * (res['T_gas'][k] - res['T'][k]))
        Q = 2.0 * np.pi * np.trapezoid(rates, t[:k_end + 1], axis=0)
        stored = 2.0 * np.pi * np.sum(mesh['volume'] * (np.interp(res['T'][k_end], T_grid, H_grid) - np.interp(res['T'][0], T_grid, H_grid)))
        row = {'coil': i + 1, **{f'Q_{s}_MJ': q / 1e6 for s, q in zip(SURFACES, Q)}, 'Q_total_MJ': Q.sum() / 1e6, 'stored_MJ': stored / 1e6}
        row['error_pct'] = 100.0 * (Q.sum() / stored - 1.0)
        rows.append(row)
    return pd.DataFrame(rows)


def save(fig: plt.Figure, name: str) -> None:
    '''
    Save a figure as PDF and PNG in OUTPUT and close it.

    Args:
        fig:    figure
        name:   file name without extension
    '''
    for ext in ('pdf', 'png'):
        fig.savefig(OUTPUT / f'{name}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    '''
    Build every figure and table of this module.
    '''
    OUTPUT.mkdir(parents=True, exist_ok=True)
    coils, loads = load_data()
    lid = typical_load(loads=loads)
    case = build_load_case(load_id=lid, coils_table=coils, loads_table=loads, n_r=11, n_z=15)
    results = run_case(case=case, heating_only=True, dt_max=60.0, save_interval=120.0)
    metrics = stack_metrics(case=case, results=results)
    print(f"typical charge {lid}: {case['load']['load_mass'] / 1000:.1f} t, heating {metrics['t_cold'] / HOUR:.1f} h, soak {case['load']['t_sat'] / HOUR:.1f} h, plant {case['load']['t_net'] / HOUR:.1f} h")
    save(history_figure(case=case, results=results, metrics=metrics), 'historia_carga_tipica')
    save(field_figure(case=case, results=results, metrics=metrics), 'campo_rz_inicio_remojo')

    balance = energy_balance(case=case, results=results, t_end=metrics['t_cold'])
    balance.to_csv(OUTPUT / 'balance_energia.csv', index=False)
    print(balance.round(2).to_string(index=False))

    if COMPARISON.exists():
        save(model_vs_plant_figure(physical=pd.read_csv(COMPARISON), loads=loads), 'modelo_vs_planta_nave')

    study = mesh_study(coils_table=coils, loads_table=loads, load_id=lid)
    study.to_csv(OUTPUT / 'malla.csv', index=False)
    print(study.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
