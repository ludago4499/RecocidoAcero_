'''
Calibrate the gas side of the physical model against the plant data with simulated annealing.

Owner: feature/physical-model. See docs/decision_log.md, D11 to D13.

The plant only records the net cycle time t_net (heating, soak and cooling), so the heating time of
the model is compared with a heating target: phi (t_net - t_sat), where phi is the share of the cycle
outside the soak that is heating (ESTIMATE, D11). The objective adds weighted terms (WEIGHTS), each divided by a
scale so they weigh about the same:
    level:  median model heating time minus median heating target, scale 1 h
    per_t:  slope of the model time on load mass minus phi times the plant slope, scale 0.05 h/t
    per_mm: same on mean strip thickness, scale 0.5 h/mm
    per_coil: same on number of coils, scale 0.5 h per coil
The slopes come from one least squares fit time = a + b mass + c thickness + d coils, done on the
model times and on the plant times of the same charges.

Calibrated parameters (D12): psi (Eq. 7), xi (Eq. 8), plates (multiplier of psi on the convector
plate faces) and optionally flow_scale. Each bay is calibrated on its own (D8).
'''

import math
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from bell_furnace.cases import build_case, build_load_case
from bell_furnace.furnace_parameters import COLD_SPOT_MARGIN, FURNACE, FURNACE_TERNIUM, HOUR
from bell_furnace.metrics import CONTROL_POINTS, run_case, soak_check, stack_metrics
from pipeline.data_processing import load_data
from pipeline.simulated_annealing import optimize

# name: (low, high, start). Bounds keep the parameters physical; plates outside 0.5 to 3 means the
# simplified channel fails on the plates (D1).
PARAMETERS = {
    'psi': (0.5, 5.0, 1.5),
    'xi': (1.0, 3.0, 1.2),
    'plates': (0.5, 3.0, 1.0),
    'flow_scale': (0.15, 0.6, 0.33),
}
DEFAULT_FREE = ('psi', 'xi', 'plates')
SCALES = {'level': 1.0, 'per_t': 0.05, 'per_mm': 0.5, 'per_coil': 0.5}
PHI = 0.7            # ESTIMATE: heating share of t_net - t_sat (D11, changed from 0.5 in D18)
# Weight of each objective term (D18): per mm and per coil change sign between subsets of 30 charges
# (D17), so by default only the level and the per tonne slope are fitted.
WEIGHTS = {'level': 1.0, 'per_t': 1.0, 'per_mm': 0.0, 'per_coil': 0.0}
BAY_A_MAX_BASE = 20  # bases 1 to 20 form bay A, 21 to 54 bay B (D8)

# Measured cold spot maxima of Yang et al. (2025): coil: (temperature in K, time in h)
YANG_COLD_SPOT = {1: (667.2 + 273.15, 18.5), 2: (671.2 + 273.15, 18.5)}

_COILS = None
_LOADS = None


def bay_of(*, base_id: float) -> str:
    '''
    Name the bay of an annealing base.

    Args:
        base_id: base number from the RH- Base column

    Returns:
        'A' for bases 1 to 20, 'B' otherwise.
    '''
    return 'A' if base_id <= BAY_A_MAX_BASE else 'B'


def furnace_with(*, x: dict, furnace: dict = FURNACE_TERNIUM) -> dict:
    '''
    Apply calibration parameters to a furnace dict.

    Args:
        x:       parameter dict with any of the keys of PARAMETERS
        furnace: furnace dict to start from

    Returns:
        New furnace dict.

    Raises:
        ValueError if x has a key not in PARAMETERS.
    '''
    unknown = set(x) - set(PARAMETERS)
    if unknown:
        raise ValueError(f'unknown calibration parameters: {sorted(unknown)}')
    out = {**furnace, 'psi_groups': dict(furnace.get('psi_groups', {}))}
    for key in ('psi', 'xi', 'flow_scale'):
        if key in x:
            out[key] = float(x[key])
    if 'plates' in x:
        out['psi_groups']['plates'] = float(x['plates'])
    return out


def slopes(*, table: pd.DataFrame, target: str) -> dict:
    '''
    Fit target = a + b mass + c thickness + d n_coils by least squares.

    Args:
        table:  rows with columns mass_t, thickness_mm, n_coils and target
        target: column to fit

    Returns:
        Dict with per_t (h/t), per_mm (h/mm), per_coil (h per coil) and r2.

    Raises:
        ValueError if fewer than 5 rows have a finite target.
    '''
    t = table[np.isfinite(table[target])]
    if len(t) < 5:
        raise ValueError('need at least 5 charges with a finite time to fit the slopes')
    X = np.column_stack([np.ones(len(t)), t['mass_t'], t['thickness_mm'], t['n_coils']])
    y = t[target].to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    ss = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - np.sum((y - X @ beta) ** 2) / ss if ss > 0 else float('nan')
    return {'per_t': float(beta[1]), 'per_mm': float(beta[2]), 'per_coil': float(beta[3]), 'r2': float(r2)}


def charge_table(*, loads: pd.DataFrame, load_ids: list[int], phi: float = PHI) -> pd.DataFrame:
    '''
    Collect the features and plant times of the charges used in the calibration.

    Args:
        loads:    loads table from data_processing.load_data
        load_ids: charges to keep
        phi:      heating share of t_net - t_sat

    Returns:
        Data frame indexed by load_id with mass_t, thickness_mm, n_coils, bay, t_net_h, t_sat_h and
        target_h = phi (t_net - t_sat) in h.

    Raises:
        ValueError if phi is not in (0, 1].
    '''
    if not 0.0 < phi <= 1.0:
        raise ValueError('phi must be in (0, 1]')
    sel = loads.loc[load_ids]
    table = pd.DataFrame({
        'mass_t': sel['load_mass'] / 1000.0,
        'thickness_mm': sel['thickness_mean'] * 1000.0,
        'n_coils': sel['n_coils'],
        'bay': [bay_of(base_id=b) for b in sel['base_id']],
        't_net_h': sel['t_net'] / HOUR,
        't_sat_h': sel['t_sat'] / HOUR,
    }, index=sel.index)
    table['target_h'] = phi * (table['t_net_h'] - table['t_sat_h'])
    return table


def plant_targets(*, table: pd.DataFrame) -> dict:
    '''
    Compute what the model has to reproduce on a set of charges.

    Args:
        table:  output of charge_table

    Returns:
        Dict with level (median heating target in h) and the slopes of the heating target.
    '''
    return {'level': float(table['target_h'].median()), **slopes(table=table, target='target_h')}


def mismatch(*, model: pd.Series, table: pd.DataFrame, targets: dict, weights: dict | None = None, soak_ok: pd.Series | None = None) -> dict:
    '''
    Compare model heating times with the plant targets.

    Args:
        model:        model heating time in h, indexed by load_id (nan when the point never got there)
        table:        output of charge_table for the same charges
        targets:      output of plant_targets
        weights:      weight of each term (level, per_t, per_mm, per_coil), None for WEIGHTS
        soak_ok:      optional bool per charge, true when the cold spot is within COLD_SPOT_MARGIN of
                      T_sat at the end of the real soak; each failing share of 10 % adds 1 to J (D14)

    Returns:
        Dict with J (objective, dimensionless), the terms, the model level and slopes, the share of
        charges that never reached the target temperature and the share that fail the soak check.
    '''
    t = table.assign(model_h=model.reindex(table.index))
    missing = float(t['model_h'].isna().mean())
    if missing > 0.2:
        return {'J': 1.0e3 * missing, 'missing': missing}
    fit = slopes(table=t, target='model_h')
    level = float(t['model_h'].median())
    terms = {'level': abs(level - targets['level']) / SCALES['level']}
    for key in ('per_t', 'per_mm', 'per_coil'):
        terms[key] = abs(fit[key] - targets[key]) / SCALES[key]
    soak_fail = 0.0 if soak_ok is None else float(1.0 - soak_ok.reindex(table.index).astype(float).mean())
    terms['soak'] = 10.0 * soak_fail
    w = {**WEIGHTS, **(weights or {})}
    J = sum(w[k] * terms[k] for k in ('level', 'per_t', 'per_mm', 'per_coil')) + terms['soak'] + 100.0 * missing
    return {'J': J, **{f'term_{k}': v for k, v in terms.items()}, 'level': level, **fit, 'missing': missing, 'soak_fail': soak_fail}


def score(*, frame: pd.DataFrame, table: pd.DataFrame, targets: dict, control: str, weights: dict | None = None) -> dict:
    '''
    Mismatch of one evaluator output for one control point (see mismatch).

    Args:
        frame:        output of Evaluator
        table:        output of charge_table for the same charges
        targets:      output of plant_targets
        control:      one of CONTROL_POINTS
        weights:      weight of each term, None for WEIGHTS

    Returns:
        Dict from mismatch.

    Raises:
        ValueError if control is unknown.
    '''
    if control not in CONTROL_POINTS:
        raise ValueError(f'control must be one of {CONTROL_POINTS}')
    return mismatch(model=frame[f't_{control}'], table=table, targets=targets, weights=weights, soak_ok=frame[f'ok_{control}'])


def _init_worker(path: str | None) -> None:
    '''
    Read the Excel once in each worker process.

    Args:
        path:   path of the Excel, None for the default of data_processing
    '''
    global _COILS, _LOADS
    _COILS, _LOADS = load_data() if path is None else load_data(path=Path(path))


def _heating_time(task: tuple[int, dict, int, int, float]) -> tuple[int, dict]:
    '''
    Simulate the heating and soak of one charge with one furnace.

    Args:
        task:   tuple (load_id, furnace dict, n_r, n_z, dt_max)

    Returns:
        Tuple (load_id, dict) with, for each control point c in CONTROL_POINTS, t_c (h, nan if not
        reached) and ok_c (cold spot within COLD_SPOT_MARGIN of T_sat at the end of the real soak of
        the charge started at t_c).
    '''
    load_id, furnace, n_r, n_z, dt_max = task
    case = build_load_case(load_id=load_id, coils_table=_COILS, loads_table=_LOADS, n_r=n_r, n_z=n_z)
    case['furnace'] = furnace
    results = run_case(case=case, heating_only=True, dt_max=dt_max)
    metrics = stack_metrics(case=case, results=results, margin=COLD_SPOT_MARGIN)
    t_soak = float(case['load']['t_sat'])
    out = {}
    for c in CONTROL_POINTS:
        t = metrics[f't_{c}']
        out[f't_{c}'] = t / HOUR
        out[f'ok_{c}'] = soak_check(case=case, results=results, t_start=t, t_soak=t_soak)['ok']
    return load_id, out


class Evaluator:
    '''
    Simulate a fixed set of charges for any parameter vector, in parallel, with a cache.
    '''

    def __init__(self, *, load_ids: list[int], excel_path: Path | None = None, n_r: int = 11, n_z: int = 15, dt_max: float = 120.0, workers: int | None = None) -> None:
        '''
        Start the worker processes.

        Args:
            load_ids:   charges to simulate on every call
            excel_path: path of the Excel, None for the default of data_processing
            n_r:        radial nodes per coil
            n_z:        axial nodes per coil
            dt_max:     largest time step in s
            workers:    number of processes, None for every CPU
        '''
        self.load_ids = [int(i) for i in load_ids]
        self.settings = (n_r, n_z, dt_max)
        self.cache: dict[tuple, pd.DataFrame] = {}
        self.pool = ProcessPoolExecutor(max_workers=workers or os.cpu_count(), initializer=_init_worker, initargs=(None if excel_path is None else str(excel_path),))

    def __call__(self, *, x: dict, ids: list[int] | None = None) -> pd.DataFrame:
        '''
        Control times and soak checks of the charges for one parameter vector.

        Only charges not yet simulated with this x are run, so calibration charges can be evaluated
        on every iteration and validation charges only when needed.

        Args:
            x:      calibration parameters
            ids:    charges to return, None for all charges of the evaluator

        Returns:
            Data frame indexed by load_id with t_probe, t_surface, t_cold (h) and ok_probe,
            ok_surface, ok_cold (see _heating_time).
        '''
        ids = self.load_ids if ids is None else [int(i) for i in ids]
        key = tuple(sorted((k, round(float(v), 6)) for k, v in x.items()))
        done = self.cache.get(key)
        todo = [i for i in ids if done is None or i not in done.index]
        if todo:
            furnace = furnace_with(x=x)
            tasks = [(i, furnace, *self.settings) for i in todo]
            new = pd.DataFrame.from_dict(dict(self.pool.map(_heating_time, tasks)), orient='index')
            self.cache[key] = new if done is None else pd.concat([done, new])
        return self.cache[key].loc[ids]

    def close(self) -> None:
        '''
        Stop the worker processes.
        '''
        self.pool.shutdown()


def make_neighbor(*, free: tuple[str, ...], step: float = 0.15) -> Callable[[dict, np.random.Generator], dict]:
    '''
    Build a neighbour that moves one free parameter by a log-normal factor, reflected inside its bounds.

    The move is symmetric in the logarithm of the parameter, as the Metropolis rule assumes.

    Args:
        free:   names of the parameters that may change
        step:   standard deviation of the log factor

    Returns:
        Function (x, rng) -> new x.

    Raises:
        ValueError if free is empty or has a name not in PARAMETERS, or step is not positive.
    '''
    if not free or set(free) - set(PARAMETERS):
        raise ValueError(f'free must be a nonempty subset of {list(PARAMETERS)}')
    if step <= 0.0:
        raise ValueError('step must be positive')

    def neighbor(x: dict, rng: np.random.Generator) -> dict:
        name = free[int(rng.integers(len(free)))]
        low, high, _ = PARAMETERS[name]
        u = math.log(x[name]) + step * float(rng.normal())
        lo, hi = math.log(low), math.log(high)
        while u < lo or u > hi:  # reflect at the bounds
            u = 2.0 * lo - u if u < lo else 2.0 * hi - u
        x[name] = math.exp(u)
        return x

    return neighbor


def calibrate(*, evaluator: Evaluator, table: pd.DataFrame, x0: dict, free: tuple[str, ...] = DEFAULT_FREE, n_iter: int = 150, T0: float | None = None, T_final: float = 0.05, step: float = 0.3, seed: int = 0, weights: dict | None = None, control: str = 'cold', log: Callable[[str], None] | None = print) -> dict:
    '''
    Calibrate the parameters on one set of charges with simulated annealing.

    Args:
        evaluator: Evaluator built on the charges of table
        table:     output of charge_table for the calibration charges
        x0:        starting parameters (all keys of PARAMETERS that are used)
        free:      parameters that may change
        n_iter:    simulated annealing iterations (one evaluation each)
        T0:        initial algorithm temperature in units of J; None estimates it from the size of 8 pilot moves
        T_final:   algorithm temperature at the last iteration
        step:      standard deviation of the log step of the neighbour
        seed:      random seed
        weights:   weight of each term, None for WEIGHTS
        control:   control point that starts the soak, one of CONTROL_POINTS (D14)
        log:       function that receives one progress line per iteration, None for silence

    Returns:
        Dict from simulated_annealing.optimize plus targets, start (mismatch at x0), best
        (mismatch at x_best), T0 and evaluated (every parameter vector tried, with its J).
    '''
    from pipeline.simulated_annealing import cooling_factor, estimate_initial_temperature

    targets = plant_targets(table=table)
    count = {'n': 0}
    evaluated: list[dict] = []

    def objective(x: dict) -> float:
        result = score(frame=evaluator(x=x, ids=list(table.index)), table=table, targets=targets, control=control, weights=weights)
        count['n'] += 1
        evaluated.append({**x, 'J': result['J']})
        if log is not None:
            values = ' '.join(f'{k}={v:.3f}' for k, v in x.items())
            log(f"[{count['n']:4d}] J={result['J']:.3f} {values}")
        return result['J']

    neighbor = make_neighbor(free=free, step=step)
    if T0 is None:
        rng = np.random.default_rng(seed + 1)
        J0 = objective(dict(x0))
        deltas = [objective(neighbor(dict(x0), rng)) - J0 for _ in range(8)]
        T0 = estimate_initial_temperature([abs(d) for d in deltas])  # size of a typical move, up or down
    T_final = min(T_final, 0.5 * T0)
    alpha = cooling_factor(T0, T_final, max(n_iter, 2))
    out = optimize(objective=objective, x0=dict(x0), neighbor=neighbor, T0=T0, alpha=alpha, n_iter=n_iter, seed=seed)
    out['targets'] = targets
    out['start'] = score(frame=evaluator(x=x0, ids=list(table.index)), table=table, targets=targets, control=control, weights=weights)
    out['best'] = score(frame=evaluator(x=out['x_best'], ids=list(table.index)), table=table, targets=targets, control=control, weights=weights)
    out['T0'] = T0
    out['evaluated'] = evaluated
    return out


def yang_check(*, x: dict, dt_max: float = 60.0) -> pd.DataFrame:
    '''
    Run the paper case (Yang et al. 2025, Table 3 coils, MOCK schedule) with calibrated parameters.

    The paper furnace has no convector plate under coil 1, so bottom_mode is 'yang'. Compared with
    the measured cold spot maxima of coils 1 and 2 (667.2 and 671.2 C at 18.5 h).

    Args:
        x:      calibration parameters
        dt_max: largest time step in s

    Returns:
        Data frame with coil, model and measured cold spot maximum (C) and their times (h).
    '''
    case = build_case(case='paper', n_r=11, n_z=15)
    case['furnace'] = furnace_with(x={k: v for k, v in x.items() if k != 'flow_scale'}, furnace={**FURNACE, 'channel_model': 'scaled', 'bottom_mode': 'yang'})
    results = run_case(case=case, dt_max=dt_max)
    rows = []
    for coil, (T_meas, t_meas) in YANG_COLD_SPOT.items():
        r = results[coil - 1]
        k = int(np.argmax(r['T_min']))
        rows.append({'coil': coil, 'model_C': r['T_min'][k] - 273.15, 'model_h': r['time'][k] / HOUR, 'measured_C': T_meas - 273.15, 'measured_h': t_meas})
    return pd.DataFrame(rows)
