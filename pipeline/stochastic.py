'''
Stochastic version of the physical model: soak timer noise and parameter uncertainty by Monte Carlo.

Owner: feature/physical-model. See docs/decision_log.md, D15.

Two sources of randomness, both drawn from one numpy generator with a fixed seed (SEED), so every
run is reproducible:
    soak:       the plant soak is a timer of about 8 h (479 to 480 min in 366 of 520 valid charges,
                longer by whole hours in the rest). Each sample draws one soak from the empirical
                distribution of the valid charges, plus a uniform jitter of +-JITTER_MIN minutes.
    parameters: psi, xi and the plate multiplier are drawn log-normally around the calibrated values,
                with the spread of an ensemble of calibrations (different seeds or charge subsets)
                when there is one, or a relative spread of REL_SD otherwise (ESTIMATE).

predict_cycle runs the stack once per sample and returns the distribution of the control time, the
cycle time (control time plus soak) and the share of samples where the cold spot finishes the soak
within COLD_SPOT_MARGIN of T_sat.
'''

import numpy as np
import pandas as pd

from bell_furnace.furnace_parameters import HOUR
from bell_furnace.metrics import CONTROL_POINTS, run_case, soak_check, stack_metrics
from pipeline.calibration import PARAMETERS, furnace_with

MINUTE = 60.0
SEED = 42
JITTER_MIN = 2.0   # ESTIMATE: +- minutes of noise around each sampled soak
REL_SD = 0.10      # ESTIMATE: relative spread of the parameters without an ensemble


def soak_distribution(*, loads: pd.DataFrame) -> np.ndarray:
    '''
    Soak durations of the valid charges.

    Args:
        loads:  loads table from data_processing.load_data

    Returns:
        Array of soak durations in s.

    Raises:
        ValueError if no valid charge has a positive soak.
    '''
    t = loads.loc[loads['valid'], 't_sat'].to_numpy(dtype=float)
    t = t[t > 0.0]
    if t.size == 0:
        raise ValueError('no valid charge with a positive soak')
    return t


def sample_soak(*, n: int, distribution: np.ndarray, rng: np.random.Generator, jitter_min: float = JITTER_MIN) -> np.ndarray:
    '''
    Draw soak durations from the empirical distribution with a small uniform jitter.

    Args:
        n:            number of samples
        distribution: soak durations in s (soak_distribution)
        rng:          numpy generator
        jitter_min:   half width of the uniform jitter in minutes

    Returns:
        Array of n soak durations in s, never below 1 minute.

    Raises:
        ValueError if n is not positive or jitter_min is negative.
    '''
    if n <= 0:
        raise ValueError('n must be positive')
    if jitter_min < 0.0:
        raise ValueError('jitter_min cannot be negative')
    base = rng.choice(distribution, size=n, replace=True)
    return np.maximum(base + rng.uniform(-jitter_min, jitter_min, size=n) * MINUTE, MINUTE)


def parameter_spread(*, ensemble: list[dict]) -> tuple[dict, dict]:
    '''
    Centre and log standard deviation of an ensemble of calibrated parameter vectors.

    Args:
        ensemble:   list of x_best dicts from several calibrations

    Returns:
        Tuple (centre, log_sd): geometric mean and standard deviation of the log of each parameter.
        With a single member the log_sd is log(1 + REL_SD).

    Raises:
        ValueError if the ensemble is empty.
    '''
    if not ensemble:
        raise ValueError('ensemble is empty')
    keys = sorted(set().union(*ensemble))
    centre, log_sd = {}, {}
    for k in keys:
        logs = np.log([x[k] for x in ensemble if k in x])
        centre[k] = float(np.exp(logs.mean()))
        log_sd[k] = float(logs.std(ddof=1)) if logs.size > 1 else float(np.log1p(REL_SD))
    return centre, log_sd


def sample_parameters(*, n: int, centre: dict, log_sd: dict, rng: np.random.Generator) -> list[dict]:
    '''
    Draw parameter vectors log-normally around a centre, clipped to the bounds of PARAMETERS.

    Args:
        n:      number of samples
        centre: parameter dict (geometric mean)
        log_sd: standard deviation of the log of each parameter (0 keeps it fixed)
        rng:    numpy generator

    Returns:
        List of n parameter dicts.
    '''
    out = []
    for _ in range(n):
        x = {}
        for k, c in centre.items():
            low, high, _ = PARAMETERS[k]
            x[k] = float(np.clip(c * np.exp(log_sd.get(k, 0.0) * rng.normal()), low, high))
        out.append(x)
    return out


def predict_cycle(*, case: dict, centre: dict, log_sd: dict, soaks: np.ndarray, n: int = 20, control: str = 'probe', seed: int = SEED, dt_max: float = 120.0) -> pd.DataFrame:
    '''
    Monte Carlo of one stack: one simulation per sample of parameters and soak.

    Args:
        case:    case dict from bell_furnace.cases (build_stack_case or build_load_case)
        centre:  calibrated parameters
        log_sd:  log spread of each parameter (parameter_spread)
        soaks:   soak durations in s to sample from (soak_distribution)
        n:       number of samples
        control: control point that starts the soak, one of CONTROL_POINTS
        seed:    random seed
        dt_max:  largest time step in s

    Returns:
        Data frame with one row per sample: the parameters, soak_h, control_h, cycle_h (control
        plus soak), gap_K (T_sat minus cold spot at the end of the soak) and ok.

    Raises:
        ValueError if control is unknown or n is not positive.
    '''
    if control not in CONTROL_POINTS:
        raise ValueError(f'control must be one of {CONTROL_POINTS}')
    if n <= 0:
        raise ValueError('n must be positive')
    rng = np.random.default_rng(seed)
    xs = sample_parameters(n=n, centre=centre, log_sd=log_sd, rng=rng)
    soak = sample_soak(n=n, distribution=soaks, rng=rng)
    rows = []
    for x, t_soak in zip(xs, soak):
        run = {**case, 'furnace': furnace_with(x=x, furnace=case['furnace'])}
        results = run_case(case=run, heating_only=True, dt_max=dt_max)
        t_control = stack_metrics(case=run, results=results)[f't_{control}']
        check = soak_check(case=run, results=results, t_start=t_control, t_soak=float(t_soak))
        rows.append({**x, 'soak_h': t_soak / HOUR, 'control_h': t_control / HOUR, 'cycle_h': (t_control + t_soak) / HOUR, 'gap_K': check['gap'], 'ok': check['ok']})
    return pd.DataFrame(rows)


def summarize(*, samples: pd.DataFrame) -> dict:
    '''
    Percentiles of a Monte Carlo of predict_cycle.

    Args:
        samples:    output of predict_cycle

    Returns:
        Dict with p10, p50, p90 of control_h and cycle_h and p_ok, the share of samples that pass
        the soak check.
    '''
    out = {}
    for col in ('control_h', 'cycle_h'):
        q = np.nanpercentile(samples[col], [10, 50, 90])
        out.update({f'{col}_p10': q[0], f'{col}_p50': q[1], f'{col}_p90': q[2]})
    out['p_ok'] = float(samples['ok'].mean())
    return out


def ensemble_from_calibration(*, summary: dict, tol: float = 1.0) -> list[dict]:
    '''
    Parameter vectors of one calibration that fit almost as well as the best one.

    Every vector tried by the simulated annealing with J <= J_best + tol is kept (decision log D18).
    A tol of 1 is worth about 1 h of level error or 0.05 h/t of slope error. This is a cheap stand in
    for an ensemble of independent calibrations.

    Args:
        summary:    contents of best_<bay>_<control>.json (needs evaluated)
        tol:        tolerance on J above the best value

    Returns:
        List of parameter dicts (without J), best first.

    Raises:
        ValueError if summary has no evaluated vectors or tol is negative.
    '''
    if tol < 0.0:
        raise ValueError('tol cannot be negative')
    evaluated = summary.get('evaluated') or []
    if not evaluated:
        raise ValueError('summary has no evaluated parameter vectors')
    J_best = min(e['J'] for e in evaluated)
    kept = sorted((e for e in evaluated if e['J'] <= J_best + tol), key=lambda e: e['J'])
    unique, seen = [], set()
    for e in kept:
        x = {k: v for k, v in e.items() if k != 'J'}
        key = tuple(sorted((k, round(v, 6)) for k, v in x.items()))
        if key not in seen:
            seen.add(key)
            unique.append(x)
    return unique
