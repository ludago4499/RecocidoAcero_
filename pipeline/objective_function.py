'''
Define what the optimizer minimizes: J(x) for a candidate charge x.

Two evaluators, so the two optimizations can be compared:
    'random_forest': fast, predicted net time from random_forest.predict
    'physical':      slow, heating time of the calibrated physical model (cold spot control, D14,
                     D18) plus the soak time of the charge
Both add constraints.penalty for every violated geometric or operational constraint; the physical
evaluator also counts a failed soak check (cold spot not within COLD_SPOT_MARGIN of T_sat at the
end of the soak) as a violation.

The inventory search of the report (pipeline.integral_search, Recocido_Ternium_Integral.ipynb)
builds its own objective over whole inventories with the same models; this function scores one
charge, for checks and for the comparison of Section VII.
'''

from bell_furnace.cases import build_stack_case, load_schedule
from bell_furnace.furnace_parameters import CONTACT_TERNIUM, FURNACE_TERNIUM, HOUR
from bell_furnace.metrics import run_case, soak_check, stack_metrics
from pipeline.constraints import check_load, penalty
from pipeline.random_forest import predict

EVALUATORS = ('random_forest', 'physical')


def physical_time(*, load: dict, n_r: int = 11, n_z: int = 15, dt_max: float = 120.0) -> dict:
    '''
    Heating and cycle time of one charge with the calibrated physical model.

    Args:
        load:    candidate charge dict (coils bottom first, T_sat in K, t_sat in s)
        n_r:     radial nodes per coil
        n_z:     axial nodes per coil
        dt_max:  largest time step in s

    Returns:
        Dict with heating_h (cold spot control time), cycle_h (heating plus soak), soak_ok and the
        stack metrics.
    '''
    case = build_stack_case(coils=load['coils'], schedule=load_schedule(T_sat=load['T_sat'], t_sat=load['t_sat']), furnace=FURNACE_TERNIUM, contact=CONTACT_TERNIUM, n_r=n_r, n_z=n_z, strict=False)
    results = run_case(case=case, heating_only=True, dt_max=dt_max)
    m = stack_metrics(case=case, results=results)
    ok = soak_check(case=case, results=results, t_start=m['t_cold'], t_soak=load['t_sat'])['ok']
    return {'heating_h': m['t_cold'] / HOUR, 'cycle_h': (m['t_cold'] + load['t_sat']) / HOUR, 'soak_ok': ok, **m}


def objective(*, load: dict, evaluator: str = 'random_forest', model: tuple | None = None, penalty_weight: float = 1.0e3) -> float:
    '''
    Evaluate J(x) for one candidate charge; lower is better.

    Args:
        load:           candidate charge dict (see constraints)
        evaluator:      'random_forest' or 'physical'
        model:          time_model tuple from random_forest.fit, needed with 'random_forest'
        penalty_weight: penalty per violated constraint, in h

    Returns:
        Objective value in h: predicted net time (random_forest) or heating plus soak (physical),
        plus the penalties.

    Raises:
        ValueError if evaluator is unknown or model is missing for 'random_forest'.
    '''
    if evaluator not in EVALUATORS:
        raise ValueError(f'evaluator must be one of {EVALUATORS}')
    problems = check_load(load=load)
    if evaluator == 'random_forest':
        if model is None:
            raise ValueError("the 'random_forest' evaluator needs model")
        time_h = float(predict(model=model, loads=[load])[0])
    else:
        result = physical_time(load=load)
        time_h = result['cycle_h']
        if not result['soak_ok']:
            problems.append('cold spot not within margin at the end of the soak')
    return time_h + penalty(problems=problems, weight=penalty_weight)
