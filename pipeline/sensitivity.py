'''
Sensitivity of the thermal behaviour to the model parameters and to the charge.

Owner: feature/physical-model. One-at-a-time variations around a base charge, run with
bell_furnace.cases.build_stack_case and bell_furnace.metrics. Two uses:
    calibration: which uncertain parameters (psi, xi, channel_area, contact) move the heating time
                 enough to close the gap with the plant data
    optimization: which charge variables (mass, thickness, number of coils, T_sat) matter physically
'''

import copy

import pandas as pd

from bell_furnace.furnace_parameters import HOUR
from bell_furnace.metrics import run_case, stack_metrics

# Parameters to vary: name -> (dict that holds it, key). 'plates' is the plate multiplier in
# furnace['psi_groups'] (D6, D18); channel_area only acts with channel_model 'simple'.
PARAMETERS = {
    'psi': ('furnace', 'psi'),
    'xi': ('furnace', 'xi'),
    'flow_scale': ('furnace', 'flow_scale'),
    'plates': ('furnace', 'plates'),
    'channel_area': ('furnace', 'channel_area'),
    'q_flow': ('furnace', 'q_flow'),
    'roughness': ('contact', 'roughness'),
    'pressure': ('contact', 'pressure'),
    'k_oxide': ('contact', 'k_oxide'),
}
TIME_KEYS = ('t_cold', 't_probe', 't_surface', 't_heat_cold', 't_heat_mean')


def one_at_a_time(*, case: dict, parameters: list[str], factors: tuple[float, ...] = (0.5, 0.75, 1.0, 1.5, 2.0), dt_max: float = 120.0) -> pd.DataFrame:
    '''
    Rerun a case multiplying one parameter at a time by each factor.

    Args:
        case:       base case dict from bell_furnace.cases
        parameters: keys of PARAMETERS to vary
        factors:    multipliers of the base value
        dt_max:     largest time step in s

    Returns:
        Data frame with columns parameter, factor, value and the scalar metrics of stack_metrics
        (times in h).

    Raises:
        ValueError if a parameter is unknown or missing from the case.
    '''
    unknown = set(parameters) - set(PARAMETERS)
    if unknown:
        raise ValueError(f'unknown parameters: {sorted(unknown)}')
    rows = []
    for name in parameters:
        holder, key = PARAMETERS[name]
        for factor in factors:
            run = copy.deepcopy(case)
            if name == 'plates':
                groups = run['furnace'].setdefault('psi_groups', {})
                base = groups.get('plates', 1.0)
                groups['plates'] = base * factor
            else:
                if key not in run[holder]:
                    raise ValueError(f'{name}: {holder} has no key {key!r}')
                base = run[holder][key]
                run[holder][key] = base * factor
            m = stack_metrics(case=run, results=run_case(case=run, heating_only=True, dt_max=dt_max))
            row = {'parameter': name, 'factor': factor, 'value': base * factor}
            row.update({k: (m[k] / HOUR if k in TIME_KEYS else m[k]) for k in m if not isinstance(m[k], (list, dict))})
            rows.append(row)
    return pd.DataFrame(rows)
