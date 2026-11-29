'''
Tests for the integration modules that do not need the Excel: objective, sensitivity, comparison.

Run from the project root with: python -m pytest tests
'''

import numpy as np
import pandas as pd
import pytest

from bell_furnace.cases import build_stack_case, load_schedule
from bell_furnace.furnace_parameters import HOUR
from pipeline.comparison import compare_predictions, summarize
from pipeline.objective_function import objective
from pipeline.sensitivity import one_at_a_time


def coils(n: int = 4) -> list[dict]:
    '''
    Equal coils of a typical charge.

    Args:
        n:  number of coils

    Returns:
        Coil dicts with the keys used by the models and the constraints.
    '''
    return [{'inner_diameter': 0.508, 'outer_diameter': 1.70, 'width': 1.1, 'thickness': 1.2e-3, 'grade': 'SAE1006', 'mass': 16000.0,
             'family': 'CS', 'steel_code': 'T1'} for _ in range(n)]


class ConstantModel:
    '''
    Stand-in for a fitted estimator that always predicts the same time.
    '''

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        '''
        Predict 30 h for every row.

        Args:
            rows:   feature rows

        Returns:
            Array of 30.0.
        '''
        return np.full(len(rows), 30.0)


def test_objective_random_forest_and_penalty() -> None:
    '''
    A feasible charge scores the predicted time; an out of range soak adds one penalty.
    '''
    load = {'coils': coils(), 'T_sat': 944.0, 't_sat': 8 * HOUR}
    model = (ConstantModel(), ['mass_t'])
    assert objective(load=load, model=model) == pytest.approx(30.0)
    assert objective(load={**load, 't_sat': 30 * HOUR}, model=model, penalty_weight=100.0) == pytest.approx(130.0)
    with pytest.raises(ValueError):
        objective(load=load, evaluator='random_forest')


def test_sensitivity_runs_and_scales() -> None:
    '''
    Doubling psi shortens the heating time of the cold spot.
    '''
    case = build_stack_case(coils=coils(3), schedule=load_schedule(T_sat=944.0, t_sat=8 * HOUR), n_r=5, n_z=5, strict=False)
    table = one_at_a_time(case=case, parameters=['psi'], factors=(1.0, 2.0), dt_max=300.0)
    assert list(table['factor']) == [1.0, 2.0]
    assert table['t_cold'].iloc[1] < table['t_cold'].iloc[0]
    with pytest.raises(ValueError):
        one_at_a_time(case=case, parameters=['zeta'])


def test_compare_predictions() -> None:
    '''
    The join keeps common charges and the physical cycle adds the soak.
    '''
    physical = pd.DataFrame({'load_id': [1, 2, 3], 'model_t_heat_cold_h': [20.0, 22.0, 24.0], 't_sat_h': [8.0, 8.0, 8.0]})
    predicted = pd.Series([35.0, 37.0], index=[1, 2])
    loads = pd.DataFrame({'base_id': [5, 30], 'load_mass': [60e3, 75e3], 't_net': [36 * HOUR, 38 * HOUR]}, index=[1, 2])
    t = compare_predictions(physical=physical, predicted=predicted, loads=loads)
    assert list(t.index) == [1, 2]
    assert list(t['bay']) == ['A', 'B']
    assert t.loc[1, 'physical_cycle_h'] == pytest.approx(28.0)
    assert t.loc[2, 'rf_error_h'] == pytest.approx(-1.0)
    assert set(summarize(table=t)['bay']) == {'A', 'B'}
