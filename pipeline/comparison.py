'''
Compare the physical, predictive and optimization results (Section VII of the report).

Inputs:
    physical:      results/ternium_loads/model_vs_data.csv (scripts/run_ternium_loads.py)
    predictive:    random_forest.predict on the same charges
    optimization:  candidate charges of the inventory search, checked with the physical model
The time of each method is not the same quantity (model heating vs plant net time), so the comparison
is by level, trend and ranking, not one to one. The physical model is compared through its cycle
estimate: heating (cold spot control) plus the real soak of the charge; the plant time also has
cooling, so a positive gap is expected.
'''

import numpy as np
import pandas as pd

from pipeline.calibration import bay_of
from pipeline.constraints import check_load
from pipeline.objective_function import physical_time
from pipeline.random_forest import predict

MASS_BINS = (45.0, 60.0, 70.0, 80.0, 90.0)   # t, ranges of the summary by mass


def compare_predictions(*, physical: pd.DataFrame, predicted: pd.Series, loads: pd.DataFrame) -> pd.DataFrame:
    '''
    Join the physical model, the Random Forest and the plant data per charge.

    Args:
        physical:  model_vs_data.csv as a data frame (column load_id, model_t_heat_cold_h, t_sat_h)
        predicted: Random Forest net time in h, indexed by load_id
        loads:     loads table from data_processing.load_data

    Returns:
        Data frame indexed by load_id with bay, mass_t, plant_h (net time), rf_h, physical_heating_h,
        physical_cycle_h (heating plus real soak) and the errors rf_error_h and physical_gap_h
        (plant minus physical cycle, which includes cooling).
    '''
    p = physical.set_index('load_id')
    common = p.index.intersection(predicted.index).intersection(loads.index)
    out = pd.DataFrame(index=common)
    out.index.name = 'load_id'
    out['bay'] = [bay_of(base_id=b) for b in loads.loc[common, 'base_id']]
    out['mass_t'] = loads.loc[common, 'load_mass'] / 1000.0
    out['plant_h'] = loads.loc[common, 't_net'] / 3600.0
    out['rf_h'] = predicted.loc[common]
    out['physical_heating_h'] = p.loc[common, 'model_t_heat_cold_h']
    out['physical_cycle_h'] = out['physical_heating_h'] + p.loc[common, 't_sat_h']
    out['rf_error_h'] = out['rf_h'] - out['plant_h']
    out['physical_gap_h'] = out['plant_h'] - out['physical_cycle_h']
    return out


def summarize(*, table: pd.DataFrame) -> pd.DataFrame:
    '''
    Summary of compare_predictions by bay and mass range.

    Args:
        table:  output of compare_predictions

    Returns:
        Data frame with n, medians of plant, Random Forest and physical cycle (h), Random Forest MAE,
        median physical gap and the Spearman rank correlation of each method with the plant.
    '''
    t = table.assign(mass_range=pd.cut(table['mass_t'], MASS_BINS))
    rows = []
    for (bay, rng), g in t.groupby(['bay', 'mass_range'], observed=True):
        rows.append({'bay': bay, 'mass_range': str(rng), 'n': len(g), 'plant_h': g['plant_h'].median(), 'rf_h': g['rf_h'].median(),
                     'physical_cycle_h': g['physical_cycle_h'].median(), 'rf_MAE_h': g['rf_error_h'].abs().mean(),
                     'physical_gap_h': g['physical_gap_h'].median(),
                     'rf_spearman': g['rf_h'].corr(g['plant_h'], method='spearman') if len(g) > 2 else np.nan,
                     'physical_spearman': g['physical_cycle_h'].corr(g['plant_h'], method='spearman') if len(g) > 2 else np.nan})
    return pd.DataFrame(rows)


def compare_optimum(*, baseline: list[dict], optimum: list[dict], model: tuple) -> pd.DataFrame:
    '''
    Compare optimized charges against the real ones, with both evaluators and the constraints.

    Args:
        baseline: candidate charge dicts of the real charges of an inventory
        optimum:  candidate charge dicts proposed by the search for the same inventory
        model:    time_model tuple from random_forest.fit

    Returns:
        Data frame with one row per charge: configuration (actual or optimized), slot, mass_t,
        rf_h, physical_heating_h, physical_cycle_h, soak_ok and violations (number of violated
        constraints).
    '''
    rows = []
    for name, charges in (('actual', baseline), ('optimizada', optimum)):
        rf = predict(model=model, loads=charges)
        for slot, (load, rf_h) in enumerate(zip(charges, rf), start=1):
            phys = physical_time(load=load)
            rows.append({'configuration': name, 'slot': slot, 'mass_t': sum(c['mass'] for c in load['coils']) / 1000.0, 'rf_h': float(rf_h),
                         'physical_heating_h': phys['heating_h'], 'physical_cycle_h': phys['cycle_h'], 'soak_ok': phys['soak_ok'],
                         'violations': len(check_load(load=load))})
    return pd.DataFrame(rows)
