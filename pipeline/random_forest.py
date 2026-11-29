'''
Predictive models of the net annealing time per charge and of the elongation per coil.

Integration of the statistical models of Recocido_Ternium_Integral.ipynb (pipeline.integral_models,
written by Axel Peña). That module builds the features from the tower itself (same constructor for
real and hypothetical charges), splits charges so no charge is in train and test, and compares
linear regression with Random Forest. This file keeps the interface the optimizer uses:
    fit:                trains every model and selects the time and quality models
    candidate_features: features of a candidate charge (constraints.check_load format)
    predict:            net time (h) of candidate charges with the selected time model
    train_test_table:   Table I of the report (R2, RMSE, MAE on train and test)
'''

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from pipeline.data_processing import EXCEL_PATH
from pipeline.integral_models import estimator, features, fit_all, metrics, prepare

TREES = 64    # trees per forest, as the standard profile of the notebook
SEED = 42
# Model tags of integral_models.fit_all used in Table I: same 602 / 130 charge split for both.
TABLE_MODELS = {'linear_extra': 'Regresión lineal', 'expanded_extra': 'Random Forest'}


def fit(*, out_dir: Path, excel_path: Path = EXCEL_PATH, trees: int = TREES, seed: int = SEED) -> dict:
    '''
    Train and validate every model of integral_models and keep the selected ones.

    Args:
        out_dir:    folder for the metric, residual and importance tables (keep it out of git)
        excel_path: path of Recocido -Tec.xlsx
        trees:      trees per Random Forest
        seed:       random seed of the splits and the forests

    Returns:
        Dict with towers and equipment (per load id), test_ids, train_ids, time_model and
        quality_model (tuples estimator, columns), support (elongation references per steel code),
        audit (counts and the names of the selected models) and metrics (data frame of every model).

    Raises:
        FileNotFoundError if the Excel is missing.
    '''
    if not Path(excel_path).exists():
        raise FileNotFoundError(f'{excel_path} not found')
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    towers, equipment, test, train, time_pack, quality_pack, support, audit = fit_all(Path(excel_path), out_dir, trees, seed)
    return {'towers': towers, 'equipment': equipment, 'test_ids': list(test), 'train_ids': sorted(train), 'time_model': time_pack,
            'quality_model': quality_pack, 'support': support, 'audit': audit, 'metrics': pd.read_csv(out_dir / 'metricas.csv')}


def candidate_features(*, load: dict) -> pd.DataFrame:
    '''
    Convert a candidate charge into one row of time-model features.

    Args:
        load:   candidate charge dict with coils (bottom first, keys mass, width, thickness,
                outer_diameter, family, steel_code), and optionally base_id, furnace_id, cooler_id,
                T_sat (K) and t_sat (s)

    Returns:
        Data frame with one row, built with integral_models.features.
    '''
    equipment = {k: str(load.get(k, '<unknown>')) for k in ('base_id', 'furnace_id', 'cooler_id')}
    equipment['temp_C'] = load['T_sat'] - 273.15 if load.get('T_sat') is not None else np.nan
    equipment['soak_h'] = load['t_sat'] / 3600.0 if load.get('t_sat') is not None else np.nan
    row, _ = features(load['coils'], equipment)
    return pd.DataFrame([row])


def predict(*, model: tuple, loads: list[dict]) -> np.ndarray:
    '''
    Predict the net annealing time of candidate charges.

    Args:
        model:  tuple (estimator, columns), the time_model returned by fit
        loads:  candidate charge dicts (see candidate_features)

    Returns:
        Predicted net time in h, one value per charge.
    '''
    estimator_, columns = model
    rows = pd.concat([candidate_features(load=load) for load in loads], ignore_index=True)
    return estimator_.predict(rows[columns])


def train_test_table(*, out_dir: Path, excel_path: Path = EXCEL_PATH, trees: int = TREES, seed: int = SEED) -> pd.DataFrame:
    '''
    Metrics of the linear regression and the Random Forest of net time on train and test charges.

    Refits the two models of TABLE_MODELS on the training charges written by fit (particion.csv)
    to get the training metrics, which fit_all does not store. The test charges are rebuilt with the
    split of fit_all (130 charges with complete soak data) and the test metrics are checked against it.

    Args:
        out_dir:    folder where fit wrote its tables
        excel_path: path of Recocido -Tec.xlsx
        trees:      trees per Random Forest
        seed:       random seed

    Returns:
        Data frame with columns model, set, n, R2, RMSE, MAE (h).

    Raises:
        AssertionError if the refit test metrics differ from fit_all.
    '''
    A = prepare(Path(excel_path))[0]
    split = pd.read_csv(Path(out_dir) / 'particion.csv')
    logs = pd.read_csv(Path(out_dir) / 'metricas.csv').set_index('model')
    sat = ['temp_C', 'soak_h']
    # Same test charges as fit_all: the hold-out of the charges with complete soak data.
    common = A.dropna(subset=['y', *sat])
    test_ids = set(train_test_split(common['lid'], test_size=0.25, random_state=seed)[1])
    train_ids = set(split.loc[split['split'] == 'train', 'lid'])
    data = A.dropna(subset=['y'])
    basic = ['mass_t', 'n', 'thick_mean', 'thick_max', 'width_max']
    expanded = [k for k in A if k not in ['lid', 'y', 'date', *sat]]
    rows = []
    for tag, label in TABLE_MODELS.items():
        cols = basic if tag.startswith('linear') else expanded
        kind = 'linear' if tag.startswith('linear') else 'rf'
        a = data[data['lid'].isin(train_ids)]
        b = data[data['lid'].isin(test_ids)]
        model = estimator(a, cols, kind, trees, seed).fit(a[cols], a['y'])
        test_metrics = metrics(b['y'], model.predict(b[cols]))
        assert abs(test_metrics['RMSE'] - logs.loc[tag, 'RMSE']) < 1e-6, f'{tag}: refit differs from fit_all'
        rows.append({'model': label, 'set': 'Entrenamiento', 'n': len(a), **metrics(a['y'], model.predict(a[cols]))})
        rows.append({'model': label, 'set': 'Prueba', 'n': len(b), **test_metrics})
    return pd.DataFrame(rows)
