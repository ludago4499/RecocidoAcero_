'''
Calibrate psi, xi and the plate multiplier of the physical model per bay with simulated annealing.

For each bay the valid charges are split into a calibration set and a held-out validation set. The
calibration set drives pipeline.calibration.calibrate; the validation set is only simulated at the
start and at the best parameters, to check that the fit generalises. See docs/decision_log.md, D11 to D13.

Outputs (results/calibration/, ignored by git because it derives from the confidential Excel)
    history_<bay>_<control>.csv   one row per simulated annealing iteration
    best_<bay>_<control>.json     best parameters, targets and mismatch on calibration and validation charges
    yang_check.csv      paper case with the parameters of bay A (with --yang)

Usage, from the project root:
    python scripts/calibrate_physical_model.py --bay A --train 30 --test 20 --iters 150
'''

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bell_furnace.metrics import CONTROL_POINTS  # noqa: E402
from pipeline.calibration import DEFAULT_FREE, PARAMETERS, PHI, WEIGHTS, Evaluator, calibrate, charge_table, plant_targets, score, yang_check  # noqa: E402
from pipeline.data_processing import load_data  # noqa: E402

OUTPUT = ROOT / 'results' / 'calibration'


def split(*, ids: np.ndarray, n_train: int, n_test: int, seed: int) -> tuple[list[int], list[int]]:
    '''
    Draw disjoint calibration and validation charges.

    Args:
        ids:     candidate load ids
        n_train: calibration charges
        n_test:  validation charges
        seed:    random seed

    Returns:
        Tuple (calibration ids, validation ids).

    Raises:
        ValueError if there are fewer ids than n_train + n_test.
    '''
    if len(ids) < n_train + n_test:
        raise ValueError(f'only {len(ids)} charges for {n_train} + {n_test}')
    chosen = np.random.default_rng(seed).choice(ids, size=n_train + n_test, replace=False)
    return [int(i) for i in chosen[:n_train]], [int(i) for i in chosen[n_train:]]


def run_bay(*, bay: str, loads: pd.DataFrame, args: argparse.Namespace) -> dict:
    '''
    Calibrate one bay and validate on held-out charges.

    Args:
        bay:    'A' or 'B'
        loads:  loads table from data_processing.load_data
        args:   command line arguments

    Returns:
        Dict with the best parameters and the mismatch at start and best on both sets.
    '''
    valid = loads[loads['valid']]
    in_bay = valid.index[[('A' if b <= 20 else 'B') == bay for b in valid['base_id']]].to_numpy()
    train, test = split(ids=in_bay, n_train=args.train, n_test=args.test, seed=args.seed)
    t_train = charge_table(loads=loads, load_ids=train, phi=args.phi)
    t_test = charge_table(loads=loads, load_ids=test, phi=args.phi)
    x0 = {k: PARAMETERS[k][2] for k in PARAMETERS}
    if args.start:
        with open(args.start) as f:
            x0.update(json.load(f)['x_best'])

    evaluator = Evaluator(load_ids=train + test)
    try:
        print(f'bay {bay}: {len(train)} calibration and {len(test)} validation charges, free {args.free}')
        out = calibrate(evaluator=evaluator, table=t_train, x0=x0, free=tuple(args.free), n_iter=args.iters, seed=args.seed, step=args.step, weights=args.weights, control=args.control)
        test_targets = plant_targets(table=t_test)
        validation = {
            'start': score(frame=evaluator(x=x0, ids=test), table=t_test, targets=test_targets, control=args.control, weights=args.weights),
            'best': score(frame=evaluator(x=out['x_best'], ids=test), table=t_test, targets=test_targets, control=args.control, weights=args.weights),
        }
    finally:
        evaluator.close()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out['history']).to_csv(OUTPUT / f'history_{bay}_{args.control}.csv', index=False)
    summary = {'bay': bay, 'control': args.control, 'phi': args.phi, 'weights': {**WEIGHTS, **args.weights}, 'x0': x0, 'x_best': out['x_best'], 'T0': out['T0'], 'n_evaluations': out['n_evaluations'], 'acceptance_rate': out['acceptance_rate'],
               'targets_calibration': out['targets'], 'calibration': {'start': out['start'], 'best': out['best']}, 'targets_validation': test_targets, 'validation': validation,
               'evaluated': out['evaluated'], 'train_ids': train, 'test_ids': test, 'seed': args.seed, 'iters': args.iters}
    with open(OUTPUT / f'best_{bay}_{args.control}.json', 'w') as f:
        json.dump(summary, f, indent=2, default=float)
    return summary


def main() -> None:
    '''
    Parse the arguments, calibrate each requested bay and print a short report.
    '''
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--bay', choices=['A', 'B', 'all'], default='all')
    parser.add_argument('--train', type=int, default=30, help='calibration charges per bay')
    parser.add_argument('--test', type=int, default=20, help='validation charges per bay')
    parser.add_argument('--iters', type=int, default=150, help='simulated annealing iterations')
    parser.add_argument('--free', nargs='+', default=list(DEFAULT_FREE), choices=list(PARAMETERS))
    parser.add_argument('--phi', type=float, default=PHI, help='heating share of t_net - t_sat')
    parser.add_argument('--control', choices=list(CONTROL_POINTS), default='cold', help='control point that starts the soak')
    parser.add_argument('--weights', nargs='*', default=[], help='term=weight pairs, e.g. per_mm=1 per_coil=1 (default: level and per_t only)')
    parser.add_argument('--step', type=float, default=0.3, help='log step of the neighbour')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--start', default=None, help='best_<bay>_<control>.json of an earlier run to start from')
    parser.add_argument('--yang', action='store_true', help='also run the paper case check')
    args = parser.parse_args()
    args.weights = {k: float(v) for k, v in (pair.split('=') for pair in args.weights)}

    _, loads = load_data()
    bays = ['A', 'B'] if args.bay == 'all' else [args.bay]
    for bay in bays:
        s = run_bay(bay=bay, loads=loads, args=args)
        rows = []
        for label, block, targets in (('calibration', s['calibration'], s['targets_calibration']), ('validation', s['validation'], s['targets_validation'])):
            rows.append({'bay': bay, 'set': label, 'what': 'target', 'level_h': targets['level'], 'per_t': targets['per_t'], 'per_mm': targets['per_mm'], 'per_coil': targets['per_coil'], 'J': np.nan})
            for when in ('start', 'best'):
                m = block[when]
                rows.append({'bay': bay, 'set': label, 'what': when, 'level_h': m.get('level'), 'per_t': m.get('per_t'), 'per_mm': m.get('per_mm'), 'per_coil': m.get('per_coil'), 'soak_fail': m.get('soak_fail'), 'J': m['J']})
        print('best parameters:', {k: round(v, 3) for k, v in s['x_best'].items()})
        print(pd.DataFrame(rows).round(3).to_string(index=False))

    if args.yang:
        with open(OUTPUT / f'best_{bays[0]}_{args.control}.json') as f:
            x = json.load(f)['x_best']
        check = yang_check(x=x)
        check.to_csv(OUTPUT / 'yang_check.csv', index=False)
        print(check.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
