'''
Tests for the calibration helpers that do not need the Excel.

Run from the project root with: python -m pytest tests
'''

import numpy as np
import pandas as pd
import pytest

from bell_furnace.furnace_parameters import FURNACE_TERNIUM
from pipeline.calibration import PARAMETERS, bay_of, furnace_with, make_neighbor, mismatch, plant_targets, slopes


def table(n: int = 40, seed: int = 0) -> pd.DataFrame:
    '''
    Build a synthetic charge table with known slopes.

    Args:
        n:    number of charges
        seed: random seed

    Returns:
        Data frame with the columns of calibration.charge_table.
    '''
    rng = np.random.default_rng(seed)
    t = pd.DataFrame({'mass_t': rng.uniform(40, 100, n), 'thickness_mm': rng.uniform(0.4, 3.0, n), 'n_coils': rng.integers(3, 6, n)})
    t['target_h'] = 5.0 + 0.15 * t['mass_t'] - 0.4 * t['thickness_mm'] + 0.5 * t['n_coils']
    return t


def test_bays() -> None:
    '''
    Bases 1 to 20 are bay A and 21 to 54 bay B.
    '''
    assert bay_of(base_id=20) == 'A'
    assert bay_of(base_id=21) == 'B'


def test_furnace_with() -> None:
    '''
    Parameters land in the right keys and the base furnace is not modified.
    '''
    f = furnace_with(x={'psi': 2.0, 'xi': 1.5, 'plates': 1.8, 'flow_scale': 0.4})
    assert (f['psi'], f['xi'], f['flow_scale']) == (2.0, 1.5, 0.4)
    assert f['psi_groups']['plates'] == 1.8
    assert FURNACE_TERNIUM['psi_groups']['plates'] == 1.0
    with pytest.raises(ValueError):
        furnace_with(x={'zeta': 1.0})


def test_slopes_recover_known_values() -> None:
    '''
    The least squares fit returns the slopes used to build the table.
    '''
    s = slopes(table=table(), target='target_h')
    assert s['per_t'] == pytest.approx(0.15)
    assert s['per_mm'] == pytest.approx(-0.4)
    assert s['per_coil'] == pytest.approx(0.5)


def test_mismatch_zero_at_target() -> None:
    '''
    A model equal to the target has J = 0; a 2 h shift costs 2.
    '''
    t = table()
    targets = plant_targets(table=t)
    assert mismatch(model=t['target_h'], table=t, targets=targets)['J'] == pytest.approx(0.0, abs=1e-9)
    assert mismatch(model=t['target_h'] + 2.0, table=t, targets=targets)['J'] == pytest.approx(2.0)
    many_nan = t['target_h'].copy()
    many_nan.iloc[:20] = np.nan
    assert mismatch(model=many_nan, table=t, targets=targets)['J'] >= 100.0


def test_neighbor_stays_in_bounds() -> None:
    '''
    The neighbour only moves free parameters and never leaves the bounds.
    '''
    neighbor = make_neighbor(free=('psi', 'plates'), step=2.0)
    rng = np.random.default_rng(1)
    x = {k: v[2] for k, v in PARAMETERS.items()}
    for _ in range(500):
        x = neighbor(x, rng)
        for k, (low, high, _) in PARAMETERS.items():
            assert low <= x[k] <= high
    assert x['xi'] == PARAMETERS['xi'][2]
    assert x['flow_scale'] == PARAMETERS['flow_scale'][2]


def test_soak_sampler_reproducible() -> None:
    '''
    Soak samples come from the distribution, stay within the jitter and repeat with the same seed.
    '''
    from pipeline.stochastic import sample_soak

    dist = np.array([480.0, 480.0, 540.0]) * 60.0
    a = sample_soak(n=200, distribution=dist, rng=np.random.default_rng(42))
    b = sample_soak(n=200, distribution=dist, rng=np.random.default_rng(42))
    assert np.array_equal(a, b)
    assert a.min() >= 478.0 * 60.0 and a.max() <= 542.0 * 60.0


def test_parameter_sampling() -> None:
    '''
    The ensemble spread is used when there are several members, and samples stay inside the bounds.
    '''
    from pipeline.stochastic import parameter_spread, sample_parameters

    centre, log_sd = parameter_spread(ensemble=[{'psi': 2.0, 'xi': 1.2}, {'psi': 3.0, 'xi': 1.2}])
    assert centre['psi'] == pytest.approx(np.sqrt(6.0))
    assert log_sd['xi'] == pytest.approx(0.0)
    xs = sample_parameters(n=300, centre={'psi': 4.9, 'xi': 1.2}, log_sd={'psi': 0.5, 'xi': 0.0}, rng=np.random.default_rng(0))
    assert all(PARAMETERS['psi'][0] <= x['psi'] <= PARAMETERS['psi'][1] for x in xs)
    assert all(x['xi'] == 1.2 for x in xs)


def test_default_weights_ignore_noisy_slopes() -> None:
    '''
    By default a wrong per mm or per coil slope does not change J; with weights it does.
    '''
    t = table()
    targets = plant_targets(table=t)
    model = t['target_h'] + 0.5 * t['n_coils']
    default = mismatch(model=model, table=t, targets=targets)
    assert default['J'] == pytest.approx(default['term_level'])
    weighted = mismatch(model=model, table=t, targets=targets, weights={'per_coil': 1.0})
    assert weighted['J'] == pytest.approx(default['J'] + 1.0)


def test_ensemble_from_calibration() -> None:
    '''
    Only vectors within tol of the best J are kept, without duplicates, best first.
    '''
    from pipeline.stochastic import ensemble_from_calibration

    summary = {'evaluated': [{'psi': 2.0, 'J': 5.0}, {'psi': 3.0, 'J': 4.0}, {'psi': 3.0, 'J': 4.0}, {'psi': 1.0, 'J': 9.0}]}
    assert ensemble_from_calibration(summary=summary, tol=1.0) == [{'psi': 3.0}, {'psi': 2.0}]
