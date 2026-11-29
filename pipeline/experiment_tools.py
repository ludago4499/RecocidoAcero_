"""Shared settings, private artifacts and reports for the five experiment notebooks."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from pipeline.data_processing import build_coils, build_loads, read_raw


@dataclass(frozen=True)
class Settings:
    seed: int = 42
    test_size: float = 0.25
    n_estimators: int = 35
    max_depth: int | None = 6
    n_iter: int = 15
    T0: float = 1.0
    alpha: float = 0.95
    n_seeds: int = 1
    n_loads: int = 2
    n_r: int = 5
    n_z: int = 5
    budget: int = 20
    cv_folds: int = 3
    importance_repeats: int = 2
    dt_max: float = 120.0
    save_interval: float = 300.0


PROFILES = {
    'rapida': Settings(),
    'intermedia': Settings(n_estimators=120, max_depth=10, n_iter=60, budget=80,
                           n_seeds=3, n_loads=5, n_r=9, n_z=9, importance_repeats=5),
    'completa': Settings(n_estimators=300, max_depth=None, n_iter=300, budget=400,
                         n_seeds=5, n_loads=12, n_r=17, n_z=17, cv_folds=5,
                         importance_repeats=10, dt_max=60, save_interval=120),
}


def read_experiment(path):
    """Keep one source row per sample for Ridge and one feature row per charge for time."""
    from pipeline.random_forest import prepare_features
    raw = read_raw(path=Path(path))
    coils = build_coils(raw=raw)
    loads = build_loads(raw=raw, coils=coils)
    return raw, coils, loads, prepare_features(coils=coils, loads=loads, raw=raw)


def _digest(path):
    h = sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_models(models, *, output, excel, settings, split):
    """Record model selection, data identity and parameters in a private bundle."""
    import sklearn
    dest = Path(output) / 'modelos.joblib'
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(models=models, excel_sha256=_digest(excel), settings=asdict(settings),
                   split=split, sklearn=sklearn.__version__)
    # Serialize beside the destination first, retaining a working bundle on failure.
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        joblib.dump(payload, tmp, compress=3)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def load_models(*, output, excel):
    """Read only your own local bundle, fitted to the same workbook and sklearn version."""
    import sklearn
    model_path = Path(output) / 'modelos.joblib'
    if not model_path.is_file():
        raise FileNotFoundError(f'Ejecuta el entrenamiento y guardado del notebook 2: {model_path}')
    bundle = joblib.load(model_path)
    if bundle['excel_sha256'] != _digest(excel):
        raise ValueError('El Excel cambió. Vuelve a entrenar con el notebook 2.')
    if bundle['sklearn'] != sklearn.__version__:
        raise ValueError('Usa la misma versión de scikit-learn o vuelve a entrenar.')
    return bundle


def pick_loads(coils, loads, ids, *, count, seed):
    """Choose valid original charges deterministically among the supplied eligible IDs."""
    from pipeline.constraints import check_load
    from pipeline.objective_function import original_load
    if count < 1:
        raise ValueError('n_loads debe ser positivo')
    eligible = loads.index[loads['valid'] & loads.index.isin(list(ids))]
    selected = []
    for idx in np.random.default_rng(seed).permutation(len(eligible)):
        lid = eligible[idx]
        load = original_load(coils=coils, loads=loads, load_id=lid)
        if not check_load(load=load):
            selected.append((lid, load))
            if len(selected) == count:
                break
    if not selected:
        raise ValueError('No hay cargas admisibles entre los identificadores seleccionados.')
    return selected


def search_once(space, scorer, method, cfg, seed, *, label=''):
    """Run one explicitly requested trial and attach comparable cost and search history."""
    from pipeline.experimental_search import InfeasibleBaseline, run_search
    from tqdm.auto import tqdm
    with tqdm(total=cfg.budget, desc=f'{label} {method} · {seed}', leave=False) as bar:
        def progress(used, limit):
            bar.total = limit
            bar.update(max(0, used - bar.n))
        try:
            result = run_search(space, scorer, method=method, seed=seed, budget=cfg.budget,
                                n_iter=cfg.n_iter, T0=cfg.T0, alpha=cfg.alpha, progress=progress)
        except InfeasibleBaseline as exc:
            print(f'{label} · {method}: {exc}')
            return None
    result['summary']['case'] = label
    return result


def report_search(runs):
    """One row per run and trajectories on an evaluation-count axis."""
    import matplotlib.pyplot as plt
    valid = [r for r in runs if r is not None]
    table = pd.DataFrame([r['summary'] for r in valid])
    if table.empty:
        print('Sin corridas factibles. Revisa la configuración original y sus restricciones.')
        return table
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout='constrained')
    paths = []
    for run in valid:
        summary = run['summary']
        paths.append(run['history'].assign(method=summary['method']))
    paths = pd.concat(paths, ignore_index=True)
    for method, group in paths.groupby('method'):
        by_eval = group.groupby('evaluation', sort=True)
        axes[0].plot(by_eval['best_h'].median(), label=method)
        rates = by_eval['acceptance_rate'].median().dropna()
        if len(rates):
            axes[1].plot(rates, label=method)
    axes[0].set(xlabel='Configuraciones evaluadas', ylabel='Mejor costo (h)', title='Mediana entre corridas')
    axes[0].legend(fontsize=8)
    axes[1].set(xlabel='Configuraciones evaluadas', ylabel='Tasa acumulada', ylim=(0, 1.02), title='Aceptación del SA')
    for method, g in table.groupby('method'):
        axes[2].scatter([method] * len(g), g['saved_h'], alpha=.55)
    axes[2].tick_params(axis='x', labelrotation=30)
    axes[2].set(ylabel='Horas respecto a la original', title='Distribución del ahorro estimado')
    plt.show()
    return table


def timed_fit(label, function, **kwargs):
    start = perf_counter()
    result = function(**kwargs)
    result['elapsed_s'] = perf_counter() - start
    print(f'{label} · {result["elapsed_s"]:.2f} s')
    return result
