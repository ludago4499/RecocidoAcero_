'''
Run the whole procedure: data, predictive models, inventory search and thermal check of the finalists.

The search and its report are the ones of Recocido_Ternium_Integral.ipynb (pipeline.robust_report,
pipeline.integral_search, written by Axel Peña), with the predictive models of
pipeline.integral_models; the finalists are then simulated with the calibrated physical model
(pipeline.thermal_final, FURNACE_TERNIUM with the D18 values). Results go to a private folder
outside git because they derive from the confidential Excel.

Usage, from the project root:
    python scripts/run_optimization.py --profile estandar --private results/private
Profiles: rapido (minutes), estandar (the report, hours on 2 CPUs), extenso.
'''

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.data_processing import EXCEL_PATH  # noqa: E402


def main() -> None:
    '''
    Run the search, report it and run the thermal check of the finalists (standard profile only).
    '''
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--profile', choices=['rapido', 'estandar', 'extenso'], default='estandar')
    parser.add_argument('--private', default=str(ROOT / 'results' / 'private'), help='output folder, keep out of git')
    parser.add_argument('--excel', default=str(EXCEL_PATH))
    parser.add_argument('--skip-thermal', action='store_true', help='do not simulate the finalists')
    args = parser.parse_args()

    from pipeline.robust_report import run, show  # noqa: E402
    excel, private = Path(args.excel), Path(args.private)
    result = run(excel, private, args.profile)
    show(result)
    if args.profile == 'estandar' and not args.skip_thermal:
        from pipeline.thermal_final import run as thermal  # noqa: E402
        from pipeline.thermal_results import report  # noqa: E402
        out = thermal(excel, result, private / 'termica' / ('integral-' + result.name))
        report(out)
        print('thermal results:', shutil.make_archive(str(out), 'zip', out))


if __name__ == '__main__':
    main()
