#!/usr/bin/env python3
"""Rebuild the reviewed paper analysis figures from the packaged raw files.

The distributed package needs no existing caches. Intermediate files are
generated during this run in a new output folder. Plotting code is unchanged.
"""
import argparse
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

SCRIPTS = {
    4: 'pareto_front_three_states.py',
    5: 's1.py',
    6: 'tda_release_minus_tda_arf_three_panels_optimized_leftspan.py',
    7: 'tda_redistribution_area_vs_objectives.py',
    8: 'storage_system_historical_pareto_vs_robust_future.py',
    9: 'hydro_energy_5x2_historical_pareto_vs_robust_future_shared_cmap.py',
}
ORDER = [6, 7, 4, 5, 8, 9]
OUTPUT_NAMES = {4: 'fig04_pareto', 5: 'fig05_sensitivity', 6: 'fig06_seasonality',
                7: 'fig07_redistribution', 8: 'fig08_storage', 9: 'fig09_energy'}


def selected_figures(requested):
    figures = set(requested)
    if 4 in figures:
        figures.update([6, 7])
    if 7 in figures:
        figures.add(6)
    return [number for number in ORDER if number in figures]


def stage_environment(root, output, number, inherited=None):
    env = dict(os.environ if inherited is None else inherited)
    # Remove settings which could redirect a run to someone's previous caches.
    for name in ['PARETO_CACHE_PATH', 'PARETO_OBJECTIVE_SUMMARY', 'FIG_CACHE_DIR',
                 'FIG_OUT_DIR', 'SEASONAL_CACHE_PATH', 'PYTHONPATH', 'PYTHONHOME',
                 'NUM_FUTURE_SCENARIOS', 'SCENARIO_START']:
        env.pop(name, None)
    historical = str(root / 'over_historical_data')
    future_hist = str(root / 'resimulate_over_all')
    future_opt = str(root / 'previous_over_all')
    env.update({
        'PROJECT_ROOT': str(root), 'HISTORICAL_DIR': historical,
        'HISTORICAL_PARETO_DIR': historical, 'HIST_OVER_HIST_DIR': historical,
        'HISTORICAL_FUTURE_DIR': future_hist, 'HISTORICAL_PROJECTION_DIR': future_hist,
        'HIST_OVER_PROJ_DIR': future_hist, 'FUTURE_DIR': future_opt,
        'REOPTIMIZED_FUTURE_DIR': future_opt, 'ROBUST_FUTURE_DIR': future_opt,
        'ROBUST_OVER_PROJ_DIR': future_opt,
        'HISTORICAL_PARETO_OBJECTIVES_FILE': str(root / 'over_historical_data' /
                                                 'pareto_front_resimulated_historical.txt'),
        'CLIMATE_PATTERN': str(root / 'data/climate_files/datafiles/ClimateFilesAll' /
                               '{scenario_id}' / 'synth_weather.txt'),
        'HISTORICAL_CLIMATE_PATH': str(root / 'data/optimize_four_1000/2/synth_weather.txt'),
        'FIG_OUT_DIR': str(output / OUTPUT_NAMES[number]),
        'FIG_CACHE_DIR': str(output / OUTPUT_NAMES[number] / 'intermediates'),
        'INPUT_CACHE_ONLY': '0', 'FORCE_REBUILD_CACHE': '1',
        'FORCE_REBUILD_S1': '1', 'SENSITIVITY_INDEX': 'S1',
        'SENSITIVITY_SEED': '20261016', 'SENSITIVITY_RESAMPLES': '100',
        'SAVE_PDF': '1', 'MPLBACKEND': 'Agg',
        'MPLCONFIGDIR': str(output / 'matplotlib_config'), 'PYTHONNOUSERSITE': '1',
    })
    if number == 7:
        env['SEASONAL_CACHE_PATH'] = str(output / OUTPUT_NAMES[6] / 'intermediates' /
            'tda_rf_minus_tda_uf_four_panels_optimized_water_year_sep1_full10.pkl')
    if number == 4:
        env['PARETO_OBJECTIVE_SUMMARY'] = str(output / OUTPUT_NAMES[7] /
            'redistribution_policy_metrics_and_objectives.csv')
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default=str(Path(__file__).resolve().parent))
    parser.add_argument('--code-dir', default=None)
    parser.add_argument('--output-dir', default=None,
                        help='Must not already exist; every run starts from raw data.')
    parser.add_argument('--figures', type=int, nargs='+', choices=sorted(SCRIPTS),
                        default=sorted(SCRIPTS))
    parser.add_argument('--dry-run', action='store_true', help='Show the plan without running analysis.')
    args = parser.parse_args()
    root = Path(args.data_root).expanduser().resolve()
    # Data may be downloaded from Zenodo while this runner/code live in GitHub.
    repository = Path(__file__).resolve().parent
    default_code = repository / 'code' if (repository / 'code').is_dir() else repository
    code = Path(args.code_dir or str(default_code)).expanduser().resolve()
    output = Path(args.output_dir or str(root / ('reproduced_figures_' +
                  datetime.now().strftime('%Y%m%d_%H%M%S_%f')))).expanduser().resolve()
    if not root.is_dir():
        parser.error('Missing data root: ' + str(root))
    if output.exists():
        parser.error('Choose a new --output-dir so this run cannot reuse previous results.')
    figures = selected_figures(args.figures)
    for number in figures:
        script = code / SCRIPTS[number]
        if not script.is_file():
            parser.error('Missing figure script: ' + str(script))
        print('Fig. {}: {} -> {}'.format(number, script.name, output / OUTPUT_NAMES[number]), flush=True)
    print('Dependency order:', ' -> '.join(map(str, figures)), flush=True)
    if args.dry_run:
        print('Dry run: no analyses run and no outputs created.')
        return
    absent = [name for name in ['numpy', 'pandas', 'scipy', 'matplotlib', 'SALib', 'seaborn']
              if importlib.util.find_spec(name) is None]
    if absent:
        parser.error('Install the packaged requirements first. Missing: ' + ', '.join(absent))
    for directory in ['over_historical_data', 'resimulate_over_all', 'previous_over_all']:
        if not (root / directory).is_dir():
            parser.error('Missing raw-data directory: ' + str(root / directory))
    output.mkdir(parents=True, exist_ok=False)
    completed = []
    record = {'data_root': str(root), 'code_dir': str(code), 'python': sys.version,
              'executable': sys.executable, 'requested_figures': args.figures,
              'execution_order': figures, 'completed_figures': completed}
    for number in figures:
        env = stage_environment(root, output, number)
        if number == 7 and not Path(env['SEASONAL_CACHE_PATH']).is_file():
            raise RuntimeError('Fig. 6 did not produce the required seasonal curves.')
        if number == 4 and not Path(env['PARETO_OBJECTIVE_SUMMARY']).is_file():
            raise RuntimeError('Fig. 7 did not produce the required objective table.')
        stage = output / OUTPUT_NAMES[number]
        stage.mkdir(parents=True, exist_ok=False)
        command = [sys.executable, '-u', str(code / SCRIPTS[number])]
        with (stage / 'run.log').open('w', encoding='utf-8') as log:
            print('Running Fig. {}. Log: {}'.format(number, stage / 'run.log'), flush=True)
            log.write('Command: ' + repr(command) + '\n')
            log.write('Raw input root: ' + str(root) + '\n')
            log.flush()
            result = subprocess.run(command, cwd=str(root), env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            record['failed_figure'] = number
            (output / 'reproduction_run.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
            raise RuntimeError('Fig. {} failed. See {}'.format(number, stage / 'run.log'))
        completed.append(number)
        (output / 'reproduction_run.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print('Completed figures:', ', '.join(map(str, completed)), flush=True)
    print('Outputs:', output, flush=True)


if __name__ == '__main__':
    main()
