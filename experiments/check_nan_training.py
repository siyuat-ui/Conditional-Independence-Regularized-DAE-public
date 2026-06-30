"""
Check which rep_NNN/{method}/training_history.json files contain NaN values.

Usage:
    python experiments/check_nan_training.py \
        --results-dir results/adult_comparison_30

    # Check a specific method only
    python experiments/check_nan_training.py \
        --results-dir results/adult_comparison_30 \
        --method dpa_ci
"""

import argparse
import json
import math
from pathlib import Path


ALL_METHODS = ['dpa_ci', 'dpa_no_ci', 'ae', 'vae', 'shen_single',
               'tabsyn', 'goggle']


def check_nan(results_dir: Path, methods: list):
    summary = {m: {'nan': [], 'ok': [], 'missing': []} for m in methods}

    print(f'{"Rep":<12}', end='')
    for m in methods:
        print(f'{m:<15}', end='')
    print()
    print('-' * (12 + 15 * len(methods)))

    for rep_dir in sorted(results_dir.glob('rep_*')):
        print(f'{rep_dir.name:<12}', end='')
        for method in methods:
            history_path = rep_dir / method / 'training_history.json'

            if not history_path.exists():
                summary[method]['missing'].append(rep_dir.name)
                print(f'{"missing":<15}', end='')
                continue

            with open(history_path) as f:
                history = json.load(f)

            # Check all loss keys present in this history for NaN or Infinity
            bad_epochs = []
            bad_key    = None
            for key, vals in history.items():
                if not isinstance(vals, list):
                    continue
                bad = [i for i, v in enumerate(vals)
                       if v is None or (isinstance(v, float) and
                          (math.isnan(v) or math.isinf(v)))]
                if bad and (not bad_epochs or bad[0] < bad_epochs[0]):
                    bad_epochs = bad
                    bad_key    = key

            if bad_epochs:
                summary[method]['nan'].append(rep_dir.name)
                label = f'NaN/Inf@{bad_epochs[0]}({bad_key})'
                print(f'{label:<15}', end='')
            else:
                summary[method]['ok'].append(rep_dir.name)
                print(f'{"ok":<15}', end='')
        print()

    print(f'\n{"=" * 60}')
    print(f'Summary ({results_dir.name}):')
    print(f'{"=" * 60}')
    print(f'{"Method":<15} {"OK":>5} {"NaN/Inf":>8} {"Missing":>8}')
    print(f'{"-" * 40}')
    for method in methods:
        s = summary[method]
        nan_list = s['nan']
        print(f'{method:<15} {len(s["ok"]):>5} {len(nan_list):>5} '
              f'{len(s["missing"]):>8}', end='')
        if nan_list:
            print(f'   NaN/Inf reps: {nan_list}', end='')
        print()


def main():
    parser = argparse.ArgumentParser(
        description='Find training_history.json files containing NaN'
    )
    parser.add_argument('--results-dir', required=True,
                        help='e.g. results/adult_comparison_30')
    parser.add_argument('--method', default=None,
                        help='Check a single method only (default: all methods)')
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        print(f'ERROR: {results_dir} does not exist')
        return

    methods = [args.method] if args.method else ALL_METHODS

    print(f'Checking {results_dir} for methods: {methods}\n')
    check_nan(results_dir, methods)


if __name__ == '__main__':
    main()
