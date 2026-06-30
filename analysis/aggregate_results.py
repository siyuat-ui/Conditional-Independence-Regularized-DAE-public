"""
Aggregate per-rep metrics into summary.json.
Reads from rep_NNN/{method}/metrics.json.
Includes metrics, best_lambda_cind (for dpa_ci), status, and time_s if present.

Usage:
    python experiments/aggregate_results.py \
        --results-dir results/adult_comparison \
        --config experiments/configs/adult_dpa.yaml
"""

import argparse
import json
import numpy as np
from pathlib import Path
import yaml


ALL_METHODS = ['dpa_ci', 'dpa_no_ci', 'ae', 'vae', 'shen_single',
               'tabsyn', 'goggle']

KEY_METRICS = [
    'energy_distance',
    'relative_frobenius',
    'ks_ks_statistics_mean',
    'categorical_tv_distance_mean',
    'pearson_frobenius',
    'pearson_relative_frobenius',
    'correlation_ratio_frobenius',
    'correlation_ratio_relative_frobenius',
    'theils_u_frobenius',
    'theils_u_relative_frobenius',
    'combined_assoc_frobenius',
    'combined_assoc_relative_frobenius',
    'energy_distance_cont',
    'energy_distance_cat',
]

# Fields to carry through from the method subdir metrics.json
EXTRA_FIELDS = ['status', 'time_s', 'best_lambda_cind',
                'renorm_lambda_cont', 'renorm_lambda_cat', 'renorm_lambda_cind']


def aggregate(results_dir: Path, config_path: Path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    n_reps     = cfg['n_reps']
    start_seed = cfg['start_seed']

    all_results = []

    for rep in range(n_reps):
        rep_dir = results_dir / f'rep_{rep:03d}'
        seed    = start_seed + rep

        if not rep_dir.exists():
            print(f'  rep_{rep:03d}: directory not found, skipping')
            continue

        rep_result = {'rep': rep, 'seed': seed}

        # Read top-level rep metrics.json for n_train, n_test, best_lambda_cind
        top_path = rep_dir / 'metrics.json'
        if top_path.exists():
            with open(top_path) as f:
                top = json.load(f)
            for k in ['n_train', 'n_test', 'best_lambda_cind']:
                if k in top:
                    rep_result[k] = top[k]

        for method in ALL_METHODS:
            p = rep_dir / method / 'metrics.json'
            if not p.exists():
                continue

            with open(p) as f:
                raw = json.load(f)

            # Separate metrics from extra fields
            # raw may be flat (all keys at top level) or nested under 'metrics'
            if 'metrics' in raw and isinstance(raw['metrics'], dict):
                metrics = raw['metrics']
                extra   = {k: raw[k] for k in EXTRA_FIELDS if k in raw}
            else:
                metrics = {k: raw[k] for k in KEY_METRICS if k in raw}
                extra   = {k: raw[k] for k in EXTRA_FIELDS if k in raw}

            if not metrics:
                continue

            entry = {'metrics': metrics}
            entry.update(extra)

            # best_lambda_cind from subdir takes priority for dpa_ci
            if method == 'dpa_ci' and 'best_lambda_cind' in entry:
                rep_result['best_lambda_cind'] = entry['best_lambda_cind']

            rep_result[method] = entry

        found = [m for m in ALL_METHODS if m in rep_result]
        print(f'  rep_{rep:03d}: {found}')
        all_results.append(rep_result)

    print(f'\nLoaded {len(all_results)} / {n_reps} reps')

    summary = {
        'n_reps':           n_reps,
        'n_reps_found':     len(all_results),
        'train_frac':       cfg['train_frac'],
        'val_frac':         cfg.get('val_frac', 0.2),
        'start_seed':       start_seed,
        'd_latent':         cfg['model']['d_latent'],
        'lambda_cind_grid': cfg.get('lambda_cind_grid', []),
        'results':          all_results,
    }

    print('\n' + '=' * 80)
    print('SUMMARY')
    print('=' * 80)

    for method in ALL_METHODS:
        method_reps = [r for r in all_results
                       if method in r
                       and isinstance(r[method].get('metrics'), dict)
                       and r[method]['metrics']]
        if not method_reps:
            continue

        print(f'\n{method} ({len(method_reps)} reps):')
        for metric in KEY_METRICS:
            vals = []
            for r in method_reps:
                v = r[method]['metrics'].get(metric)
                if v is not None:
                    try:
                        fv = float(v)
                        if np.isfinite(fv):
                            vals.append(fv)
                    except (TypeError, ValueError):
                        pass
            if not vals:
                continue
            mean = float(np.mean(vals))
            std  = float(np.std(vals, ddof=1)) if len(vals) > 1 else float('nan')
            summary[f'{method}_{metric}_mean'] = mean
            summary[f'{method}_{metric}_std']  = std
            print(f'  {metric:<45}: {mean:.6f} +/- {std:.6f}  (n={len(vals)})')

    summary_path = results_dir / 'summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'\nSaved: {summary_path}')


def main():
    parser = argparse.ArgumentParser(
        description='Aggregate per-rep metrics into summary.json'
    )
    parser.add_argument('--results-dir', required=True)
    parser.add_argument('--config',      required=True)
    args = parser.parse_args()
    aggregate(Path(args.results_dir), Path(args.config))


if __name__ == '__main__':
    main()
