"""
Recompute standardized energy distances for simulation results.

Overwrites `energy_distance` (joint) and `energy_distance_cont` (continuous only)
in each rep's metrics.json, using continuous features standardized by training-set
col_means / col_stds.  `energy_distance_cat` is left untouched.

Convention (mirrors real-data full_metrics):
  - energy_distance_cont : energy distance on standardized continuous features only
  - energy_distance      : energy distance on [X_cont_std || one_hot(X_cat)]

Training data  : {output_dir}/training_data.npz   (X_cont, X_cat)
Test data      : {output_dir}/test_data.npz        (X_cont, X_cat)
Synthetic data : {output_dir}/synthetic_data.npz  (X_cont, X_cat)

Usage:
    python recompute_energy_distance_simulation.py \
        --summary results/scenarios/merged/overall_summary.json

    # write to a different file instead of overwriting:
    python recompute_energy_distance_simulation.py \
        --summary results/scenarios/merged/overall_summary.json \
        --output  results/scenarios/merged/overall_summary_std_ed.json
"""

import argparse
import json
import numpy as np
from pathlib import Path
from scipy.spatial.distance import cdist
from sklearn.preprocessing import OneHotEncoder


# ============================================================================
# Helpers
# ============================================================================

def energy_distance(X_real: np.ndarray, X_syn: np.ndarray) -> float:
    """V-statistic energy distance (non-negative by construction)."""
    cross = cdist(X_real, X_syn, metric='euclidean').mean()
    real  = cdist(X_real, X_real, metric='euclidean').mean()
    syn   = cdist(X_syn,  X_syn,  metric='euclidean').mean()
    return float(max(0.0, 2 * cross - real - syn))


def one_hot(X_cat: np.ndarray, K_list: list) -> np.ndarray:
    enc = OneHotEncoder(
        categories=[range(k) for k in K_list],
        sparse_output=False,
        handle_unknown='ignore',
    )
    enc.fit(X_cat)
    return enc.transform(X_cat).astype(np.float32)


def fit_scaler(X_cont: np.ndarray):
    col_means = X_cont.mean(axis=0).astype(np.float32)
    col_stds  = np.maximum(X_cont.std(axis=0), 1e-8).astype(np.float32)
    return col_means, col_stds


def standardize(X_cont: np.ndarray, col_means, col_stds) -> np.ndarray:
    return ((X_cont - col_means) / col_stds).astype(np.float32)


# ============================================================================
# Main processing
# ============================================================================

def process_summary(summary_path: Path, output_path: Path):
    with open(summary_path) as f:
        summary = json.load(f)

    results   = summary['results']
    total     = 0
    succeeded = 0
    skipped   = 0
    failed    = 0

    for scenario_name, scenario_data in results.items():
        for method_name, reps in scenario_data.items():
            for rep_dict in reps:
                total += 1
                output_dir = Path(rep_dict['output_dir'])

                # ---- locate directory ----
                found_dir = None
                for candidate in [output_dir,
                                   summary_path.parent.parent / output_dir,
                                   Path(output_dir)]:
                    if candidate.exists():
                        found_dir = candidate
                        break

                if found_dir is None:
                    print(f'  SKIP (dir not found): {output_dir}')
                    skipped += 1
                    continue

                train_npz = found_dir / 'training_data.npz'
                test_npz  = found_dir / 'test_data.npz'
                syn_npz   = found_dir / 'synthetic_data.npz'

                if not train_npz.exists():
                    print(f'  SKIP (no training_data.npz): {found_dir.name}')
                    skipped += 1
                    continue
                if not test_npz.exists():
                    print(f'  SKIP (no test_data.npz): {found_dir.name}')
                    skipped += 1
                    continue
                if not syn_npz.exists():
                    print(f'  SKIP (no synthetic_data.npz): {found_dir.name}')
                    skipped += 1
                    continue

                try:
                    train_data = np.load(train_npz, allow_pickle=True)
                    test_data  = np.load(test_npz,  allow_pickle=True)
                    syn_data   = np.load(syn_npz,   allow_pickle=True)

                    X_train_cont = train_data['X_cont'].astype(np.float32)
                    X_test_cont  = test_data['X_cont'].astype(np.float32)
                    X_test_cat   = test_data['X_cat'].astype(np.int32)
                    X_syn_cont   = syn_data['X_cont'].astype(np.float32)
                    X_syn_cat    = syn_data['X_cat'].astype(np.int32)

                    # Derive K_list from test categorical data
                    d_cat  = X_test_cat.shape[1]
                    K_list = [int(X_test_cat[:, j].max()) + 1
                              for j in range(d_cat)]

                    # Fit scaler on training continuous features
                    col_means, col_stds = fit_scaler(X_train_cont)

                    # Standardize
                    X_test_std = standardize(X_test_cont, col_means, col_stds)
                    X_syn_std  = standardize(X_syn_cont,  col_means, col_stds)

                    # One-hot encode categoricals
                    X_test_oh = one_hot(X_test_cat, K_list)
                    X_syn_oh  = one_hot(X_syn_cat,  K_list)

                    # energy_distance_cont : standardized continuous only
                    ed_cont = energy_distance(X_test_std, X_syn_std)

                    # energy_distance (joint): [std_cont || one_hot_cat]
                    X_test_joint = np.hstack([X_test_std, X_test_oh])
                    X_syn_joint  = np.hstack([X_syn_std,  X_syn_oh])
                    ed_joint     = energy_distance(X_test_joint, X_syn_joint)

                    # ---- update in-memory rep dict ----
                    metrics = rep_dict.get('metrics', {})
                    metrics['energy_distance']      = ed_joint
                    metrics['energy_distance_cont'] = ed_cont
                    rep_dict['metrics'] = metrics

                    # ---- update metrics.json on disk ----
                    metrics_path = found_dir / 'metrics.json'
                    if metrics_path.exists():
                        with open(metrics_path) as f:
                            disk_metrics = json.load(f)
                        disk_metrics['energy_distance']      = ed_joint
                        disk_metrics['energy_distance_cont'] = ed_cont
                        with open(metrics_path, 'w') as f:
                            json.dump(disk_metrics, f, indent=2)

                    succeeded += 1
                    if succeeded % 100 == 0:
                        print(f'  Progress: {succeeded} computed, '
                              f'{skipped} skipped, {failed} failed '
                              f'({succeeded + skipped + failed}/{total})')

                except Exception as e:
                    print(f'  FAILED {found_dir}: {e}')
                    failed += 1

    print(f'\nDone: {succeeded} computed, {skipped} skipped, {failed} failed '
          f'(total={total})')

    # ---- save updated summary ----
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'Saved: {output_path}')


# ============================================================================
# Entry point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Recompute standardized energy distances for simulation results'
    )
    parser.add_argument(
        '--summary',
        required=True,
        help='Path to overall_summary.json '
             '(e.g. results/scenarios/merged/overall_summary.json)'
    )
    parser.add_argument(
        '--output',
        default=None,
        help='Output path for updated summary '
             '(default: overwrite --summary in place)'
    )
    args = parser.parse_args()

    summary_path = Path(args.summary)
    output_path  = Path(args.output) if args.output else summary_path

    print(f'Summary : {summary_path}')
    print(f'Output  : {output_path}')
    print()

    process_summary(summary_path, output_path)


if __name__ == '__main__':
    main()
