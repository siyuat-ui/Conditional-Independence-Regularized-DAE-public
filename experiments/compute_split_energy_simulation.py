"""
Post-process simulation results to compute split energy distances:
  - energy_distance_cont: energy distance on continuous features
  - energy_distance_cat:  energy distance on one-hot encoded categorical features

Reads existing test_data.npz and synthetic_data.npz from each rep directory,
updates metrics.json in place, then rebuilds overall_summary.json.

Usage:
    python experiments/compute_split_energy_simulation.py \
        --summary results/scenarios/merged/overall_summary_updated.json \
        --scenarios-base-dir results/scenarios \
        --output results/scenarios/merged/overall_summary_updated.json
"""

import argparse
import json
import numpy as np
from pathlib import Path
from scipy.spatial.distance import cdist
from sklearn.preprocessing import OneHotEncoder


def energy_distance(X_real: np.ndarray, X_syn: np.ndarray) -> float:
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


def process_summary(summary_path: Path, scenarios_base_dir: Path,
                    output_path: Path):
    with open(summary_path) as f:
        summary = json.load(f)

    results = summary['results']
    total = succeeded = skipped = failed = 0

    for scenario_name, scenario_data in results.items():
        for method_name, reps in scenario_data.items():
            for rep_dict in reps:
                total += 1
                output_dir = Path(rep_dict['output_dir'])

                # Resolve path
                found_dir = None
                for d in [output_dir, scenarios_base_dir.parent / output_dir]:
                    if d.exists():
                        found_dir = d
                        break
                if found_dir is None:
                    skipped += 1
                    continue

                # Skip if already computed
                if 'energy_distance_cont' in rep_dict.get('metrics', {}):
                    skipped += 1
                    continue

                test_npz = found_dir / 'test_data.npz'
                syn_npz  = found_dir / 'synthetic_data.npz'
                if not test_npz.exists() or not syn_npz.exists():
                    skipped += 1
                    continue

                try:
                    test_data = np.load(test_npz, allow_pickle=True)
                    syn_data  = np.load(syn_npz,  allow_pickle=True)

                    X_real_cont  = test_data['X_cont'].astype(np.float32)
                    X_real_cat   = test_data['X_cat'].astype(np.int32)
                    X_syn_cont   = syn_data['X_cont'].astype(np.float32)
                    X_syn_cat    = syn_data['X_cat'].astype(np.int32)

                    d_cat  = X_real_cat.shape[1]
                    K_list = [int(X_real_cat[:, j].max()) + 1
                              for j in range(d_cat)]

                    X_real_oh = one_hot(X_real_cat, K_list)
                    X_syn_oh  = one_hot(X_syn_cat,  K_list)

                    ed_cont = energy_distance(X_real_cont, X_syn_cont)
                    ed_cat  = energy_distance(X_real_oh,   X_syn_oh)

                    rep_dict['metrics']['energy_distance_cont'] = ed_cont
                    rep_dict['metrics']['energy_distance_cat']  = ed_cat

                    # Update metrics.json on disk
                    metrics_path = found_dir / 'metrics.json'
                    if metrics_path.exists():
                        with open(metrics_path) as f:
                            disk_m = json.load(f)
                        disk_m['energy_distance_cont'] = ed_cont
                        disk_m['energy_distance_cat']  = ed_cat
                        with open(metrics_path, 'w') as f:
                            json.dump(disk_m, f, indent=2)

                    succeeded += 1
                    if succeeded % 100 == 0:
                        print(f'  {succeeded} computed, {skipped} skipped, '
                              f'{failed} failed  ({succeeded+skipped+failed}'
                              f'/{total})')

                except Exception as e:
                    print(f'  FAILED {found_dir}: {e}')
                    failed += 1

    print(f'\nDone: {succeeded} computed, {skipped} skipped, {failed} failed')

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'Saved: {output_path}')


def main():
    parser = argparse.ArgumentParser(
        description='Compute split energy distances for simulation results'
    )
    parser.add_argument('--summary',
                        default='results/scenarios/merged/overall_summary_updated.json')
    parser.add_argument('--scenarios-base-dir',
                        default='results/scenarios')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()

    summary_path   = Path(args.summary)
    scenarios_base = Path(args.scenarios_base_dir)
    output_path    = Path(args.output) if args.output else summary_path

    process_summary(summary_path, scenarios_base, output_path)


if __name__ == '__main__':
    main()
