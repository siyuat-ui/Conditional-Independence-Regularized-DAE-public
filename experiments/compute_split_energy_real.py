"""
Post-process real data results to compute split energy distances:
  - energy_distance_cont: energy distance on continuous features (raw scale)
  - energy_distance_cat:  energy distance on one-hot encoded categorical features

Reads:  rep_NNN/test_data.npz
        rep_NNN/{method}/synthetic_data.npz
        rep_NNN/{method}/metrics.json

Writes: rep_NNN/{method}/metrics.json  (updated in place)
        summary.json                    (rebuilt)

Usage:
    python experiments/compute_split_energy_real.py \
        --results-dir results/adult_comparison \
        --config experiments/configs/adult_dpa.yaml
"""

import argparse
import json
import numpy as np
from pathlib import Path
from scipy.spatial.distance import cdist
from sklearn.preprocessing import OneHotEncoder
import yaml


ALL_METHODS = ['dpa_ci', 'dpa_no_ci', 'ae', 'vae', 'shen_single',
               'tabsyn', 'goggle']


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


def compute(results_dir: Path, config_path: Path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    n_reps     = cfg['n_reps']
    start_seed = cfg['start_seed']

    succeeded = 0
    skipped   = 0
    failed    = 0

    for rep in range(n_reps):
        rep_dir  = results_dir / f'rep_{rep:03d}'
        test_npz = rep_dir / 'test.npz'

        if not rep_dir.exists() or not test_npz.exists():
            skipped += 1
            continue

        test_data = np.load(test_npz, allow_pickle=True)
        X_real_cont = test_data['X_cont_raw'].astype(np.float32)
        X_real_cat  = test_data['X_cat'].astype(np.int32)
        K_list      = cfg['dataset']['K_list']

        X_real_cat_oh = one_hot(X_real_cat, K_list)

        for method in ALL_METHODS:
            syn_npz      = rep_dir / method / 'synthetic_data.npz'
            metrics_path = rep_dir / method / 'metrics.json'

            if not syn_npz.exists() or not metrics_path.exists():
                continue

            # Skip if already computed
            with open(metrics_path) as f:
                m = json.load(f)
            if 'energy_distance_cont' in m:
                skipped += 1
                continue

            try:
                syn_data    = np.load(syn_npz, allow_pickle=True)
                X_syn_cont  = syn_data['X_cont_raw'].astype(np.float32)
                X_syn_cat   = syn_data['X_cat'].astype(np.int32)
                X_syn_cat_oh = one_hot(X_syn_cat, K_list)

                ed_cont = energy_distance(X_real_cont,    X_syn_cont)
                ed_cat  = energy_distance(X_real_cat_oh,  X_syn_cat_oh)

                m['energy_distance_cont'] = ed_cont
                m['energy_distance_cat']  = ed_cat

                with open(metrics_path, 'w') as f:
                    json.dump(m, f, indent=2)

                succeeded += 1
                if succeeded % 20 == 0:
                    print(f'  {succeeded} computed, {skipped} skipped, '
                          f'{failed} failed')

            except Exception as e:
                print(f'  FAILED rep_{rep:03d}/{method}: {e}')
                failed += 1

    print(f'\nDone: {succeeded} computed, {skipped} skipped, {failed} failed')


def main():
    parser = argparse.ArgumentParser(
        description='Compute split energy distances for real data results'
    )
    parser.add_argument('--results-dir', required=True)
    parser.add_argument('--config',      required=True)
    args = parser.parse_args()
    compute(Path(args.results_dir), Path(args.config))


if __name__ == '__main__':
    main()
