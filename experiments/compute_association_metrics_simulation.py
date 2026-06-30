"""
Post-process existing simulation results to compute and append new
association metrics (Pearson, correlation ratio, Theil's U, combined)
to each rep's metrics.json, then rebuild overall_summary.json.

Usage:
    python experiments/compute_association_metrics_simulation.py \
        --summary results/scenarios/merged/overall_summary.json \
        --scenarios-base-dir results/scenarios \
        --output results/scenarios/merged/overall_summary.json

The script:
1. Reads overall_summary.json
2. For each scenario / method / rep:
   a. Locates output_dir (e.g. results/scenarios/batch_.../scenario_.../method/rep_NNN)
   b. Loads test_data.npz (real) and synthetic_data.npz (synthetic)
   c. Computes association metrics
   d. Appends them to the in-memory rep dict AND to the rep's metrics.json
3. Saves updated overall_summary.json
"""

import argparse
import json
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.metrics import compute_association_metrics


def process_summary(summary_path: Path, scenarios_base_dir: Path, output_path: Path):
    with open(summary_path) as f:
        summary = json.load(f)

    results = summary['results']
    scenarios = list(results.keys())
    print(f'Scenarios: {len(scenarios)}')

    # Infer K_list from scenario name and DGP
    # We read it from the saved scenario_params.npz if available,
    # otherwise derive from a metrics.json that has it stored.
    # Actually K_list is in the config — easiest to read from synthetic_data shape.

    total     = 0
    succeeded = 0
    failed    = 0
    skipped   = 0

    for scenario_name, scenario_data in results.items():
        for method_name, reps in scenario_data.items():
            for rep_dict in reps:
                total += 1
                output_dir = Path(rep_dict['output_dir'])

                # Try to find the actual directory — may be relative to CWD
                # or relative to scenarios_base_dir
                candidate_dirs = [
                    output_dir,
                    scenarios_base_dir.parent / output_dir,
                    Path(output_dir),
                ]
                found_dir = None
                for d in candidate_dirs:
                    if d.exists():
                        found_dir = d
                        break

                if found_dir is None:
                    print(f'  SKIP (dir not found): {output_dir}')
                    skipped += 1
                    continue

                # Check if already computed
                if 'pearson_frobenius' in rep_dict.get('metrics', {}):
                    skipped += 1
                    continue

                # Load test data (real)
                test_npz = found_dir / 'test_data.npz'
                syn_npz  = found_dir / 'synthetic_data.npz'

                if not test_npz.exists() or not syn_npz.exists():
                    print(f'  SKIP (missing npz): {found_dir.name}')
                    skipped += 1
                    continue

                try:
                    test_data = np.load(test_npz, allow_pickle=True)
                    syn_data  = np.load(syn_npz,  allow_pickle=True)

                    X_real_cont = test_data['X_cont'].astype(np.float32)
                    X_real_cat  = test_data['X_cat'].astype(np.int32)
                    X_syn_cont  = syn_data['X_cont'].astype(np.float32)
                    X_syn_cat   = syn_data['X_cat'].astype(np.int32)

                    # Derive K_list from real categorical data
                    d_cat  = X_real_cat.shape[1]
                    K_list = [int(X_real_cat[:, j].max()) + 1
                              for j in range(d_cat)]

                    assoc = compute_association_metrics(
                        X_real_cont, X_real_cat,
                        X_syn_cont,  X_syn_cat,
                        K_list,
                    )

                    # Update in-memory rep dict
                    rep_dict['metrics'].update(assoc)

                    # Update metrics.json on disk
                    metrics_path = found_dir / 'metrics.json'
                    if metrics_path.exists():
                        with open(metrics_path) as f:
                            disk_metrics = json.load(f)
                        disk_metrics.update(assoc)
                        with open(metrics_path, 'w') as f:
                            json.dump(disk_metrics, f, indent=2)

                    succeeded += 1
                    if succeeded % 50 == 0:
                        print(f'  Progress: {succeeded} computed, '
                              f'{skipped} skipped, {failed} failed '
                              f'(total processed: {succeeded+skipped+failed}/{total})')

                except Exception as e:
                    print(f'  FAILED {found_dir}: {e}')
                    failed += 1

    print(f'\nDone: {succeeded} computed, {skipped} skipped, {failed} failed')

    # Save updated summary
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'Saved: {output_path}')


def main():
    parser = argparse.ArgumentParser(
        description='Post-process simulation results to add association metrics'
    )
    parser.add_argument('--summary',
                        default='results/scenarios/merged/overall_summary.json',
                        help='Path to overall_summary.json')
    parser.add_argument('--scenarios-base-dir',
                        default='results/scenarios',
                        help='Base directory containing batch_* folders')
    parser.add_argument('--output', default=None,
                        help='Output path for updated summary '
                             '(default: overwrite input)')
    args = parser.parse_args()

    summary_path      = Path(args.summary)
    scenarios_base    = Path(args.scenarios_base_dir)
    output_path       = Path(args.output) if args.output else summary_path

    print(f'Summary  : {summary_path}')
    print(f'Base dir : {scenarios_base}')
    print(f'Output   : {output_path}')
    print()

    process_summary(summary_path, scenarios_base, output_path)


if __name__ == '__main__':
    main()
