"""
Plot sensitivity analysis results: lambda_cind vs metrics.

Style consistent with plot_scenarios.py (simulation visualization conventions).

For each scenario (K, d_z) and each metric:
  - Line plot with lambda_cind on x-axis (evenly spaced, linear)
  - Mean ± SE across reps, with signed log10 transform on y-axis
  - Saved to results_dir/plots/

Usage:
    python analysis/plot_sensitivity_scenarios.py \
        --results-dir results/sensitivity_scenarios \
        --config experiments/configs/sensitivity_scenarios.yaml

    python analysis/plot_sensitivity_scenarios.py \
        --results-dir results/sensitivity_scenarios_test \
        --config experiments/configs/sensitivity_scenarios_test.yaml \
        --n-reps 2
"""

import argparse
import json
import sys
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import yaml

matplotlib.rcParams.update({
    'font.size': 13,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
})
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('husl')

# ============================================================================
# Metric configuration — consistent with plot_scenarios.py
# ============================================================================

LOG_SCALE_METRICS = {
    'relative_frobenius',
    'energy_distance',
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
}

METRIC_TITLES = {
    'energy_distance':                       'Energy Distance',
    'relative_frobenius':                    'Relative Frobenius Norm',
    'ks_ks_statistics_mean':                 'KS Statistic',
    'categorical_tv_distance_mean':          'Categorical TV Distance',
    'pearson_frobenius':                     'Pearson Frobenius',
    'pearson_relative_frobenius':            'Pearson Relative Frobenius',
    'correlation_ratio_frobenius':           'Corr. Ratio Frobenius',
    'correlation_ratio_relative_frobenius':  'Corr. Ratio Rel. Frobenius',
    'theils_u_frobenius':                    "Theil's U Frobenius",
    'theils_u_relative_frobenius':           "Theil's U Rel. Frobenius",
    'combined_assoc_frobenius':              'Combined Assoc. Frobenius',
    'combined_assoc_relative_frobenius':     'Combined Assoc. Rel. Frobenius',
    'energy_distance_cont':                  'Energy Distance (Numerical)',
    'energy_distance_cat':                   'Energy Distance (Categorical)',
}

YLABEL_SHORT = {
    'energy_distance':                       'Energy Dist.',
    'relative_frobenius':                    'RF Norm',
    'ks_ks_statistics_mean':                 'KS',
    'categorical_tv_distance_mean':          'TV',
    'pearson_frobenius':                     'Pearson Frob.',
    'pearson_relative_frobenius':            'Pearson RF',
    'correlation_ratio_frobenius':           'Corr. Ratio Frob.',
    'correlation_ratio_relative_frobenius':  'Corr. Ratio RF',
    'theils_u_frobenius':                    "Theil's U Frob.",
    'theils_u_relative_frobenius':           "Theil's U RF",
    'combined_assoc_frobenius':              'Comb. Assoc. Frob.',
    'combined_assoc_relative_frobenius':     'Comb. Assoc. RF',
    'energy_distance_cont':                  'Energy Dist. (Num.)',
    'energy_distance_cat':                   'Energy Dist. (Cat.)',
}

DEFAULT_METRICS = list(METRIC_TITLES.keys())


def apply_signed_log(values):
    """Signed log10 transform — consistent with plot_scenarios.py."""
    return np.sign(values) * np.log10(np.abs(values) + 1e-10)


def ylabel_str(metric_key: str) -> str:
    short = YLABEL_SHORT.get(metric_key, metric_key.replace('_', ' ').title())
    if metric_key in LOG_SCALE_METRICS:
        return short + ' (log10)'
    return short


# ============================================================================
# Load results
# ============================================================================

def load_scenario_results(results_dir: Path, K: int, d_z: int,
                           lambda_grid: list, n_reps: int) -> dict:
    """Returns {lambda_val -> list of metric dicts (one per rep)}."""
    scenario_dir = results_dir / f'K{K}_dz{d_z}'
    data = {lci: [] for lci in lambda_grid}

    for rep_idx in range(n_reps):
        rep_dir = scenario_dir / f'rep_{rep_idx:03d}'
        for lci in lambda_grid:
            lci_str      = f'{lci:.2f}'
            metrics_path = rep_dir / f'lambda_{lci_str}' / 'metrics.json'
            if not metrics_path.exists():
                continue
            with open(metrics_path) as f:
                m = json.load(f)
            data[lci].append(m)

    return data


# ============================================================================
# Plot one metric for one scenario
# ============================================================================

def plot_sensitivity_metric(
    data: dict,
    metric_key: str,
    lambda_grid: list,
    output_path: Path,
    scenario_title: str,
):
    use_log = metric_key in LOG_SCALE_METRICS
    title   = METRIC_TITLES.get(metric_key,
                                metric_key.replace('_', ' ').title())

    xs    = []
    means = []
    ses   = []

    for lci in lambda_grid:
        vals = [m[metric_key] for m in data[lci]
                if metric_key in m and m[metric_key] is not None
                and np.isfinite(m[metric_key])]
        if not vals:
            continue
        arr = np.array(vals, dtype=float)
        if use_log:
            arr = apply_signed_log(arr)
        xs.append(lci)
        means.append(arr.mean())
        ses.append(arr.std(ddof=1) / np.sqrt(len(arr)) if len(arr) > 1 else 0.0)

    if not xs:
        return

    lambda_labels = [str(x) for x in xs]
    pos   = np.arange(len(xs))   # equally spaced integer positions
    means = np.array(means)
    ses   = np.array(ses)

    fig, ax = plt.subplots(figsize=(7, 5))

    color = sns.color_palette('husl', 1)[0]
    ax.plot(pos, means, 'o-', color=color, linewidth=2, markersize=7)
    ax.fill_between(pos, means - ses, means + ses,
                    alpha=0.2, color=color)

    ax.set_xticks(pos)
    ax.set_xticklabels(lambda_labels, fontsize=12)
    ax.set_xlabel(r'$\lambda_{\mathrm{CInd}}$', fontsize=15, fontweight='bold')
    ax.set_ylabel(ylabel_str(metric_key), fontsize=15, fontweight='bold')
    ax.set_title(f'{scenario_title}\n{title}',
                 fontsize=16, fontweight='bold')
    ax.tick_params(axis='y', which='major', labelsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


# ============================================================================
# Plot all scenarios and metrics
# ============================================================================

def plot_all(results_dir: Path, cfg: dict, n_reps_override: int = None):
    K_values    = cfg['scenarios']['K_values']
    d_z_values  = cfg['scenarios']['d_z_values']
    lambda_grid = cfg['lambda_cind_grid']
    n_reps      = n_reps_override or cfg['n_reps']

    output_dir = results_dir / 'plots'
    output_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for K in K_values:
        for d_z in d_z_values:
            scenario_title = f'K={K}, $d_z$={d_z}'
            print(f'\nPlotting scenario K={K} d_z={d_z}...')
            data = load_scenario_results(
                results_dir, K, d_z, lambda_grid, n_reps)

            n_found = sum(len(v) for v in data.values())
            if n_found == 0:
                print(f'  No results found, skipping.')
                continue

            for metric_key in DEFAULT_METRICS:
                fname = f'sensitivity_K{K}_dz{d_z}_{metric_key}.png'
                plot_sensitivity_metric(
                    data, metric_key, lambda_grid,
                    output_dir / fname,
                    scenario_title,
                )
                total += 1

    print(f'\nSaved {total} plots to {output_dir}')


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Plot sensitivity analysis: lambda_cind vs metrics'
    )
    parser.add_argument('--results-dir', required=True)
    parser.add_argument('--config',      required=True)
    parser.add_argument('--n-reps',      type=int, default=None,
                        help='Override n_reps from config')
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    plot_all(results_dir, cfg, n_reps_override=args.n_reps)


if __name__ == '__main__':
    main()
