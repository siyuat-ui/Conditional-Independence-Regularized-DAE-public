"""
Re-plot real-data comparison figures with DDPM added as a new method.

Reads:
  - {dataset}_comparison_final/summary.json   (dpa_ci, dpa_no_ci, ae, vae, shen_single)
  - {dataset}_ddpm/rep_NNN/metrics.json        (ddpm)

Produces one PNG per metric per dataset, e.g.:
  categorical_tv_distance_mean_adult.png

All outputs go to results/real_comparison_with_ddpm/plots/

Usage:
    python analysis/plot_real_data_with_ddpm.py \\
        --comparison-dirs results/adult_comparison_final \\
                          results/insurance_comparison_final \\
                          results/shoppers_comparison_final \\
                          results/pm25_comparison_final \\
        --ddpm-dirs       results/adult_ddpm \\
                          results/insurance_ddpm \\
                          results/shoppers_ddpm \\
                          results/pm25_ddpm \\
        --output-dir      results/real_comparison_with_ddpm/plots
"""

import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams.update({
    'font.size':        13,
    'axes.titlesize':   16,
    'axes.labelsize':   14,
    'xtick.labelsize':  14,
    'ytick.labelsize':  14,
    'legend.fontsize':  12,
})
import seaborn as sns
from pathlib import Path

plt.style.use('seaborn-v0_8-whitegrid')

# ============================================================================
# Constants
# ============================================================================

METHOD_ORDER = [
    'dpa_ci', 'dpa_no_ci', 'ae', 'vae', 'shen_single', 'ddpm'
]

METHOD_LABELS = {
    'dpa_ci':      'CI-Reg',
    'dpa_no_ci':   'CI-Reg-0',
    'ae':          'AE',
    'vae':         'VAE',
    'shen_single': 'DPA',
    'ddpm':        'DDPM',
}

PALETTE = {
    'dpa_ci':      '#4878CF',
    'dpa_no_ci':   '#6ACC65',
    'ae':          '#D65F5F',
    'vae':         '#B47CC7',
    'shen_single': '#C4AD66',
    'ddpm':        '#E36F4E',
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

METRICS = [
    ('energy_distance',                      'Energy Distance'),
    ('relative_frobenius',                   'Relative Frobenius Norm'),
    ('ks_ks_statistics_mean',                'KS Statistic'),
    ('categorical_tv_distance_mean',         'Categorical TV Distance'),
    ('pearson_frobenius',                    'Pearson Frobenius'),
    ('pearson_relative_frobenius',           'Pearson Relative Frobenius'),
    ('correlation_ratio_frobenius',          'Corr. Ratio Frobenius'),
    ('correlation_ratio_relative_frobenius', 'Corr. Ratio Rel. Frobenius'),
    ('theils_u_frobenius',                   "Theil's U Frobenius"),
    ('theils_u_relative_frobenius',          "Theil's U Rel. Frobenius"),
    ('combined_assoc_frobenius',             'Combined Assoc. Frobenius'),
    ('combined_assoc_relative_frobenius',    'Combined Assoc. Rel. Frobenius'),
    ('energy_distance_cont',                 'Energy Distance (Numerical)'),
    ('energy_distance_cat',                  'Energy Distance (Categorical)'),
]

EXISTING_METHODS = ['dpa_ci', 'dpa_no_ci', 'ae', 'vae', 'shen_single']


# ============================================================================
# Data loading
# ============================================================================

def load_existing(comparison_dir: Path) -> pd.DataFrame:
    """Load existing methods from summary.json."""
    summary_path = comparison_dir / 'summary.json'
    if not summary_path.exists():
        raise FileNotFoundError(f'summary.json not found in {comparison_dir}')

    with open(summary_path) as f:
        summary = json.load(f)

    rows = []
    for rep_result in summary['results']:
        rep = rep_result['rep']
        for method in EXISTING_METHODS:
            r = rep_result.get(method, {})
            if not isinstance(r, dict):
                continue
            m = r.get('metrics', {})
            if not m:
                continue
            row = {'rep': rep, 'method': method,
                   'method_label': METHOD_LABELS[method]}
            for metric_key, _ in METRICS:
                row[metric_key] = m.get(metric_key, np.nan)
            rows.append(row)

    return pd.DataFrame(rows)


def load_ddpm(ddpm_dir: Path) -> pd.DataFrame:
    """Load DDPM results from per-rep metrics.json files."""
    rows = []
    for rep_dir in sorted(ddpm_dir.glob('rep_*')):
        metrics_path = rep_dir / 'metrics.json'
        if not metrics_path.exists():
            continue
        rep_idx = int(rep_dir.name.split('_')[1])
        with open(metrics_path) as f:
            m = json.load(f)
        row = {'rep': rep_idx, 'method': 'ddpm',
               'method_label': 'DDPM'}
        for metric_key, _ in METRICS:
            row[metric_key] = m.get(metric_key, np.nan)
        rows.append(row)

    df = pd.DataFrame(rows)
    print(f'  DDPM: loaded {len(df)} reps from {ddpm_dir}')
    return df


def load_dataset(comparison_dir: Path, ddpm_dir: Path,
                 dataset_name: str) -> pd.DataFrame:
    """Load and combine existing + DDPM results for one dataset."""
    print(f'\nLoading {dataset_name}...')
    df_existing = load_existing(comparison_dir)
    df_ddpm     = load_ddpm(ddpm_dir)
    df          = pd.concat([df_existing, df_ddpm], ignore_index=True)
    counts      = df['method'].value_counts().to_dict()
    print(f'  Combined: {counts}')
    return df


# ============================================================================
# Plotting
# ============================================================================

def plot_single_metric(df: pd.DataFrame, metric_key: str, metric_title: str,
                       output_path: Path, title: str):
    """Box plot for one metric, one dataset."""
    sub = df[['method', 'method_label', metric_key]].dropna()

    order  = [METHOD_LABELS[m] for m in METHOD_ORDER
              if METHOD_LABELS[m] in sub['method_label'].values]
    colors = [PALETTE[m] for m in METHOD_ORDER
              if METHOD_LABELS[m] in sub['method_label'].values]

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.boxplot(
        data=sub, x='method_label', y=metric_key,
        order=order, hue='method_label', hue_order=order,
        palette=colors, ax=ax, legend=False, width=0.5,
    )

    ax.set_title(metric_title, fontsize=16, fontweight='bold')
    from matplotlib.ticker import FixedLocator, MaxNLocator
    ax.xaxis.set_major_locator(FixedLocator(ax.get_xticks()))
    ax.set_xticklabels(ax.get_xticklabels(), fontsize=14, fontweight='bold')
    ax.set_xlabel('')
    ylabel = YLABEL_SHORT.get(metric_key, metric_title)
    ax.set_ylabel(ylabel, fontsize=14, fontweight='bold')
    ax.yaxis.set_major_locator(MaxNLocator(nbins=8))
    ax.tick_params(axis='x', labelsize=14, rotation=30)
    ax.tick_params(axis='y', which='major', labelsize=14)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha='right')
    ax.grid(True, alpha=0.35, axis='y', which='major')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {output_path.name}')


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Plot real-data comparison with DDPM for all 4 datasets'
    )
    parser.add_argument('--comparison-dirs', nargs='+', required=True,
                        help='Paths to {dataset}_comparison_final directories')
    parser.add_argument('--ddpm-dirs', nargs='+', required=True,
                        help='Paths to {dataset}_ddpm directories')
    parser.add_argument('--output-dir',
                        default='results/real_comparison_with_ddpm/plots')
    args = parser.parse_args()

    if len(args.comparison_dirs) != len(args.ddpm_dirs):
        raise ValueError('--comparison-dirs and --ddpm-dirs must have '
                         'the same number of entries')

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for comp_dir, ddpm_dir in zip(args.comparison_dirs, args.ddpm_dirs):
        comp_dir = Path(comp_dir)
        ddpm_dir = Path(ddpm_dir)

        # Derive dataset name: adult_comparison_final -> adult
        dataset_name = (comp_dir.name
                        .replace('_comparison_final', '')
                        .replace('_comparison', ''))
        title = f'{dataset_name.replace("_", " ").title()} Dataset'

        df = load_dataset(comp_dir, ddpm_dir, dataset_name)
        if df.empty:
            print(f'  No data for {dataset_name}, skipping.')
            continue

        print(f'\nPlotting {dataset_name}...')
        for metric_key, metric_title in METRICS:
            fname = output_dir / f'{metric_key}_{dataset_name}.png'
            plot_single_metric(df, metric_key, metric_title, fname, title)

        # Summary JSON: mean +/- std per method per metric
        summary = {}
        for method in METHOD_ORDER:
            method_df = df[df['method'] == method]
            if method_df.empty:
                continue
            summary[method] = {}
            for metric_key, _ in METRICS:
                vals = method_df[metric_key].dropna().values
                if len(vals) == 0:
                    continue
                summary[method][metric_key] = {
                    'mean': float(np.mean(vals)),
                    'std':  float(np.std(vals, ddof=1)) if len(vals) > 1
                            else float('nan'),
                    'n':    int(len(vals)),
                }
        summary_path = output_dir / f'summary_{dataset_name}.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f'  Saved: {summary_path.name}')

    print(f'\nAll outputs saved to: {output_dir}')


if __name__ == '__main__':
    main()
