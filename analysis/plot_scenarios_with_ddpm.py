"""
Plot scenario grid results combining scenarios_warmstart and scenarios_ddpm.

Reads:
  - results/scenarios_warmstart/merged/overall_summary.json
    (methods: ci_regularized, split_no_ci, ae, vae, shen_single)
  - results/scenarios_ddpm/batch_*/scenario_{name}/rep_{NNN}/metrics.json
    (method: ddpm)

Produces all plot types from plot_scenarios.py with DDPM added:
  - {metric}_comparison_grid.png
  - {metric}_vs_K.png
  - {metric}_vs_dz.png
  - {metric}_heatmap.png

Output: results/scenarios_warmstart_with_ddpm/plots/

Usage:
    python analysis/plot_scenarios_with_ddpm.py \\
        --warmstart-summary results/scenarios_warmstart/merged/overall_summary.json \\
        --ddpm-dir          results/scenarios_ddpm \\
        --output-dir        results/scenarios_warmstart_with_ddpm/plots
"""

import argparse
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams.update({
    'font.size':        13,
    'axes.titlesize':   16,
    'axes.labelsize':   14,
    'xtick.labelsize':  12,
    'ytick.labelsize':  12,
    'legend.fontsize':  12,
})
import seaborn as sns
from pathlib import Path

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('husl')

# ============================================================================
# Method config  (mirrors plot_scenarios.py)
# ============================================================================

METHOD_ORDER = [
    'ci_regularized',
    'split_no_ci',
    'ae',
    'vae',
    'shen_single',
    'ddpm',
]

METHOD_LABELS = {
    'ci_regularized': 'CI-Reg',
    'split_no_ci':    'CI-Reg-0',
    'ae':             'AE',
    'vae':            'VAE',
    'shen_single':    'DPA',
    'ddpm':           'DDPM',
}

# ============================================================================
# Metric config  (mirrors plot_scenarios.py)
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
    'relative_frobenius':                    'Relative Frobenius Norm',
    'energy_distance':                       'Energy Distance',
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
    'relative_frobenius':                    'RF Norm',
    'energy_distance':                       'Energy Dist.',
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


def ylabel_str(metric: str) -> str:
    short = YLABEL_SHORT.get(metric, metric.replace('_', ' ').title())
    if metric in LOG_SCALE_METRICS:
        return short + ' (log10)'
    return short


def apply_signed_log(values):
    return np.sign(values) * np.log10(np.abs(values) + 1e-10)


def apply_transform(series: pd.Series, metric: str) -> pd.Series:
    if metric not in LOG_SCALE_METRICS:
        return series
    if metric == 'energy_distance':
        return apply_signed_log(series)
    return np.log10(series.clip(lower=1e-10))


def _ordered_methods(available):
    return [m for m in METHOD_ORDER if m in available]


def _ordered_labels(available_methods):
    return [METHOD_LABELS.get(m, m) for m in _ordered_methods(available_methods)]


# ============================================================================
# Data loading
# ============================================================================

def load_warmstart(summary_path: Path) -> pd.DataFrame:
    """Load warmstart results into long-format DataFrame."""
    with open(summary_path) as f:
        summary = json.load(f)

    rows = []
    for scenario_name, scenario_results in summary['results'].items():
        parts   = scenario_name.split('_')
        K_part  = next(p for p in parts if p.startswith('K'))
        dz_part = next(p for p in parts if p.startswith('dz'))
        K   = int(K_part[1:])
        d_z = int(dz_part[2:])

        for method, method_results in scenario_results.items():
            if method not in METHOD_ORDER:
                continue
            for run in [r for r in method_results if 'error' not in r]:
                for metric, value in run['metrics'].items():
                    if metric not in DEFAULT_METRICS:
                        continue
                    rows.append({
                        'scenario_name': scenario_name,
                        'K':             K,
                        'd_z':           d_z,
                        'method':        method,
                        'method_label':  METHOD_LABELS.get(method, method),
                        'rep':           run['rep'],
                        'metric':        metric,
                        'value':         float(value),
                    })

    df = pd.DataFrame(rows)
    print(f'Warmstart: loaded {len(df)} metric values')
    print(f'  methods  : {df["method"].unique().tolist()}')
    print(f'  scenarios: {df["scenario_name"].nunique()}')
    return df


def load_ddpm(ddpm_dir: Path) -> pd.DataFrame:
    """
    Load DDPM results directly from per-rep metrics.json files.

    Expected structure:
      ddpm_dir/batch_*/scenario_{name}/rep_{NNN}/metrics.json
    or
      ddpm_dir/batch_*/scenario_{name}/scenario_summary.json
    """
    rows = []

    batch_dirs = sorted(ddpm_dir.glob('batch_*'))
    if not batch_dirs:
        batch_dirs = [ddpm_dir]

    for batch_dir in batch_dirs:
        for scenario_dir in sorted(batch_dir.glob('scenario_*')):
            scenario_name = scenario_dir.name.replace('scenario_', '')

            # Parse K and d_z from scenario name e.g. K2_dz3
            try:
                parts   = scenario_name.split('_')
                K_part  = next(p for p in parts if p.startswith('K'))
                dz_part = next(p for p in parts if p.startswith('dz'))
                K   = int(K_part[1:])
                d_z = int(dz_part[2:])
            except Exception:
                continue

            # Try reading from per-rep metrics.json
            for rep_dir in sorted(scenario_dir.glob('rep_*')):
                metrics_path = rep_dir / 'metrics.json'
                if not metrics_path.exists():
                    continue
                rep_idx = int(rep_dir.name.split('_')[1])
                with open(metrics_path) as f:
                    m = json.load(f)
                for metric, value in m.items():
                    if metric not in DEFAULT_METRICS:
                        continue
                    try:
                        fval = float(value)
                    except (TypeError, ValueError):
                        continue
                    if not np.isfinite(fval):
                        continue
                    rows.append({
                        'scenario_name': scenario_name,
                        'K':             K,
                        'd_z':           d_z,
                        'method':        'ddpm',
                        'method_label':  'DDPM',
                        'rep':           rep_idx,
                        'metric':        metric,
                        'value':         fval,
                    })

    df = pd.DataFrame(rows)
    print(f'DDPM: loaded {len(df)} metric values')
    if not df.empty:
        print(f'  scenarios: {df["scenario_name"].nunique()}')
        print(f'  reps/scenario: ~{df.groupby("scenario_name")["rep"].nunique().mean():.0f}')
    return df


# ============================================================================
# Plot functions  (mirrors plot_scenarios.py)
# ============================================================================

def plot_metric_by_K(df: pd.DataFrame, metric: str, output_path: Path):
    mdf = df[df['metric'] == metric].copy()
    if mdf.empty:
        return
    mdf['value'] = apply_transform(mdf['value'], metric)
    d_z_values = sorted(mdf['d_z'].unique())
    n_cols = 2
    n_rows = (len(d_z_values) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3 * n_rows))
    axes = np.array(axes).flatten()

    for idx, d_z in enumerate(d_z_values):
        ax      = axes[idx]
        dz_df   = mdf[mdf['d_z'] == d_z]
        methods = _ordered_methods(dz_df['method'].unique())
        offsets = np.linspace(-0.15, 0.15, len(methods)) if len(methods) > 1 else [0]

        for mi, method in enumerate(methods):
            agg = (dz_df[dz_df['method'] == method]
                   .groupby('K')['value']
                   .agg(['mean', 'std']).reset_index())
            ax.errorbar(agg['K'] + offsets[mi], agg['mean'], yerr=agg['std'],
                        marker='o', markersize=8, linewidth=2, capsize=5,
                        label=METHOD_LABELS.get(method, method))

        ax.set_xlabel('K (Categories per Variable)', fontsize=15)
        ax.set_ylabel(ylabel_str(metric), fontsize=15)
        ax.set_title(f'd_z = {d_z}', fontsize=16, fontweight='bold')
        ax.legend(fontsize=13)
        ax.grid(True, alpha=0.3)

    for idx in range(len(d_z_values), len(axes)):
        axes[idx].axis('off')

    plt.suptitle(f'{METRIC_TITLES.get(metric, metric)} vs K',
                 fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig(str(output_path), dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {output_path.name}')


def plot_metric_by_dz(df: pd.DataFrame, metric: str, output_path: Path):
    mdf = df[df['metric'] == metric].copy()
    if mdf.empty:
        return
    mdf['value'] = apply_transform(mdf['value'], metric)
    K_values = sorted(mdf['K'].unique())
    n_cols   = 2
    n_rows   = (len(K_values) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3 * n_rows))
    axes = np.array(axes).flatten()

    for idx, K in enumerate(K_values):
        ax      = axes[idx]
        K_df    = mdf[mdf['K'] == K]
        methods = _ordered_methods(K_df['method'].unique())
        offsets = np.linspace(-0.3, 0.3, len(methods)) if len(methods) > 1 else [0]

        for mi, method in enumerate(methods):
            agg = (K_df[K_df['method'] == method]
                   .groupby('d_z')['value']
                   .agg(['mean', 'std']).reset_index())
            ax.errorbar(agg['d_z'] + offsets[mi], agg['mean'], yerr=agg['std'],
                        marker='s', markersize=8, linewidth=2, capsize=5,
                        label=METHOD_LABELS.get(method, method))

        ax.set_xlabel('d_z (True Latent Dimension)', fontsize=15)
        ax.set_ylabel(ylabel_str(metric), fontsize=15)
        ax.set_title(f'K = {K}', fontsize=16, fontweight='bold')
        ax.legend(fontsize=13)
        ax.grid(True, alpha=0.3)

    for idx in range(len(K_values), len(axes)):
        axes[idx].axis('off')

    plt.suptitle(f'{METRIC_TITLES.get(metric, metric)} vs d_z',
                 fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig(str(output_path), dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {output_path.name}')


def plot_heatmap(df: pd.DataFrame, metric: str, output_path: Path):
    mdf = df[df['metric'] == metric]
    if mdf.empty:
        return
    methods   = _ordered_methods(mdf['method'].unique())
    n_methods = len(methods)
    fig, axes = plt.subplots(1, n_methods, figsize=(6 * n_methods, 5))
    if n_methods == 1:
        axes = [axes]

    for idx, method in enumerate(methods):
        method_df = mdf[mdf['method'] == method]
        pivot     = method_df.pivot_table(values='value',
                                          index='d_z', columns='K',
                                          aggfunc='mean')
        if metric in LOG_SCALE_METRICS:
            pivot = (apply_signed_log(pivot)
                     if metric == 'energy_distance'
                     else np.log10(pivot.clip(lower=1e-10)))

        sns.heatmap(pivot, ax=axes[idx], cmap='viridis',
                    annot=True, fmt='.4f',
                    cbar_kws={'label': ylabel_str(metric)})
        axes[idx].set_xlabel('K (Categories)', fontsize=15)
        axes[idx].set_ylabel('d_z (True Latent Dim)', fontsize=15)
        axes[idx].set_title(METHOD_LABELS.get(method, method),
                            fontsize=16, fontweight='bold')

    plt.suptitle(f'{METRIC_TITLES.get(metric, metric)} Heatmap',
                 fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig(str(output_path), dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {output_path.name}')


def plot_comparison_grid(df: pd.DataFrame, metric: str, output_path: Path):
    mdf = df[df['metric'] == metric]
    if mdf.empty:
        return

    K_values   = sorted(mdf['K'].unique())
    d_z_values = sorted(mdf['d_z'].unique())

    fig, axes = plt.subplots(
        len(d_z_values), len(K_values),
        figsize=(4 * len(K_values), 3 * len(d_z_values))
    )

    for i, d_z in enumerate(d_z_values):
        for j, K in enumerate(K_values):
            if len(d_z_values) == 1 and len(K_values) == 1:
                ax = axes
            elif len(d_z_values) == 1:
                ax = axes[j]
            elif len(K_values) == 1:
                ax = axes[i]
            else:
                ax = axes[i, j]

            scenario_df = mdf[
                (mdf['K'] == K) & (mdf['d_z'] == d_z)
            ].copy()

            if scenario_df.empty:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                        transform=ax.transAxes)
                continue

            scenario_df['value'] = apply_transform(scenario_df['value'], metric)
            order = _ordered_labels(scenario_df['method'].unique())

            sns.boxplot(
                data=scenario_df, x='method_label', y='value',
                hue='method_label', order=order, hue_order=order,
                ax=ax, palette='Set2', legend=False,
            )
            ax.set_title(f'K={K}, d_z={d_z}', fontsize=18, fontweight='bold')
            ax.set_xlabel('')
            ax.set_ylabel(ylabel_str(metric) if j == 0 else '', fontsize=13)
            ax.tick_params(axis='x', rotation=45)
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45,
                     ha='right', fontsize=16)

    plt.suptitle(METRIC_TITLES.get(metric, metric),
                 fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig(str(output_path), dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {output_path.name}')


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Plot scenario grid with DDPM added as a method'
    )
    parser.add_argument('--warmstart-summary', required=True,
                        help='Path to scenarios_warmstart/merged/overall_summary.json')
    parser.add_argument('--ddpm-dir', required=True,
                        help='Root directory of DDPM scenario results '
                             '(e.g. results/scenarios_ddpm)')
    parser.add_argument('--output-dir',
                        default='results/scenarios_warmstart_with_ddpm/plots')
    parser.add_argument('--metrics', nargs='+', default=DEFAULT_METRICS)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load ----
    print('=' * 60)
    print('Loading results...')
    print('=' * 60)
    df_warm = load_warmstart(Path(args.warmstart_summary))
    df_ddpm = load_ddpm(Path(args.ddpm_dir))
    df      = pd.concat([df_warm, df_ddpm], ignore_index=True)

    print(f'\nCombined: {len(df)} rows, '
          f'methods={df["method"].unique().tolist()}')

    # ---- Plot ----
    print('\n' + '=' * 60)
    print('Generating plots...')
    print('=' * 60)

    for metric in args.metrics:
        if df[df['metric'] == metric].empty:
            print(f'Skipping {metric} — no data')
            continue
        print(f'\n{metric}')
        plot_metric_by_K(
            df, metric, output_dir / f'{metric}_vs_K.png')
        plot_metric_by_dz(
            df, metric, output_dir / f'{metric}_vs_dz.png')
        plot_heatmap(
            df, metric, output_dir / f'{metric}_heatmap.png')
        plot_comparison_grid(
            df, metric, output_dir / f'{metric}_comparison_grid.png')

    print(f'\nAll outputs saved to: {output_dir}')


if __name__ == '__main__':
    main()
