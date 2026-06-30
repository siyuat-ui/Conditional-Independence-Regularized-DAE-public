"""
Visualize results from scenario grid experiments.

Creates plots showing:
- Performance across K values
- Performance across d_z values
- Heatmaps of metric values
- Method comparisons within each scenario
"""

import sys
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams.update({
    'font.size': 13,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
})
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# ============================================================================
# Method ordering and display labels
# ============================================================================

METHOD_ORDER = [
    'ci_regularized',
    'split_no_ci',
    'ae',
    'vae',
    'shen_single',
    'tabsyn',
    'goggle',
]

METHOD_ORDER_WITH_ORACLE = [
    'ci_regularized',
    'split_no_ci',
    'ci_regularized_oracle',
    'ae',
    'vae',
    'shen_single',
    'tabsyn',
    'goggle',
]

METHOD_LABELS = {
    'ci_regularized':        'CI-Reg',
    'ci_regularized_oracle': 'CI-Reg (Oracle)',
    'split_no_ci':           'CI-Reg-0',
    'ae':                    'AE',
    'vae':                   'VAE',
    'shen_single':           'DPA',
    'tabsyn':                'TabSyn',
    'goggle':                'GOGGLE',
}


def _ordered_methods(available):
    return [m for m in METHOD_ORDER if m in available]


def _ordered_labels(available_methods):
    return [METHOD_LABELS.get(m, m) for m in _ordered_methods(available_methods)]


# ============================================================================
# Metric configuration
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

DEFAULT_METRICS = [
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
]


def should_use_log_scale(metric_name: str) -> bool:
    return metric_name in LOG_SCALE_METRICS


def metric_title(metric_name: str) -> str:
    return METRIC_TITLES.get(metric_name, metric_name.replace('_', ' ').title())


# ============================================================================
# Helpers
# ============================================================================

def apply_signed_log(values):
    return np.sign(values) * np.log10(np.abs(values))


def load_scenario_results(results_dir: Path) -> dict:
    summary_path = results_dir / 'overall_summary.json'
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary file not found: {summary_path}")
    with open(summary_path, 'r') as f:
        return json.load(f)


def extract_all_metrics(summary: dict) -> pd.DataFrame:
    """Extract all metrics into a long-format DataFrame."""
    data = []
    for scenario_name, scenario_results in summary['results'].items():
        parts   = scenario_name.split('_')
        K_part  = next(p for p in parts if p.startswith('K'))
        dz_part = next(p for p in parts if p.startswith('dz'))
        K   = int(K_part[1:])
        d_z = int(dz_part[2:])

        for method, method_results in scenario_results.items():
            successful_runs = [r for r in method_results if 'error' not in r]
            for run in successful_runs:
                for metric_name, value in run['metrics'].items():
                    data.append({
                        'scenario_name': scenario_name,
                        'K':             K,
                        'd_z':           d_z,
                        'method':        method,
                        'method_label':  METHOD_LABELS.get(method, method),
                        'rep':           run['rep'],
                        'metric':        metric_name,
                        'value':         value,
                    })
    return pd.DataFrame(data)


def apply_transform(series: pd.Series, metric_name: str) -> pd.Series:
    if not should_use_log_scale(metric_name):
        return series
    if metric_name == 'energy_distance':
        return apply_signed_log(series)
    return np.log10(series)


# Short y-axis labels for concise axis annotation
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

def ylabel_str(metric_name: str) -> str:
    title = YLABEL_SHORT.get(metric_name, metric_title(metric_name))
    if should_use_log_scale(metric_name):
        title += ' (log10)'
    return title


# ============================================================================
# Standard metric plot functions
# ============================================================================

def plot_metric_by_K(df: pd.DataFrame, metric_name: str, output_path: Path = None):
    """Plot metric values across K values, one line per method, faceted by d_z."""
    metric_df = df[df['metric'] == metric_name].copy()
    if metric_df.empty:
        print(f"  No data for metric: {metric_name}")
        return

    metric_df['value'] = apply_transform(metric_df['value'], metric_name)
    d_z_values = sorted(metric_df['d_z'].unique())
    n_cols = 2
    n_rows = (len(d_z_values) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3 * n_rows))
    axes = np.array(axes).flatten()

    for idx, d_z in enumerate(d_z_values):
        ax      = axes[idx]
        dz_df   = metric_df[metric_df['d_z'] == d_z]
        methods = _ordered_methods(dz_df['method'].unique())
        offsets = np.linspace(-0.15, 0.15, len(methods)) if len(methods) > 1 else [0]

        for method_idx, method in enumerate(methods):
            agg = (dz_df[dz_df['method'] == method]
                   .groupby('K')['value']
                   .agg(['mean', 'std'])
                   .reset_index())
            ax.errorbar(
                agg['K'] + offsets[method_idx], agg['mean'], yerr=agg['std'],
                marker='o', markersize=8, linewidth=2,
                label=METHOD_LABELS.get(method, method), capsize=5
            )

        ax.set_xlabel('K (Categories per Variable)', fontsize=15)
        ax.set_ylabel(ylabel_str(metric_name), fontsize=15)
        ax.set_title(f'd_z = {d_z}', fontsize=16, fontweight='bold')
        ax.legend(fontsize=13)
        ax.grid(True, alpha=0.3)

    for idx in range(len(d_z_values), len(axes)):
        axes[idx].axis('off')

    plt.suptitle(f'{metric_title(metric_name)} vs K', fontsize=18, fontweight='bold')
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {output_path.name}")
    plt.close()


def plot_metric_by_dz(df: pd.DataFrame, metric_name: str, output_path: Path = None):
    """Plot metric values across d_z values, one line per method, faceted by K."""
    metric_df = df[df['metric'] == metric_name].copy()
    if metric_df.empty:
        print(f"  No data for metric: {metric_name}")
        return

    metric_df['value'] = apply_transform(metric_df['value'], metric_name)
    K_values = sorted(metric_df['K'].unique())
    n_cols   = 2
    n_rows   = (len(K_values) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3 * n_rows))
    axes = np.array(axes).flatten()

    for idx, K in enumerate(K_values):
        ax      = axes[idx]
        K_df    = metric_df[metric_df['K'] == K]
        methods = _ordered_methods(K_df['method'].unique())
        offsets = np.linspace(-0.3, 0.3, len(methods)) if len(methods) > 1 else [0]

        for method_idx, method in enumerate(methods):
            agg = (K_df[K_df['method'] == method]
                   .groupby('d_z')['value']
                   .agg(['mean', 'std'])
                   .reset_index())
            ax.errorbar(
                agg['d_z'] + offsets[method_idx], agg['mean'], yerr=agg['std'],
                marker='s', markersize=8, linewidth=2,
                label=METHOD_LABELS.get(method, method), capsize=5
            )

        ax.set_xlabel('d_z (True Latent Dimension)', fontsize=15)
        ax.set_ylabel(ylabel_str(metric_name), fontsize=15)
        ax.set_title(f'K = {K}', fontsize=16, fontweight='bold')
        ax.legend(fontsize=13)
        ax.grid(True, alpha=0.3)

    for idx in range(len(K_values), len(axes)):
        axes[idx].axis('off')

    plt.suptitle(f'{metric_title(metric_name)} vs d_z', fontsize=18, fontweight='bold')
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {output_path.name}")
    plt.close()


def plot_heatmap(df: pd.DataFrame, metric_name: str, output_path: Path = None):
    """Heatmap of metric values across K and d_z, one panel per method."""
    metric_df = df[df['metric'] == metric_name]
    if metric_df.empty:
        print(f"  No data for metric: {metric_name}")
        return

    methods   = _ordered_methods(metric_df['method'].unique())
    n_methods = len(methods)
    fig, axes = plt.subplots(1, n_methods, figsize=(6 * n_methods, 5))
    if n_methods == 1:
        axes = [axes]

    for idx, method in enumerate(methods):
        method_df = metric_df[metric_df['method'] == method]
        pivot     = method_df.pivot_table(
            values='value', index='d_z', columns='K', aggfunc='mean'
        )
        if should_use_log_scale(metric_name):
            pivot = (apply_signed_log(pivot)
                     if metric_name == 'energy_distance'
                     else np.log10(pivot))

        sns.heatmap(
            pivot, ax=axes[idx], cmap='viridis', annot=True, fmt='.4f',
            cbar_kws={'label': ylabel_str(metric_name)}
        )
        axes[idx].set_xlabel('K (Categories)', fontsize=15)
        axes[idx].set_ylabel('d_z (True Latent Dim)', fontsize=15)
        axes[idx].set_title(METHOD_LABELS.get(method, method),
                            fontsize=16, fontweight='bold')

    plt.suptitle(f'{metric_title(metric_name)} Heatmap', fontsize=18, fontweight='bold')
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {output_path.name}")
    plt.close()


def plot_method_comparison_grid(
    df: pd.DataFrame, metric_name: str, output_path: Path = None
):
    """Grid of box plots comparing methods within each (K, d_z) scenario."""
    metric_df = df[df['metric'] == metric_name]
    if metric_df.empty:
        print(f"  No data for metric: {metric_name}")
        return

    K_values   = sorted(metric_df['K'].unique())
    d_z_values = sorted(metric_df['d_z'].unique())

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

            scenario_df = metric_df[
                (metric_df['K'] == K) & (metric_df['d_z'] == d_z)
            ].copy()

            if scenario_df.empty:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                        transform=ax.transAxes)
                continue

            scenario_df['value'] = apply_transform(scenario_df['value'], metric_name)
            order = _ordered_labels(scenario_df['method'].unique())

            sns.boxplot(
                data=scenario_df, x='method_label', y='value',
                hue='method_label', order=order, hue_order=order,
                ax=ax, palette='Set2', legend=False
            )
            ax.set_title(f'K={K}, d_z={d_z}', fontsize=18, fontweight='bold')
            ax.set_xlabel('')
            ax.set_ylabel(ylabel_str(metric_name) if j == 0 else '', fontsize=13)
            ax.tick_params(axis='x', rotation=45)
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45,
                     ha='right', fontsize=16)

    plt.suptitle(f'{metric_title(metric_name)}',
                 fontsize=18, fontweight='bold')
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {output_path.name}")
    plt.close()


# ============================================================================
# Per-scenario comparison boxplots
# ============================================================================

def plot_scenario_results(scenario_dir: Path, scenario: dict):
    """
    2×2 grid for a single scenario:
      Relative Frobenius (log)  |  Energy Distance (log)
      KS Statistic mean (log)   |  TV Distance mean (log)
    """
    summary_path = scenario_dir / 'scenario_summary.json'
    if not summary_path.exists():
        print(f"Warning: No summary found at {summary_path}")
        return

    with open(summary_path, 'r') as f:
        summary = json.load(f)

    data = []
    for method, method_results in summary['results'].items():
        for run in [r for r in method_results if 'error' not in r]:
            row = {
                'method':       method,
                'method_label': METHOD_LABELS.get(method, method),
                'rep':          run['rep'],
            }
            row.update(run['metrics'])
            data.append(row)

    if not data:
        print(f"Warning: No data to plot for scenario {scenario.get('name', '')}")
        return

    df          = pd.DataFrame(data)
    label_order = _ordered_labels(df['method'].unique())

    scalar_metrics = [
        ('relative_frobenius',           'Relative Frobenius Norm (log10)', True),
        ('energy_distance',              'Energy Distance (log10)',          True),
        ('ks_ks_statistics_mean',        'KS Statistic Mean (log10)',        True),
        ('categorical_tv_distance_mean', 'Categorical TV Distance Mean (log10)', True),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, (metric, title, use_log) in enumerate(scalar_metrics):
        ax = axes[idx]

        if metric not in df.columns:
            ax.text(0.5, 0.5, f'Not available:\n{metric}',
                    ha='center', va='center', transform=ax.transAxes, fontsize=18)
            ax.set_title(title, fontsize=15, fontweight='bold')
            continue

        plot_df = df[['method_label', metric]].dropna().copy()
        if plot_df.empty:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                    transform=ax.transAxes)
            ax.set_title(title, fontsize=15, fontweight='bold')
            continue

        if use_log:
            plot_df[metric] = (apply_signed_log(plot_df[metric])
                               if metric == 'energy_distance'
                               else np.log10(plot_df[metric]))

        order = [l for l in label_order if l in plot_df['method_label'].values]

        sns.boxplot(
            data=plot_df, x='method_label', y=metric,
            hue='method_label', order=order, hue_order=order,
            ax=ax, palette='Set2', legend=False
        )
        sns.swarmplot(
            data=plot_df, x='method_label', y=metric,
            hue='method_label', order=order, hue_order=order,
            ax=ax, palette=['black'] * len(order),
            alpha=0.4, size=3, legend=False
        )
        for pos, label in enumerate(order):
            vals = plot_df[plot_df['method_label'] == label][metric]
            ax.plot(pos, vals.mean(), 'rD', markersize=8, zorder=5,
                    label='Mean' if pos == 0 else '')

        ax.set_title(title, fontsize=15, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel(title, fontsize=13)
        ax.tick_params(axis='x', rotation=45)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=16)
        ax.grid(True, alpha=0.3, axis='y')
        if idx == 0:
            ax.legend(fontsize=7, loc='upper right')

    plt.suptitle(
        f'Performance Metrics  (K={scenario["K"]}, d_z={scenario["d_z"]})',
        fontsize=18, fontweight='bold', y=0.995
    )
    plt.tight_layout(rect=[0, 0, 1, 0.99])

    plots_dir = scenario_dir / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_path  = plots_dir / 'comparison_boxplots.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  \u2713 Saved: {plot_path}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Plot scenario grid results')
    parser.add_argument('results_dir', type=str)
    parser.add_argument('--output-dir', type=str, default=None)
    parser.add_argument('--metrics', type=str, nargs='+',
                        default=DEFAULT_METRICS)
    parser.add_argument('--show-oracle', action='store_true', help='Include ci_regularized_oracle in plots')
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir  = Path(args.output_dir) if args.output_dir else results_dir / 'plots'
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading scenario results...")
    summary = load_scenario_results(results_dir)

    print("Extracting metrics...")
    df = extract_all_metrics(summary)

    if args.show_oracle:
        METHOD_ORDER[:] = METHOD_ORDER_WITH_ORACLE

    found = df['method'].unique()
    print(f"Methods found : {list(found)}")
    print(f"Plot order    : {_ordered_methods(found)}")
    print(f"Metrics       : {args.metrics}")
    print()

    for metric in args.metrics:
        if df[df['metric'] == metric].empty:
            print(f"Skipping {metric} — not found in results")
            continue

        print(f"Plotting: {metric}")
        try:
            plot_metric_by_K(df, metric,
                             output_path=output_dir / f'{metric}_vs_K.png')
            plot_metric_by_dz(df, metric,
                              output_path=output_dir / f'{metric}_vs_dz.png')
            plot_heatmap(df, metric,
                         output_path=output_dir / f'{metric}_heatmap.png')
            plot_method_comparison_grid(
                df, metric,
                output_path=output_dir / f'{metric}_comparison_grid.png')
        except Exception as e:
            print(f"  Error plotting {metric}: {e}")

    print(f"\nAll plots saved to: {output_dir}")
    print("Done!")


if __name__ == '__main__':
    main()
