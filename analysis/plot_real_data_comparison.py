"""
Visualize and compare results from Adult / Credit real-data experiments.

Produces:
  - comparison_boxplots.png  : 2x2 grid, all methods, all 4 metrics
  - summary_table.csv        : mean ± std per method per metric

Usage:
    python analysis/plot_real_data_comparison.py results/adult_comparison
    python analysis/plot_real_data_comparison.py results/credit_comparison \
        --output-dir results/credit_comparison/plots
"""

import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams.update({
    'font.size': 13,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 12,
})
import seaborn as sns
from pathlib import Path

plt.style.use('seaborn-v0_8-whitegrid')

METHOD_ORDER = [
    'dpa_ci', 'dpa_no_ci', 'ae', 'vae', 'shen_single', 'tabsyn', 'goggle'
]

METHOD_LABELS = {
    'dpa_ci':      'CI-Reg',
    'dpa_no_ci':   'CI-Reg-0',
    'ae':          'AE',
    'vae':         'VAE',
    'shen_single': 'DPA',
    'tabsyn':      'TabSyn',
    'goggle':      'GOGGLE',
}

PALETTE = {
    'dpa_ci':      '#4878CF',
    'dpa_no_ci':   '#6ACC65',
    'ae':          '#D65F5F',
    'vae':         '#B47CC7',
    'shen_single': '#C4AD66',
    'tabsyn':      '#77BEDB',
    'goggle':      '#E36F4E',
}


# Metrics that should NOT use log scale
NO_LOG_METRICS = {'energy_distance_cat'}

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


# ============================================================================
# Load
# ============================================================================

def load_results(results_dir: Path) -> pd.DataFrame:
    """Load per-rep metrics into a long-format DataFrame."""
    summary_path = results_dir / 'summary.json'
    if not summary_path.exists():
        raise FileNotFoundError(f'summary.json not found in {results_dir}')

    with open(summary_path) as f:
        summary = json.load(f)

    rows = []
    for rep_result in summary['results']:
        rep = rep_result['rep']
        for method in METHOD_ORDER:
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

    df = pd.DataFrame(rows)
    if df.empty:
        print('Warning: no successful results found.')
    else:
        counts = df['method'].value_counts().to_dict()
        print(f'Loaded {len(df)} successful rep-method pairs: {counts}')
    return df


# ============================================================================
# Comparison boxplots
# ============================================================================

def plot_single_metric(
    df: pd.DataFrame, metric_key: str, metric_title: str,
    output_path: Path, title: str,
):
    """Box+swarm+mean plot for a single metric."""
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
    from matplotlib.ticker import FixedLocator
    ax.xaxis.set_major_locator(FixedLocator(ax.get_xticks()))
    ax.set_xticklabels(ax.get_xticklabels(), fontsize=14, fontweight='bold')
    ax.set_xlabel('')
    ylabel  = YLABEL_SHORT.get(metric_key, metric_title)
    ax.set_ylabel(ylabel, fontsize=14, fontweight='bold')
    from matplotlib.ticker import MaxNLocator
    ax.yaxis.set_major_locator(MaxNLocator(nbins=8))
    ax.tick_params(axis='x', labelsize=14, rotation=30)
    ax.tick_params(axis='y', which='major', labelsize=20)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha='right')
    ax.grid(True, alpha=0.35, axis='y', which='major')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_path}')


def plot_comparison_boxplots(df: pd.DataFrame, output_dir: Path, title: str, dataset_name: str = ''):
    """One PNG per metric, saved to output_dir."""
    for metric_key, metric_title in METRICS:
        fname = f'{metric_key}_{dataset_name}.png'
        plot_single_metric(df, metric_key, metric_title,
                           output_dir / fname, title)


# ============================================================================
# Summary table
# ============================================================================

def plot_lambda_distribution(results: list, output_path: Path, title: str, dataset_name: str = ''):
    """Bar chart of selected lambda_cind values across reps."""
    lambdas = [r['best_lambda_cind'] for r in results
               if 'best_lambda_cind' in r and r['best_lambda_cind'] is not None]
    if not lambdas:
        print('No lambda_cind values found, skipping.')
        return

    unique_vals = sorted(set(lambdas))
    counts      = [lambdas.count(v) for v in unique_vals]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(
        [str(v) for v in unique_vals], counts,
        color='steelblue', edgecolor='white', linewidth=0.8,
    )
    # Annotate bar heights
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.05,
                str(count), ha='center', va='bottom', fontsize=14)

    ax.set_xlabel('lambda_cind (raw, before renormalization)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Number of reps selected', fontsize=14, fontweight='bold')
    ax.set_title(f'{title}\nEmpirical distribution of selected λ_CI\n'
                 f'(n={len(lambdas)} reps)',
                 fontsize=16, fontweight='bold')
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_path}')


def plot_lambda_vs_metrics(results: list, output_dir: Path, title: str, dataset_name: str = ''):
    """
    Scatter plots of best_lambda_cind vs each evaluation metric for dpa_ci.
    One PNG per metric.
    """
    # Extract lambda and metrics for dpa_ci reps
    lambdas = []
    metric_vals = {mk: [] for mk, _ in METRICS}

    for r in results:
        lci = r.get('best_lambda_cind')
        dpa = r.get('dpa_ci', {})
        if lci is None or not isinstance(dpa, dict) or not dpa.get('metrics'):
            continue
        m = dpa.get('metrics', {})
        lambdas.append(lci)
        for mk, _ in METRICS:
            metric_vals[mk].append(m.get(mk, np.nan))

    if not lambdas:
        print('No dpa_ci results with lambda found, skipping lambda-vs-metrics plots.')
        return

    lambdas = np.array(lambdas)
    unique_lambdas = sorted(set(lambdas))

    for mk, metric_title in METRICS:
        vals = np.array(metric_vals[mk])
        if np.all(np.isnan(vals)):
            continue

        fig, ax = plt.subplots(figsize=(7, 5))

        # Scatter points
        ax.scatter(lambdas, vals, color='steelblue', alpha=0.7,
                   s=60, zorder=3, label='Rep')

        # Mean per unique lambda value
        for lv in unique_lambdas:
            mask = lambdas == lv
            mean_val = np.nanmean(vals[mask])
            ax.plot(lv, mean_val, 'rD', markersize=10, zorder=5,
                    label='Mean' if lv == unique_lambdas[0] else '')

        # Connect means
        means = [np.nanmean(vals[lambdas == lv]) for lv in unique_lambdas]
        ax.plot(unique_lambdas, means, 'r--', linewidth=1.5, alpha=0.7)

        ax.set_xlabel('Selected λ_CI (raw)', fontsize=14, fontweight='bold')
        ax.set_ylabel(YLABEL_SHORT.get(mk, metric_title), fontsize=14, fontweight='bold')
        from matplotlib.ticker import MaxNLocator
        ax.yaxis.set_major_locator(MaxNLocator(nbins=8))
        ax.tick_params(axis='y', which='major', labelsize=20)
        ax.set_xticks(unique_lambdas)
        ax.set_xticklabels([str(v) for v in unique_lambdas], fontsize=14)
        ax.set_title(f'{title}\ndpa_ci: λ_CI vs {metric_title}\n'
                     f'(n={len(lambdas)} reps)',
                     fontsize=16, fontweight='bold')
        ax.legend(fontsize=14)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fname = f'lambda_vs_{mk}_{dataset_name}.png'
        plt.savefig(output_dir / fname, dpi=300, bbox_inches='tight')
        plt.close()
        print(f'Saved: {output_dir / fname}')


def print_and_save_table(df: pd.DataFrame, output_path: Path):
    """Print mean ± std table and save as CSV."""
    rows = []
    for method in METHOD_ORDER:
        method_df = df[df['method'] == method]
        if method_df.empty:
            continue
        row = {'Method': METHOD_LABELS[method]}
        for metric_key, metric_title in METRICS:
            vals = method_df[metric_key].dropna()
            row[f'{metric_title} mean'] = vals.mean()
            row[f'{metric_title} std']  = vals.std(ddof=1)
            row['n reps'] = len(vals)
        rows.append(row)

    table_df = pd.DataFrame(rows).set_index('Method')

    print('\n' + '=' * 80)
    print('SUMMARY TABLE')
    print('=' * 80)
    for method in METHOD_ORDER:
        label = METHOD_LABELS[method]
        if label not in table_df.index:
            continue
        print(f'\n{label}:')
        for metric_key, metric_title in METRICS:
            m = table_df.loc[label, f'{metric_title} mean']
            s = table_df.loc[label, f'{metric_title} std']
            n = int(table_df.loc[label, 'n reps'])
            print(f'  {metric_title:<35}: {m:.6f} ± {s:.6f}  (n={n})')

    table_df.round(6).to_csv(output_path)
    print(f'\nSaved table: {output_path}')


# ============================================================================
# Main
# ============================================================================

def plot_ci_diff(df: pd.DataFrame, output_dir: Path, dataset_name: str = ''):
    """
    Strip plot of per-rep differences: dpa_ci - dpa_no_ci for each metric.
    Blue = CI-Reg better (lower), Red = CI-Reg-0 better (lower).
    """
    ci_df   = df[df['method'] == 'dpa_ci'].set_index('rep')
    noci_df = df[df['method'] == 'dpa_no_ci'].set_index('rep')
    common_reps = ci_df.index.intersection(noci_df.index)

    if len(common_reps) == 0:
        print('  No reps with both dpa_ci and dpa_no_ci — skipping diff plot.')
        return

    for metric_key, metric_title in METRICS:
        if metric_key not in ci_df.columns or metric_key not in noci_df.columns:
            continue

        ci_vals   = ci_df.loc[common_reps, metric_key]
        noci_vals = noci_df.loc[common_reps, metric_key]
        diffs     = (ci_vals - noci_vals).dropna()

        if diffs.empty:
            continue

        fig, ax = plt.subplots(figsize=(max(6, len(diffs) * 0.6), 4))

        reps   = diffs.index.tolist()
        colors = ['#2196F3' if d < 0 else '#F44336' for d in diffs]
        ax.scatter(reps, diffs.values, c=colors, s=60, zorder=3)
        ax.axhline(0, color='black', linewidth=1.0, linestyle='--', zorder=2)

        ax.set_xlabel('Rep', fontsize=14, fontweight='bold')
        ylabel = YLABEL_SHORT.get(metric_key, metric_title)
        ax.set_ylabel(f'\u0394 {ylabel}', fontsize=14, fontweight='bold')
        ax.set_title(f'{metric_title}\nCI-Reg minus CI-Reg-0 (blue = CI-Reg better)',
                     fontsize=14, fontweight='bold')
        ax.set_xticks(reps)
        ax.set_xticklabels([str(r) for r in reps], fontsize=14)
        ax.tick_params(axis='y', which='major', labelsize=20)
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        suffix = f'_{dataset_name}' if dataset_name else ''
        fname  = output_dir / f'diff_{metric_key}{suffix}.png'
        fig.savefig(fname, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f'Saved: {fname}')


def main():
    parser = argparse.ArgumentParser(
        description='Plot real-data comparison results (adult, credit, etc.)'
    )
    parser.add_argument('results_dir',   type=str)
    parser.add_argument('--output-dir',  type=str, default=None)
    parser.add_argument('--title',       type=str, default=None)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir  = Path(args.output_dir) if args.output_dir else results_dir / 'plots'
    output_dir.mkdir(parents=True, exist_ok=True)

    # Derive a readable title from directory name if not provided
    if args.title:
        title = args.title
    else:
        dataset_name = results_dir.name.replace('_comparison', '')
        stem  = dataset_name.replace('_', ' ').title()
        title = f'{stem} Dataset — Method Comparison'

    _summary_path = results_dir / 'summary.json'
    df = load_results(results_dir)
    if df.empty:
        print('No data to plot.')
        return

    plot_comparison_boxplots(df, output_dir, title, dataset_name)
    plot_ci_diff(df, output_dir, dataset_name)
    print_and_save_table(df, output_dir / 'summary_table.csv')

    # Lambda vs metrics scatter plots
    with open(_summary_path) as _f2:
        _summary2 = json.load(_f2)
    plot_lambda_vs_metrics(_summary2['results'], output_dir, title, dataset_name)

    # Lambda distribution
    with open(_summary_path) as _f:
        _summary = json.load(_f)
    plot_lambda_distribution(
        _summary['results'],
        output_dir / f'lambda_cind_distribution_{dataset_name}.png', title, dataset_name,
    )

    print(f'\nAll outputs saved to: {output_dir}')


if __name__ == '__main__':
    main()
