"""
Aggregate and plot results from:
  - results/scenarios_structured/batch_*/       (9 methods x 3 d_latent x 10 reps)
  - results/scenarios_structured_diffusion/batch_*/  (ddpm x 10 reps)

Produces:
  1. Structured-only plots  : one PNG per metric, 3 panels (d_latent), 9 methods
  2. Diffusion-only plots   : one PNG per metric, single panel, DDPM only
  3. Combined plots         : one PNG per metric, 3 panels (d_latent), 10 methods
  4. Summary JSONs          : mean +/- std per method per metric per d_latent

Usage:
    python analysis/plot_structured_results.py \\
        --structured-dir  results/scenarios_structured \\
        --diffusion-dir   results/scenarios_structured_diffusion \\
        --output-dir      results/scenarios_structured_plots
"""

import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path

matplotlib.rcParams.update({
    'font.size':        20,
    'font.weight':      'bold',
    'axes.titlesize':   26,
    'axes.titleweight': 'bold',
    'axes.labelsize':   22,
    'axes.labelweight': 'bold',
    'xtick.labelsize':  18,
    'ytick.labelsize':  18,
    'legend.fontsize':  18,
    'figure.titlesize': 28,
})
plt.style.use('seaborn-v0_8-whitegrid')

# ============================================================================
# Constants
# ============================================================================

D_LATENT_VALUES = [10, 15, 20]

# Full method list kept for data loading and sensitivity analysis
ALL_CI_METHODS = [
    'ci_reg_0.00',
    'ci_reg_0.01',
    'ci_reg_0.03',
    'ci_reg_0.10',
    'ci_reg_0.30',
    'ci_reg_0.90',
]

STRUCTURED_METHOD_ORDER_FULL = ALL_CI_METHODS + ['ae', 'vae', 'shen_single']

# Reduced method list for comparison plots (CI-Reg-0 and CI-Reg-0.03 only)
STRUCTURED_METHOD_ORDER = [
    'ci_reg_0.00',
    'ci_reg_0.03',
    'ae',
    'vae',
    'shen_single',
]

DIFFUSION_METHOD = 'ddpm'

COMBINED_METHOD_ORDER = STRUCTURED_METHOD_ORDER + [DIFFUSION_METHOD]

METHOD_LABELS = {
    'ci_reg_0.00': 'CI-Reg-0',
    'ci_reg_0.01': 'CI-Reg-0.01',
    'ci_reg_0.03': 'CI-Reg',
    'ci_reg_0.10': 'CI-Reg-0.10',
    'ci_reg_0.30': 'CI-Reg-0.30',
    'ci_reg_0.90': 'CI-Reg-0.90',
    'ae':          'AE',
    'vae':         'VAE',
    'shen_single': 'DPA',
    'ddpm':        'DDPM',
}

# Colour palette — one colour per method in the full list
_BASE_PALETTE = sns.color_palette('tab10', len(STRUCTURED_METHOD_ORDER_FULL) + 1)
METHOD_PALETTE = {m: _BASE_PALETTE[i]
                  for i, m in enumerate(STRUCTURED_METHOD_ORDER_FULL + [DIFFUSION_METHOD])}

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

DEFAULT_METRICS = [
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


def ylabel_str(metric: str) -> str:
    short = YLABEL_SHORT.get(metric, metric.replace('_', ' ').title())
    if metric in LOG_SCALE_METRICS:
        return short + ' (log10)'
    return short


# ============================================================================
# Data loading
# ============================================================================

def load_structured_results(structured_dir: Path) -> pd.DataFrame:
    """
    Load all metrics from results/scenarios_structured/batch_*/
    into a long-format DataFrame.

    Columns: d_latent, method, rep, metric, value
    """
    rows = []
    batch_dirs = sorted(structured_dir.glob('batch_*'))
    if not batch_dirs:
        # Also accept the directory itself if it has d_latent_* directly
        batch_dirs = [structured_dir]

    for batch_dir in batch_dirs:
        for d_latent in D_LATENT_VALUES:
            d_latent_dir = batch_dir / f'd_latent_{d_latent}'
            if not d_latent_dir.exists():
                continue
            for rep_dir in sorted(d_latent_dir.glob('rep_*')):
                rep_idx = int(rep_dir.name.split('_')[1])
                for method in STRUCTURED_METHOD_ORDER_FULL:
                    metrics_path = rep_dir / method / 'metrics.json'
                    if not metrics_path.exists():
                        continue
                    with open(metrics_path) as f:
                        m = json.load(f)
                    for metric in DEFAULT_METRICS:
                        val = m.get(metric)
                        if val is not None and np.isfinite(float(val)):
                            rows.append({
                                'd_latent': d_latent,
                                'method':   method,
                                'rep':      rep_idx,
                                'metric':   metric,
                                'value':    float(val),
                            })

    df = pd.DataFrame(rows)
    print(f'Structured: loaded {len(df)} metric values from {structured_dir}')
    if not df.empty:
        counts = df.groupby(['d_latent', 'method'])['rep'].nunique()
        print(counts.to_string())
    return df


def load_diffusion_results(diffusion_dir: Path) -> pd.DataFrame:
    """
    Load all metrics from results/scenarios_structured_diffusion/batch_*/
    into a long-format DataFrame.

    Columns: method, rep, metric, value
    (d_latent is not applicable for DDPM; set to NaN)
    """
    rows = []
    batch_dirs = sorted(diffusion_dir.glob('batch_*'))
    if not batch_dirs:
        batch_dirs = [diffusion_dir]

    for batch_dir in batch_dirs:
        for rep_dir in sorted(batch_dir.glob('rep_*')):
            rep_idx = int(rep_dir.name.split('_')[1])
            metrics_path = rep_dir / 'metrics.json'
            if not metrics_path.exists():
                continue
            with open(metrics_path) as f:
                m = json.load(f)
            for metric in DEFAULT_METRICS:
                val = m.get(metric)
                if val is not None and np.isfinite(float(val)):
                    rows.append({
                        'd_latent': None,
                        'method':   DIFFUSION_METHOD,
                        'rep':      rep_idx,
                        'metric':   metric,
                        'value':    float(val),
                    })

    df = pd.DataFrame(rows)
    print(f'Diffusion : loaded {len(df)} metric values from {diffusion_dir}')
    if not df.empty:
        print(f'  reps: {df["rep"].nunique()}')
    return df


# ============================================================================
# Summary JSON
# ============================================================================

def build_summary(df_struct: pd.DataFrame,
                  df_diff:   pd.DataFrame) -> dict:
    """
    Compute mean +/- std per method per metric per d_latent.
    DDPM has d_latent=None (not applicable).
    """
    summary = {}

    # Structured methods
    for (d_latent, method), grp in df_struct.groupby(['d_latent', 'method']):
        key = f'd_latent_{d_latent}'
        summary.setdefault(key, {})
        summary[key].setdefault(method, {})
        for metric, mgrp in grp.groupby('metric'):
            vals = mgrp['value'].values
            summary[key][method][metric] = {
                'mean': float(np.mean(vals)),
                'std':  float(np.std(vals, ddof=1)) if len(vals) > 1
                        else float('nan'),
                'n':    int(len(vals)),
            }

    # DDPM
    if not df_diff.empty:
        summary['ddpm'] = {}
        for metric, grp in df_diff.groupby('metric'):
            vals = grp['value'].values
            summary['ddpm'][metric] = {
                'mean': float(np.mean(vals)),
                'std':  float(np.std(vals, ddof=1)) if len(vals) > 1
                        else float('nan'),
                'n':    int(len(vals)),
            }

    return summary


# ============================================================================
# Plotting helpers
# ============================================================================

def _apply_log(series: pd.Series, metric: str) -> pd.Series:
    if metric in LOG_SCALE_METRICS:
        return np.log10(series.clip(lower=1e-10))
    return series


def _boxplot_panel(ax, data: pd.DataFrame, method_order: list,
                   metric: str, title: str):
    """
    Draw boxplots for one panel (one d_latent or DDPM-only).
    data columns: method, value  (already log-transformed if needed)
    """
    labels = [METHOD_LABELS[m] for m in method_order
              if m in data['method'].values]
    order  = [m for m in method_order if m in data['method'].values]
    colors = [METHOD_PALETTE[m] for m in order]

    sns.boxplot(
        data=data, x='method', y='value',
        order=order,
        hue='method', hue_order=order,
        palette=colors,
        ax=ax, legend=False, width=0.55,
        flierprops=dict(marker='o', markersize=3, alpha=0.5),
    )

    ax.set_title(title, fontsize=26, fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel(ylabel_str(metric), fontsize=22, fontweight='bold')
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels, rotation=45, ha='right',
                       fontsize=18, fontweight='bold')
    ax.tick_params(axis='y', labelsize=18)
    ax.grid(True, alpha=0.3, axis='y')


def _save_fig(fig, path: Path):
    fig.savefig(str(path), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {path.name}')


# ============================================================================
# Plot 1: Structured-only  (3 panels per metric)
# ============================================================================

def plot_structured(df: pd.DataFrame, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    print('\nGenerating structured-only plots...')

    for metric in DEFAULT_METRICS:
        mdf = df[df['metric'] == metric].copy()
        if mdf.empty:
            continue
        mdf['value'] = _apply_log(mdf['value'], metric)

        fig, axes = plt.subplots(1, 3, figsize=(26, 7), sharey=False)

        for ax, d_latent in zip(axes, D_LATENT_VALUES):
            sub = mdf[mdf['d_latent'] == d_latent]
            _boxplot_panel(ax, sub, STRUCTURED_METHOD_ORDER,
                           metric, f'd = {d_latent}')

        fig.suptitle(METRIC_TITLES.get(metric, metric),
                     fontsize=28, fontweight='bold', y=1.02)
        plt.tight_layout()
        _save_fig(fig, output_dir / f'structured_{metric}.png')


# ============================================================================
# Plot 2: Diffusion-only  (1 panel per metric)
# ============================================================================

def plot_diffusion(df: pd.DataFrame, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    print('\nGenerating diffusion-only plots...')

    for metric in DEFAULT_METRICS:
        mdf = df[df['metric'] == metric].copy()
        if mdf.empty:
            continue
        mdf['value'] = _apply_log(mdf['value'], metric)

        fig, ax = plt.subplots(figsize=(7, 7))
        _boxplot_panel(ax, mdf, [DIFFUSION_METHOD], metric, 'DDPM')
        fig.suptitle(METRIC_TITLES.get(metric, metric),
                     fontsize=28, fontweight='bold', y=1.02)
        plt.tight_layout()
        _save_fig(fig, output_dir / f'diffusion_{metric}.png')


# ============================================================================
# Plot 3: Combined  (3 panels per metric, all 10 methods)
# ============================================================================

def plot_combined(df_struct: pd.DataFrame,
                  df_diff:   pd.DataFrame,
                  output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    print('\nGenerating combined plots...')

    for metric in DEFAULT_METRICS:
        ms = df_struct[df_struct['metric'] == metric].copy()
        md = df_diff[df_diff['metric'] == metric].copy()

        if ms.empty and md.empty:
            continue

        # Apply log transform
        ms['value'] = _apply_log(ms['value'], metric)
        md['value'] = _apply_log(md['value'], metric)

        fig, axes = plt.subplots(1, 3, figsize=(34, 7), sharey=False)

        for ax, d_latent in zip(axes, D_LATENT_VALUES):
            sub_struct = ms[ms['d_latent'] == d_latent]
            combined   = pd.concat([sub_struct, md], ignore_index=True)
            _boxplot_panel(ax, combined, COMBINED_METHOD_ORDER,
                           metric, f'd = {d_latent}')

        fig.suptitle(METRIC_TITLES.get(metric, metric),
                     fontsize=28, fontweight='bold', y=1.02)
        plt.tight_layout()
        _save_fig(fig, output_dir / f'combined_{metric}.png')


# ============================================================================
# Plot 4: Sensitivity analysis — lambda_cind vs metrics
# ============================================================================

LAMBDA_GRID    = [0.0, 0.01, 0.03, 0.10, 0.30, 0.90]
LAMBDA_METHODS = [f'ci_reg_{lci:.2f}' for lci in LAMBDA_GRID]

# One colour + marker per d_latent
D_LATENT_COLORS  = {10: '#4878CF', 15: '#6ACC65', 20: '#D65F5F'}
D_LATENT_MARKERS = {10: 'o', 15: 's', 20: '^'}


def plot_sensitivity(df: pd.DataFrame, output_dir: Path):
    """
    For each metric: one figure with lambda_cind on x-axis (evenly spaced),
    mean ± SE across reps on y-axis, one line per d_latent value.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    print('\nGenerating sensitivity plots...')

    # Keep only CI methods
    df_ci = df[df['method'].isin(LAMBDA_METHODS)].copy()
    if df_ci.empty:
        print('  No CI method data found, skipping sensitivity plots.')
        return

    # Map method name -> lambda value
    df_ci['lambda'] = df_ci['method'].map(
        {f'ci_reg_{lci:.2f}': lci for lci in LAMBDA_GRID}
    )

    # Evenly spaced integer positions for x-axis
    lambda_to_pos = {lci: i for i, lci in enumerate(LAMBDA_GRID)}
    lambda_labels = [str(lci) for lci in LAMBDA_GRID]
    positions     = list(range(len(LAMBDA_GRID)))

    for metric in DEFAULT_METRICS:
        mdf = df_ci[df_ci['metric'] == metric].copy()
        if mdf.empty:
            continue

        use_log = metric in LOG_SCALE_METRICS
        if use_log:
            mdf['value'] = np.log10(mdf['value'].clip(lower=1e-10))

        fig, ax = plt.subplots(figsize=(10, 6))

        for d_latent in D_LATENT_VALUES:
            sub = mdf[mdf['d_latent'] == d_latent]
            if sub.empty:
                continue

            agg = (sub.groupby('lambda')['value']
                   .agg(['mean', 'std', 'count'])
                   .reset_index())
            agg['se'] = agg['std'] / np.sqrt(agg['count'])
            agg['pos'] = agg['lambda'].map(lambda_to_pos)
            agg = agg.sort_values('pos')

            color  = D_LATENT_COLORS[d_latent]
            marker = D_LATENT_MARKERS[d_latent]

            ax.plot(agg['pos'], agg['mean'],
                    color=color, marker=marker, linewidth=2.5,
                    markersize=10, label=f'd = {d_latent}')
            ax.fill_between(agg['pos'],
                            agg['mean'] - agg['se'],
                            agg['mean'] + agg['se'],
                            alpha=0.2, color=color)

        ax.set_xticks(positions)
        ax.set_xticklabels(lambda_labels, fontsize=18, fontweight='bold')
        ax.set_xlabel(r'$\lambda_{\mathrm{CInd}}$',
                      fontsize=22, fontweight='bold')
        ax.set_ylabel(ylabel_str(metric), fontsize=22, fontweight='bold')
        ax.tick_params(axis='y', labelsize=18)
        ax.set_title(METRIC_TITLES.get(metric, metric),
                     fontsize=26, fontweight='bold')
        ax.legend(fontsize=18, framealpha=0.9)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        _save_fig(fig, output_dir / f'sensitivity_{metric}.png')


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Aggregate and plot structured simulation + DDPM results'
    )
    parser.add_argument(
        '--structured-dir', required=True,
        help='Root directory of structured results '
             '(e.g. results/scenarios_structured)'
    )
    parser.add_argument(
        '--diffusion-dir', required=True,
        help='Root directory of diffusion results '
             '(e.g. results/scenarios_structured_diffusion)'
    )
    parser.add_argument(
        '--output-dir', default=None,
        help='Output directory for all plots and summaries '
             '(default: results/scenarios_structured_plots)'
    )
    args = parser.parse_args()

    structured_dir = Path(args.structured_dir)
    diffusion_dir  = Path(args.diffusion_dir)
    output_dir     = Path(args.output_dir) if args.output_dir \
                     else Path('results/scenarios_structured_plots')

    # Per-type output subdirectories
    dir_struct      = output_dir / 'structured'
    dir_diff        = output_dir / 'diffusion'
    dir_combined    = output_dir / 'combined'
    dir_sensitivity = output_dir / 'sensitivity'
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load ----
    print('=' * 60)
    print('Loading results...')
    print('=' * 60)
    df_struct = load_structured_results(structured_dir)
    df_diff   = load_diffusion_results(diffusion_dir)

    # ---- Summary JSON ----
    print('\nBuilding summary JSON...')
    summary = build_summary(df_struct, df_diff)
    summary_path = output_dir / 'summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'  Saved: {summary_path}')

    # Print quick overview
    print('\nMean values (energy_distance):')
    for d_latent in D_LATENT_VALUES:
        key = f'd_latent_{d_latent}'
        if key not in summary:
            continue
        print(f'\n  d_latent={d_latent}:')
        for method in STRUCTURED_METHOD_ORDER:
            if method not in summary[key]:
                continue
            ed = summary[key][method].get('energy_distance', {})
            print(f'    {METHOD_LABELS[method]:<15}: '
                  f'{ed.get("mean", float("nan")):.4f} '
                  f'+/- {ed.get("std", float("nan")):.4f}  '
                  f'(n={ed.get("n", 0)})')
    if 'ddpm' in summary:
        ed = summary['ddpm'].get('energy_distance', {})
        print(f'\n  DDPM:')
        print(f'    {"DDPM":<15}: '
              f'{ed.get("mean", float("nan")):.4f} '
              f'+/- {ed.get("std", float("nan")):.4f}  '
              f'(n={ed.get("n", 0)})')

    # ---- Plots ----
    print('\n' + '=' * 60)
    if not df_struct.empty:
        plot_structured(df_struct, dir_struct)

    if not df_diff.empty:
        plot_diffusion(df_diff, dir_diff)

    if not df_struct.empty and not df_diff.empty:
        plot_combined(df_struct, df_diff, dir_combined)
    elif not df_struct.empty:
        print('Skipping combined plots (no diffusion results found).')
    elif not df_diff.empty:
        print('Skipping combined plots (no structured results found).')

    if not df_struct.empty:
        plot_sensitivity(df_struct, dir_sensitivity)

    print('\n' + '=' * 60)
    print(f'All outputs saved to: {output_dir}')
    print('=' * 60)


if __name__ == '__main__':
    main()
