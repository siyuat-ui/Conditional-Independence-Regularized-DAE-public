"""
Visualize DPA (ci_regularized), DPA (split_no_ci), and TabSyn
comparison results on UCI Adult dataset.

Produces:
  - comparison_boxplots.png  : box + swarm plots for both metrics
  - summary_table.csv        : mean ± std table

Usage:
    python analysis/plot_adult_comparison.py results/adult_comparison
    python analysis/plot_adult_comparison.py results/adult_comparison \
        --output-dir results/adult_comparison/plots
"""

import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

plt.style.use('seaborn-v0_8-whitegrid')

METHOD_ORDER = ['dpa_ci', 'dpa_no_ci', 'tabsyn']

METHOD_LABELS = {
    'dpa_ci':    'CI-Reg (DPA)',
    'dpa_no_ci': 'Split (No CI)',
    'tabsyn':    'TabSyn',
}

PALETTE = {
    'dpa_ci':    '#4878CF',
    'dpa_no_ci': '#6ACC65',
    'tabsyn':    '#E36F4E',
}

METRICS = ['energy_distance', 'relative_frobenius']

METRIC_TITLES = {
    'energy_distance':    'Energy Distance',
    'relative_frobenius': 'Relative Frobenius Norm',
}


# ============================================================================
# Load
# ============================================================================

def load_results(results_dir: Path):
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
            if r.get('status') != 'ok':
                continue
            m = r['metrics']
            rows.append({
                'rep':                rep,
                'method':             method,
                'method_label':       METHOD_LABELS[method],
                'energy_distance':    m['energy_distance'],
                'relative_frobenius': m['relative_frobenius'],
            })

    df = pd.DataFrame(rows)
    counts = df['method'].value_counts().to_dict() if not df.empty else {}
    print(f'Loaded {len(df)} successful rep-method pairs: {counts}')
    return df, summary


# ============================================================================
# Plots
# ============================================================================

def plot_comparison_boxplots(df: pd.DataFrame, output_path: Path):
    """Box + swarm + mean diamond for both metrics side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, metric in zip(axes, METRICS):
        sub   = df[['method_label', metric]].dropna()
        order = [METHOD_LABELS[m] for m in METHOD_ORDER
                 if METHOD_LABELS[m] in sub['method_label'].values]
        colors = [PALETTE[m] for m in METHOD_ORDER
                  if METHOD_LABELS[m] in sub['method_label'].values]

        sns.boxplot(
            data=sub, x='method_label', y=metric,
            order=order,
            hue='method_label', hue_order=order,
            palette=colors,
            ax=ax, legend=False,
            width=0.5,
        )
        sns.swarmplot(
            data=sub, x='method_label', y=metric,
            order=order,
            hue='method_label', hue_order=order,
            palette=['black'] * len(order),
            ax=ax, legend=False,
            alpha=0.55, size=5,
        )

        # Mean diamond
        for pos, label in enumerate(order):
            vals = sub[sub['method_label'] == label][metric]
            ax.plot(pos, vals.mean(), 'rD', markersize=9, zorder=6,
                    label='Mean' if pos == 0 else '')

        ax.set_title(METRIC_TITLES[metric], fontsize=13, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel(METRIC_TITLES[metric], fontsize=11)
        ax.tick_params(axis='x', labelsize=11)
        ax.grid(True, alpha=0.3, axis='y')
        if metric == METRICS[0]:
            ax.legend(fontsize=9, loc='upper right')

    n_reps = df['rep'].nunique()
    plt.suptitle(
        f'CI-Reg (DPA) vs Split (No CI) vs TabSyn — UCI Adult Dataset\n'
        f'({n_reps} reps, evaluated in original scale, '
        f'continuous + one-hot categorical)',
        fontsize=12, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_path}')


# ============================================================================
# Summary table
# ============================================================================

def print_and_save_table(df: pd.DataFrame, output_path: Path):
    """Print mean ± std table and save as CSV."""
    rows = []
    for method in METHOD_ORDER:
        method_df = df[df['method'] == method]
        if method_df.empty:
            continue
        row = {'Method': METHOD_LABELS[method]}
        for metric in METRICS:
            vals = method_df[metric].dropna()
            row[f'{METRIC_TITLES[metric]} (mean)'] = vals.mean()
            row[f'{METRIC_TITLES[metric]} (std)']  = vals.std(ddof=1)
            row['n reps'] = len(vals)
        rows.append(row)

    table_df = pd.DataFrame(rows).set_index('Method')

    print('\n' + '=' * 72)
    print('SUMMARY TABLE')
    print('=' * 72)
    for method in METHOD_ORDER:
        label = METHOD_LABELS[method]
        if label not in table_df.index:
            continue
        print(f'\n{label}:')
        for metric in METRICS:
            m = table_df.loc[label, f'{METRIC_TITLES[metric]} (mean)']
            s = table_df.loc[label, f'{METRIC_TITLES[metric]} (std)']
            n = int(table_df.loc[label, 'n reps'])
            print(f'  {METRIC_TITLES[metric]:<28}: {m:.6f} ± {s:.6f}  (n={n})')

    table_df.round(6).to_csv(output_path)
    print(f'\nSaved table: {output_path}')


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Plot DPA vs TabSyn adult comparison results'
    )
    parser.add_argument('results_dir',  type=str)
    parser.add_argument('--output-dir', type=str, default=None)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir  = Path(args.output_dir) if args.output_dir else results_dir / 'plots'
    output_dir.mkdir(parents=True, exist_ok=True)

    df, summary = load_results(results_dir)

    if df.empty:
        print('No successful results found.')
        return

    plot_comparison_boxplots(df, output_dir / 'comparison_boxplots.png')
    print_and_save_table(df, output_dir / 'summary_table.csv')

    print(f'\nAll outputs saved to: {output_dir}')


if __name__ == '__main__':
    main()
