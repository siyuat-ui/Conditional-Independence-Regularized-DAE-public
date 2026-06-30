"""
Visualize and compare results from real dataset experiments.

Works with any dataset (obesity, steel, etc.)

Usage:
  python analysis/plot_real_data_results.py results/obesity_cluster
  python analysis/plot_real_data_results.py results/steel_cluster
"""

import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

METHOD_ORDER = ['ci_regularized', 'split_no_ci', 'ae', 'vae', 'shen_single']

def load_results(results_dir: Path):
    """Load all results from experiment directory."""
    print(f"Loading results from: {results_dir}")
    
    # Load summary
    summary_path = results_dir / 'summary.json'
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary not found: {summary_path}")
    
    with open(summary_path) as f:
        summary = json.load(f)
    
    # Extract data
    data = []
    for method, method_results in summary['results'].items():
        for d_latent, result in method_results.items():
            if 'error' in result:
                print(f"  Skipping {method} d_latent={d_latent}: {result['error']}")
                continue
            
            metrics = result['metrics']
            data.append({
                'method': method,
                'd_latent': int(d_latent),
                'relative_frobenius': metrics.get('relative_frobenius', np.nan),
                'energy_distance': metrics.get('energy_distance', np.nan),
                'ks_ks_statistics_mean': metrics.get('ks_ks_statistics_mean', np.nan),
                'categorical_tv_distance_mean': metrics.get('categorical_tv_distance_mean', np.nan)
            })
    
    df = pd.DataFrame(data)
    print(f"Loaded {len(df)} results")
    print(f"  Methods: {sorted(df['method'].unique())}")
    print(f"  d_latent values: {sorted(df['d_latent'].unique())}")
    print()
    
    return df


def plot_comparison_per_d_latent(df: pd.DataFrame, output_dir: Path):
    """Create comparison plots for each d_latent value."""
    print("Creating comparison plots per d_latent...")
    
    d_latent_values = sorted(df['d_latent'].unique())
    
    metrics_info = [
        ('relative_frobenius', 'Relative Frobenius Norm', True),
        ('energy_distance', 'Energy Distance', True),
        ('ks_ks_statistics_mean', 'KS Statistics (Mean)', True),
        ('categorical_tv_distance_mean', 'Categorical TV Distance (Mean)', True)
    ]
    
    for d_latent in d_latent_values:
        df_subset = df[df['d_latent'] == d_latent]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        for idx, (metric, title, use_log) in enumerate(metrics_info):
            ax = axes[idx]
            
            metric_df = df_subset[['method', metric]].dropna()
            
            if len(metric_df) == 0:
                ax.text(0.5, 0.5, f'No data for\n{metric}',
                       ha='center', va='center', transform=ax.transAxes)
                continue
            
            # Apply log if needed
            if use_log:
                metric_df[metric] = np.log10(metric_df[metric])
                title += ' (log₁₀)'
            
            order = [m for m in METHOD_ORDER if m in metric_df['method'].values]

            # Box plot
            sns.boxplot(
                data=metric_df, x='method', y=metric,
                hue='method', ax=ax, palette='Set2', legend=False,
                order=order
            )
            
            # Swarm plot
            sns.swarmplot(
                data=metric_df, x='method', y=metric,
                hue='method', ax=ax,
                palette=['black'] * len(metric_df['method'].unique()),
                alpha=0.4, size=4, legend=False,
                order=order
            )
            
            # Mean marker
            for i, method in enumerate(metric_df['method'].unique()):
                method_data = metric_df[metric_df['method'] == method][metric]
                mean_val = method_data.mean()
                ax.plot(i, mean_val, 'rD', markersize=8, label='Mean' if i == 0 else '')
            
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.set_xlabel('')
            ax.set_ylabel(metric, fontsize=10)
            ax.tick_params(axis='x', rotation=45)
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=9)
            ax.grid(True, alpha=0.3, axis='y')
            
            if idx == 0:
                ax.legend(fontsize=8)
        
        plt.suptitle(f'Method Comparison (d_latent={d_latent})',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        plot_path = output_dir / f'comparison_d_latent_{d_latent}.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Saved: {plot_path.name}")


def plot_metrics_vs_d_latent(df: pd.DataFrame, output_dir: Path):
    """Create line plots showing metrics vs d_latent for each method."""
    print("\nCreating metrics vs d_latent plots...")
    
    metrics_info = [
        ('relative_frobenius', 'Relative Frobenius Norm (log₁₀)', True),
        ('energy_distance', 'Energy Distance (log₁₀)', True),
        ('ks_ks_statistics_mean', 'KS Statistics Mean (log₁₀)', True),
        ('categorical_tv_distance_mean', 'Categorical TV Distance Mean (log₁₀)', True)
    ]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, (metric, title, use_log) in enumerate(metrics_info):
        ax = axes[idx]
        
        metric_df = df[['method', 'd_latent', metric]].dropna()
        
        if len(metric_df) == 0:
            ax.text(0.5, 0.5, f'No data for\n{metric}',
                   ha='center', va='center', transform=ax.transAxes)
            continue
        
        # Apply log if needed
        if use_log:
            metric_df[metric] = np.log10(metric_df[metric])
        
        # Plot line for each method
        for method in [m for m in METHOD_ORDER if m in metric_df['method'].unique()]:
            method_data = metric_df[metric_df['method'] == method].sort_values('d_latent')
            ax.plot(
                method_data['d_latent'],
                method_data[metric],
                marker='o',
                label=method,
                linewidth=2,
                markersize=6
            )
        
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Latent Dimension (d_latent)', fontsize=10)
        ax.set_ylabel(metric, fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Performance vs Latent Dimension',
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    plot_path = output_dir / 'metrics_vs_d_latent.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: {plot_path.name}")


def plot_heatmaps(df: pd.DataFrame, output_dir: Path):
    """Create heatmaps showing metrics across methods and d_latent."""
    print("\nCreating heatmaps...")
    
    metrics_info = [
        ('relative_frobenius', 'Relative Frobenius Norm', True),
        ('energy_distance', 'Energy Distance', True),
        ('ks_ks_statistics_mean', 'KS Statistics (Mean)', True),
        ('categorical_tv_distance_mean', 'Categorical TV Distance (Mean)', True)
    ]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    for idx, (metric, title, use_log) in enumerate(metrics_info):
        ax = axes[idx]
        
        # Pivot table
        metric_df = df[['method', 'd_latent', metric]].dropna()
        
        if len(metric_df) == 0:
            ax.text(0.5, 0.5, f'No data for\n{metric}',
                   ha='center', va='center', transform=ax.transAxes)
            continue
        
        # Apply log if needed
        if use_log:
            metric_df[metric] = np.log10(metric_df[metric])
            title += ' (log₁₀)'
        
        pivot = metric_df.pivot_table(
            index='method',
            columns='d_latent',
            values=metric
        )
        
        # Heatmap
        sns.heatmap(
            pivot,
            annot=True,
            fmt='.3f',
            cmap='RdYlGn_r',  # Red=bad, Green=good
            ax=ax,
            cbar_kws={'label': metric}
        )
        
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Latent Dimension', fontsize=10)
        ax.set_ylabel('Method', fontsize=10)
    
    plt.suptitle('Performance Heatmaps: Methods × Latent Dimensions',
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    plot_path = output_dir / 'heatmaps.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: {plot_path.name}")


def create_summary_table(df: pd.DataFrame, output_dir: Path):
    """Create summary CSV table."""
    print("\nCreating summary table...")
    
    # Round values for readability
    df_summary = df.copy()
    for col in ['relative_frobenius', 'energy_distance', 'ks_ks_statistics_mean', 'categorical_tv_distance_mean']:
        if col in df_summary.columns:
            df_summary[col] = df_summary[col].round(6)
    
    # Sort by method and d_latent
    df_summary = df_summary.sort_values(['method', 'd_latent'])
    
    # Save
    csv_path = output_dir / 'summary_results.csv'
    df_summary.to_csv(csv_path, index=False)
    
    print(f"  ✓ Saved: {csv_path.name}")
    print()
    
    # Print top performers
    print("Top performers by metric:")
    for metric in ['energy_distance', 'relative_frobenius']:
        if metric in df.columns:
            best = df.nsmallest(5, metric)[['method', 'd_latent', metric]]
            print(f"\n{metric}:")
            print(best.to_string(index=False))
    print()


def main():
    parser = argparse.ArgumentParser(
        description='Visualize real dataset experiment results (obesity, steel, etc.)'
    )
    parser.add_argument(
        'results_dir',
        type=str,
        help='Path to results directory'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        help='Output directory for plots (default: same as results_dir/plots)'
    )
    
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = results_dir / 'plots'
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    dataset_name = results_dir.name.replace('_cluster', '').replace('_', ' ').title()
    print(f"REAL DATASET RESULTS VISUALIZATION - {dataset_name}")
    print("=" * 80)
    print()
    
    # Load results
    df = load_results(results_dir)
    
    # Create visualizations
    plot_comparison_per_d_latent(df, output_dir)
    plot_metrics_vs_d_latent(df, output_dir)
    plot_heatmaps(df, output_dir)
    create_summary_table(df, output_dir)
    
    print("=" * 80)
    print("VISUALIZATION COMPLETE")
    print("=" * 80)
    print(f"All plots saved to: {output_dir}")
    print()


if __name__ == '__main__':
    main()
