"""
Plot comparison results from multiple repetitions.
"""

import sys
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

METHOD_ORDER = ['ci_regularized', 'split_no_ci', 'ci_regularized_oracle', 'ae', 'vae', 'shen_single']

def apply_signed_log(values):
    """
    Apply signed log10 transform: sign(x) * log10(abs(x))
    
    Handles negative values while preserving sign information.
    Returns NaN for values that are exactly 0.
    """
    result = np.sign(values) * np.log10(np.abs(values))
    return result


def load_results(comparison_dir: Path):
    """Load results from a comparison directory."""
    summary_path = comparison_dir / 'summary.json'
    
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary file not found: {summary_path}")
    
    with open(summary_path, 'r') as f:
        summary = json.load(f)
    
    return summary


def prepare_plot_data(results: dict):
    """
    Prepare data for plotting.
    
    Returns a DataFrame with all metrics for all methods and repetitions.
    """
    methods = results['methods']
    
    data = []
    
    for method in methods:
        method_results = results['results'][method]
        
        # Filter out failed runs
        successful_runs = [r for r in method_results if 'error' not in r]
        
        for run in successful_runs:
            metrics = run['metrics']
            rep = run['rep']
            
            for metric_name, value in metrics.items():
                data.append({
                    'method': method,
                    'rep': rep,
                    'metric': metric_name,
                    'value': value
                })
    
    df = pd.DataFrame(data)
    return df


def should_use_log_scale(metric_name: str) -> bool:
    """Determine if a metric should use log10 scale."""
    log_scale_metrics = [
        'relative_frobenius',
        # 'energy_distance',
        'ks_ks_statistics_mean',
        'categorical_tv_distance_mean'
    ]
    return metric_name in log_scale_metrics


def plot_metric_comparison(
    df: pd.DataFrame,
    metric_name: str,
    output_path: Path = None,
    title: str = None,
    ylabel: str = None
):
    """
    Create box plot comparing methods for a specific metric.
    """
    # Filter data for this metric
    metric_df = df[df['metric'] == metric_name].copy()
    
    if len(metric_df) == 0:
        print(f"Warning: No data found for metric '{metric_name}'")
        return
    
    # Check if metric should use log scale
    use_log = should_use_log_scale(metric_name)
    
    # Apply log10 if needed
    if use_log:
        if metric_name == 'energy_distance':
            # Use signed log for energy_distance (can be negative)
            metric_df['value'] = apply_signed_log(metric_df['value'])
        else:
            # Regular log for other metrics (always positive)
            metric_df['value'] = np.log10(metric_df['value'])
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    order = [m for m in METHOD_ORDER if m in metric_df['method'].values]

    # Create box plot
    sns.boxplot(
        data=metric_df,
        x='method',
        y='value',
        hue='method',
        ax=ax,
        palette='Set2',
        legend=False,
        order=order
    )
    
    # Add swarm plot for individual points
    sns.swarmplot(
        data=metric_df,
        x='method',
        y='value',
        hue='method',
        ax=ax,
        palette=['black'] * len(metric_df['method'].unique()),
        alpha=0.3,
        size=3,
        legend=False,
        order=order
    )
    
    # Formatting
    if title is None:
        title = f'{metric_name.replace("_", " ").title()}'
        if use_log:
            title += ' (log10 scale)'
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    ax.set_xlabel('Method', fontsize=12)
    if ylabel is None:
        ylabel = metric_name.replace('_', ' ').title()
        if use_log:
            if metric_name == 'energy_distance':
                ylabel += ' (signed log10)'
            else:
                ylabel += ' (log10)'
    ax.set_ylabel(ylabel, fontsize=12)
    
    # Rotate x-axis labels
    plt.xticks(rotation=45, ha='right')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to: {output_path}")
    
    plt.close()


def plot_multiple_metrics(
    df: pd.DataFrame,
    metrics: list,
    output_path: Path = None,
    figsize: tuple = (15, 10)
):
    """
    Create a grid of box plots for multiple metrics.
    """
    n_metrics = len(metrics)
    n_cols = 2
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten()
    
    for idx, metric_name in enumerate(metrics):
        ax = axes[idx]
        
        # Filter data for this metric
        metric_df = df[df['metric'] == metric_name].copy()
        
        if len(metric_df) == 0:
            ax.text(0.5, 0.5, f'No data for\n{metric_name}',
                   ha='center', va='center', transform=ax.transAxes)
            continue
        
        # Check if metric should use log scale
        use_log = should_use_log_scale(metric_name)
        
        # Apply log10 if needed
        if use_log:
            if metric_name == 'energy_distance':
                # Use signed log for energy_distance (can be negative)
                metric_df['value'] = apply_signed_log(metric_df['value'])
            else:
                # Regular log for other metrics (always positive)
                metric_df['value'] = np.log10(metric_df['value'])
        
        order = [m for m in METHOD_ORDER if m in metric_df['method'].values]

        # Create box plot
        sns.boxplot(
            data=metric_df,
            x='method',
            y='value',
            hue='method',
            ax=ax,
            palette='Set2',
            legend=False,
            order=order
        )
        
        # Add swarm plot
        sns.swarmplot(
            data=metric_df,
            x='method',
            y='value',
            hue='method',
            ax=ax,
            palette=['black'] * len(metric_df['method'].unique()),
            alpha=0.3,
            size=2,
            legend=False,
            order=order
        )
        
        # Formatting
        title = metric_name.replace('_', ' ').title()
        if use_log:
            if metric_name == 'energy_distance':
                title += ' (signed log10)'
            else:
                title += ' (log10)'
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('')
        ylabel = metric_name.replace('_', ' ').title()
        if use_log:
            if metric_name == 'energy_distance':
                ylabel += ' (signed log10)'
            else:
                ylabel += ' (log10)'
        ax.set_ylabel(ylabel, fontsize=9)
        ax.tick_params(axis='x', rotation=45)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # Hide unused subplots
    for idx in range(n_metrics, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Comparison of Methods Across Metrics', 
                fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved multi-metric plot to: {output_path}")
    
    plt.close()


def plot_training_curves(comparison_dir: Path, output_path: Path = None):
    """
    Plot training curves for all methods (if available).
    """
    summary_path = comparison_dir / 'summary.json'
    with open(summary_path, 'r') as f:
        summary = json.load(f)
    
    methods = summary['methods']
    
    fig, axes = plt.subplots(1, len(methods), figsize=(15, 4))
    if len(methods) == 1:
        axes = [axes]
    
    for idx, method in enumerate(methods):
        ax = axes[idx]
        
        # Get first successful run
        method_results = summary['results'][method]
        successful_runs = [r for r in method_results if 'error' not in r]
        
        if len(successful_runs) == 0:
            ax.text(0.5, 0.5, 'No successful runs',
                   ha='center', va='center', transform=ax.transAxes)
            continue
        
        # Load training history from first run
        first_run = successful_runs[0]
        history_path = Path(first_run['output_dir']) / 'training_history.json'
        
        if not history_path.exists():
            ax.text(0.5, 0.5, 'No training history',
                   ha='center', va='center', transform=ax.transAxes)
            continue
        
        with open(history_path, 'r') as f:
            history = json.load(f)
        
        # Plot training loss
        if 'loss_total' in history:
            ax.plot(history['loss_total'], label='Total Loss', linewidth=2)
        
        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel('Loss', fontsize=11)
        ax.set_title(f'{method.replace("_", " ").title()}',
                    fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Training Curves (First Repetition)', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved training curves to: {output_path}")
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Plot comparison results')
    parser.add_argument(
        'comparison_dir',
        type=str,
        help='Path to comparison directory'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        help='Output directory for plots'
    )
    parser.add_argument(
        '--metrics',
        type=str,
        nargs='+',
        default=[
            'relative_frobenius',
            'relative_frobenius_pvalue',
            'energy_distance',
            'energy_distance_pvalue',
            'ks_ks_statistics_mean',
            'categorical_tv_distance_mean'
        ],
        help='Metrics to plot'
    )
    
    args = parser.parse_args()
    
    comparison_dir = Path(args.comparison_dir)
    
    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = comparison_dir / 'plots'
        output_dir.mkdir(exist_ok=True)
    
    # Load results
    print("Loading results...")
    results = load_results(comparison_dir)
    
    # Prepare plot data
    print("Preparing plot data...")
    df = prepare_plot_data(results)
    
    # Create individual plots for key metrics
    print("Creating individual metric plots...")
    for metric in args.metrics:
        try:
            plot_metric_comparison(
                df,
                metric,
                output_path=output_dir / f'{metric}.png'
            )
        except Exception as e:
            print(f"Error plotting {metric}: {e}")
    
    # Create multi-metric plot
    print("Creating multi-metric comparison plot...")
    try:
        plot_multiple_metrics(
            df,
            args.metrics,
            output_path=output_dir / 'multi_metric_comparison.png'
        )
    except Exception as e:
        print(f"Error creating multi-metric plot: {e}")
    
    # Create training curves plot
    print("Creating training curves plot...")
    try:
        plot_training_curves(
            comparison_dir,
            output_path=output_dir / 'training_curves.png'
        )
    except Exception as e:
        print(f"Error creating training curves plot: {e}")
    
    print(f"\nAll plots saved to: {output_dir}")
    print("Done!")


if __name__ == '__main__':
    main()