"""
Aggregate results from scenario grid experiments.

This script aggregates metrics across:
- Different scenarios (K, d_z combinations)
- Different methods (ci_regularized, split_no_ci, shen_single)
- Multiple repetitions

Creates summary tables and identifies trends.
"""

import sys
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))


def load_scenario_results(results_dir: Path):
    """Load results from a scenario grid run."""
    summary_path = results_dir / 'overall_summary.json'
    
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary file not found: {summary_path}")
    
    with open(summary_path, 'r') as f:
        summary = json.load(f)
    
    return summary


def extract_all_metrics(summary: dict):
    """
    Extract all metrics into a structured DataFrame.
    
    Returns:
    --------
    df : pd.DataFrame
        Columns: scenario_name, K, d_z, method, rep, metric_name, value
    """
    data = []
    
    for scenario_name, scenario_results in summary['results'].items():
        # Parse scenario name to get K and d_z
        parts = scenario_name.split('_')
        K = int(parts[0][1:])  # Remove 'K' prefix
        d_z = int(parts[1][2:])  # Remove 'dz' prefix
        
        for method, method_results in scenario_results.items():
            # Filter successful runs
            successful_runs = [r for r in method_results if 'error' not in r]
            
            for run in successful_runs:
                rep = run['rep']
                metrics = run['metrics']
                
                for metric_name, value in metrics.items():
                    data.append({
                        'scenario_name': scenario_name,
                        'K': K,
                        'd_z': d_z,
                        'method': method,
                        'rep': rep,
                        'metric': metric_name,
                        'value': value
                    })
    
    df = pd.DataFrame(data)
    return df


def aggregate_by_scenario(df: pd.DataFrame):
    """
    Aggregate metrics by scenario and method.
    
    Returns:
    --------
    agg_df : pd.DataFrame
        Aggregated statistics for each scenario-method-metric combination
    """
    agg_df = df.groupby(['scenario_name', 'K', 'd_z', 'method', 'metric'])['value'].agg([
        ('n', 'count'),
        ('mean', 'mean'),
        ('std', 'std'),
        ('median', 'median'),
        ('q25', lambda x: np.percentile(x, 25)),
        ('q75', lambda x: np.percentile(x, 75)),
        ('min', 'min'),
        ('max', 'max')
    ]).reset_index()
    
    return agg_df


def create_scenario_comparison_table(agg_df: pd.DataFrame, metric_name: str):
    """
    Create a comparison table for a specific metric across scenarios.
    
    Returns:
    --------
    table : pd.DataFrame
        Pivot table with scenarios as rows and methods as columns
    """
    # Filter for specific metric
    metric_df = agg_df[agg_df['metric'] == metric_name].copy()
    
    # Create pivot table
    table = metric_df.pivot_table(
        values='mean',
        index=['K', 'd_z'],
        columns='method',
        aggfunc='first'
    )
    
    # Add std as well
    std_table = metric_df.pivot_table(
        values='std',
        index=['K', 'd_z'],
        columns='method',
        aggfunc='first'
    )
    
    # Combine mean ± std
    for col in table.columns:
        if col in std_table.columns:
            table[col] = table[col].apply(lambda x: f"{x:.4f}") + " ± " + std_table[col].apply(lambda x: f"{x:.4f}")
    
    return table


def analyze_scenario_effects(df: pd.DataFrame, metric_name: str):
    """
    Analyze the effect of K and d_z on a specific metric.
    
    Performs ANOVA and correlation analysis.
    """
    metric_df = df[df['metric'] == metric_name].copy()
    
    results = {}
    
    for method in metric_df['method'].unique():
        method_df = metric_df[metric_df['method'] == method]
        
        # Check if we have enough data for statistical tests
        n_K_values = len(method_df['K'].unique())
        n_dz_values = len(method_df['d_z'].unique())
        
        # ANOVA for K (need at least 2 groups)
        if n_K_values >= 2:
            K_groups = [group['value'].values for _, group in method_df.groupby('K')]
            f_stat_K, p_val_K = stats.f_oneway(*K_groups)
        else:
            f_stat_K, p_val_K = np.nan, np.nan
        
        # ANOVA for d_z (need at least 2 groups)
        if n_dz_values >= 2:
            dz_groups = [group['value'].values for _, group in method_df.groupby('d_z')]
            f_stat_dz, p_val_dz = stats.f_oneway(*dz_groups)
        else:
            f_stat_dz, p_val_dz = np.nan, np.nan
        
        # Correlation with K and d_z (need at least 2 points)
        if len(method_df) >= 2:
            corr_K, p_corr_K = stats.pearsonr(method_df['K'], method_df['value'])
            corr_dz, p_corr_dz = stats.pearsonr(method_df['d_z'], method_df['value'])
        else:
            corr_K, p_corr_K = np.nan, np.nan
            corr_dz, p_corr_dz = np.nan, np.nan
        
        results[method] = {
            'anova_K_f': f_stat_K,
            'anova_K_p': p_val_K,
            'anova_dz_f': f_stat_dz,
            'anova_dz_p': p_val_dz,
            'corr_K': corr_K,
            'corr_K_p': p_corr_K,
            'corr_dz': corr_dz,
            'corr_dz_p': p_corr_dz
        }
    
    return results


def print_scenario_summary(agg_df: pd.DataFrame):
    """Print summary of results across scenarios."""
    print("\n" + "=" * 100)
    print("SCENARIO GRID SUMMARY")
    print("=" * 100)
    
    scenarios = agg_df[['K', 'd_z']].drop_duplicates().sort_values(['K', 'd_z'])
    methods = agg_df['method'].unique()
    
    print(f"\nScenarios: {len(scenarios)} total")
    print(f"Methods: {', '.join(methods)}")
    print(f"Metrics per scenario: {agg_df['metric'].nunique()}")
    
    print("\n" + "-" * 100)
    print("Scenarios tested:")
    print("-" * 100)
    for _, row in scenarios.iterrows():
        print(f"  K={row['K']}, d_z={row['d_z']}")
    
    print("\n" + "=" * 100)


def print_metric_comparison(agg_df: pd.DataFrame, metric_name: str):
    """Print comparison table for a specific metric."""
    print(f"\n{'=' * 100}")
    print(f"METRIC: {metric_name.upper()}")
    print(f"{'=' * 100}")
    
    table = create_scenario_comparison_table(agg_df, metric_name)
    print(table.to_string())
    print()


def print_scenario_effects(df: pd.DataFrame, metric_name: str):
    """Print scenario effect analysis."""
    print(f"\n{'=' * 100}")
    print(f"SCENARIO EFFECTS FOR: {metric_name.upper()}")
    print(f"{'=' * 100}")
    
    effects = analyze_scenario_effects(df, metric_name)
    
    for method, stats_dict in effects.items():
        print(f"\n{method.upper()}:")
        print(f"  Effect of K:")
        print(f"    ANOVA: F={stats_dict['anova_K_f']:.4f}, p={stats_dict['anova_K_p']:.4f} {'***' if stats_dict['anova_K_p'] < 0.001 else ('*' if stats_dict['anova_K_p'] < 0.05 else '')}")
        print(f"    Correlation: r={stats_dict['corr_K']:.4f}, p={stats_dict['corr_K_p']:.4f}")
        print(f"  Effect of d_z:")
        print(f"    ANOVA: F={stats_dict['anova_dz_f']:.4f}, p={stats_dict['anova_dz_p']:.4f} {'***' if stats_dict['anova_dz_p'] < 0.001 else ('*' if stats_dict['anova_dz_p'] < 0.05 else '')}")
        print(f"    Correlation: r={stats_dict['corr_dz']:.4f}, p={stats_dict['corr_dz_p']:.4f}")
    
    print()


def main():
    parser = argparse.ArgumentParser(
        description='Aggregate results from scenario grid experiments'
    )
    parser.add_argument(
        'results_dir',
        type=str,
        help='Path to scenario grid results directory'
    )
    parser.add_argument(
        '--output',
        type=str,
        help='Output directory for aggregated results'
    )
    parser.add_argument(
        '--key-metrics',
        type=str,
        nargs='+',
        default=['relative_frobenius', 'relative_frobenius_pvalue', 'energy_distance', 'energy_distance_pvalue'],
        help='Key metrics to analyze'
    )
    
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    
    # Load results
    print("Loading scenario results...")
    summary = load_scenario_results(results_dir)
    
    # Extract all metrics
    print("Extracting metrics...")
    df = extract_all_metrics(summary)
    
    # Aggregate by scenario
    print("Aggregating by scenario...")
    agg_df = aggregate_by_scenario(df)
    
    # Print summary
    print_scenario_summary(agg_df)
    
    # Print key metric comparisons
    for metric in args.key_metrics:
        try:
            print_metric_comparison(agg_df, metric)
            print_scenario_effects(df, metric)
        except KeyError:
            print(f"Warning: Metric '{metric}' not found in results")
    
    # Save results if output directory specified
    if args.output:
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save full metrics DataFrame
        df.to_csv(output_dir / 'all_metrics.csv', index=False)
        print(f"Saved all metrics to: {output_dir / 'all_metrics.csv'}")
        
        # Save aggregated DataFrame
        agg_df.to_csv(output_dir / 'aggregated_metrics.csv', index=False)
        print(f"Saved aggregated metrics to: {output_dir / 'aggregated_metrics.csv'}")
        
        # Save comparison tables for key metrics
        for metric in args.key_metrics:
            try:
                table = create_scenario_comparison_table(agg_df, metric)
                table.to_csv(output_dir / f'comparison_{metric}.csv')
                print(f"Saved comparison table for {metric}")
            except KeyError:
                pass
        
        # Save scenario effects analysis
        effects_data = []
        for metric in args.key_metrics:
            try:
                effects = analyze_scenario_effects(df, metric)
                for method, stats_dict in effects.items():
                    effects_data.append({
                        'metric': metric,
                        'method': method,
                        **stats_dict
                    })
            except KeyError:
                pass
        
        if effects_data:
            effects_df = pd.DataFrame(effects_data)
            effects_df.to_csv(output_dir / 'scenario_effects.csv', index=False)
            print(f"Saved scenario effects analysis")
    
    print("\nDone!")


if __name__ == '__main__':
    main()
