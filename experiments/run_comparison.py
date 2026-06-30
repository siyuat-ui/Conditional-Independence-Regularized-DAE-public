"""
Run comparison experiment across multiple methods and repetitions.

This script is designed to be run on a cluster with multiple jobs.
"""

import sys
import argparse
from pathlib import Path
import json
import numpy as np
from datetime import datetime
import time

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from src.utils.config import ExperimentConfig
from run_single_experiment import run_experiment


def run_comparison(
    base_config_path: Path,
    methods: list,
    n_reps: int,
    start_seed: int = 42,
    output_base_dir: Path = None
):
    """
    Run comparison across methods with multiple repetitions.
    
    Parameters:
    -----------
    base_config_path : Path
        Path to base configuration file
    methods : list
        List of methods to compare
    n_reps : int
        Number of repetitions
    start_seed : int
        Starting seed (will use start_seed, start_seed+1, ..., start_seed+n_reps-1)
    output_base_dir : Path
        Base directory for results
    """
    print("=" * 80)
    print("RUNNING COMPARISON EXPERIMENT")
    print("=" * 80)
    print(f"Methods: {methods}")
    print(f"Number of repetitions: {n_reps}")
    print(f"Seeds: {start_seed} to {start_seed + n_reps - 1}")
    print()
    
    # Load base configuration
    base_config = ExperimentConfig.from_yaml(base_config_path)
    
    if output_base_dir is None:
        output_base_dir = Path(base_config.results_dir)
    else:
        output_base_dir = Path(output_base_dir)
    
    # Create timestamp for this comparison run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    comparison_dir = output_base_dir / f'comparison_{timestamp}'
    
    print(f"Results will be saved to: {comparison_dir}")
    print()
    
    # Track results
    all_results = {method: [] for method in methods}
    
    total_experiments = len(methods) * n_reps
    completed = 0
    
    start_time = time.time()
    
    # Run experiments
    for method in methods:
        print("\n" + "=" * 80)
        print(f"METHOD: {method.upper()}")
        print("=" * 80)
        print()
        
        for rep in range(n_reps):
            seed = start_seed + rep
            
            print(f"\n{'='*80}")
            print(f"Repetition {rep + 1}/{n_reps} (Seed: {seed})")
            print(f"{'='*80}\n")
            
            # Create configuration for this experiment
            config = ExperimentConfig.from_yaml(base_config_path)
            config.method = method
            config.seed = seed
            config.__post_init__()  # Re-adjust parameters for method
            
            # Set output directory
            output_dir = comparison_dir / method / f'rep_{rep+1:03d}'
            
            try:
                # Run experiment
                metrics = run_experiment(config, output_dir)
                
                # Store results
                all_results[method].append({
                    'rep': rep + 1,
                    'seed': seed,
                    'metrics': metrics,
                    'output_dir': str(output_dir)
                })
                
                completed += 1
                
                # Print progress
                elapsed = time.time() - start_time
                avg_time = elapsed / completed
                remaining = (total_experiments - completed) * avg_time
                
                print(f"\nProgress: {completed}/{total_experiments} experiments completed")
                print(f"Elapsed: {elapsed/3600:.2f} hours")
                print(f"Estimated remaining: {remaining/3600:.2f} hours")
                print()
                
            except Exception as e:
                print(f"\nERROR in {method}, rep {rep + 1}:")
                print(f"  {str(e)}")
                print("Continuing with next experiment...")
                
                all_results[method].append({
                    'rep': rep + 1,
                    'seed': seed,
                    'error': str(e),
                    'output_dir': str(output_dir)
                })
                
                continue
    
    # Save summary
    summary_path = comparison_dir / 'summary.json'
    with open(summary_path, 'w') as f:
        json.dump({
            'methods': methods,
            'n_reps': n_reps,
            'start_seed': start_seed,
            'timestamp': timestamp,
            'total_time_hours': (time.time() - start_time) / 3600,
            'results': all_results
        }, f, indent=2)
    
    print("\n" + "=" * 80)
    print("COMPARISON COMPLETED")
    print("=" * 80)
    print(f"Total time: {(time.time() - start_time)/3600:.2f} hours")
    print(f"Summary saved to: {summary_path}")
    print()
    
    # Print quick summary
    print("Quick Summary:")
    print("-" * 80)
    for method in methods:
        successful = len([r for r in all_results[method] if 'error' not in r])
        print(f"{method}: {successful}/{n_reps} successful runs")
    print("-" * 80)
    print()
    
    return all_results


def main():
    parser = argparse.ArgumentParser(
        description='Run comparison experiment across methods'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='experiments/configs/default_config.yaml',
        help='Path to base configuration file'
    )
    parser.add_argument(
        '--methods',
        type=str,
        nargs='+',
        default=['ci_regularized', 'split_no_ci', 'shen_single'],
        choices=['ci_regularized', 'split_no_ci', 'shen_single'],
        help='Methods to compare'
    )
    parser.add_argument(
        '--n-reps',
        type=int,
        default=100,
        help='Number of repetitions'
    )
    parser.add_argument(
        '--start-seed',
        type=int,
        default=42,
        help='Starting random seed'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        help='Base output directory'
    )
    parser.add_argument(
        '--rep-start',
        type=int,
        help='Start repetition (for parallel runs on cluster)'
    )
    parser.add_argument(
        '--rep-end',
        type=int,
        help='End repetition (for parallel runs on cluster)'
    )
    
    args = parser.parse_args()
    
    # If rep_start and rep_end are specified, run only those repetitions
    # This is useful for parallel execution on a cluster
    if args.rep_start is not None and args.rep_end is not None:
        print(f"Running repetitions {args.rep_start} to {args.rep_end}")
        
        # Adjust n_reps and start_seed for this subset
        n_reps = args.rep_end - args.rep_start + 1
        start_seed = args.start_seed + args.rep_start - 1
    else:
        n_reps = args.n_reps
        start_seed = args.start_seed
    
    results = run_comparison(
        base_config_path=Path(args.config),
        methods=args.methods,
        n_reps=n_reps,
        start_seed=start_seed,
        output_base_dir=Path(args.output_dir) if args.output_dir else None
    )


if __name__ == '__main__':
    main()
