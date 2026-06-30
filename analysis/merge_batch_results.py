#!/usr/bin/env python3
"""
Merge results from multiple SLURM batch directories into one overall summary.

Automatically ignores old merged_* directories.
"""

import json
from pathlib import Path
import argparse
import shutil
from datetime import datetime


def merge_batch_results(scenarios_dir: Path, output_dir: Path):
    """
    Merge all batch_* directories into unified results.
    
    Input structure:
        scenarios_dir/
        ├── batch_41927471/
        │   ├── overall_summary.json
        │   └── scenario_K2_dz3/
        ├── batch_41927472/
        │   ├── overall_summary.json
        │   └── scenario_K2_dz5/
        ├── merged_20260209_190339/  ← IGNORED automatically
        └── ...
    
    Output structure:
        output_dir/
        ├── overall_summary.json  ← merged summary
        ├── scenario_K2_dz3/
        ├── scenario_K2_dz5/
        └── ...
    """
    print("=" * 80)
    print("MERGING BATCH RESULTS")
    print("=" * 80)
    print()
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all batch directories (ONLY batch_*, ignore merged_*)
    all_dirs = sorted(scenarios_dir.glob('*'))
    batch_dirs = [d for d in all_dirs if d.is_dir() and d.name.startswith('batch_')]
    
    # Report what we found
    ignored_dirs = [d for d in all_dirs if d.is_dir() and not d.name.startswith('batch_')]
    
    print(f"Scanning directory: {scenarios_dir}")
    print(f"Found {len(batch_dirs)} batch directories to merge:")
    for bd in batch_dirs:
        print(f"  ✓ {bd.name}")
    
    if ignored_dirs:
        print(f"\nIgnoring {len(ignored_dirs)} non-batch directories:")
        for igd in ignored_dirs:
            print(f"  ⊗ {igd.name}")
    
    print()
    
    if len(batch_dirs) == 0:
        print("❌ ERROR: No batch_* directories found!")
        print(f"   Looking in: {scenarios_dir.absolute()}")
        return None
    
    # Collect all results
    merged_results = {}
    merged_scenarios = []
    methods = set()
    n_reps = None
    start_seed = None
    total_time = 0
    
    for batch_dir in batch_dirs:
        print(f"Processing {batch_dir.name}...")
        
        # Load summary from this batch
        summary_file = batch_dir / 'overall_summary.json'
        if not summary_file.exists():
            print(f"  ⚠ Warning: No overall_summary.json found, skipping")
            continue
        
        with open(summary_file) as f:
            summary = json.load(f)
        
        # Get scenarios list
        if 'scenarios' in summary:
            batch_scenarios = summary['scenarios']
            merged_scenarios.extend(batch_scenarios)
            print(f"  Found {len(batch_scenarios)} scenarios")
        
        # Get methods
        if 'methods' in summary:
            methods.update(summary['methods'])
        
        # Get n_reps
        if 'n_reps' in summary and n_reps is None:
            n_reps = summary['n_reps']
        
        # Get start_seed
        if 'start_seed' in summary and start_seed is None:
            start_seed = summary['start_seed']
        
        # Accumulate total time
        if 'total_time_hours' in summary:
            total_time += summary['total_time_hours']
        
        # Merge results
        if 'results' in summary:
            for scenario_name, scenario_results in summary['results'].items():
                if scenario_name in merged_results:
                    print(f"  ⚠ Warning: {scenario_name} already exists, skipping")
                else:
                    merged_results[scenario_name] = scenario_results
                    print(f"  ✓ Added {scenario_name}")
        
        # Copy scenario directories
        for scenario_dir in batch_dir.glob('scenario_*'):
            dest_dir = output_dir / scenario_dir.name
            
            if dest_dir.exists():
                print(f"  ⚠ Warning: {scenario_dir.name} already exists in output, skipping")
                continue
            
            print(f"  → Copying {scenario_dir.name}...")
            shutil.copytree(scenario_dir, dest_dir)
        
        print()
    
    # Remove duplicate scenarios (by name)
    unique_scenarios = []
    seen_names = set()
    for s in merged_scenarios:
        if s['name'] not in seen_names:
            unique_scenarios.append(s)
            seen_names.add(s['name'])
    
    # Create merged summary
    merged_summary = {
        'scenarios': unique_scenarios,
        'methods': sorted(list(methods)),
        'n_reps': n_reps,
        'start_seed': start_seed,
        'total_time_hours': total_time,
        'n_batches_merged': len(batch_dirs),
        'results': merged_results
    }
    
    # Save merged summary
    output_file = output_dir / 'overall_summary.json'
    with open(output_file, 'w') as f:
        json.dump(merged_summary, f, indent=2)
    
    print("=" * 80)
    print("MERGE COMPLETE")
    print("=" * 80)
    print(f"✓ Merged {len(batch_dirs)} batches")
    print(f"✓ Total scenarios: {len(merged_results)}")
    print(f"✓ Methods: {sorted(list(methods))}")
    print(f"✓ Reps per method: {n_reps}")
    print(f"✓ Total compute time: {total_time:.2f} hours")
    print(f"✓ Output directory: {output_dir}")
    print(f"✓ Overall summary: {output_file}")
    print()
    
    return merged_summary


def main():
    parser = argparse.ArgumentParser(
        description='Merge SLURM batch results into unified summary',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Merge all batch_* folders in results/scenarios
  python analysis/merge_batch_results.py results/scenarios
  
  # Merge with custom output directory
  python analysis/merge_batch_results.py results/scenarios --output-dir results/all_scenarios
  
Note: Automatically ignores merged_* directories from previous merges.
        """
    )
    parser.add_argument(
        'scenarios_dir',
        type=str,
        help='Directory containing batch_* subdirectories (e.g., results/scenarios)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory for merged results (default: scenarios_dir/merged_TIMESTAMP)'
    )
    
    args = parser.parse_args()
    
    scenarios_dir = Path(args.scenarios_dir)
    
    if not scenarios_dir.exists():
        print(f"❌ ERROR: Directory not found: {scenarios_dir}")
        return
    
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = scenarios_dir / f'merged_{timestamp}'
    
    result = merge_batch_results(scenarios_dir, output_dir)
    
    if result:
        print("=" * 80)
        print("NEXT STEPS")
        print("=" * 80)
        print()
        print("1. Generate comparison plots:")
        print(f"   python analysis/plot_scenarios.py {output_dir}")
        print()
        print("2. Create CSV summary:")
        print(f"   python analysis/aggregate_scenarios.py {output_dir}")
        print()


if __name__ == '__main__':
    main()