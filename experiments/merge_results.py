"""
Merge multiple scenario grid batch result directories into a single
overall_summary.json suitable for plot_scenarios.py.

Each batch directory produced by run_scenarios.py contains one
scenario_summary.json per scenario subdirectory, e.g.:

    batch_44093855/
        scenario_K2_dz3/
            scenario_summary.json
            ci_regularized/rep_001/...
        scenario_K2_dz5/
            scenario_summary.json
        ...

This script collects all scenario_summary.json files across all batch
directories, merges the run lists, de-duplicates by rep index, and
writes a single overall_summary.json to the output directory.

Usage
-----
# Merge all batches
python experiments/merge_results.py \\
    --input-dirs results/scenarios_linear/batch_* \\
    --output-dir results/scenarios_linear/merged

# Dry run: print stats without writing
python experiments/merge_results.py \\
    --input-dirs results/scenarios_linear/batch_* \\
    --output-dir results/scenarios_linear/merged \\
    --dry-run

# Also copy per-rep files (metrics.json, plots) into output dir
python experiments/merge_results.py \\
    --input-dirs results/scenarios_linear/batch_* \\
    --output-dir results/scenarios_linear/merged \\
    --copy-artifacts
"""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path


# ============================================================================
# Core merge logic
# ============================================================================

def collect_batch_dirs(input_dirs: list[Path]) -> list[Path]:
    """
    Return only directories that contain at least one scenario_summary.json.
    Non-directories (e.g. .zip files) are skipped with a warning.
    """
    valid = []
    for d in input_dirs:
        if not d.is_dir():
            print(f"  Warning: skipping {d} — not a directory")
            continue
        scenario_summaries = list(d.rglob('scenario_summary.json'))
        if scenario_summaries:
            valid.append(d)
        else:
            print(f"  Warning: skipping {d} — no scenario_summary.json found")
    return valid


def load_summary(batch_dir: Path) -> dict:
    """
    Build an overall summary dict from all scenario_summary.json files
    found recursively under batch_dir.

    Each scenario_summary.json lives at:
        batch_dir / scenario_K{K}_dz{dz} / scenario_summary.json
    and has the structure:
        {'results': {method: [run_dicts]}}

    Returns:
        {'results': {scenario_name: {method: [run_dicts]}}}
    """
    results = {}
    for path in sorted(batch_dir.rglob('scenario_summary.json')):
        scenario_name = path.parent.name
        with open(path, 'r') as f:
            data = json.load(f)
        if 'results' not in data:
            raise ValueError(f"No 'results' key in {path}")
        results[scenario_name] = data['results']

    if not results:
        raise ValueError(f"No scenario_summary.json files found under {batch_dir}")

    return {'results': results}


def merge_summaries(summaries: list[dict]) -> dict:
    """
    Merge a list of overall summary dicts.

    Merging strategy:
      - Concatenate run lists across batches for each (scenario, method)
      - De-duplicate by rep index (last-write-wins if the same rep appears
        in multiple batches, e.g. from a requeued job)
      - Sort by rep index in the final output
    """
    # merged[scenario][method][rep] = run_dict
    merged: dict[str, dict[str, dict[int, dict]]] = defaultdict(
        lambda: defaultdict(dict)
    )

    for summary in summaries:
        for scenario_name, scenario_results in summary['results'].items():
            for method, run_list in scenario_results.items():
                for run in run_list:
                    rep = run.get('rep', -1)
                    merged[scenario_name][method][rep] = run

    # Convert back to sorted lists
    results = {}
    for scenario_name, scenario_results in merged.items():
        results[scenario_name] = {}
        for method, rep_dict in scenario_results.items():
            results[scenario_name][method] = [
                rep_dict[rep] for rep in sorted(rep_dict.keys())
            ]

    return {'results': results}


def print_merge_stats(merged: dict, batch_dirs: list[Path]):
    """Print a human-readable summary of the merged results."""
    results  = merged['results']
    scenarios = sorted(results.keys())

    total_ok  = 0
    total_err = 0
    for scenario in scenarios:
        for method, runs in results[scenario].items():
            total_ok  += sum(1 for r in runs if 'error' not in r)
            total_err += sum(1 for r in runs if 'error' in r)

    print(f"\n{'='*60}")
    print("MERGE SUMMARY")
    print(f"{'='*60}")
    print(f"  Batches merged : {len(batch_dirs)}")
    print(f"  Scenarios      : {len(scenarios)}")
    print(f"  Successful runs: {total_ok}")
    if total_err:
        print(f"  Failed runs    : {total_err}  (stored with 'error' key)")

    print(f"\n  Per-scenario successful rep counts:")
    for scenario in scenarios:
        methods = sorted(results[scenario].keys())
        counts  = {
            m: sum(1 for r in results[scenario][m] if 'error' not in r)
            for m in methods
        }
        count_str = ', '.join(f"{m}: {n}" for m, n in counts.items())
        print(f"    {scenario}: {count_str}")

    print(f"{'='*60}\n")


# ============================================================================
# Optional: copy per-rep artifact files
# ============================================================================

def copy_rep_artifacts(batch_dirs: list[Path], output_dir: Path):
    """
    Copy per-rep directories (containing metrics.json, *.png, etc.) from
    all batch directories into the merged output directory, preserving the
    scenario/method/rep_XXX structure.

    If the same rep appears in multiple batches, the last batch wins
    (consistent with the JSON merge strategy).
    """
    copied = 0
    for batch_dir in batch_dirs:
        for rep_dir in sorted(batch_dir.rglob('rep_*')):
            if not rep_dir.is_dir():
                continue
            try:
                rel  = rep_dir.relative_to(batch_dir)
            except ValueError:
                continue
            dest = output_dir / rel
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(rep_dir, dest)
            copied += 1

    print(f"  Copied {copied} rep directories to {output_dir}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Merge multiple scenario grid batch results into one directory.'
    )
    parser.add_argument(
        '--input-dirs', nargs='+', required=True, type=Path,
        help='Batch result directories to merge (supports shell globs)'
    )
    parser.add_argument(
        '--output-dir', required=True, type=Path,
        help='Output directory for merged overall_summary.json'
    )
    parser.add_argument(
        '--copy-artifacts', action='store_true',
        help='Also copy per-rep files (metrics.json, plots) into output dir'
    )
    parser.add_argument(
        '--dry-run', action='store_true',
        help='Print merge stats without writing any files'
    )

    args = parser.parse_args()

    # Resolve input directories
    print(f"Scanning {len(args.input_dirs)} input path(s)...")
    batch_dirs = collect_batch_dirs(args.input_dirs)

    if not batch_dirs:
        print("Error: no valid batch directories found.")
        return

    print(f"Found {len(batch_dirs)} valid batch(es):")
    for d in batch_dirs:
        print(f"  {d}")

    # Load all summaries
    print("\nLoading summaries...")
    summaries = []
    for d in batch_dirs:
        try:
            s = load_summary(d)
            summaries.append(s)
            n_scenarios = len(s['results'])
            print(f"  Loaded: {d.name}  ({n_scenarios} scenario(s))")
        except Exception as e:
            print(f"  Error loading {d}: {e}")

    if not summaries:
        print("Error: no summaries could be loaded.")
        return

    # Merge
    print("\nMerging...")
    merged = merge_summaries(summaries)

    # Print stats
    print_merge_stats(merged, batch_dirs)

    if args.dry_run:
        print("Dry run — no files written.")
        return

    # Write output
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / 'overall_summary.json'

    with open(output_path, 'w') as f:
        json.dump(merged, f, indent=2)

    print(f"Wrote merged summary to: {output_path}")

    # Optionally copy rep artifacts
    if args.copy_artifacts:
        print("\nCopying per-rep artifacts...")
        copy_rep_artifacts(batch_dirs, args.output_dir)

    print("\nDone! To visualize:")
    print(f"  python analysis/plot_scenarios.py {args.output_dir} \\")
    print(f"      --output-dir {args.output_dir}/plots")


if __name__ == '__main__':
    main()
