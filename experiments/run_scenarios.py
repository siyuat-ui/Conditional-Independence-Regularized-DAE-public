"""
Run experiments across multiple scenarios.

Scenarios are defined by combinations of:
- K: Number of categories per categorical variable
- d_z: True latent dimension in DGP

Usage:
  # Run all scenarios (16 scenarios × 6 methods × 100 reps = 9,600 experiments)
  python run_scenarios.py --config configs/scenario_grid.yaml
  
  # Run specific scenario
  python run_scenarios.py --K 5 --d-z 10 --n-reps 100
  
  # Run by scenario ID (for cluster array jobs)
  python run_scenarios.py --scenario-id 5 --n-reps 100
"""

import sys
import argparse
from pathlib import Path
import yaml
import json
from datetime import datetime
import time
from itertools import product
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils.config import ExperimentConfig
from run_single_experiment import run_experiment
from analysis.plot_scenarios import plot_scenario_results


def load_scenario_config(config_path: Path):
    """Load scenario grid configuration."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def generate_scenarios(scenario_config: dict):
    """
    Generate all scenario combinations, ordered by difficulty (K × d_z descending).

    Returns:
    --------
    scenarios : list of dict
        List of scenario parameters, sorted by K × d_z (descending)
    """
    K_values   = scenario_config['scenarios']['K_values']
    d_z_values = scenario_config['scenarios']['d_z_values']

    scenarios = []

    for K, d_z in product(K_values, d_z_values):
        scenarios.append({
            'K':          K,
            'd_z':        d_z,
            'difficulty': K * d_z,
            'name':       f'K{K}_dz{d_z}'
        })

    # Sort by difficulty (K × d_z) descending, then K descending, then d_z descending
    scenarios.sort(key=lambda x: (-x['difficulty'], -x['K'], -x['d_z']))

    for scenario_id, scenario in enumerate(scenarios):
        scenario['scenario_id'] = scenario_id
        del scenario['difficulty']

    return scenarios


def create_experiment_config(
    base_config: dict,
    scenario: dict,
    method: str,
    seed: int
) -> ExperimentConfig:
    """
    Create experiment configuration for a specific scenario.
    """
    config_dict = {
        'method':               method,
        'seed':                 seed,
        'device':               base_config['device'],
        'save_models':          base_config['save_models'],
        'save_synthetic_data':  base_config['save_synthetic_data'],
        'save_training_data':   base_config.get('save_training_data', False),
        'save_test_data':       base_config.get('save_test_data', False),
        'data':                 base_config['data'].copy(),
        'model':                base_config['model'].copy(),
        'training':             base_config['training'].copy(),
        'evaluation':           base_config['evaluation'].copy()
    }

    # Override with scenario-specific parameters
    config_dict['data']['d_z']    = scenario['d_z']
    config_dict['data']['K_list'] = [scenario['K']] * config_dict['data']['d_cat']

    # ORACLE MODEL: Use true latent dimension
    if method == 'ci_regularized_oracle':
        config_dict['model']['d_latent'] = scenario['d_z']
        print(f"  ✓ Oracle: Setting d_latent={scenario['d_z']} (matches true d_z)")

    from src.utils.config import DataConfig, ModelConfig, TrainingConfig, EvaluationConfig

    data_config       = DataConfig(**config_dict['data'])
    model_config      = ModelConfig(**config_dict['model'])
    training_config   = TrainingConfig(**config_dict['training'])
    evaluation_config = EvaluationConfig(**config_dict['evaluation'])

    exp_config = ExperimentConfig(
        method               = method,
        seed                 = seed,
        device               = config_dict['device'],
        data                 = data_config,
        model                = model_config,
        training             = training_config,
        evaluation           = evaluation_config,
        save_models          = config_dict['save_models'],
        save_synthetic_data  = config_dict['save_synthetic_data'],
        save_training_data   = config_dict['save_training_data'],
        save_test_data       = config_dict['save_test_data'],
    )

    return exp_config


def run_scenario(
    scenario: dict,
    methods: list,
    n_reps: int,
    start_seed: int,
    base_config: dict,
    output_base_dir: Path
):
    """
    Run all experiments for a single scenario.
    """
    scenario_name = scenario['name']
    print("\n" + "=" * 80)
    print(f"SCENARIO: {scenario_name}")
    print(f"  K (categories): {scenario['K']}")
    print(f"  d_z (true latent): {scenario['d_z']}")
    print("=" * 80)
    print()

    scenario_dir = output_base_dir / f'scenario_{scenario_name}'

    # ==================== GENERATE FIXED PARAMETERS ====================
    print("Generating fixed DGP parameters (shared across all reps)...")
    from src.data.data_generator import GMMDataGenerator

    fixed_params = GMMDataGenerator.generate_fixed_params(
        d_z    = scenario['d_z'],
        d_cont = base_config['data']['d_cont'],
        d_cat  = base_config['data']['d_cat'],
        K_list = [scenario['K']] * base_config['data']['d_cat'],
        seed   = 0
    )

    params_path = scenario_dir / 'scenario_params.npz'
    params_path.parent.mkdir(parents=True, exist_ok=True)
    GMMDataGenerator.save_fixed_params(fixed_params, str(params_path))
    print(f"✓ Fixed parameters saved to: {params_path}")
    print()

    results = {method: [] for method in methods}

    for method in methods:
        print(f"\n{'=' * 80}")
        print(f"METHOD: {method.upper()}")
        print(f"{'=' * 80}\n")

        for rep in range(n_reps):
            seed = start_seed + rep

            print(f"\nRepetition {rep + 1}/{n_reps} (Seed: {seed})")
            print("-" * 80)

            config     = create_experiment_config(base_config, scenario, method, seed)
            output_dir = scenario_dir / method / f'rep_{rep+1:03d}'

            try:
                metrics = run_experiment(config, output_dir, fixed_params_path=params_path)

                results[method].append({
                    'rep':        rep + 1,
                    'seed':       seed,
                    'metrics':    metrics,
                    'output_dir': str(output_dir)
                })

                print(f"✓ Completed successfully")

            except Exception as e:
                print(f"\n✗ ERROR: {str(e)}")
                results[method].append({
                    'rep':        rep + 1,
                    'seed':       seed,
                    'error':      str(e),
                    'output_dir': str(output_dir)
                })

    # Save scenario summary
    scenario_summary = {
        'scenario':   scenario,
        'methods':    methods,
        'n_reps':     n_reps,
        'start_seed': start_seed,
        'results':    results
    }

    summary_path = scenario_dir / 'scenario_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(scenario_summary, f, indent=2)

    print(f"\n✓ Scenario {scenario_name} completed")
    print(f"  Summary saved to: {summary_path}")

    # Create comparison plots (imported from analysis/plot_scenarios.py)
    print(f"  Creating comparison plots...")
    try:
        plot_scenario_results(scenario_dir, scenario)
    except Exception as e:
        print(f"  ✗ Error creating plots: {e}")

    print()

    return results


def run_all_scenarios(
    scenario_config_path: Path,
    specific_scenario: dict = None,
    n_reps: int = None,
    output_dir: Path = None
):
    """
    Run experiments for all scenarios or a specific scenario.
    """
    scenario_config = load_scenario_config(scenario_config_path)
    all_scenarios   = generate_scenarios(scenario_config)

    if specific_scenario:
        scenarios_to_run = [
            s for s in all_scenarios
            if s['K'] == specific_scenario['K'] and s['d_z'] == specific_scenario['d_z']
        ]
        if not scenarios_to_run:
            raise ValueError(
                f"Scenario not found: K={specific_scenario['K']}, "
                f"d_z={specific_scenario['d_z']}"
            )
    else:
        scenarios_to_run = all_scenarios

    methods     = scenario_config['methods']
    if n_reps is None:
        n_reps  = scenario_config['n_reps']
    start_seed  = scenario_config['start_seed']
    base_config = scenario_config['base_config']

    if output_dir is None:
        timestamp       = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_base_dir = Path(scenario_config['results_dir']) / f'run_{timestamp}'
    else:
        output_base_dir = Path(output_dir)

    print("=" * 80)
    print("SCENARIO GRID EXPERIMENTS")
    print("=" * 80)
    print(f"Total scenarios: {len(scenarios_to_run)}")
    print(f"Methods per scenario: {len(methods)}")
    print(f"Repetitions per method: {n_reps}")
    print(f"Total experiments: {len(scenarios_to_run) * len(methods) * n_reps}")
    print(f"Output directory: {output_base_dir}")
    print()

    all_results = {}
    start_time  = time.time()

    for idx, scenario in enumerate(scenarios_to_run):
        print(f"\n{'=' * 80}")
        print(f"SCENARIO {idx + 1}/{len(scenarios_to_run)}")
        print(f"{'=' * 80}")

        results = run_scenario(
            scenario, methods, n_reps, start_seed,
            base_config, output_base_dir
        )

        all_results[scenario['name']] = results

        elapsed   = time.time() - start_time
        avg_time  = elapsed / (idx + 1)
        remaining = avg_time * (len(scenarios_to_run) - idx - 1)

        print(f"\nProgress: {idx + 1}/{len(scenarios_to_run)} scenarios completed")
        print(f"Elapsed: {elapsed/3600:.2f} hours")
        print(f"Estimated remaining: {remaining/3600:.2f} hours")

    # Save overall summary
    overall_summary = {
        'scenarios':        scenarios_to_run,
        'methods':          methods,
        'n_reps':           n_reps,
        'start_seed':       start_seed,
        'total_time_hours': (time.time() - start_time) / 3600,
        'results':          all_results
    }

    summary_path = output_base_dir / 'overall_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(overall_summary, f, indent=2)

    print("\n" + "=" * 80)
    print("ALL SCENARIOS COMPLETED")
    print("=" * 80)
    print(f"Total time: {(time.time() - start_time)/3600:.2f} hours")
    print(f"Results saved to: {output_base_dir}")
    print(f"Overall summary: {summary_path}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description='Run DPA experiments across scenario grid'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='experiments/configs/scenario_grid.yaml',
        help='Path to scenario grid configuration'
    )
    parser.add_argument('--K',           type=int, help='Run specific K value only')
    parser.add_argument('--d-z',         type=int, help='Run specific d_z value only')
    parser.add_argument('--scenario-id', type=int,
                        help='Run specific scenario by ID (0-based)')
    parser.add_argument('--n-reps',      type=int,
                        help='Number of repetitions (override config)')
    parser.add_argument('--output-dir',  type=str,
                        help='Output directory (override default)')
    parser.add_argument('--list-scenarios', action='store_true',
                        help='List all scenarios and exit')

    args = parser.parse_args()

    config_path = Path(args.config)

    if args.list_scenarios:
        scenario_config = load_scenario_config(config_path)
        scenarios       = generate_scenarios(scenario_config)

        print("\nAvailable scenarios:")
        print("-" * 60)
        print(f"{'ID':<5} {'Name':<15} {'K':<10} {'d_z':<10}")
        print("-" * 60)
        for s in scenarios:
            print(f"{s['scenario_id']:<5} {s['name']:<15} {s['K']:<10} {s['d_z']:<10}")
        print("-" * 60)
        print(f"Total: {len(scenarios)} scenarios")
        print()
        return

    specific_scenario = None

    if args.scenario_id is not None:
        scenario_config = load_scenario_config(config_path)
        scenarios       = generate_scenarios(scenario_config)

        if args.scenario_id < 0 or args.scenario_id >= len(scenarios):
            raise ValueError(
                f"Invalid scenario ID: {args.scenario_id} "
                f"(valid range: 0-{len(scenarios)-1})"
            )

        scenario          = scenarios[args.scenario_id]
        specific_scenario = {'K': scenario['K'], 'd_z': scenario['d_z']}
        print(f"Running scenario {args.scenario_id}: {scenario['name']}")

    elif args.K is not None and args.d_z is not None:
        specific_scenario = {'K': args.K, 'd_z': args.d_z}
        print(f"Running scenario: K={args.K}, d_z={args.d_z}")

    elif args.K is not None or args.d_z is not None:
        raise ValueError("Must specify both --K and --d-z, or use --scenario-id")

    run_all_scenarios(
        config_path,
        specific_scenario = specific_scenario,
        n_reps            = args.n_reps,
        output_dir        = Path(args.output_dir) if args.output_dir else None
    )


if __name__ == '__main__':
    main()
