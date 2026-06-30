"""
DDPM baseline for the original simulation scenario grid.

Mirrors run_scenarios_warmstart.py structure:
  - 12 scenarios (K in {2,3,5,8} x d_z in {3,5,10})
  - 30 reps per scenario, fixed DGP params (seed=0)
  - One SLURM job per scenario (--array=0-11)
  - All 30 reps run sequentially within each job

Metrics follow existing simulation pipeline:
  - energy_distance and energy_distance_cont on raw (unstandardized) scale
  - compute_all_metrics + _add_split_energy

t-SNE: tsne_test_vs_reconstructed.png only (no encoder)

Usage:
    # local test:
    python experiments/run_diffusion_scenarios.py \\
        --scenario-id 0 \\
        --config experiments/configs/scenario_ddpm_simulation.yaml \\
        --output-dir results/scenarios_ddpm/test

    # cluster:
    sbatch --array=0-11 submit_diffusion_scenarios.slurm
"""

import argparse
import json
import os
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch
import yaml

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.data_generator import GMMDataGenerator
from src.utils.helpers import get_device, set_seed
from src.evaluation.metrics import compute_all_metrics
from sklearn.preprocessing import OneHotEncoder
from scipy.spatial.distance import cdist

# Reuse DDPM components from run_diffusion_structured
from experiments.run_diffusion_structured import (
    GaussianDiffusion, DenoisingMLP, DDPMTrainer,
    _energy_distance, _one_hot, _split_comb,
    _fit_scaler, _standardize, _inverse_standardize,
    _tsne_test_vs_reconstructed,
)


# ============================================================================
# Scenario ordering  (identical to run_scenarios_warmstart.py)
# ============================================================================

def generate_scenarios(cfg: dict) -> list:
    K_values   = cfg['scenarios']['K_values']
    d_z_values = cfg['scenarios']['d_z_values']
    scenarios  = []
    for K, d_z in product(K_values, d_z_values):
        scenarios.append({
            'K':          K,
            'd_z':        d_z,
            'difficulty': K * d_z,
            'name':       f'K{K}_dz{d_z}',
        })
    scenarios.sort(key=lambda x: (-x['difficulty'], -x['K'], -x['d_z']))
    for idx, s in enumerate(scenarios):
        s['scenario_id'] = idx
        del s['difficulty']
    return scenarios


# ============================================================================
# Helpers
# ============================================================================

def _add_split_energy(metrics, X_cont_test, X_cat_test,
                      X_cont_syn, X_cat_syn, K_list):
    """Raw scale — consistent with existing simulation pipeline."""
    try:
        X_test_oh = _one_hot(X_cat_test, K_list)
        X_syn_oh  = _one_hot(X_cat_syn,  K_list)
        metrics['energy_distance_cont'] = _energy_distance(
            X_cont_test.astype(np.float32),
            X_cont_syn.astype(np.float32),
        )
        metrics['energy_distance_cat'] = _energy_distance(X_test_oh, X_syn_oh)
    except Exception as e:
        print(f'    [split energy failed: {e}]')
    return metrics


# ============================================================================
# Single rep
# ============================================================================

def run_rep(cfg: dict, K: int, d_z: int, rep_idx: int,
            scenario_dir: Path, fixed_params: dict,
            device: torch.device) -> dict:

    seed      = cfg['start_seed'] + rep_idx
    K_list    = [K] * cfg['base_config']['data']['d_cat']
    d_cont    = cfg['base_config']['data']['d_cont']
    diff_cfg  = cfg['base_config']['diffusion']
    t_cfg     = cfg['base_config']
    d_input   = d_cont + sum(K_list)

    set_seed(seed)

    out_dir = scenario_dir / f'rep_{rep_idx:03d}'
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Data ----
    data_gen = GMMDataGenerator(
        n_samples          = t_cfg['data']['n_samples'],
        d_z                = d_z,
        d_cont             = d_cont,
        d_cat              = t_cfg['data']['d_cat'],
        K_list             = K_list,
        sigma_noise        = t_cfg['data']['sigma_noise'],
        K_z                = t_cfg['data']['K_z'],
        cluster_separation = t_cfg['data']['cluster_separation'],
        cluster_variance   = t_cfg['data']['cluster_variance'],
        mixing_proportions = t_cfg['data']['mixing_proportions'],
        seed               = seed,
        fixed_params       = fixed_params,
        dgp_type           = t_cfg['data']['dgp_type'],
    )
    X_cont, X_cat, Z, cluster_labels = data_gen.generate()
    X_cont_test = data_gen.generate_continuous(Z)
    X_cat_test  = data_gen.generate_categorical(Z)
    n_test      = len(X_cont_test)

    if t_cfg.get('save_training_data', True):
        np.savez(out_dir / 'training_data.npz',
                 X_cont=X_cont, X_cat=X_cat,
                 Z=Z, cluster_labels=cluster_labels)
    if t_cfg.get('save_test_data', True):
        np.savez(out_dir / 'test_data.npz',
                 X_cont=X_cont_test, X_cat=X_cat_test, Z=Z)

    # ---- Standardize + flat input ----
    col_means, col_stds = _fit_scaler(X_cont)
    X_cont_std          = _standardize(X_cont, col_means, col_stds)
    np.savez(out_dir / 'scaler.npz', col_means=col_means, col_stds=col_stds)

    enc      = OneHotEncoder(
        sparse_output=False,
        categories=[range(k) for k in K_list],
        handle_unknown='ignore',
    )
    X_cat_oh  = enc.fit_transform(X_cat)
    X_train   = np.hstack([X_cont_std, X_cat_oh]).astype(np.float32)
    X_train_t = torch.FloatTensor(X_train).to(device)

    # ---- Build DDPM ----
    diffusion = GaussianDiffusion(
        T          = diff_cfg['T'],
        beta_start = diff_cfg['beta_start'],
        beta_end   = diff_cfg['beta_end'],
        device     = device,
    )
    model = DenoisingMLP(
        d_input     = d_input,
        hidden_dims = diff_cfg['hidden_dims'],
        t_embed_dim = diff_cfg.get('t_embed_dim', 128),
    ).to(device)

    trainer = DDPMTrainer(
        model         = model,
        diffusion     = diffusion,
        device        = device,
        learning_rate = diff_cfg['learning_rate'],
        grad_clip     = diff_cfg['grad_clip'],
        patience      = diff_cfg['patience'],
        min_delta     = diff_cfg['min_delta'],
    )

    # ---- Train ----
    t0      = time.time()
    history = trainer.fit(
        X               = X_train_t,
        n_epochs        = diff_cfg['n_epochs'],
        batch_size      = diff_cfg['batch_size'],
        report_interval = diff_cfg.get('report_interval', 20),
    )
    with open(out_dir / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=2)

    if t_cfg.get('save_model', False):
        torch.save(model.state_dict(), out_dir / 'model.pt')

    # ---- Generate ----
    X_syn_comb = diffusion.p_sample_loop(
        model, n_samples=n_test, d_input=d_input
    ).cpu().numpy()

    X_cont_syn_std, X_cat_syn = _split_comb(X_syn_comb, d_cont, K_list, seed)
    X_cont_syn = _inverse_standardize(X_cont_syn_std, col_means, col_stds)

    if t_cfg.get('save_synthetic_data', True):
        np.savez(out_dir / 'synthetic_data.npz',
                 X_cont=X_cont_syn, X_cat=X_cat_syn)

    # ---- Evaluate (raw scale — simulation convention) ----
    metrics = compute_all_metrics(
        X_real_cont    = X_cont_test,
        X_real_cat     = X_cat_test,
        X_syn_cont     = X_cont_syn,
        X_syn_cat      = X_cat_syn,
        K_list         = K_list,
        n_folds        = 5,
        random_state   = seed,
        n_permutations = t_cfg['evaluation']['n_permutations'],
    )
    metrics = _add_split_energy(
        metrics, X_cont_test, X_cat_test,
        X_cont_syn, X_cat_syn, K_list,
    )
    elapsed = time.time() - t0
    metrics['training_time_s'] = elapsed

    with open(out_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f'    rep={rep_idx:03d}  '
          f'ed={metrics["energy_distance"]:.4f}  '
          f'tv={metrics["categorical_tv_distance_mean"]:.4f}  '
          f'({elapsed:.0f}s)')

    # ---- t-SNE ----
    _tsne_test_vs_reconstructed(
        X_cont_test, X_cat_test,
        X_cont_syn,  X_cat_syn,
        K_list,
        out_dir / 'tsne_test_vs_reconstructed.png',
        seed,
    )

    return {
        'rep':        rep_idx,
        'seed':       seed,
        'metrics':    metrics,
        'output_dir': str(out_dir),
        'elapsed_s':  elapsed,
    }


# ============================================================================
# Single scenario
# ============================================================================

def run_scenario(cfg: dict, scenario: dict, output_base: Path,
                 device: torch.device):
    K, d_z = scenario['K'], scenario['d_z']
    n_reps  = cfg['n_reps']
    K_list  = [K] * cfg['base_config']['data']['d_cat']

    print('\n' + '=' * 70)
    print(f'SCENARIO: {scenario["name"]}  (K={K}, d_z={d_z})')
    print('=' * 70)

    scenario_dir = output_base / f'scenario_{scenario["name"]}'
    scenario_dir.mkdir(parents=True, exist_ok=True)

    # Fixed DGP params (seed=0, shared across reps)
    fixed_params = GMMDataGenerator.generate_fixed_params(
        d_z    = d_z,
        d_cont = cfg['base_config']['data']['d_cont'],
        d_cat  = cfg['base_config']['data']['d_cat'],
        K_list = K_list,
        seed   = 0,
    )
    params_path = scenario_dir / 'scenario_params.npz'
    GMMDataGenerator.save_fixed_params(fixed_params, str(params_path))

    all_results = []
    t0 = time.time()

    for rep_idx in range(n_reps):
        result = run_rep(cfg, K, d_z, rep_idx, scenario_dir,
                         fixed_params, device)
        all_results.append(result)

    elapsed = time.time() - t0

    # Scenario summary
    summary = {
        'scenario':   scenario,
        'n_reps':     n_reps,
        'results':    {'ddpm': all_results},
        'elapsed_s':  elapsed,
    }
    with open(scenario_dir / 'scenario_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f'\nScenario {scenario["name"]} done in {elapsed/60:.1f} min')
    return all_results


# ============================================================================
# Entry point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='DDPM baseline for original simulation scenario grid'
    )
    parser.add_argument('--config',      required=True)
    parser.add_argument('--scenario-id', type=int, required=True,
                        help='0-based scenario index (SLURM_ARRAY_TASK_ID)')
    parser.add_argument('--output-dir',  default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    scenarios = generate_scenarios(cfg)
    if args.scenario_id < 0 or args.scenario_id >= len(scenarios):
        raise ValueError(
            f'--scenario-id {args.scenario_id} out of range '
            f'(0–{len(scenarios)-1})'
        )
    scenario = scenarios[args.scenario_id]

    if args.output_dir:
        output_base = Path(args.output_dir)
    else:
        job_id      = os.environ.get('SLURM_JOB_ID', 'local')
        output_base = PROJECT_ROOT / cfg['results_dir'] / f'batch_{job_id}'
    output_base.mkdir(parents=True, exist_ok=True)

    device = get_device(cfg['base_config'].get('device', 'auto'))

    print('=' * 70)
    print('DDPM SIMULATION SCENARIO GRID')
    print(f'  config      : {args.config}')
    print(f'  scenario    : {scenario["name"]}  (id={args.scenario_id})')
    print(f'  n_reps      : {cfg["n_reps"]}')
    print(f'  device      : {device}')
    print(f'  output_base : {output_base}')
    print('=' * 70)

    run_scenario(cfg, scenario, output_base, device)


if __name__ == '__main__':
    main()
