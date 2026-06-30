"""
Sensitivity analysis: vary lambda_cind across simulation scenarios.

For each (scenario, rep):
  1. Generate train/test data (same Z, different noise for test)
  2. Train with lambda_cind=0 (baseline, n_auditor_steps=1) -> save state
  3. For each lambda_cind > 0: warm-start from baseline, train, evaluate
  4. Also evaluate baseline (lambda_cind=0)
  5. Save metrics to results/sensitivity_scenarios/K{K}_dz{dz}/rep_{NNN}/lambda_{X}/metrics.json

Array index encodes both scenario and rep:
  scenario_idx = task_id // n_reps
  rep_idx      = task_id % n_reps

Usage:
    # Single run (local test):
    python experiments/run_sensitivity_scenarios.py \
        --config experiments/configs/sensitivity_scenarios_test.yaml \
        --task-id 0

    # SLURM array (12 scenarios x 10 reps = 120 jobs):
    sbatch --array=0-119 submit_sensitivity_scenarios.slurm
"""

import argparse
import copy
import json
import sys
import os
import time

import numpy as np
import torch
import yaml
from pathlib import Path

# Add project root and src to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

from src.data.data_generator import GMMDataGenerator
from src.models.split_decoder_dpa import SplitDecoderDPA
from src.training.trainer_split import SplitDecoderTrainer
from src.utils.helpers import get_device, set_seed
from src.evaluation.metrics import compute_all_metrics
from sklearn.preprocessing import OneHotEncoder
from scipy.spatial.distance import cdist


def _energy_distance(X_real: np.ndarray, X_syn: np.ndarray) -> float:
    cross = cdist(X_real, X_syn, metric='euclidean').mean()
    real  = cdist(X_real, X_real, metric='euclidean').mean()
    syn   = cdist(X_syn,  X_syn,  metric='euclidean').mean()
    return float(max(0.0, 2 * cross - real - syn))


def add_split_energy(metrics: dict, X_cont_test, X_cat_test,
                     X_cont_syn_np, X_cat_syn_np, K_list) -> dict:
    """Add energy_distance_cont and energy_distance_cat to metrics dict."""
    try:
        enc = OneHotEncoder(
            sparse_output=False,
            categories=[range(k) for k in K_list],
            handle_unknown='ignore',
        )
        X_real_oh = enc.fit_transform(X_cat_test).astype(np.float32)
        X_syn_oh  = enc.transform(X_cat_syn_np).astype(np.float32)
        metrics['energy_distance_cont'] = _energy_distance(
            X_cont_test.astype(np.float32),
            X_cont_syn_np.astype(np.float32),
        )
        metrics['energy_distance_cat'] = _energy_distance(X_real_oh, X_syn_oh)
    except Exception as e:
        print(f'  [split energy distance failed: {e}]')
    return metrics


# ============================================================================
# Helpers
# ============================================================================

def get_device_from_cfg(cfg):
    d = cfg['base_config'].get('device', 'auto')
    if d == 'auto':
        return get_device()
    return torch.device(d)


def build_model(cfg, K_list, device):
    m = cfg['base_config']['model']
    data_cfg = cfg['base_config']['data']
    return SplitDecoderDPA(
        d_cont               = data_cfg['d_cont'],
        d_cat                = data_cfg['d_cat'],
        K_list               = K_list,
        d_latent             = m['d_latent'],
        d_epsilon            = m['d_epsilon'],
        embed_dim            = m['embed_dim'],
        encoder_hidden       = m['encoder_hidden'],
        decoder_cont_hidden  = m['decoder_cont_hidden'],
        decoder_cat_hidden   = m['decoder_cat_hidden'],
        q_theta_hidden       = m['q_theta_hidden'],
        q_psi_hidden         = m['q_psi_hidden'],
        use_ci_regularization = True,
    ).to(device)


def build_trainer(cfg, model, lambda_cind_raw, device):
    t  = cfg['base_config']['training']
    li = float(lambda_cind_raw)
    # For lambda=0, use n_auditor_steps=1 (auditors have no effect)
    n_aud = 1 if li == 0.0 else t['n_auditor_steps']
    return SplitDecoderTrainer(
        model              = model,
        device             = device,
        learning_rate      = t['learning_rate'],
        auditor_lr         = t['auditor_lr'],
        beta               = t['beta'],
        lambda_cont        = t['lambda_cont'],
        lambda_cat         = t['lambda_cat'],
        lambda_cind        = li,
        m_diversity        = t['m_diversity'],
        n_auditor_steps    = n_aud,
        grad_clip          = t['grad_clip'],
        separate_grad_clip = t.get('separate_grad_clip', False),
        patience           = t['patience'],
        min_delta          = t['min_delta'],
    )


# ============================================================================
# Main run function
# ============================================================================

def run_rep(cfg, K, d_z, rep_idx, results_dir, device):
    """Run one rep for one scenario across all lambda values."""
    K_list      = [K] * cfg['base_config']['data']['d_cat']
    seed        = cfg['start_seed'] + rep_idx
    t           = cfg['base_config']['training']
    data_cfg    = cfg['base_config']['data']
    lambda_grid = cfg['lambda_cind_grid']

    rep_dir = results_dir / f'K{K}_dz{d_z}' / f'rep_{rep_idx:03d}'
    rep_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Fixed DGP params (shared across reps, seed=0 as in existing code)
    # ------------------------------------------------------------------
    fixed_params = GMMDataGenerator.generate_fixed_params(
        d_z    = d_z,
        d_cont = data_cfg['d_cont'],
        d_cat  = data_cfg['d_cat'],
        K_list = K_list,
        seed   = 0,
    )

    # ------------------------------------------------------------------
    # Generate train data
    # ------------------------------------------------------------------
    set_seed(seed)
    data_gen = GMMDataGenerator(
        n_samples          = data_cfg['n_samples'],
        d_z                = d_z,
        d_cont             = data_cfg['d_cont'],
        d_cat              = data_cfg['d_cat'],
        K_list             = K_list,
        sigma_noise        = data_cfg['sigma_noise'],
        K_z                = data_cfg['K_z'],
        cluster_separation = data_cfg['cluster_separation'],
        cluster_variance   = data_cfg['cluster_variance'],
        mixing_proportions = data_cfg['mixing_proportions'],
        seed               = seed,
        fixed_params       = fixed_params,
        dgp_type           = data_cfg['dgp_type'],
    )
    X_cont, X_cat, Z, cluster_labels = data_gen.generate()

    # Test data: same Z, different noise realization
    X_cont_test = data_gen.generate_continuous(Z)
    X_cat_test  = data_gen.generate_categorical(Z)

    # Tensors (no standardization — consistent with existing simulation)
    X_cont_t, X_cat_t = data_gen.to_tensors(X_cont, X_cat, device, one_hot=False)

    n_gen_per_sample = t.get('n_generate_per_sample', 1)

    # ------------------------------------------------------------------
    # Step 1: Train baseline (lambda_cind=0)
    # ------------------------------------------------------------------
    print(f'\n  [lambda=0.00] training baseline...')
    set_seed(seed)
    baseline_model   = build_model(cfg, K_list, device)
    baseline_trainer = build_trainer(cfg, baseline_model, 0.0, device)

    t0 = time.time()
    history_base = baseline_trainer.fit(
        X_cont          = X_cont_t,
        X_cat           = X_cat_t,
        n_epochs        = t['n_epochs'],
        batch_size      = t['batch_size'],
        report_interval = t.get('report_interval', 50),
    )
    elapsed_base = time.time() - t0
    print(f'  [lambda=0.00] done in {elapsed_base:.0f}s')

    baseline_state = copy.deepcopy(baseline_model.state_dict())

    # Generate and evaluate baseline
    X_cont_syn, X_cat_syn = baseline_trainer.generate(
        X_cont_ref           = X_cont_t,
        X_cat_ref            = X_cat_t,
        n_generate_per_sample = n_gen_per_sample,
    )
    X_cont_syn_np = X_cont_syn.cpu().numpy()
    X_cat_syn_np  = X_cat_syn.cpu().numpy()

    metrics_base = compute_all_metrics(
        X_real_cont    = X_cont_test,
        X_real_cat     = X_cat_test,
        X_syn_cont     = X_cont_syn_np,
        X_syn_cat      = X_cat_syn_np,
        K_list         = K_list,
        n_folds        = 5,
        random_state   = seed,
        n_permutations = cfg['base_config']['evaluation']['n_permutations'],
    )
    metrics_base = add_split_energy(metrics_base, X_cont_test, X_cat_test,
                                   X_cont_syn_np, X_cat_syn_np, K_list)
    metrics_base['lambda_cind']     = 0.0
    metrics_base['training_time_s'] = elapsed_base

    out_dir = rep_dir / 'lambda_0.00'
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / 'metrics.json', 'w') as f:
        json.dump(metrics_base, f, indent=2)
    with open(out_dir / 'training_history.json', 'w') as f:
        json.dump(history_base, f, indent=2)
    if cfg['base_config'].get('save_synthetic_data', True):
        np.savez(out_dir / 'synthetic_data.npz',
                 X_cont=X_cont_syn_np, X_cat=X_cat_syn_np)
    print(f'  [lambda=0.00] ed={metrics_base["energy_distance"]:.4f}')

    # ------------------------------------------------------------------
    # Step 2: Warm-start for each lambda_cind > 0
    # ------------------------------------------------------------------
    for lci in lambda_grid:
        if lci == 0 or lci == 0.0:
            continue

        lci_str = f'{lci:.2f}'
        print(f'\n  [lambda={lci_str}] warm-starting from baseline...')
        set_seed(seed)
        model   = build_model(cfg, K_list, device)
        model.load_state_dict(baseline_state, strict=False)
        trainer = build_trainer(cfg, model, lci, device)

        t0 = time.time()
        history = trainer.fit(
            X_cont          = X_cont_t,
            X_cat           = X_cat_t,
            n_epochs        = t['n_epochs'],
            batch_size      = t['batch_size'],
            report_interval = t.get('report_interval', 50),
        )
        elapsed = time.time() - t0
        print(f'  [lambda={lci_str}] done in {elapsed:.0f}s')

        X_cont_syn, X_cat_syn = trainer.generate(
            X_cont_ref           = X_cont_t,
            X_cat_ref            = X_cat_t,
            n_generate_per_sample = n_gen_per_sample,
        )
        X_cont_syn_np = X_cont_syn.cpu().numpy()
        X_cat_syn_np  = X_cat_syn.cpu().numpy()

        metrics = compute_all_metrics(
            X_real_cont    = X_cont_test,
            X_real_cat     = X_cat_test,
            X_syn_cont     = X_cont_syn_np,
            X_syn_cat      = X_cat_syn_np,
            K_list         = K_list,
            n_folds        = 5,
            random_state   = seed,
            n_permutations = cfg['base_config']['evaluation']['n_permutations'],
        )
        metrics = add_split_energy(metrics, X_cont_test, X_cat_test,
                                  X_cont_syn_np, X_cat_syn_np, K_list)
        metrics['lambda_cind']     = lci
        metrics['training_time_s'] = elapsed

        out_dir = rep_dir / f'lambda_{lci_str}'
        out_dir.mkdir(exist_ok=True)
        with open(out_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        with open(out_dir / 'training_history.json', 'w') as f:
            json.dump(history, f, indent=2)
        if cfg['base_config'].get('save_synthetic_data', True):
            np.savez(out_dir / 'synthetic_data.npz',
                     X_cont=X_cont_syn_np, X_cat=X_cat_syn_np)
        print(f'  [lambda={lci_str}] ed={metrics["energy_distance"]:.4f}')


# ============================================================================
# Entry point
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',  required=True)
    parser.add_argument('--task-id', type=int, default=0,
                        help='SLURM_ARRAY_TASK_ID: encodes scenario × rep')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    K_values   = cfg['scenarios']['K_values']
    d_z_values = cfg['scenarios']['d_z_values']
    scenarios  = [(K, dz) for K in K_values for dz in d_z_values]
    n_reps     = cfg['n_reps']

    scenario_idx = args.task_id // n_reps
    rep_idx      = args.task_id % n_reps

    if scenario_idx >= len(scenarios):
        print(f'task_id={args.task_id} out of range '
              f'(max={len(scenarios)*n_reps - 1}), exiting.')
        return

    K, d_z = scenarios[scenario_idx]
    print(f'Task {args.task_id}: scenario K={K} d_z={d_z} rep={rep_idx}')

    device      = get_device_from_cfg(cfg)
    results_dir = Path(cfg['results_dir'])
    results_dir.mkdir(parents=True, exist_ok=True)

    run_rep(cfg, K, d_z, rep_idx, results_dir, device)
    print(f'\nDone: K={K} d_z={d_z} rep={rep_idx}')


if __name__ == '__main__':
    main()
