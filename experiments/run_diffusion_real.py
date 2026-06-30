"""
DDPM baseline for real datasets (Adult, Insurance, Shoppers, PM2.5).

Mirrors run_adult_comparison.py conventions:
  - 80/20 train/test split, seed = start_seed + rep
  - X_cont standardized using training-set col_means/col_stds
  - energy_distance and energy_distance_cont on standardized continuous
  - Full metrics via compute_all_metrics + split energy distances
  - One rep per SLURM array task

Each rep produces identical train/test data to the corresponding rep
in run_adult_comparison.py (same split_data function, same seed).

t-SNE: tsne_test_vs_reconstructed.png only (no encoder).

Usage:
    # local test:
    python experiments/run_diffusion_real.py \\
        --rep 0 \\
        --config experiments/configs/adult_ddpm.yaml

    # cluster (e.g. Adult, 50 reps):
    sbatch --array=0-49 submit_diffusion_adult.slurm
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

import matplotlib
matplotlib.use('Agg')

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.helpers import get_device, set_seed
from src.evaluation.metrics import compute_all_metrics
from sklearn.preprocessing import OneHotEncoder
from scipy.spatial.distance import cdist

# Reuse DDPM components
from experiments.run_diffusion_structured import (
    GaussianDiffusion, DenoisingMLP, DDPMTrainer,
    _energy_distance, _one_hot, _split_comb,
    _fit_scaler, _standardize, _inverse_standardize,
    _tsne_test_vs_reconstructed,
)

# Reuse split helpers from run_adult_comparison
from experiments.run_adult_comparison import split_data


# ============================================================================
# Metrics (real-data convention: standardized continuous)
# ============================================================================

def full_metrics(X_cont_test_raw, X_cat_test,
                 X_cont_syn_raw, X_cat_syn,
                 K_list, seed, col_means, col_stds,
                 n_permutations=0):
    """
    Compute all metrics. energy_distance and energy_distance_cont use
    standardized continuous features (mirrors run_adult_comparison.py).
    """
    metrics = compute_all_metrics(
        X_real_cont    = X_cont_test_raw,
        X_real_cat     = X_cat_test,
        X_syn_cont     = X_cont_syn_raw,
        X_syn_cat      = X_cat_syn,
        K_list         = K_list,
        n_folds        = 10,
        random_state   = seed,
        n_permutations = n_permutations,
    )

    # Recompute energy distances on standardized scale
    try:
        enc = OneHotEncoder(
            sparse_output=False,
            categories=[range(k) for k in K_list],
            handle_unknown='ignore',
        )
        X_real_oh = enc.fit_transform(X_cat_test).astype(np.float32)
        X_syn_oh  = enc.transform(X_cat_syn).astype(np.float32)

        X_cont_test_std = _standardize(X_cont_test_raw, col_means, col_stds)
        X_cont_syn_std  = _standardize(X_cont_syn_raw,  col_means, col_stds)

        metrics['energy_distance_cont'] = _energy_distance(
            X_cont_test_std, X_cont_syn_std)
        metrics['energy_distance_cat']  = _energy_distance(
            X_real_oh, X_syn_oh)

        X_real_joint = np.hstack([X_cont_test_std, X_real_oh])
        X_syn_joint  = np.hstack([X_cont_syn_std,  X_syn_oh])
        metrics['energy_distance'] = _energy_distance(
            X_real_joint, X_syn_joint)
    except Exception as e:
        print(f'  [split energy distance failed: {e}]')

    return metrics


# ============================================================================
# Single rep
# ============================================================================

def run_rep(cfg: dict, rep: int, results_dir: Path,
            X_cont_raw: np.ndarray, X_cat: np.ndarray,
            K_list: list, device: torch.device):

    seed       = cfg['start_seed'] + rep
    train_frac = cfg['train_frac']
    diff_cfg   = cfg['diffusion']
    d_cont     = cfg['dataset']['d_cont']
    d_input    = d_cont + sum(K_list)

    set_seed(seed)

    rep_dir = results_dir / f'rep_{rep:03d}'
    rep_dir.mkdir(parents=True, exist_ok=True)

    # ---- Train / test split (mirrors run_adult_comparison.py) ----
    (X_cont_train_raw, X_cat_train,
     X_cont_test_raw,  X_cat_test) = split_data(
        X_cont_raw, X_cat, train_frac, seed
    )
    print(f'  Split: {len(X_cont_train_raw)} train / '
          f'{len(X_cont_test_raw)} test')
    n_test = len(X_cont_test_raw)

    # ---- Standardize continuous features ----
    col_means, col_stds = _fit_scaler(X_cont_train_raw)
    X_cont_train_std    = _standardize(X_cont_train_raw, col_means, col_stds)
    np.savez(rep_dir / 'scaler.npz', col_means=col_means, col_stds=col_stds)

    # Save train/test npz in same format as run_adult_comparison.py
    np.savez(rep_dir / 'train.npz',
             X_cont_raw=X_cont_train_raw, X_cont_std=X_cont_train_std,
             X_cat=X_cat_train, col_means=col_means, col_stds=col_stds)
    np.savez(rep_dir / 'test.npz',
             X_cont_raw=X_cont_test_raw, X_cat=X_cat_test)

    # ---- Flat input [X_cont_std || one_hot(X_cat)] ----
    enc      = OneHotEncoder(
        sparse_output=False,
        categories=[range(k) for k in K_list],
        handle_unknown='ignore',
    )
    X_cat_oh  = enc.fit_transform(X_cat_train)
    X_train   = np.hstack([X_cont_train_std, X_cat_oh]).astype(np.float32)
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
    with open(rep_dir / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=2)

    if cfg.get('save_model', False):
        torch.save(model.state_dict(), rep_dir / 'model.pt')

    # ---- Generate n_test samples ----
    X_syn_comb = diffusion.p_sample_loop(
        model, n_samples=n_test, d_input=d_input
    ).cpu().numpy()

    # Split and inverse-standardize
    X_cont_syn_std, X_cat_syn = _split_comb(X_syn_comb, d_cont, K_list, seed)
    X_cont_syn_raw = _inverse_standardize(X_cont_syn_std, col_means, col_stds)

    if cfg.get('save_synthetic_data', True):
        np.savez(rep_dir / 'synthetic_data.npz',
                 X_cont_raw=X_cont_syn_raw, X_cat=X_cat_syn)

    # ---- Evaluate (standardized energy distances) ----
    metrics = full_metrics(
        X_cont_test_raw, X_cat_test,
        X_cont_syn_raw,  X_cat_syn,
        K_list, seed, col_means, col_stds,
        n_permutations=cfg['evaluation']['n_permutations'],
    )
    elapsed = time.time() - t0
    metrics['training_time_s'] = elapsed

    with open(rep_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f'  ed={metrics["energy_distance"]:.4f}  '
          f'rf={metrics["relative_frobenius"]:.4f}  '
          f'tv={metrics["categorical_tv_distance_mean"]:.4f}  '
          f'({elapsed:.0f}s)')

    # ---- t-SNE ----
    if not cfg.get('skip_tsne', True):
        _tsne_test_vs_reconstructed(
            X_cont_test_raw, X_cat_test,
            X_cont_syn_raw,  X_cat_syn,
            K_list,
            rep_dir / 'tsne_test_vs_reconstructed.png',
            seed,
        )

    return {
        'rep':        rep,
        'seed':       seed,
        'metrics':    metrics,
        'output_dir': str(rep_dir),
        'elapsed_s':  elapsed,
    }


# ============================================================================
# Entry point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='DDPM baseline for real datasets'
    )
    parser.add_argument('--config',     required=True)
    parser.add_argument('--rep',        type=int, required=True,
                        help='Rep index (0-based, SLURM_ARRAY_TASK_ID)')
    parser.add_argument('--output-dir', default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    n_reps = cfg['n_reps']
    if args.rep < 0 or args.rep >= n_reps:
        raise ValueError(f'--rep {args.rep} out of range (0–{n_reps-1})')

    # Output directory
    if args.output_dir:
        results_dir = Path(args.output_dir)
    else:
        results_dir = PROJECT_ROOT / cfg['results_dir']
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    data = np.load(PROJECT_ROOT / cfg['dataset']['path'], allow_pickle=True)
    X_cont_raw = data['X_cont'].astype(np.float32)
    X_cat      = data['X_cat'].astype(np.int32)
    K_list     = list(data['K_list'].astype(int))

    device = get_device(cfg.get('device', 'auto'))

    print('=' * 70)
    print('DDPM REAL DATA')
    print(f'  config   : {args.config}')
    print(f'  rep      : {args.rep}')
    print(f'  dataset  : {cfg["dataset"]["path"]}')
    print(f'  n_train  : ~{int(len(X_cont_raw)*cfg["train_frac"])}')
    print(f'  d_input  : {cfg["dataset"]["d_cont"] + sum(K_list)}')
    print(f'  device   : {device}')
    print(f'  results  : {results_dir}')
    print('=' * 70)

    result = run_rep(cfg, args.rep, results_dir,
                     X_cont_raw, X_cat, K_list, device)

    # Write per-rep summary alongside the top-level metrics.json
    with open(results_dir / f'rep_{args.rep:03d}' / 'rep_summary.json', 'w') as f:
        json.dump(result, f, indent=2)

    print(f'\nRep {args.rep} done.')


if __name__ == '__main__':
    main()
