"""
Run scenario grid experiments where ci_regularized is warm-started
from split_no_ci, mirroring the real-data pipeline.

Per-rep execution order within each scenario:
  1. ae          — trained independently from scratch
  2. vae         — trained independently from scratch
  3. shen_single — trained independently from scratch
  4. split_no_ci — trained independently from scratch
  5. ci_regularized — warm-started from split_no_ci state dict

All other conventions are identical to run_scenarios.py:
  - Fixed DGP parameters shared across reps (seed=0)
  - Per-rep seeds: start_seed + rep_idx
  - Same model architecture, training hyperparameters, evaluation

Array indexing (same as submit_gpu.slurm):
  --scenario-id maps 0-11 onto the 12 (K, d_z) combinations,
  ordered by descending difficulty (K × d_z).

Usage:
    # Single scenario locally (for testing):
    python experiments/run_scenarios_warmstart.py \\
        --scenario-id 0 \\
        --config experiments/configs/scenario_grid_warmstart.yaml \\
        --output-dir results/scenarios_warmstart/test

    # Via SLURM array (see submit_warmstart_gpu.slurm):
    sbatch --array=0-11 submit_warmstart_gpu.slurm
"""

import argparse
import copy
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

# ---- project root on path ----
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.data_generator import GMMDataGenerator
from src.models.split_decoder_dpa import SplitDecoderDPA
from src.models.single_decoder_dpa import SingleDecoderDPA
from src.models.autoencoder import VanillaAutoencoder
from src.models.vae import VanillaVAE
from src.training.trainer_split import SplitDecoderTrainer
from src.training.trainer_single import SingleDecoderTrainer
from src.training.trainer_ae import AETrainer
from src.training.trainer_vae import VAETrainer
from src.evaluation.metrics import compute_all_metrics
from src.utils.helpers import get_device, set_seed
from src.utils.config import (
    ExperimentConfig, DataConfig, ModelConfig,
    TrainingConfig, EvaluationConfig,
)
from sklearn.preprocessing import OneHotEncoder
from scipy.spatial.distance import cdist

# Import plot helper from analysis (best-effort; skip if unavailable)
try:
    from analysis.plot_scenarios import plot_scenario_results
    _HAVE_PLOT = True
except Exception:
    _HAVE_PLOT = False


# ============================================================================
# Helpers
# ============================================================================

def _energy_distance(X_real: np.ndarray, X_syn: np.ndarray) -> float:
    cross = cdist(X_real, X_syn, metric='euclidean').mean()
    real  = cdist(X_real, X_real, metric='euclidean').mean()
    syn   = cdist(X_syn,  X_syn,  metric='euclidean').mean()
    return float(max(0.0, 2 * cross - real - syn))


def _one_hot(X_cat: np.ndarray, K_list: list) -> np.ndarray:
    enc = OneHotEncoder(
        categories=[range(k) for k in K_list],
        sparse_output=False,
        handle_unknown='ignore',
    )
    enc.fit(X_cat)
    return enc.transform(X_cat).astype(np.float32)


def _add_split_energy(
    metrics: dict,
    X_cont_test: np.ndarray, X_cat_test: np.ndarray,
    X_cont_syn: np.ndarray,  X_cat_syn: np.ndarray,
    K_list: list,
) -> dict:
    """Append energy_distance_cont and energy_distance_cat (no standardization
    — consistent with existing simulation convention)."""
    try:
        X_test_oh = _one_hot(X_cat_test, K_list)
        X_syn_oh  = _one_hot(X_cat_syn,  K_list)
        metrics['energy_distance_cont'] = _energy_distance(
            X_cont_test.astype(np.float32),
            X_cont_syn.astype(np.float32),
        )
        metrics['energy_distance_cat'] = _energy_distance(X_test_oh, X_syn_oh)
    except Exception as e:
        print(f'    [split energy distance failed: {e}]')
    return metrics


def _tsne_test_vs_reconstructed(
    X_cont_test, X_cat_test,
    X_cont_syn, X_cat_syn,
    K_list, output_path, seed,
):
    """t-SNE: Test vs Reconstructed Data."""
    try:
        from sklearn.manifold import TSNE

        enc       = OneHotEncoder(
            sparse_output=False,
            categories=[range(k) for k in K_list],
            handle_unknown='ignore',
        )
        X_test_oh = enc.fit_transform(X_cat_test)
        X_syn_oh  = enc.transform(X_cat_syn)

        X_test_comb = np.hstack([X_cont_test, X_test_oh])
        X_syn_comb  = np.hstack([X_cont_syn,  X_syn_oh])
        X_all       = np.vstack([X_test_comb, X_syn_comb])
        n           = len(X_all)
        labels      = np.array(['Test']          * len(X_test_comb) +
                                ['Reconstructed'] * len(X_syn_comb))

        perplexity = min(30, n - 1)
        tsne       = TSNE(n_components=2, perplexity=perplexity,
                          random_state=seed)
        X_emb      = tsne.fit_transform(X_all)

        fig, ax = plt.subplots(figsize=(10, 8))
        mask = labels == 'Test'
        ax.scatter(X_emb[mask, 0],  X_emb[mask, 1],
                   c='steelblue', alpha=0.5, s=20,
                   label='Test', edgecolors='none')
        ax.scatter(X_emb[~mask, 0], X_emb[~mask, 1],
                   c='tomato', alpha=0.5, s=20,
                   label='Reconstructed', edgecolors='none')
        ax.set_xlabel('t-SNE Component 1', fontsize=12)
        ax.set_ylabel('t-SNE Component 2', fontsize=12)
        ax.set_title('t-SNE: Test vs Reconstructed Data',
                     fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(str(output_path), dpi=300, bbox_inches='tight')
        plt.close(fig)
    except Exception as e:
        print(f'    [tsne test_vs_reconstructed failed: {e}]')


def _tsne_embedding(
    model, model_type,
    X_cont_t, X_cat_t,
    cluster_labels,
    output_path, seed, device, K_list,
):
    """t-SNE of Encoder Embeddings (coloured by GMM cluster)."""
    try:
        from sklearn.manifold import TSNE

        model.eval()
        with torch.no_grad():
            if model_type in ('split', 'single'):
                Z_emb = model.encode(X_cont_t, X_cat_t).cpu().numpy()
            elif model_type == 'ae':
                enc = OneHotEncoder(
                    sparse_output=False,
                    categories=[range(k) for k in K_list],
                    handle_unknown='ignore',
                )
                X_cat_np  = X_cat_t.cpu().numpy()
                X_oh      = enc.fit_transform(X_cat_np)
                X_cont_np = X_cont_t.cpu().numpy()
                X_comb_t2 = torch.FloatTensor(
                    np.hstack([X_cont_np, X_oh])
                ).to(device)
                Z_emb = model.encode(X_comb_t2).cpu().numpy()
            elif model_type == 'vae':
                enc = OneHotEncoder(
                    sparse_output=False,
                    categories=[range(k) for k in K_list],
                    handle_unknown='ignore',
                )
                X_cat_np  = X_cat_t.cpu().numpy()
                X_oh      = enc.fit_transform(X_cat_np)
                X_cont_np = X_cont_t.cpu().numpy()
                X_comb_t2 = torch.FloatTensor(
                    np.hstack([X_cont_np, X_oh])
                ).to(device)
                mu, _ = model.encode(X_comb_t2)
                Z_emb  = mu.cpu().numpy()

        n          = len(Z_emb)
        perplexity = min(30, n - 1)
        tsne       = TSNE(n_components=2, perplexity=perplexity,
                          random_state=seed)
        Z_2d       = tsne.fit_transform(Z_emb)

        cluster_ids = np.unique(cluster_labels)
        palette     = matplotlib.colormaps['tab10'].resampled(len(cluster_ids))

        fig, ax = plt.subplots(figsize=(8, 6))
        for k in cluster_ids:
            mask = cluster_labels == k
            ax.scatter(Z_2d[mask, 0], Z_2d[mask, 1],
                       c=[palette(k)], alpha=0.6, s=15,
                       label=f'GMM cluster {k}', edgecolors='none')
        ax.set_xlabel('t-SNE 1', fontsize=12)
        ax.set_ylabel('t-SNE 2', fontsize=12)
        ax.set_title('t-SNE of Encoder Embeddings (coloured by GMM cluster)',
                     fontsize=12, fontweight='bold')
        ax.legend(fontsize=9, markerscale=2)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(str(output_path), dpi=300, bbox_inches='tight')
        plt.close(fig)
    except Exception as e:
        print(f'    [tsne embedding failed: {e}]')


# ============================================================================
# Scenario ordering (identical to run_scenarios.py)
# ============================================================================

def generate_scenarios(scenario_config: dict) -> list:
    K_values   = scenario_config['scenarios']['K_values']
    d_z_values = scenario_config['scenarios']['d_z_values']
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
# Model builders  (mirror run_scenarios.py / run_single_experiment.py)
# ============================================================================

def _build_split_dpa(cfg: dict, K_list: list, use_ci: bool,
                     device: torch.device) -> SplitDecoderDPA:
    m = cfg['model']
    return SplitDecoderDPA(
        d_cont                = cfg['data']['d_cont'],
        d_cat                 = cfg['data']['d_cat'],
        K_list                = K_list,
        d_latent              = m['d_latent'],
        d_epsilon             = m['d_epsilon'],
        embed_dim             = m['embed_dim'],
        encoder_hidden        = m['encoder_hidden'],
        decoder_cont_hidden   = m['decoder_cont_hidden'],
        decoder_cat_hidden    = m['decoder_cat_hidden'],
        q_theta_hidden        = m['q_theta_hidden'],
        q_psi_hidden          = m['q_psi_hidden'],
        use_ci_regularization = use_ci,
    ).to(device)


def _make_split_trainer(model: SplitDecoderDPA, cfg: dict,
                        use_ci: bool, device: torch.device) -> SplitDecoderTrainer:
    t  = cfg['training']
    lc = t['lambda_cont']
    lk = t['lambda_cat']
    li = t['lambda_cind'] if use_ci else 0.0
    n_aud = t['n_auditor_steps'] if use_ci else 1
    return SplitDecoderTrainer(
        model              = model,
        device             = device,
        learning_rate      = t['learning_rate'],
        auditor_lr         = t['auditor_lr'],
        beta               = t['beta'],
        lambda_cont        = lc,
        lambda_cat         = lk,
        lambda_cind        = li,
        m_diversity        = t['m_diversity'],
        n_auditor_steps    = n_aud,
        grad_clip          = t['grad_clip'],
        separate_grad_clip = t.get('separate_grad_clip', False),
        patience           = t['patience'],
        min_delta          = t['min_delta'],
    )


def _build_single_dpa(cfg: dict, K_list: list,
                      device: torch.device) -> SingleDecoderDPA:
    m = cfg['model']
    return SingleDecoderDPA(
        d_cont         = cfg['data']['d_cont'],
        d_cat          = cfg['data']['d_cat'],
        K_list         = K_list,
        d_latent       = m['d_latent'],
        d_epsilon      = m['d_epsilon'],
        encoder_hidden = m['encoder_hidden'],
        decoder_hidden = m['decoder_hidden'],
    ).to(device)


def _ae_vae_namespace(cfg: dict):
    """Minimal config namespace accepted by AETrainer / VAETrainer."""
    import types
    t = cfg['training']
    ns = types.SimpleNamespace(
        training=types.SimpleNamespace(
            n_epochs        = t['n_epochs'],
            batch_size      = t['batch_size'],
            learning_rate   = t['learning_rate'],
            patience        = t['patience'],
            min_delta       = t['min_delta'],
            beta            = t['beta'],
            report_interval = t.get('report_interval', 50),
            m_diversity     = t.get('m_diversity', 100),
            grad_clip       = t.get('grad_clip', 5.0),
        )
    )
    return ns


def _build_ae(cfg: dict, K_list: list, device: torch.device) -> VanillaAutoencoder:
    m = cfg['model']
    return VanillaAutoencoder(
        d_cont         = cfg['data']['d_cont'],
        d_cat          = cfg['data']['d_cat'],
        K_list         = K_list,
        d_latent       = m['d_latent'],
        embed_dim      = m.get('embed_dim', 2),
        encoder_hidden = m['encoder_hidden'],
        decoder_hidden = m.get('decoder_hidden', m['decoder_cont_hidden']),
    ).to(device)


def _build_vae(cfg: dict, K_list: list, device: torch.device) -> VanillaVAE:
    m = cfg['model']
    return VanillaVAE(
        d_cont         = cfg['data']['d_cont'],
        d_cat          = cfg['data']['d_cat'],
        K_list         = K_list,
        d_latent       = m['d_latent'],
        embed_dim      = m.get('embed_dim', 2),
        encoder_hidden = m['encoder_hidden'],
        decoder_hidden = m.get('decoder_hidden', m['decoder_cont_hidden']),
    ).to(device)


# ============================================================================
# Train + generate helpers
# ============================================================================

def _run_split(model, trainer, X_cont_t, X_cat_t, cfg) -> dict:
    t = cfg['training']
    return trainer.fit(
        X_cont          = X_cont_t,
        X_cat           = X_cat_t,
        n_epochs        = t['n_epochs'],
        batch_size      = t['batch_size'],
        report_interval = t.get('report_interval', 50),
    )


def _gen_split(trainer, X_cont_t, X_cat_t):
    X_cont_syn, X_cat_syn = trainer.generate(
        X_cont_ref            = X_cont_t,
        X_cat_ref             = X_cat_t,
        n_generate_per_sample = 1,
    )
    return X_cont_syn.cpu().numpy(), X_cat_syn.cpu().numpy()


def _run_ae_vae(method, model, X_cont, X_cat, K_list, d_cont, cfg,
                device, output_dir, seed):
    """Train AE or VAE, return (X_cont_syn, X_cat_syn) in original scale."""
    enc      = OneHotEncoder(
        sparse_output=False,
        categories=[range(k) for k in K_list],
        handle_unknown='ignore',
    )
    X_cat_oh = enc.fit_transform(X_cat)
    X_comb   = np.hstack([X_cont, X_cat_oh]).astype(np.float32)
    X_comb_t = torch.FloatTensor(X_comb).to(device)

    ae_cfg = _ae_vae_namespace(cfg)
    trainer = AETrainer(model, ae_cfg, device) if method == 'ae' \
              else VAETrainer(model, ae_cfg, device)
    trainer.fit(X_comb_t)
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_history(output_dir / 'training_history.json')

    model.eval()
    with torch.no_grad():
        X_syn_comb = model.generate(X_comb_t).cpu().numpy()

    X_cont_syn = X_syn_comb[:, :d_cont]

    rng = np.random.default_rng(seed)
    X_cat_syn = np.zeros((len(X_syn_comb), len(K_list)), dtype=np.int32)
    offset = d_cont
    for j, k in enumerate(K_list):
        logits = X_syn_comb[:, offset:offset + k].astype(np.float64)
        probs  = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        X_cat_syn[:, j] = np.array([rng.choice(k, p=p) for p in probs])
        offset += k

    return X_cont_syn, X_cat_syn


# ============================================================================
# Evaluate one method
# ============================================================================

def _evaluate(
    X_cont_test, X_cat_test,
    X_cont_syn, X_cat_syn,
    K_list, seed, cfg,
) -> dict:
    metrics = compute_all_metrics(
        X_real_cont    = X_cont_test,
        X_real_cat     = X_cat_test,
        X_syn_cont     = X_cont_syn,
        X_syn_cat      = X_cat_syn,
        K_list         = K_list,
        n_folds        = 5,
        random_state   = seed,
        n_permutations = cfg['evaluation']['n_permutations'],
    )
    metrics = _add_split_energy(
        metrics,
        X_cont_test, X_cat_test,
        X_cont_syn,  X_cat_syn,
        K_list,
    )
    return metrics


# ============================================================================
# Single rep
# ============================================================================

def run_rep(cfg: dict, K: int, d_z: int, rep_idx: int,
            scenario_dir: Path, fixed_params: dict,
            device: torch.device) -> dict:
    """
    Run one rep for one scenario.  Returns a result dict compatible with
    the overall_summary.json format used by plot_scenarios.py.
    """
    seed   = cfg['start_seed'] + rep_idx
    K_list = [K] * cfg['base_config']['data']['d_cat']
    t_cfg  = cfg['base_config']

    set_seed(seed)

    # ------------------------------------------------------------------
    # 1. Generate data
    # ------------------------------------------------------------------
    data_gen = GMMDataGenerator(
        n_samples          = t_cfg['data']['n_samples'],
        d_z                = d_z,
        d_cont             = t_cfg['data']['d_cont'],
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

    # Test: same Z, independent noise
    X_cont_test = data_gen.generate_continuous(Z)
    X_cat_test  = data_gen.generate_categorical(Z)

    X_cont_t, X_cat_t = data_gen.to_tensors(X_cont, X_cat, device, one_hot=False)

    d_cont = t_cfg['data']['d_cont']
    n_gen  = t_cfg['training'].get('n_generate_per_sample', 1)

    results = {}

    # ------------------------------------------------------------------
    # Helper: save rep artefacts for one method
    # ------------------------------------------------------------------
    def _save(method_name, output_dir, X_cont_syn, X_cat_syn,
              history, metrics, model=None):
        output_dir.mkdir(parents=True, exist_ok=True)
        if t_cfg.get('save_training_data', True):
            np.savez(output_dir / 'training_data.npz',
                     X_cont=X_cont, X_cat=X_cat,
                     Z=Z, cluster_labels=cluster_labels)
        if t_cfg.get('save_test_data', True):
            np.savez(output_dir / 'test_data.npz',
                     X_cont=X_cont_test, X_cat=X_cat_test, Z=Z)
        if t_cfg.get('save_synthetic_data', True):
            np.savez(output_dir / 'synthetic_data.npz',
                     X_cont=X_cont_syn, X_cat=X_cat_syn)
        if history is not None:
            with open(output_dir / 'training_history.json', 'w') as f:
                json.dump(history, f, indent=2)
        with open(output_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        if model is not None and t_cfg.get('save_models', False):
            torch.save(model.state_dict(),
                       output_dir / 'model_checkpoint.pt')

    # ------------------------------------------------------------------
    # 2. AE
    # ------------------------------------------------------------------
    method = 'ae'
    print(f'\n    [{method}]')
    t0 = time.time()
    try:
        set_seed(seed)
        model = _build_ae(t_cfg, K_list, device)
        out   = scenario_dir / method / f'rep_{rep_idx+1:03d}'
        X_cont_syn, X_cat_syn = _run_ae_vae(
            method, model, X_cont, X_cat, K_list, d_cont,
            t_cfg, device, out, seed,
        )
        metrics = _evaluate(X_cont_test, X_cat_test,
                            X_cont_syn, X_cat_syn, K_list, seed, t_cfg)
        _save(method, out, X_cont_syn, X_cat_syn, None, metrics, model)
        _tsne_test_vs_reconstructed(
            X_cont_test, X_cat_test, X_cont_syn, X_cat_syn, K_list,
            out / 'tsne_test_vs_reconstructed.png', seed)
        _tsne_embedding(model, 'ae', X_cont_t, X_cat_t, cluster_labels,
                        out / 'tsne_embeddings.png', seed, device, K_list)
        results[method] = {
            'rep': rep_idx + 1, 'seed': seed,
            'metrics': metrics, 'output_dir': str(out),
        }
        print(f'      ed={metrics["energy_distance"]:.4f}  '
              f'({time.time()-t0:.0f}s)')
    except Exception as e:
        print(f'      FAILED: {e}')
        results[method] = {'rep': rep_idx + 1, 'seed': seed, 'error': str(e)}

    # ------------------------------------------------------------------
    # 3. VAE
    # ------------------------------------------------------------------
    method = 'vae'
    print(f'\n    [{method}]')
    t0 = time.time()
    try:
        set_seed(seed)
        model = _build_vae(t_cfg, K_list, device)
        out   = scenario_dir / method / f'rep_{rep_idx+1:03d}'
        X_cont_syn, X_cat_syn = _run_ae_vae(
            method, model, X_cont, X_cat, K_list, d_cont,
            t_cfg, device, out, seed,
        )
        metrics = _evaluate(X_cont_test, X_cat_test,
                            X_cont_syn, X_cat_syn, K_list, seed, t_cfg)
        _save(method, out, X_cont_syn, X_cat_syn, None, metrics, model)
        _tsne_test_vs_reconstructed(
            X_cont_test, X_cat_test, X_cont_syn, X_cat_syn, K_list,
            out / 'tsne_test_vs_reconstructed.png', seed)
        _tsne_embedding(model, 'vae', X_cont_t, X_cat_t, cluster_labels,
                        out / 'tsne_embeddings.png', seed, device, K_list)
        results[method] = {
            'rep': rep_idx + 1, 'seed': seed,
            'metrics': metrics, 'output_dir': str(out),
        }
        print(f'      ed={metrics["energy_distance"]:.4f}  '
              f'({time.time()-t0:.0f}s)')
    except Exception as e:
        print(f'      FAILED: {e}')
        results[method] = {'rep': rep_idx + 1, 'seed': seed, 'error': str(e)}

    # ------------------------------------------------------------------
    # 4. shen_single
    # ------------------------------------------------------------------
    method = 'shen_single'
    print(f'\n    [{method}]')
    t0 = time.time()
    try:
        set_seed(seed)
        model   = _build_single_dpa(t_cfg, K_list, device)
        trainer = SingleDecoderTrainer(
            model         = model,
            device        = device,
            learning_rate = t_cfg['training']['learning_rate'],
            beta          = t_cfg['training']['beta'],
            m_diversity   = t_cfg['training']['m_diversity'],
            grad_clip     = t_cfg['training']['grad_clip'],
            patience      = t_cfg['training']['patience'],
            min_delta     = t_cfg['training']['min_delta'],
        )
        history = trainer.fit(
            X_cont          = X_cont_t,
            X_cat           = X_cat_t,
            n_epochs        = t_cfg['training']['n_epochs'],
            batch_size      = t_cfg['training']['batch_size'],
            report_interval = t_cfg['training'].get('report_interval', 50),
        )
        X_cont_syn_t, X_cat_syn_t = trainer.generate(
            X_cont_ref=X_cont_t, X_cat_ref=X_cat_t,
            n_generate_per_sample=n_gen,
        )
        X_cont_syn = X_cont_syn_t.cpu().numpy()
        X_cat_syn  = X_cat_syn_t.cpu().numpy()
        metrics    = _evaluate(X_cont_test, X_cat_test,
                               X_cont_syn, X_cat_syn, K_list, seed, t_cfg)
        out = scenario_dir / method / f'rep_{rep_idx+1:03d}'
        _save(method, out, X_cont_syn, X_cat_syn, history, metrics, model)
        _tsne_test_vs_reconstructed(
            X_cont_test, X_cat_test, X_cont_syn, X_cat_syn, K_list,
            out / 'tsne_test_vs_reconstructed.png', seed)
        _tsne_embedding(model, 'single', X_cont_t, X_cat_t, cluster_labels,
                        out / 'tsne_embeddings.png', seed, device, K_list)
        results[method] = {
            'rep': rep_idx + 1, 'seed': seed,
            'metrics': metrics, 'output_dir': str(out),
        }
        print(f'      ed={metrics["energy_distance"]:.4f}  '
              f'({time.time()-t0:.0f}s)')
    except Exception as e:
        print(f'      FAILED: {e}')
        results[method] = {'rep': rep_idx + 1, 'seed': seed, 'error': str(e)}

    # ------------------------------------------------------------------
    # 5. split_no_ci  (train from scratch; keep state dict for warm-start)
    # ------------------------------------------------------------------
    method = 'split_no_ci'
    print(f'\n    [{method}]')
    t0 = time.time()
    no_ci_state = None
    try:
        set_seed(seed)
        no_ci_model   = _build_split_dpa(t_cfg, K_list, use_ci=False, device=device)
        no_ci_trainer = _make_split_trainer(no_ci_model, t_cfg,
                                            use_ci=False, device=device)
        history = _run_split(no_ci_model, no_ci_trainer,
                             X_cont_t, X_cat_t, t_cfg)
        no_ci_state = copy.deepcopy(no_ci_model.state_dict())

        X_cont_syn, X_cat_syn = _gen_split(no_ci_trainer, X_cont_t, X_cat_t)
        metrics = _evaluate(X_cont_test, X_cat_test,
                            X_cont_syn, X_cat_syn, K_list, seed, t_cfg)
        out = scenario_dir / method / f'rep_{rep_idx+1:03d}'
        _save(method, out, X_cont_syn, X_cat_syn, history, metrics, no_ci_model)
        _tsne_test_vs_reconstructed(
            X_cont_test, X_cat_test, X_cont_syn, X_cat_syn, K_list,
            out / 'tsne_test_vs_reconstructed.png', seed)
        _tsne_embedding(no_ci_model, 'split', X_cont_t, X_cat_t, cluster_labels,
                        out / 'tsne_embeddings.png', seed, device, K_list)
        results[method] = {
            'rep': rep_idx + 1, 'seed': seed,
            'metrics': metrics, 'output_dir': str(out),
        }
        print(f'      ed={metrics["energy_distance"]:.4f}  '
              f'({time.time()-t0:.0f}s)')
    except Exception as e:
        print(f'      FAILED: {e}')
        results[method] = {'rep': rep_idx + 1, 'seed': seed, 'error': str(e)}

    # ------------------------------------------------------------------
    # 6. ci_regularized — warm-started from split_no_ci
    # ------------------------------------------------------------------
    method = 'ci_regularized'
    print(f'\n    [{method}] (warm-start from split_no_ci)')
    t0 = time.time()
    try:
        set_seed(seed)
        ci_model = _build_split_dpa(t_cfg, K_list, use_ci=True, device=device)

        if no_ci_state is not None:
            ci_model.load_state_dict(no_ci_state, strict=False)
            print('      warm-start: split_no_ci state loaded')
        else:
            print('      WARNING: split_no_ci failed; ci_regularized '
                  'will train from random init')

        ci_trainer = _make_split_trainer(ci_model, t_cfg,
                                         use_ci=True, device=device)
        history = _run_split(ci_model, ci_trainer, X_cont_t, X_cat_t, t_cfg)

        X_cont_syn, X_cat_syn = _gen_split(ci_trainer, X_cont_t, X_cat_t)
        metrics = _evaluate(X_cont_test, X_cat_test,
                            X_cont_syn, X_cat_syn, K_list, seed, t_cfg)
        out = scenario_dir / method / f'rep_{rep_idx+1:03d}'
        _save(method, out, X_cont_syn, X_cat_syn, history, metrics, ci_model)
        _tsne_test_vs_reconstructed(
            X_cont_test, X_cat_test, X_cont_syn, X_cat_syn, K_list,
            out / 'tsne_test_vs_reconstructed.png', seed)
        _tsne_embedding(ci_model, 'split', X_cont_t, X_cat_t, cluster_labels,
                        out / 'tsne_embeddings.png', seed, device, K_list)
        results[method] = {
            'rep': rep_idx + 1, 'seed': seed,
            'metrics': metrics, 'output_dir': str(out),
        }
        print(f'      ed={metrics["energy_distance"]:.4f}  '
              f'({time.time()-t0:.0f}s)')
    except Exception as e:
        print(f'      FAILED: {e}')
        results[method] = {'rep': rep_idx + 1, 'seed': seed, 'error': str(e)}

    return results


# ============================================================================
# Single scenario
# ============================================================================

def run_scenario(cfg: dict, scenario: dict, output_base_dir: Path,
                 device: torch.device):
    scenario_name = scenario['name']
    K, d_z        = scenario['K'], scenario['d_z']
    n_reps        = cfg['n_reps']
    methods       = cfg['methods']

    print('\n' + '=' * 70)
    print(f'SCENARIO: {scenario_name}  (K={K}, d_z={d_z})')
    print('=' * 70)

    scenario_dir = output_base_dir / f'scenario_{scenario_name}'
    scenario_dir.mkdir(parents=True, exist_ok=True)

    # ---- Fixed DGP parameters (seed=0, shared across reps) ----
    K_list = [K] * cfg['base_config']['data']['d_cat']
    fixed_params = GMMDataGenerator.generate_fixed_params(
        d_z    = d_z,
        d_cont = cfg['base_config']['data']['d_cont'],
        d_cat  = cfg['base_config']['data']['d_cat'],
        K_list = K_list,
        seed   = 0,
    )
    params_path = scenario_dir / 'scenario_params.npz'
    GMMDataGenerator.save_fixed_params(fixed_params, str(params_path))

    # Accumulate results in the same structure as run_scenarios.py
    all_results = {m: [] for m in methods}

    for rep_idx in range(n_reps):
        print(f'\n  Rep {rep_idx + 1}/{n_reps}  '
              f'(seed={cfg["start_seed"] + rep_idx})')

        rep_results = run_rep(
            cfg          = cfg,
            K            = K,
            d_z          = d_z,
            rep_idx      = rep_idx,
            scenario_dir = scenario_dir,
            fixed_params = fixed_params,
            device       = device,
        )

        for m in methods:
            if m in rep_results:
                all_results[m].append(rep_results[m])

    # ---- Scenario summary ----
    scenario_summary = {
        'scenario': scenario,
        'methods':  methods,
        'n_reps':   n_reps,
        'results':  all_results,
    }
    summary_path = scenario_dir / 'scenario_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(scenario_summary, f, indent=2)
    print(f'\n  Scenario summary saved: {summary_path}')

    # ---- Optional comparison plots ----
    if _HAVE_PLOT:
        try:
            plot_scenario_results(scenario_dir, scenario)
        except Exception as e:
            print(f'  Plot failed: {e}')

    return all_results


# ============================================================================
# Entry point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Scenario grid with ci_regularized warm-started from split_no_ci'
    )
    parser.add_argument(
        '--config',
        default='experiments/configs/scenario_grid_warmstart.yaml',
        help='Path to scenario grid config (YAML)',
    )
    parser.add_argument(
        '--scenario-id',
        type=int,
        required=True,
        help='0-based scenario index (used as SLURM array task ID)',
    )
    parser.add_argument(
        '--output-dir',
        default=None,
        help='Override output directory (default: results_dir from config / batch_JOB_ID)',
    )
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

    # Output directory
    if args.output_dir:
        output_base_dir = Path(args.output_dir)
    else:
        job_id = os.environ.get('SLURM_JOB_ID', 'local')
        output_base_dir = PROJECT_ROOT / cfg['results_dir'] / f'batch_{job_id}'
    output_base_dir.mkdir(parents=True, exist_ok=True)

    device_str = cfg['base_config'].get('device', 'auto')
    device     = get_device(device_str)

    print('=' * 70)
    print('WARM-START SCENARIO GRID')
    print(f'  Config      : {args.config}')
    print(f'  Scenario    : {scenario["name"]}  '
          f'(id={args.scenario_id})')
    print(f'  n_reps      : {cfg["n_reps"]}')
    print(f'  start_seed  : {cfg["start_seed"]}')
    print(f'  methods     : {cfg["methods"]}')
    print(f'  device      : {device}')
    print(f'  output_dir  : {output_base_dir}')
    print('=' * 70)

    t_start = time.time()
    run_scenario(cfg, scenario, output_base_dir, device)

    elapsed = time.time() - t_start
    print(f'\nDone. Total time: {elapsed/3600:.2f} h')


if __name__ == '__main__':
    main()
