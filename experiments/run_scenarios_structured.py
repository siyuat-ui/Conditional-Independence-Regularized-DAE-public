"""
Structured latent simulation study.

DGP: d_z=15 latent factors from a 3-component GMM, partitioned as:
  Z_num  (indices 0-4)  : affect X_cont only  (A1/A2 cols 5-14 zeroed)
  Z_cat  (indices 5-9)  : affect X_cat only   (W_j rows 0-4 zeroed)
  Z_both (indices 10-14): affect both

Methods per experiment (independent random init, fixed order):
  ci_reg_0.00, ci_reg_0.01, ci_reg_0.03, ci_reg_0.10,
  ci_reg_0.30, ci_reg_0.90, ae, vae, shen_single

Grid: d_latent in {10, 15, 20}  x  10 reps

SLURM array: task_id 0-29
  d_latent_idx = task_id // n_reps   (0->10, 1->15, 2->20)
  rep_idx      = task_id %  n_reps   (0-9)

Usage:
    # local test:
    python experiments/run_scenarios_structured.py \\
        --task-id 0 \\
        --config experiments/configs/scenario_structured_test.yaml

    # cluster (see submit_structured_gpu.slurm):
    sbatch --array=0-29 submit_structured_gpu.slurm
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
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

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
from sklearn.preprocessing import OneHotEncoder
from scipy.spatial.distance import cdist


# ============================================================================
# Structured DGP
# ============================================================================

class StructuredGMMDataGenerator:
    """
    Mixed-type data generator with structured latent factor partition.

    Z ~ GMM(K_z components), Z in R^{d_z}
    Partition (all sizes equal to n_num_only / n_cat_only / n_both):
      Z_num  = Z[:n_num_only]          -> X_cont only
      Z_cat  = Z[n_num_only:n_num_only+n_cat_only]  -> X_cat only
      Z_both = Z[n_num_only+n_cat_only:]             -> both

    X_cont = b + A1 @ Z + sin(A2 @ Z) + N(0, sigma^2 I)
      where A1[:, n_num_only:n_num_only+n_cat_only] = 0   (Z_cat blocked)
            A2[:, n_num_only:n_num_only+n_cat_only] = 0

    X_cat_j ~ Categorical(softmax(W_j @ Z + b_j))
      where W_j[:n_num_only, :] = 0   (Z_num blocked)
    """

    def __init__(
        self,
        n_samples: int,
        d_z: int,
        d_cont: int,
        d_cat: int,
        K_list: list,
        n_num_only: int,
        n_cat_only: int,
        n_both: int,
        sigma_noise: float,
        K_z: int,
        cluster_separation: float,
        cluster_variance: float,
        mixing_proportions: list,
        seed: int,
        fixed_params: dict,
    ):
        assert n_num_only + n_cat_only + n_both == d_z, \
            f'n_num_only + n_cat_only + n_both must equal d_z ({d_z})'

        self.n_samples          = n_samples
        self.d_z                = d_z
        self.d_cont             = d_cont
        self.d_cat              = d_cat
        self.K_list             = K_list
        self.n_num_only         = n_num_only
        self.n_cat_only         = n_cat_only
        self.n_both             = n_both
        self.sigma_noise        = sigma_noise
        self.K_z                = K_z
        self.cluster_separation = cluster_separation
        self.cluster_variance   = cluster_variance
        self.mixing_proportions = np.array(mixing_proportions)
        self.seed               = seed

        np.random.seed(seed)
        torch.manual_seed(seed)

        # GMM cluster centers
        self.cluster_centers = self._make_cluster_centers()

        # DGP parameters from fixed_params
        self.b    = fixed_params['b']      # (d_cont,)
        self.A1   = fixed_params['A1']     # (d_cont, d_z) — cols zeroed by construction
        self.A2   = fixed_params['A2']     # (d_cont, d_z) — cols zeroed by construction
        self.W_cat = fixed_params['W_cat'] # list of (d_z, K_j) — rows zeroed
        self.b_cat = fixed_params['b_cat'] # list of (K_j,)

    def _make_cluster_centers(self) -> np.ndarray:
        centers = np.zeros((self.K_z, self.d_z))
        for k in range(self.K_z):
            angle = 2 * np.pi * k / self.K_z
            centers[k, 0] = self.cluster_separation * np.cos(angle)
            if self.d_z > 1:
                centers[k, 1] = self.cluster_separation * np.sin(angle)
        centers -= centers.mean(axis=0)
        return centers

    def generate_latent_z(self):
        cluster_labels = np.random.choice(
            self.K_z, size=self.n_samples, p=self.mixing_proportions
        )
        cluster_means = self.cluster_centers[cluster_labels]
        Z = cluster_means + np.random.randn(
            self.n_samples, self.d_z
        ) * np.sqrt(self.cluster_variance)
        return Z, cluster_labels

    def generate_continuous(self, Z: np.ndarray) -> np.ndarray:
        n = Z.shape[0]
        return (
            self.b[np.newaxis, :]
            + Z @ self.A1.T
            + np.sin(Z @ self.A2.T)
            + np.random.randn(n, self.d_cont) * self.sigma_noise
        )

    def generate_categorical(self, Z: np.ndarray) -> np.ndarray:
        n = Z.shape[0]
        X_cat = np.zeros((n, self.d_cat), dtype=np.int64)
        for j in range(self.d_cat):
            logits = Z @ self.W_cat[j] + self.b_cat[j]
            logits -= logits.max(axis=1, keepdims=True)
            pmf    = np.exp(logits)
            pmf   /= pmf.sum(axis=1, keepdims=True)
            for i in range(n):
                X_cat[i, j] = np.random.choice(self.K_list[j], p=pmf[i])
        return X_cat

    def generate(self):
        Z, cluster_labels = self.generate_latent_z()
        X_cont = self.generate_continuous(Z)
        X_cat  = self.generate_categorical(Z)
        return X_cont, X_cat, Z, cluster_labels

    def to_tensors(self, X_cont, X_cat, device):
        return (
            torch.FloatTensor(X_cont).to(device),
            torch.LongTensor(X_cat).to(device),
        )

    @staticmethod
    def generate_fixed_params(
        d_z: int,
        d_cont: int,
        d_cat: int,
        K_list: list,
        n_num_only: int,
        n_cat_only: int,
        seed: int = 0,
    ) -> dict:
        """
        Generate structured DGP parameters (fixed across reps).

        Zeroing convention:
          A1, A2 : columns [n_num_only : n_num_only+n_cat_only] set to 0
          W_j    : rows    [0 : n_num_only]                      set to 0
        """
        np.random.seed(seed)

        A1 = np.random.randn(d_cont, d_z)
        A2 = np.random.randn(d_cont, d_z) * 0.5

        # Z_cat indices must not affect X_cont
        cat_start = n_num_only
        cat_end   = n_num_only + n_cat_only
        A1[:, cat_start:cat_end] = 0.0
        A2[:, cat_start:cat_end] = 0.0

        W_cat = []
        b_cat = []
        for K in K_list:
            W = np.random.randn(d_z, K) * 0.5
            # Z_num indices must not affect X_cat
            W[:n_num_only, :] = 0.0
            W_cat.append(W)
            b_cat.append(np.random.randn(K))

        return {
            'b':     np.random.randn(d_cont) * 2,
            'A1':    A1,
            'A2':    A2,
            'W_cat': W_cat,
            'b_cat': b_cat,
        }

    @staticmethod
    def save_fixed_params(params: dict, filepath: str):
        save_dict = {
            'b':     params['b'],
            'A1':    params['A1'],
            'A2':    params['A2'],
            'd_cat': len(params['W_cat']),
        }
        for j, (W, b) in enumerate(zip(params['W_cat'], params['b_cat'])):
            save_dict[f'W_cat_{j}'] = W
            save_dict[f'b_cat_{j}'] = b
        np.savez(filepath, **save_dict)

    @staticmethod
    def load_fixed_params(filepath: str) -> dict:
        data  = np.load(filepath)
        d_cat = int(data['d_cat'])
        return {
            'b':     data['b'],
            'A1':    data['A1'],
            'A2':    data['A2'],
            'W_cat': [data[f'W_cat_{j}'] for j in range(d_cat)],
            'b_cat': [data[f'b_cat_{j}'] for j in range(d_cat)],
        }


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


def _add_split_energy(metrics, X_cont_test, X_cat_test,
                      X_cont_syn, X_cat_syn, K_list):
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


def _ae_vae_namespace(cfg: dict):
    import types
    t = cfg['training']
    return types.SimpleNamespace(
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


# ============================================================================
# Model builders
# ============================================================================

def _build_split(cfg, K_list, d_latent, use_ci, device):
    m = cfg['model']
    return SplitDecoderDPA(
        d_cont                = cfg['data']['d_cont'],
        d_cat                 = cfg['data']['d_cat'],
        K_list                = K_list,
        d_latent              = d_latent,
        d_epsilon             = m['d_epsilon'],
        embed_dim             = m['embed_dim'],
        encoder_hidden        = m['encoder_hidden'],
        decoder_cont_hidden   = m['decoder_cont_hidden'],
        decoder_cat_hidden    = m['decoder_cat_hidden'],
        q_theta_hidden        = m['q_theta_hidden'],
        q_psi_hidden          = m['q_psi_hidden'],
        use_ci_regularization = use_ci,
    ).to(device)


def _make_split_trainer(model, cfg, lambda_cind, device):
    t     = cfg['training']
    use_ci = lambda_cind > 0.0
    n_aud  = t['n_auditor_steps'] if use_ci else 1
    return SplitDecoderTrainer(
        model              = model,
        device             = device,
        learning_rate      = t['learning_rate'],
        auditor_lr         = t['auditor_lr'],
        beta               = t['beta'],
        lambda_cont        = t['lambda_cont'],
        lambda_cat         = t['lambda_cat'],
        lambda_cind        = lambda_cind,
        m_diversity        = t['m_diversity'],
        n_auditor_steps    = n_aud,
        grad_clip          = t['grad_clip'],
        separate_grad_clip = t.get('separate_grad_clip', False),
        patience           = t['patience'],
        min_delta          = t['min_delta'],
    )


def _build_single(cfg, K_list, d_latent, device):
    m = cfg['model']
    return SingleDecoderDPA(
        d_cont         = cfg['data']['d_cont'],
        d_cat          = cfg['data']['d_cat'],
        K_list         = K_list,
        d_latent       = d_latent,
        d_epsilon      = m['d_epsilon'],
        encoder_hidden = m['encoder_hidden'],
        decoder_hidden = m['decoder_hidden'],
    ).to(device)


def _build_ae(cfg, K_list, d_latent, device):
    m = cfg['model']
    return VanillaAutoencoder(
        d_cont         = cfg['data']['d_cont'],
        d_cat          = cfg['data']['d_cat'],
        K_list         = K_list,
        d_latent       = d_latent,
        embed_dim      = m['embed_dim'],
        encoder_hidden = m['encoder_hidden'],
        decoder_hidden = m['decoder_hidden'],
    ).to(device)


def _build_vae(cfg, K_list, d_latent, device):
    m = cfg['model']
    return VanillaVAE(
        d_cont         = cfg['data']['d_cont'],
        d_cat          = cfg['data']['d_cat'],
        K_list         = K_list,
        d_latent       = d_latent,
        embed_dim      = m['embed_dim'],
        encoder_hidden = m['encoder_hidden'],
        decoder_hidden = m['decoder_hidden'],
    ).to(device)


# ============================================================================
# Train + generate
# ============================================================================

def _run_split(model, trainer, X_cont_t, X_cat_t, cfg):
    t = cfg['training']
    return trainer.fit(
        X_cont          = X_cont_t,
        X_cat           = X_cat_t,
        n_epochs        = t['n_epochs'],
        batch_size      = t['batch_size'],
        report_interval = t.get('report_interval', 50),
    )


def _gen_split(trainer, X_cont_t, X_cat_t):
    Xc, Xk = trainer.generate(
        X_cont_ref=X_cont_t, X_cat_ref=X_cat_t, n_generate_per_sample=1
    )
    return Xc.cpu().numpy(), Xk.cpu().numpy()


def _run_ae_vae(method, model, X_cont, X_cat, K_list, d_cont,
                cfg, device, seed):
    enc      = OneHotEncoder(
        sparse_output=False,
        categories=[range(k) for k in K_list],
        handle_unknown='ignore',
    )
    X_cat_oh = enc.fit_transform(X_cat)
    X_comb   = np.hstack([X_cont, X_cat_oh]).astype(np.float32)
    X_comb_t = torch.FloatTensor(X_comb).to(device)

    ns      = _ae_vae_namespace(cfg)
    trainer = AETrainer(model, ns, device) if method == 'ae' \
              else VAETrainer(model, ns, device)
    trainer.fit(X_comb_t)

    model.eval()
    with torch.no_grad():
        X_syn_comb = model.generate(X_comb_t).cpu().numpy()

    X_cont_syn = X_syn_comb[:, :d_cont]
    rng        = np.random.default_rng(seed)
    X_cat_syn  = np.zeros((len(X_syn_comb), len(K_list)), dtype=np.int32)
    offset     = d_cont
    for j, k in enumerate(K_list):
        logits = X_syn_comb[:, offset:offset + k].astype(np.float64)
        probs  = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        X_cat_syn[:, j] = np.array([rng.choice(k, p=p) for p in probs])
        offset += k
    return X_cont_syn, X_cat_syn, trainer.history


# ============================================================================
# t-SNE helpers
# ============================================================================

def _tsne_real_vs_syn(X_cont_test, X_cat_test,
                      X_cont_syn, X_cat_syn,
                      K_list, output_path, seed):
    """
    t-SNE of test vs reconstructed data.
    Title: 't-SNE: Test vs Reconstructed Data'
    """
    try:
        from sklearn.manifold import TSNE
        from sklearn.preprocessing import OneHotEncoder as _OHE

        enc = _OHE(
            sparse_output=False,
            categories=[range(k) for k in K_list],
        )
        X_test_oh = enc.fit_transform(X_cat_test)
        X_syn_oh  = enc.transform(X_cat_syn)

        X_real_comb = np.hstack([X_cont_test, X_test_oh])
        X_syn_comb  = np.hstack([X_cont_syn,  X_syn_oh])
        X_all       = np.vstack([X_real_comb, X_syn_comb])
        labels      = (['Test']        * len(X_real_comb) +
                       ['Reconstructed'] * len(X_syn_comb))

        n              = len(X_all)
        perplexity     = min(30, n - 1)
        tsne           = TSNE(n_components=2, perplexity=perplexity,
                              random_state=seed)
        X_emb          = tsne.fit_transform(X_all)

        fig, ax = plt.subplots(figsize=(10, 8))
        mask_test = np.array(labels) == 'Test'
        ax.scatter(X_emb[mask_test, 0],  X_emb[mask_test, 1],
                   c='steelblue', alpha=0.5, s=20,
                   label='Test', edgecolors='none')
        ax.scatter(X_emb[~mask_test, 0], X_emb[~mask_test, 1],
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
        print(f'    [tsne real_vs_syn failed: {e}]')


def _tsne_embedding(model, model_type, X_cont_t, X_cat_t,
                    cluster_labels, output_path, seed, device, cfg,
                    K_list, d_cont):
    """
    t-SNE of encoder embeddings coloured by GMM cluster.
    Title: 't-SNE of Encoder Embeddings (coloured by GMM cluster)'
    """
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
# Evaluate
# ============================================================================

def _evaluate(X_cont_test, X_cat_test, X_cont_syn, X_cat_syn,
              K_list, seed, cfg):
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
        metrics, X_cont_test, X_cat_test,
        X_cont_syn, X_cat_syn, K_list,
    )
    return metrics


# ============================================================================
# Save artefacts
# ============================================================================

def _save(out_dir: Path, X_cont_syn, X_cat_syn, history, metrics,
          X_cont_train=None, X_cat_train=None, Z=None, cluster_labels=None,
          X_cont_test=None, X_cat_test=None, cfg=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg is not None and cfg.get('save_training_data', True) \
            and X_cont_train is not None:
        np.savez(out_dir / 'training_data.npz',
                 X_cont=X_cont_train, X_cat=X_cat_train,
                 Z=Z, cluster_labels=cluster_labels)
    if cfg is not None and cfg.get('save_test_data', True) \
            and X_cont_test is not None:
        np.savez(out_dir / 'test_data.npz',
                 X_cont=X_cont_test, X_cat=X_cat_test, Z=Z)
    if cfg is not None and cfg.get('save_synthetic_data', True):
        np.savez(out_dir / 'synthetic_data.npz',
                 X_cont=X_cont_syn, X_cat=X_cat_syn)
    if history is not None:
        with open(out_dir / 'training_history.json', 'w') as f:
            json.dump(history, f, indent=2)
    with open(out_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)


# ============================================================================
# Single rep
# ============================================================================

def run_rep(cfg: dict, d_latent: int, rep_idx: int,
            output_dir: Path, fixed_params: dict,
            device: torch.device) -> dict:

    seed   = cfg['start_seed'] + rep_idx
    K_list = cfg['base_config']['data']['K_list']
    d_cont = cfg['base_config']['data']['d_cont']
    d_cat  = cfg['base_config']['data']['d_cat']
    t_cfg  = cfg['base_config']

    set_seed(seed)

    # ---- Data ----
    data_gen = StructuredGMMDataGenerator(
        n_samples          = t_cfg['data']['n_samples'],
        d_z                = t_cfg['data']['d_z'],
        d_cont             = d_cont,
        d_cat              = d_cat,
        K_list             = K_list,
        n_num_only         = t_cfg['data']['n_num_only'],
        n_cat_only         = t_cfg['data']['n_cat_only'],
        n_both             = t_cfg['data']['n_both'],
        sigma_noise        = t_cfg['data']['sigma_noise'],
        K_z                = t_cfg['data']['K_z'],
        cluster_separation = t_cfg['data']['cluster_separation'],
        cluster_variance   = t_cfg['data']['cluster_variance'],
        mixing_proportions = t_cfg['data']['mixing_proportions'],
        seed               = seed,
        fixed_params       = fixed_params,
    )
    X_cont, X_cat, Z, cluster_labels = data_gen.generate()
    X_cont_test = data_gen.generate_continuous(Z)
    X_cat_test  = data_gen.generate_categorical(Z)

    X_cont_t, X_cat_t = data_gen.to_tensors(X_cont, X_cat, device)
    # Test tensors for embedding t-SNE
    X_cont_test_t = torch.FloatTensor(X_cont_test).to(device)
    X_cat_test_t  = torch.LongTensor(X_cat_test).to(device)

    results = {}

    # ---- ci_reg variants ----
    for lci in cfg['lambda_cind_grid']:
        method_name = f'ci_reg_{lci:.2f}'
        use_ci      = lci > 0.0
        print(f'\n    [{method_name}]')
        t0 = time.time()
        try:
            set_seed(seed)
            model   = _build_split(t_cfg, K_list, d_latent, use_ci, device)
            trainer = _make_split_trainer(model, t_cfg, lci, device)
            history = _run_split(model, trainer, X_cont_t, X_cat_t, t_cfg)
            X_cont_syn, X_cat_syn = _gen_split(trainer, X_cont_t, X_cat_t)
            metrics = _evaluate(X_cont_test, X_cat_test,
                                X_cont_syn, X_cat_syn, K_list, seed, t_cfg)
            out = output_dir / method_name
            _save(out, X_cont_syn, X_cat_syn, history, metrics,
                  X_cont, X_cat, Z, cluster_labels,
                  X_cont_test, X_cat_test, t_cfg)
            # t-SNE plots
            _tsne_real_vs_syn(X_cont_test, X_cat_test,
                              X_cont_syn, X_cat_syn, K_list,
                              out / 'tsne_real_vs_syn.png', seed)
            _tsne_embedding(model, 'split',
                            X_cont_test_t, X_cat_test_t,
                            cluster_labels,
                            out / 'tsne_embeddings.png',
                            seed, device, t_cfg, K_list, d_cont)
            results[method_name] = {
                'rep': rep_idx, 'seed': seed,
                'metrics': metrics, 'output_dir': str(out),
            }
            print(f'      ed={metrics["energy_distance"]:.4f}  '
                  f'tv={metrics["categorical_tv_distance_mean"]:.4f}  '
                  f'({time.time()-t0:.0f}s)')
        except Exception as e:
            print(f'      FAILED: {e}')
            results[method_name] = {
                'rep': rep_idx, 'seed': seed, 'error': str(e)
            }

    # ---- ae ----
    method_name = 'ae'
    print(f'\n    [{method_name}]')
    t0 = time.time()
    try:
        set_seed(seed)
        model = _build_ae(t_cfg, K_list, d_latent, device)
        X_cont_syn, X_cat_syn, history = _run_ae_vae(
            'ae', model, X_cont, X_cat, K_list, d_cont,
            t_cfg, device, seed,
        )
        metrics = _evaluate(X_cont_test, X_cat_test,
                            X_cont_syn, X_cat_syn, K_list, seed, t_cfg)
        out = output_dir / method_name
        _save(out, X_cont_syn, X_cat_syn, history, metrics,
              X_cont, X_cat, Z, cluster_labels,
              X_cont_test, X_cat_test, t_cfg)
        _tsne_real_vs_syn(X_cont_test, X_cat_test,
                          X_cont_syn, X_cat_syn, K_list,
                          out / 'tsne_real_vs_syn.png', seed)
        _tsne_embedding(model, 'ae',
                        X_cont_test_t, X_cat_test_t,
                        cluster_labels,
                        out / 'tsne_embeddings.png',
                        seed, device, t_cfg, K_list, d_cont)
        results[method_name] = {
            'rep': rep_idx, 'seed': seed,
            'metrics': metrics, 'output_dir': str(out),
        }
        print(f'      ed={metrics["energy_distance"]:.4f}  '
              f'({time.time()-t0:.0f}s)')
    except Exception as e:
        print(f'      FAILED: {e}')
        results[method_name] = {
            'rep': rep_idx, 'seed': seed, 'error': str(e)
        }

    # ---- vae ----
    method_name = 'vae'
    print(f'\n    [{method_name}]')
    t0 = time.time()
    try:
        set_seed(seed)
        model = _build_vae(t_cfg, K_list, d_latent, device)
        X_cont_syn, X_cat_syn, history = _run_ae_vae(
            'vae', model, X_cont, X_cat, K_list, d_cont,
            t_cfg, device, seed,
        )
        metrics = _evaluate(X_cont_test, X_cat_test,
                            X_cont_syn, X_cat_syn, K_list, seed, t_cfg)
        out = output_dir / method_name
        _save(out, X_cont_syn, X_cat_syn, history, metrics,
              X_cont, X_cat, Z, cluster_labels,
              X_cont_test, X_cat_test, t_cfg)
        _tsne_real_vs_syn(X_cont_test, X_cat_test,
                          X_cont_syn, X_cat_syn, K_list,
                          out / 'tsne_real_vs_syn.png', seed)
        _tsne_embedding(model, 'vae',
                        X_cont_test_t, X_cat_test_t,
                        cluster_labels,
                        out / 'tsne_embeddings.png',
                        seed, device, t_cfg, K_list, d_cont)
        results[method_name] = {
            'rep': rep_idx, 'seed': seed,
            'metrics': metrics, 'output_dir': str(out),
        }
        print(f'      ed={metrics["energy_distance"]:.4f}  '
              f'({time.time()-t0:.0f}s)')
    except Exception as e:
        print(f'      FAILED: {e}')
        results[method_name] = {
            'rep': rep_idx, 'seed': seed, 'error': str(e)
        }

    # ---- shen_single ----
    method_name = 'shen_single'
    print(f'\n    [{method_name}]')
    t0 = time.time()
    try:
        set_seed(seed)
        model   = _build_single(t_cfg, K_list, d_latent, device)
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
            n_generate_per_sample=1,
        )
        X_cont_syn = X_cont_syn_t.cpu().numpy()
        X_cat_syn  = X_cat_syn_t.cpu().numpy()
        metrics    = _evaluate(X_cont_test, X_cat_test,
                               X_cont_syn, X_cat_syn, K_list, seed, t_cfg)
        out = output_dir / method_name
        _save(out, X_cont_syn, X_cat_syn, history, metrics,
              X_cont, X_cat, Z, cluster_labels,
              X_cont_test, X_cat_test, t_cfg)
        _tsne_real_vs_syn(X_cont_test, X_cat_test,
                          X_cont_syn, X_cat_syn, K_list,
                          out / 'tsne_real_vs_syn.png', seed)
        _tsne_embedding(model, 'single',
                        X_cont_test_t, X_cat_test_t,
                        cluster_labels,
                        out / 'tsne_embeddings.png',
                        seed, device, t_cfg, K_list, d_cont)
        results[method_name] = {
            'rep': rep_idx, 'seed': seed,
            'metrics': metrics, 'output_dir': str(out),
        }
        print(f'      ed={metrics["energy_distance"]:.4f}  '
              f'({time.time()-t0:.0f}s)')
    except Exception as e:
        print(f'      FAILED: {e}')
        results[method_name] = {
            'rep': rep_idx, 'seed': seed, 'error': str(e)
        }

    return results


# ============================================================================
# Single (d_latent, rep) job
# ============================================================================

def run_job(cfg: dict, d_latent: int, rep_idx: int,
            output_base: Path, fixed_params: dict,
            device: torch.device):

    job_dir = output_base / f'd_latent_{d_latent}' / f'rep_{rep_idx:03d}'
    job_dir.mkdir(parents=True, exist_ok=True)

    print(f'\n{"="*70}')
    print(f'd_latent={d_latent}  rep={rep_idx}  '
          f'seed={cfg["start_seed"] + rep_idx}')
    print(f'{"="*70}')

    t0      = time.time()
    results = run_rep(cfg, d_latent, rep_idx, job_dir, fixed_params, device)
    elapsed = time.time() - t0

    # Save rep summary
    summary = {
        'd_latent': d_latent,
        'rep':      rep_idx,
        'seed':     cfg['start_seed'] + rep_idx,
        'results':  results,
        'elapsed_s': elapsed,
    }
    with open(job_dir / 'rep_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f'\nRep done in {elapsed/60:.1f} min')
    return results


# ============================================================================
# Entry point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Structured latent simulation study'
    )
    parser.add_argument('--config',   required=True)
    parser.add_argument('--task-id',  type=int, required=True,
                        help='SLURM_ARRAY_TASK_ID (0 to n_reps*n_d_latent - 1)')
    parser.add_argument('--output-dir', default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    d_latent_values = cfg['d_latent_values']
    n_reps          = cfg['n_reps']
    n_d_latent      = len(d_latent_values)

    d_latent_idx = args.task_id // n_reps
    rep_idx      = args.task_id %  n_reps

    if d_latent_idx >= n_d_latent:
        raise ValueError(
            f'task_id={args.task_id} out of range '
            f'(max={n_d_latent * n_reps - 1})'
        )

    d_latent = d_latent_values[d_latent_idx]

    # Output directory
    if args.output_dir:
        output_base = Path(args.output_dir)
    else:
        job_id      = os.environ.get('SLURM_JOB_ID', 'local')
        output_base = PROJECT_ROOT / cfg['results_dir'] / f'batch_{job_id}'
    output_base.mkdir(parents=True, exist_ok=True)

    # Fixed DGP params (seed=0, shared across all reps and d_latent values)
    params_path = output_base / 'fixed_params.npz'
    if params_path.exists():
        fixed_params = StructuredGMMDataGenerator.load_fixed_params(
            str(params_path)
        )
        print(f'Loaded fixed params from {params_path}')
    else:
        data_cfg     = cfg['base_config']['data']
        fixed_params = StructuredGMMDataGenerator.generate_fixed_params(
            d_z        = data_cfg['d_z'],
            d_cont     = data_cfg['d_cont'],
            d_cat      = data_cfg['d_cat'],
            K_list     = data_cfg['K_list'],
            n_num_only = data_cfg['n_num_only'],
            n_cat_only = data_cfg['n_cat_only'],
            seed       = 0,
        )
        StructuredGMMDataGenerator.save_fixed_params(
            fixed_params, str(params_path)
        )
        print(f'Generated and saved fixed params to {params_path}')

    device_str = cfg['base_config'].get('device', 'auto')
    device     = get_device(device_str)

    print('=' * 70)
    print('STRUCTURED LATENT SIMULATION')
    print(f'  config     : {args.config}')
    print(f'  task_id    : {args.task_id}')
    print(f'  d_latent   : {d_latent}')
    print(f'  rep_idx    : {rep_idx}')
    print(f'  device     : {device}')
    print(f'  output_base: {output_base}')
    print('=' * 70)

    run_job(cfg, d_latent, rep_idx, output_base, fixed_params, device)


if __name__ == '__main__':
    main()
