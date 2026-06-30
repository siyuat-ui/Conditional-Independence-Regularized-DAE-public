"""
Vanilla DDPM baseline for the structured latent simulation study.

Input representation: flat [X_cont_std || one_hot(X_cat)], dim = d_cont + sum(K_list)
  - X_cont is standardized using training-set col_means / col_stds before
    being passed to the diffusion model (DDPMs are sensitive to data scale)
  - one_hot(X_cat) is already in [0, 1] and is not standardized
  - At generation time, the continuous part is inverse-standardized before
    evaluation so metrics are on the original scale

Diffusion process:
  - Forward:  q(x_t | x_0) = N(x_t; sqrt(alpha_bar_t)*x_0, (1-alpha_bar_t)*I)
  - Reverse:  learned denoising MLP eps_theta(x_t, t) predicts the noise
  - Schedule: linear beta schedule from beta_start to beta_end over T steps

Generation: unconditional reverse diffusion from x_T ~ N(0, I),
  producing n_test samples evaluated against the held-out test set.

Usage:
    # local test:
    python experiments/run_diffusion_structured.py \\
        --rep 0 \\
        --config experiments/configs/scenario_structured_diffusion_test.yaml

    # cluster (see submit_diffusion_structured.slurm):
    sbatch --array=0-9 submit_diffusion_structured.slurm
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.helpers import get_device, set_seed
from src.evaluation.metrics import compute_all_metrics
from sklearn.preprocessing import OneHotEncoder
from scipy.spatial.distance import cdist

# Reuse the structured DGP from run_scenarios_structured
from experiments.run_scenarios_structured import StructuredGMMDataGenerator


# ============================================================================
# DDPM components
# ============================================================================

class SinusoidalTimeEmbedding(nn.Module):
    """
    Sinusoidal positional embedding for the diffusion timestep t.
    Maps scalar t in {1,...,T} to a vector of dimension embed_dim.
    """
    def __init__(self, embed_dim: int):
        super().__init__()
        assert embed_dim % 2 == 0
        self.embed_dim = embed_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (batch,) long or float
        half = self.embed_dim // 2
        freqs = torch.exp(
            -torch.arange(half, dtype=torch.float32, device=t.device)
            * (np.log(10000.0) / (half - 1))
        )
        t_f   = t.float().unsqueeze(1)          # (batch, 1)
        args  = t_f * freqs.unsqueeze(0)         # (batch, half)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=1)  # (batch, embed_dim)


class DenoisingMLP(nn.Module):
    """
    MLP denoising network: eps_theta(x_t, t) -> predicted noise.

    Input:  [x_t (d_input) || t_embed (t_embed_dim)]
    Output: eps_hat (d_input)
    """
    def __init__(
        self,
        d_input:     int,
        hidden_dims: list,
        t_embed_dim: int = 128,
    ):
        super().__init__()
        self.t_embed = SinusoidalTimeEmbedding(t_embed_dim)

        layers   = []
        prev_dim = d_input + t_embed_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.SiLU())
            prev_dim = h
        layers.append(nn.Linear(prev_dim, d_input))
        self.net = nn.Sequential(*layers)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.t_embed(t)                  # (batch, t_embed_dim)
        inp   = torch.cat([x_t, t_emb], dim=1)  # (batch, d_input + t_embed_dim)
        return self.net(inp)


class GaussianDiffusion:
    """
    Gaussian diffusion utilities (non-learned; pure schedule arithmetic).

    Linear beta schedule: beta_t = beta_start + (beta_end - beta_start) * t / (T-1)
    alpha_t      = 1 - beta_t
    alpha_bar_t  = prod_{s=1}^{t} alpha_s
    """

    def __init__(self, T: int, beta_start: float, beta_end: float,
                 device: torch.device):
        self.T      = T
        self.device = device

        betas      = torch.linspace(beta_start, beta_end, T,
                                    dtype=torch.float32, device=device)
        alphas     = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)

        # Register all tensors as attributes (no nn.Module needed)
        self.betas      = betas        # (T,)
        self.alphas     = alphas       # (T,)
        self.alpha_bars = alpha_bars   # (T,)

        # Precompute sqrt quantities for forward / reverse
        self.sqrt_alpha_bars          = alpha_bars.sqrt()
        self.sqrt_one_minus_alpha_bars = (1.0 - alpha_bars).sqrt()

        # For reverse step: posterior variance (simplified)
        # sigma_t^2 = beta_t  (matches Ho et al. 2020 choice 1)
        self.sqrt_betas = betas.sqrt()

        # 1 / sqrt(alpha_t)
        self.recip_sqrt_alphas = (1.0 / alphas.sqrt())

        # beta_t / sqrt(1 - alpha_bar_t)
        self.coef_eps = betas / (1.0 - alpha_bars).sqrt()

    # ------------------------------------------------------------------
    # Forward process
    # ------------------------------------------------------------------

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor,
                 noise: torch.Tensor = None):
        """
        Sample x_t ~ q(x_t | x_0) = N(sqrt(alpha_bar_t)*x0, (1-alpha_bar_t)*I).

        Parameters
        ----------
        x0    : (batch, d)
        t     : (batch,)  long, values in {0, ..., T-1}
        noise : (batch, d) optional pre-sampled noise

        Returns
        -------
        x_t   : (batch, d)
        noise : (batch, d)  the noise that was added
        """
        if noise is None:
            noise = torch.randn_like(x0)

        sqrt_ab    = self.sqrt_alpha_bars[t].view(-1, 1)
        sqrt_1mab  = self.sqrt_one_minus_alpha_bars[t].view(-1, 1)
        x_t        = sqrt_ab * x0 + sqrt_1mab * noise
        return x_t, noise

    # ------------------------------------------------------------------
    # Reverse step  (DDPM ancestral sampling)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def p_sample(self, model: DenoisingMLP,
                 x_t: torch.Tensor, t: int) -> torch.Tensor:
        """
        One reverse step: x_{t-1} ~ p_theta(x_{t-1} | x_t).

        x_{t-1} = (1/sqrt(alpha_t)) * (x_t - beta_t/sqrt(1-alpha_bar_t)*eps_theta)
                  + sigma_t * z,   z ~ N(0,I)  if t > 0 else z = 0
        """
        batch  = x_t.shape[0]
        t_vec  = torch.full((batch,), t, dtype=torch.long, device=self.device)

        eps_hat = model(x_t, t_vec)

        coef1   = self.recip_sqrt_alphas[t]
        coef2   = self.coef_eps[t]
        mean    = coef1 * (x_t - coef2 * eps_hat)

        if t > 0:
            noise = torch.randn_like(x_t)
            x_prev = mean + self.sqrt_betas[t] * noise
        else:
            x_prev = mean

        return x_prev

    @torch.no_grad()
    def p_sample_loop(self, model: DenoisingMLP,
                      n_samples: int, d_input: int) -> torch.Tensor:
        """
        Full reverse diffusion: x_T ~ N(0,I) -> x_0.

        Returns x_0 of shape (n_samples, d_input).
        """
        model.eval()
        x = torch.randn(n_samples, d_input, device=self.device)
        for t in reversed(range(self.T)):
            x = self.p_sample(model, x, t)
        return x


# ============================================================================
# Training
# ============================================================================

class DDPMTrainer:
    """
    Trains DenoisingMLP with the simple DDPM objective:
      L = E_{x0, t, eps} [ || eps - eps_theta(x_t, t) ||^2 ]
    """

    def __init__(
        self,
        model:          DenoisingMLP,
        diffusion:      GaussianDiffusion,
        device:         torch.device,
        learning_rate:  float = 1e-3,
        grad_clip:      float = 1.0,
        patience:       int   = 20,
        min_delta:      float = 1e-4,
    ):
        self.model     = model
        self.diffusion = diffusion
        self.device    = device
        self.grad_clip = grad_clip
        self.patience  = patience
        self.min_delta = min_delta

        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        self.history   = {'loss': []}

    def train_epoch(self, X: torch.Tensor, batch_size: int) -> float:
        self.model.train()
        n       = X.shape[0]
        perm    = torch.randperm(n, device=self.device)
        losses  = []

        for start in range(0, n, batch_size):
            idx    = perm[start: start + batch_size]
            x0     = X[idx]                                      # (b, d)
            b      = x0.shape[0]

            # Sample random timesteps
            t      = torch.randint(0, self.diffusion.T, (b,),
                                   device=self.device, dtype=torch.long)

            # Forward diffusion
            x_t, noise = self.diffusion.q_sample(x0, t)

            # Predict noise
            eps_hat = self.model(x_t, t)

            # Simple MSE loss
            loss = ((noise - eps_hat) ** 2).mean()

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.grad_clip
            )
            self.optimizer.step()
            losses.append(loss.item())

        return float(np.mean(losses))

    def fit(
        self,
        X:               torch.Tensor,
        n_epochs:        int,
        batch_size:      int,
        report_interval: int = 20,
    ) -> dict:
        best_loss       = float('inf')
        patience_count  = 0
        best_state      = None

        for epoch in range(n_epochs):
            loss = self.train_epoch(X, batch_size)
            self.history['loss'].append(loss)

            if (epoch + 1) % report_interval == 0 or epoch == 0:
                print(f'    Epoch {epoch+1}/{n_epochs}  loss={loss:.6f}')

            if loss < best_loss - self.min_delta:
                best_loss      = loss
                patience_count = 0
                best_state     = {k: v.cpu().clone()
                                  for k, v in self.model.state_dict().items()}
            else:
                patience_count += 1
                if patience_count >= self.patience:
                    print(f'    Early stopping at epoch {epoch+1}')
                    break

        if best_state is not None:
            self.model.load_state_dict(
                {k: v.to(self.device) for k, v in best_state.items()}
            )

        return self.history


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
        sparse_output=False,
        categories=[range(k) for k in K_list],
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


def _split_comb(X_comb: np.ndarray, d_cont: int,
                K_list: list, seed: int):
    """
    Split flat [X_cont_std || one_hot(X_cat)] back into arrays.
    Categorical columns are recovered by sampling from softmax probabilities.
    NOTE: the returned X_cont is still in standardized scale;
    caller is responsible for inverse-standardizing.
    """
    X_cont_std = X_comb[:, :d_cont]
    rng        = np.random.default_rng(seed)
    d_cat      = len(K_list)
    X_cat_syn  = np.zeros((len(X_comb), d_cat), dtype=np.int32)
    offset     = d_cont
    for j, k in enumerate(K_list):
        logits = X_comb[:, offset: offset + k].astype(np.float64)
        probs  = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        X_cat_syn[:, j] = np.array([rng.choice(k, p=p) for p in probs])
        offset += k
    return X_cont_std, X_cat_syn


def _fit_scaler(X_cont: np.ndarray):
    col_means = X_cont.mean(axis=0).astype(np.float32)
    col_stds  = np.maximum(X_cont.std(axis=0), 1e-8).astype(np.float32)
    return col_means, col_stds


def _standardize(X_cont: np.ndarray,
                 col_means: np.ndarray,
                 col_stds: np.ndarray) -> np.ndarray:
    return ((X_cont - col_means) / col_stds).astype(np.float32)


def _inverse_standardize(X_cont_std: np.ndarray,
                         col_means: np.ndarray,
                         col_stds: np.ndarray) -> np.ndarray:
    return (X_cont_std * col_stds + col_means).astype(np.float32)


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
        print(f'    [tsne failed: {e}]')


# ============================================================================
# Single rep
# ============================================================================

def run_rep(cfg: dict, rep_idx: int, output_base: Path,
            fixed_params: dict, device: torch.device):

    seed      = cfg['start_seed'] + rep_idx
    data_cfg  = cfg['data']
    diff_cfg  = cfg['diffusion']
    K_list    = data_cfg['K_list']
    d_cont    = data_cfg['d_cont']
    d_input   = d_cont + sum(K_list)              # 20 + 30 = 50

    set_seed(seed)

    rep_dir = output_base / f'rep_{rep_idx:03d}'
    rep_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Generate data
    # ------------------------------------------------------------------
    data_gen = StructuredGMMDataGenerator(
        n_samples          = data_cfg['n_samples'],
        d_z                = data_cfg['d_z'],
        d_cont             = d_cont,
        d_cat              = data_cfg['d_cat'],
        K_list             = K_list,
        n_num_only         = data_cfg['n_num_only'],
        n_cat_only         = data_cfg['n_cat_only'],
        n_both             = data_cfg['n_both'],
        sigma_noise        = data_cfg['sigma_noise'],
        K_z                = data_cfg['K_z'],
        cluster_separation = data_cfg['cluster_separation'],
        cluster_variance   = data_cfg['cluster_variance'],
        mixing_proportions = data_cfg['mixing_proportions'],
        seed               = seed,
        fixed_params       = fixed_params,
    )
    X_cont, X_cat, Z, cluster_labels = data_gen.generate()

    # Test: same Z, independent noise
    X_cont_test = data_gen.generate_continuous(Z)
    X_cat_test  = data_gen.generate_categorical(Z)
    n_test      = len(X_cont_test)

    # Save data artefacts
    if cfg.get('save_training_data', True):
        np.savez(rep_dir / 'training_data.npz',
                 X_cont=X_cont, X_cat=X_cat,
                 Z=Z, cluster_labels=cluster_labels)
    if cfg.get('save_test_data', True):
        np.savez(rep_dir / 'test_data.npz',
                 X_cont=X_cont_test, X_cat=X_cat_test, Z=Z)

    # ------------------------------------------------------------------
    # 2. Standardize X_cont and build flat training input
    #    [X_cont_std || one_hot(X_cat)], dim = d_cont + sum(K_list)
    # ------------------------------------------------------------------
    col_means, col_stds = _fit_scaler(X_cont)
    X_cont_std          = _standardize(X_cont, col_means, col_stds)

    # Save scaler for reproducibility
    np.savez(rep_dir / 'scaler.npz', col_means=col_means, col_stds=col_stds)

    enc      = OneHotEncoder(
        sparse_output=False,
        categories=[range(k) for k in K_list],
        handle_unknown='ignore',
    )
    X_cat_oh  = enc.fit_transform(X_cat)
    X_train   = np.hstack([X_cont_std, X_cat_oh]).astype(np.float32)
    X_train_t = torch.FloatTensor(X_train).to(device)

    # ------------------------------------------------------------------
    # 3. Build DDPM
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 4. Train
    # ------------------------------------------------------------------
    print(f'\n  [ddpm] rep={rep_idx}  d_input={d_input}  T={diff_cfg["T"]}')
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

    # ------------------------------------------------------------------
    # 5. Generate n_test samples via reverse diffusion
    # ------------------------------------------------------------------
    X_syn_comb = diffusion.p_sample_loop(
        model, n_samples=n_test, d_input=d_input
    ).cpu().numpy()

    # Split: X_cont_syn_std is still in standardized scale
    X_cont_syn_std, X_cat_syn = _split_comb(X_syn_comb, d_cont, K_list, seed)

    # Inverse-standardize so evaluation is on the original scale
    X_cont_syn = _inverse_standardize(X_cont_syn_std, col_means, col_stds)

    if cfg.get('save_synthetic_data', True):
        np.savez(rep_dir / 'synthetic_data.npz',
                 X_cont=X_cont_syn, X_cat=X_cat_syn)

    # ------------------------------------------------------------------
    # 6. Evaluate
    # ------------------------------------------------------------------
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

    elapsed = time.time() - t0
    metrics['training_time_s'] = elapsed
    with open(rep_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f'  ed={metrics["energy_distance"]:.4f}  '
          f'tv={metrics["categorical_tv_distance_mean"]:.4f}  '
          f'({elapsed:.0f}s)')

    # ------------------------------------------------------------------
    # 7. t-SNE: Test vs Reconstructed
    # ------------------------------------------------------------------
    _tsne_test_vs_reconstructed(
        X_cont_test, X_cat_test,
        X_cont_syn,  X_cat_syn,
        K_list,
        rep_dir / 'tsne_test_vs_reconstructed.png',
        seed,
    )

    return {
        'rep':        rep_idx,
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
        description='Vanilla DDPM baseline for structured latent simulation'
    )
    parser.add_argument('--config',  required=True)
    parser.add_argument('--rep',     type=int, required=True,
                        help='Rep index (SLURM_ARRAY_TASK_ID, 0-based)')
    parser.add_argument('--output-dir', default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    n_reps = cfg['n_reps']
    if args.rep < 0 or args.rep >= n_reps:
        raise ValueError(
            f'--rep {args.rep} out of range (0–{n_reps-1})'
        )

    # Output directory
    if args.output_dir:
        output_base = Path(args.output_dir)
    else:
        job_id      = os.environ.get('SLURM_JOB_ID', 'local')
        output_base = PROJECT_ROOT / cfg['results_dir'] / f'batch_{job_id}'
    output_base.mkdir(parents=True, exist_ok=True)

    # Fixed DGP params (seed=0, same convention as run_scenarios_structured.py)
    params_path = output_base / 'fixed_params.npz'
    if params_path.exists():
        fixed_params = StructuredGMMDataGenerator.load_fixed_params(
            str(params_path)
        )
        print(f'Loaded fixed params from {params_path}')
    else:
        data_cfg     = cfg['data']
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

    device_str = cfg.get('device', 'auto')
    device     = get_device(device_str)

    print('=' * 70)
    print('DDPM STRUCTURED SIMULATION')
    print(f'  config     : {args.config}')
    print(f'  rep        : {args.rep}')
    print(f'  device     : {device}')
    print(f'  output_base: {output_base}')
    print(f'  T          : {cfg["diffusion"]["T"]}')
    print(f'  d_input    : {cfg["data"]["d_cont"] + sum(cfg["data"]["K_list"])}')
    print('=' * 70)

    result = run_rep(cfg, args.rep, output_base, fixed_params, device)

    # Save rep summary
    with open(output_base / f'rep_{args.rep:03d}' / 'rep_summary.json', 'w') as f:
        json.dump(result, f, indent=2)

    print(f'\nRep {args.rep} done.')


if __name__ == '__main__':
    main()
