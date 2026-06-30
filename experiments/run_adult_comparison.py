"""
Run DPA (ci_regularized + split_no_ci), AE, VAE, Shen (SingleDecoder),
TabSyn, and GOGGLE comparison on UCI Adult / Credit datasets.

Per-rep flow
------------
1.  Fresh 80:20 train/test split
2.  Sub-split train -> 80:20 train_sub/val  (for lambda tuning, DPA only)
3.  Fit scaler on train_sub continuous features
4.  Lambda search (DPA only):
      a. Train dpa_no_ci on train_sub
      b. Grid search dpa_ci lambda_cind, warm-started from dpa_no_ci
      c. Pick best lambda_cind by val energy_distance (original scale)
5.  Fit scaler on full train
6.  Final training for all methods on full train
7.  Evaluate all methods on test set (original scale, full metrics)
8.  Save diagnostics plots per method

Usage:
    python experiments/run_adult_comparison.py
    python experiments/run_adult_comparison.py \\
        --config experiments/configs/adult_dpa.yaml \\
        --methods dpa_ci dpa_no_ci ae vae shen_single
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.tabular_embedder import TabularEmbedder
from src.models.split_decoder_dpa import SplitDecoderDPA
from src.models.single_decoder_dpa import SingleDecoderDPA
from src.models.autoencoder import VanillaAutoencoder
from src.models.vae import VanillaVAE
from src.training.trainer_split import SplitDecoderTrainer
from src.training.trainer_single import SingleDecoderTrainer
from src.training.trainer_ae import AETrainer
from src.training.trainer_vae import VAETrainer
from src.evaluation.metrics import (
    compute_all_metrics, energy_distance,
    create_tsne_plot, create_diagnostic_plots, create_embedding_tsne_plot,
    create_association_plots,
)
from src.utils.helpers import get_device, set_seed

ALL_METHODS = ['dpa_ci', 'dpa_no_ci', 'ae', 'vae', 'shen_single', 'tabsyn', 'goggle']


# ============================================================================
# Data helpers
# ============================================================================

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def split_data(X_cont, X_cat, frac, seed):
    n   = len(X_cont)
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    n_a = int(n * frac)
    a, b = idx[:n_a], idx[n_a:]
    return X_cont[a], X_cat[a], X_cont[b], X_cat[b]


def fit_scaler(X_cont):
    means = X_cont.mean(axis=0).astype(np.float32)
    stds  = np.maximum(X_cont.std(axis=0), 1e-8).astype(np.float32)
    return means, stds


def standardize(X_cont, means, stds):
    return ((X_cont - means) / stds).astype(np.float32)


def inverse_standardize(X_std, means, stds):
    return (X_std * stds + means).astype(np.float32)


def make_onehot_encoder(K_list):
    return OneHotEncoder(
        sparse_output=False,
        categories=[range(k) for k in K_list],
        handle_unknown='ignore',
    )


# ============================================================================
# Metric helpers
# ============================================================================

def fast_energy_distance(X_cont_raw, X_cat, X_cont_syn_raw, X_cat_syn, K_list):
    enc = make_onehot_encoder(K_list)
    enc.fit(X_cat)
    X_r = np.hstack([X_cont_raw,     enc.transform(X_cat)])
    X_s = np.hstack([X_cont_syn_raw, enc.transform(X_cat_syn)])
    return float(energy_distance(X_r, X_s))


def _energy_distance(X_real: np.ndarray, X_syn: np.ndarray) -> float:
    from scipy.spatial.distance import cdist
    cross = cdist(X_real, X_syn, metric='euclidean').mean()
    real  = cdist(X_real, X_real, metric='euclidean').mean()
    syn   = cdist(X_syn,  X_syn,  metric='euclidean').mean()
    return float(max(0.0, 2 * cross - real - syn))


def full_metrics(X_cont_test_raw, X_cat_test, X_cont_syn_raw, X_cat_syn, K_list, seed, col_means=None, col_stds=None):
    metrics = compute_all_metrics(
        X_real_cont    = X_cont_test_raw,
        X_real_cat     = X_cat_test,
        X_syn_cont     = X_cont_syn_raw,
        X_syn_cat      = X_cat_syn,
        K_list         = K_list,
        n_folds        = 10,
        random_state   = seed,
        n_permutations = 0,
    )
    # Split energy distances (use standardized continuous if scaler provided)
    try:
        enc = make_onehot_encoder(K_list)
        X_real_oh = enc.fit_transform(X_cat_test).astype(np.float32)
        X_syn_oh  = enc.transform(X_cat_syn).astype(np.float32)
        if col_means is not None and col_stds is not None:
            X_cont_test_std_ed = standardize(X_cont_test_raw, col_means, col_stds)
            X_cont_syn_std_ed  = standardize(X_cont_syn_raw,  col_means, col_stds)
        else:
            X_cont_test_std_ed = X_cont_test_raw.astype(np.float32)
            X_cont_syn_std_ed  = X_cont_syn_raw.astype(np.float32)
        metrics['energy_distance_cont'] = _energy_distance(
            X_cont_test_std_ed, X_cont_syn_std_ed)
        metrics['energy_distance_cat'] = _energy_distance(X_real_oh, X_syn_oh)
        # Update overall energy_distance using standardized continuous
        X_real_joint = np.hstack([X_cont_test_std_ed, X_real_oh])
        X_syn_joint  = np.hstack([X_cont_syn_std_ed,  X_syn_oh])
        metrics['energy_distance'] = _energy_distance(X_real_joint, X_syn_joint)
    except Exception as e:
        print(f'  [split energy distance failed: {e}]')
    return metrics


def renorm_lambdas(lc_raw, lk_raw, li_raw):
    total = lc_raw + lk_raw + li_raw
    return lc_raw / total, lk_raw / total, li_raw / total


# ============================================================================
# Visualization helpers
# ============================================================================

def run_viz(
    method_key,
    model,
    model_type,          # 'dpa', 'ae', 'vae', 'shen'
    X_cont_test_raw,
    X_cat_test,
    X_cont_syn_raw,
    X_cat_syn,
    X_cont_test_std,     # standardized test continuous features
    K_list,
    d_cont,
    tgt_idx,
    rep_dir,
    seed,
    device,
    label_name='target',
    skip_tsne=False,
):
    X_cont_test = X_cont_test_raw  # alias for clarity
    """Run all diagnostic visualisations for one method."""
    method_dir = rep_dir / method_key

    # t-SNE of real vs synthetic
    if not skip_tsne:
        try:
            create_tsne_plot(
                X_cont_test, X_cat_test,
                X_cont_syn_raw, X_cat_syn,
                K_list,
                str(method_dir / 'tsne_visualization.png'),
                random_state=seed,
            )
        except Exception as e:
            print(f'  tsne_visualization failed: {e}')

    # Diagnostic plots (QQ, histograms, contingency)
    try:
        create_diagnostic_plots(
            X_real_cont  = X_cont_test,
            X_real_cat   = X_cat_test,
            X_syn_cont   = X_cont_syn_raw,
            X_syn_cat    = X_cat_syn,
            K_list       = K_list,
            output_dir   = str(method_dir),
            random_state = seed,
        )
    except Exception as e:
        print(f'  diagnostic_plots failed: {e}')

    # Embedding t-SNE coloured by target categorical column (encode TEST data)
    if not skip_tsne:
        try:
            model.eval()
            with torch.no_grad():
                if model_type in ('dpa', 'shen'):
                    X_cont_test_t = torch.FloatTensor(X_cont_test_std).to(device)
                    X_cat_test_t  = torch.LongTensor(X_cat_test).to(device)
                    Z_emb = model.encode(X_cont_test_t, X_cat_test_t).cpu().numpy()
                elif model_type == 'ae':
                    enc      = make_onehot_encoder(K_list)
                    X_comb_t = torch.FloatTensor(
                        np.hstack([X_cont_test_std, enc.fit_transform(X_cat_test)])
                    ).to(device)
                    Z_emb = model.encode(X_comb_t).cpu().numpy()
                elif model_type == 'vae':
                    enc      = make_onehot_encoder(K_list)
                    X_comb_t = torch.FloatTensor(
                        np.hstack([X_cont_test_std, enc.fit_transform(X_cat_test)])
                    ).to(device)
                    mu, _ = model.encode(X_comb_t)
                    Z_emb  = mu.cpu().numpy()
            create_embedding_tsne_plot(
                Z_embedded     = Z_emb,
                cluster_labels = X_cat_test[:, tgt_idx],
                output_path    = str(method_dir / 'tsne_embeddings.png'),
                method         = method_key,
                random_state   = seed,
                label_name     = label_name,
            )
        except Exception as e:
            print(f'  tsne_embeddings failed: {e}')


# ============================================================================
# SplitDecoder DPA
# ============================================================================

def build_split_dpa(cfg, K_list, use_ci, device):
    m = cfg['model']
    return SplitDecoderDPA(
        d_cont                = cfg['dataset']['d_cont'],
        d_cat                 = cfg['dataset']['d_cat'],
        K_list                = K_list,
        d_latent              = m['d_latent'],
        d_epsilon             = m['d_epsilon'],
        embed_dim             = m.get('embed_dim', 4),
        encoder_hidden        = m['encoder_hidden'],
        decoder_cont_hidden   = m['decoder_cont_hidden'],
        decoder_cat_hidden    = m['decoder_cat_hidden'],
        q_theta_hidden        = m['q_theta_hidden'],
        q_psi_hidden          = m['q_psi_hidden'],
        use_ci_regularization = use_ci,
    ).to(device)


def make_split_trainer(model, cfg, use_ci, lambda_cind_raw, device):
    t      = cfg['training']
    lc_raw = cfg['lambda_cont_raw']
    lk_raw = cfg['lambda_cat_raw']
    # Use raw lambdas directly — no renormalization — for fair comparison
    # between dpa_ci and dpa_no_ci (identical reconstruction gradient scale)
    if not use_ci:
        li    = 0.0
        n_aud = 1
    else:
        li    = lambda_cind_raw
        n_aud = t['n_auditor_steps']
    return SplitDecoderTrainer(
        model           = model,
        device          = device,
        learning_rate   = t['learning_rate'],
        auditor_lr      = t['auditor_lr'],
        beta            = t['beta'],
        lambda_cont     = lc_raw,
        lambda_cat      = lk_raw,
        lambda_cind     = li,
        m_diversity     = t['m_samples'],
        n_auditor_steps = n_aud,
        grad_clip            = t['grad_clip'],
        separate_grad_clip   = t.get('separate_grad_clip', False),
        patience             = t['patience'],
        min_delta            = 0.0001,
    )


def train_split_dpa(model, trainer, X_cont_std_t, X_cat_t, cfg, report_interval=50):
    t = cfg['training']
    return trainer.fit(
        X_cont          = X_cont_std_t,
        X_cat           = X_cat_t,
        n_epochs        = t['n_epochs'],
        batch_size      = t['batch_size'],
        report_interval = report_interval,
    )


def generate_split_dpa(trainer, X_cont_std_t, X_cat_t):
    X_cont_syn, X_cat_syn = trainer.generate(
        X_cont_ref            = X_cont_std_t,
        X_cat_ref             = X_cat_t,
        n_generate_per_sample = 1,
    )
    return X_cont_syn.cpu().numpy(), X_cat_syn.cpu().numpy()


# ============================================================================
# AE / VAE
# ============================================================================

def _ae_vae_config(cfg):
    t = cfg['training']
    return SimpleNamespace(
        training=SimpleNamespace(
            n_epochs        = t['n_epochs'],
            batch_size      = t['batch_size'],
            learning_rate   = t['learning_rate'],
            patience        = t['patience'],
            min_delta       = 0.0001,
            beta            = t['beta'],
            report_interval = 50,
            m_diversity     = t.get('m_samples', 100),
            grad_clip       = t.get('grad_clip', 5.0),
        )
    )


def build_ae(cfg, K_list, device):
    m = cfg['model']
    return VanillaAutoencoder(
        d_cont         = cfg['dataset']['d_cont'],
        d_cat          = cfg['dataset']['d_cat'],
        K_list         = K_list,
        d_latent       = m['d_latent'],
        embed_dim      = m.get('embed_dim', 4),
        encoder_hidden = m['encoder_hidden'],
        decoder_hidden = m.get('decoder_hidden', m['decoder_cont_hidden']),
    ).to(device)


def build_vae(cfg, K_list, device):
    m = cfg['model']
    return VanillaVAE(
        d_cont         = cfg['dataset']['d_cont'],
        d_cat          = cfg['dataset']['d_cat'],
        K_list         = K_list,
        d_latent       = m['d_latent'],
        embed_dim      = m.get('embed_dim', 4),
        encoder_hidden = m['encoder_hidden'],
        decoder_hidden = m.get('decoder_hidden', m['decoder_cont_hidden']),
    ).to(device)


def train_and_generate_ae_vae(
    model_type, model, X_cont_std, X_cat, K_list, d_cont, cfg, device,
    output_dir=None, seed=42,
):
    """
    Train AE or VAE on standardized continuous + one-hot categorical.
    Encoder input: (d_cont + d_cat) * embed_dim  (via TabularEmbedder)
    Decoder output: d_cont + sum(K_list)  (flat, unchanged)
    Returns (X_cont_syn_std, X_cat_syn).
    """
    enc      = make_onehot_encoder(K_list)
    X_cat_oh = enc.fit_transform(X_cat)
    X_comb   = np.hstack([X_cont_std, X_cat_oh]).astype(np.float32)
    X_comb_t = torch.FloatTensor(X_comb).to(device)

    ae_cfg = _ae_vae_config(cfg)
    if model_type == 'ae':
        trainer = AETrainer(model, ae_cfg, device)
    else:
        trainer = VAETrainer(model, ae_cfg, device)

    trainer.fit(X_comb_t)
    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        trainer.save_history(Path(output_dir) / 'training_history.json')

    model.eval()
    with torch.no_grad():
        X_syn_comb = model.generate(X_comb_t).cpu().numpy()

    X_cont_syn_std = X_syn_comb[:, :d_cont]

    X_cat_syn = np.zeros((len(X_syn_comb), len(K_list)), dtype=np.int32)
    offset = d_cont
    rng = np.random.default_rng(seed)
    for j, k in enumerate(K_list):
        logits = X_syn_comb[:, offset:offset + k].astype(np.float64)
        probs  = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        X_cat_syn[:, j] = np.array([rng.choice(k, p=p) for p in probs])
        offset += k

    return X_cont_syn_std, X_cat_syn


# ============================================================================
# Shen (SingleDecoder DPA)
# ============================================================================

def build_shen(cfg, K_list, device):
    m = cfg['model']
    return SingleDecoderDPA(
        d_cont         = cfg['dataset']['d_cont'],
        d_cat          = cfg['dataset']['d_cat'],
        K_list         = K_list,
        d_latent       = m['d_latent'],
        d_epsilon      = m['d_epsilon'],
        embed_dim      = m.get('embed_dim', 4),
        encoder_hidden = m['encoder_hidden'],
        decoder_hidden = m.get('decoder_hidden', m['decoder_cont_hidden']),
    ).to(device)


def train_and_generate_shen(model, X_cont_std_t, X_cat_t, cfg, device):
    t = cfg['training']
    trainer = SingleDecoderTrainer(
        model         = model,
        device        = device,
        learning_rate = t['learning_rate'],
        beta          = t['beta'],
        m_diversity   = t.get('m_samples', 100),
        grad_clip     = t['grad_clip'],
        patience      = t['patience'],
        min_delta     = 0.0001,
    )
    history = trainer.fit(
        X_cont          = X_cont_std_t,
        X_cat           = X_cat_t,
        n_epochs        = t['n_epochs'],
        batch_size      = t['batch_size'],
        report_interval = 50,
    )
    X_cont_syn, X_cat_syn = trainer.generate(
        X_cont_ref            = X_cont_std_t,
        X_cat_ref             = X_cat_t,
        n_generate_per_sample = 1,
    )
    return X_cont_syn.cpu().numpy(), X_cat_syn.cpu().numpy(), history


# ============================================================================
# Lambda search
# ============================================================================

def run_lambda_search(
    X_cont_sub_raw, X_cat_sub,
    X_cont_val_raw, X_cat_val,
    col_means_sub, col_stds_sub,
    K_list, cfg, device, seed,
):
    """
    Single 80:20 holdout lambda search for dpa_ci.

    1. Train dpa_no_ci on train_sub → warm-start state
    2. For each lambda_cind: warm-start dpa_ci, train on train_sub,
       evaluate combined_assoc_relative_frobenius on val
    Select lambda_cind with lowest val score.

    Returns
    -------
    no_ci_sub_state : dict  (state_dict of dpa_no_ci trained on train_sub)
    best_lambda_cind : float
    """
    from src.evaluation.metrics import compute_association_metrics

    lc_raw      = cfg['lambda_cont_raw']
    lk_raw      = cfg['lambda_cat_raw']
    lambda_grid = cfg.get('lambda_cind_grid', [0.8, 0.85, 0.9, 0.95])

    X_cont_sub_std = standardize(X_cont_sub_raw, col_means_sub, col_stds_sub)
    X_cont_sub_t   = torch.FloatTensor(X_cont_sub_std).to(device)
    X_cat_sub_t    = torch.LongTensor(X_cat_sub).to(device)

    print('  [lambda search] dpa_no_ci on train_sub ...')
    set_seed(seed)
    no_ci_model   = build_split_dpa(cfg, K_list, use_ci=False, device=device)
    no_ci_trainer = make_split_trainer(no_ci_model, cfg, use_ci=False,
                                       lambda_cind_raw=0.0, device=device)
    train_split_dpa(no_ci_model, no_ci_trainer, X_cont_sub_t, X_cat_sub_t,
                    cfg, report_interval=999)
    no_ci_sub_state = no_ci_model.state_dict()

    best_lambda_cind = lambda_grid[0]
    best_score       = float('inf')

    # Pre-compute val score for lambda_cind=0 using no_ci_sub directly
    # (avoids redundant retraining from an already-converged model)
    no_ci_val_score = None
    if 0 in lambda_grid or 0.0 in lambda_grid:
        X_cont_syn_std_noci, X_cat_syn_noci = generate_split_dpa(
            no_ci_trainer, X_cont_sub_t, X_cat_sub_t
        )
        X_cont_syn_raw_noci = inverse_standardize(
            X_cont_syn_std_noci, col_means_sub, col_stds_sub)
        assoc_noci = compute_association_metrics(
            X_cont_val_raw, X_cat_val, X_cont_syn_raw_noci, X_cat_syn_noci, K_list,
        )
        no_ci_val_score = assoc_noci['combined_assoc_relative_frobenius']
        lc, lk, li = renorm_lambdas(lc_raw, lk_raw, 0.0)
        print(f'    lambda_cind_raw=0.00 (reuse no_ci_sub, no retraining)  ')
        print(f'    (renorm: cont={lc:.4f}, cat={lk:.4f}, cind={li:.4f})  ')
        print(f'    val combined_assoc_rel_frob={no_ci_val_score:.6f}')
        if no_ci_val_score < best_score:
            best_score       = no_ci_val_score
            best_lambda_cind = 0

    print(f'  [lambda search] dpa_ci grid: lambda_cind in {lambda_grid}')
    for lci in lambda_grid:
        # Skip lambda=0 — already handled above
        if lci == 0 or lci == 0.0:
            continue
        set_seed(seed)
        ci_model = build_split_dpa(cfg, K_list, use_ci=True, device=device)
        ci_model.load_state_dict(no_ci_sub_state, strict=False)
        ci_trainer = make_split_trainer(ci_model, cfg, use_ci=True,
                                        lambda_cind_raw=lci, device=device)
        train_split_dpa(ci_model, ci_trainer, X_cont_sub_t, X_cat_sub_t,
                        cfg, report_interval=999)

        X_cont_syn_std, X_cat_syn_np = generate_split_dpa(
            ci_trainer, X_cont_sub_t, X_cat_sub_t
        )
        X_cont_syn_raw = inverse_standardize(X_cont_syn_std, col_means_sub, col_stds_sub)
        assoc = compute_association_metrics(
            X_cont_val_raw, X_cat_val, X_cont_syn_raw, X_cat_syn_np, K_list,
        )
        val_score = assoc['combined_assoc_relative_frobenius']
        lc, lk, li = renorm_lambdas(lc_raw, lk_raw, lci)
        print(f'    lambda_cind_raw={lci:.2f}  ')
        print(f'    (renorm: cont={lc:.4f}, cat={lk:.4f}, cind={li:.4f})  ')
        print(f'    val combined_assoc_rel_frob={val_score:.6f}')

        if val_score < best_score:
            best_score       = val_score
            best_lambda_cind = lci

    print(f'  [lambda search] best lambda_cind={best_lambda_cind}  ')
    print(f'  (val combined_assoc_rel_frob={best_score:.6f})')
    return no_ci_sub_state, best_lambda_cind


# ============================================================================
# External baselines (TabSyn, GOGGLE)
# ============================================================================

def run_external_baseline(
    method, rep, train_npz, test_npz, rep_dir,
    meta_path, tabsyn_py, tabsyn_dir, project_root,
    X_cont_test_raw, X_cat_test, K_list, seed,
    dataset_name='adult',
):
    run_script = project_root / 'experiments' / 'run_tabsyn_rep.py'
    out_dir    = rep_dir / method
    out_dir.mkdir(exist_ok=True)

    t0 = time.time()
    print(f'\n--- {method} ---')
    try:
        result = subprocess.run(
            [
                sys.executable, str(run_script),
                '--rep',           str(rep),
                '--method',        method,
                '--dataset-name',  dataset_name,
                '--train-npz',     str(train_npz),
                '--test-npz',      str(test_npz),
                '--output-dir',    str(out_dir),
                '--metadata-path', str(meta_path),
                '--tabsyn-python', str(tabsyn_py),
                '--tabsyn-dir',    str(tabsyn_dir),
                '--project-root',  str(project_root),
            ],
            capture_output=False, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f'{method} subprocess exited with code {result.returncode}')

        syn_npz = out_dir / 'synthetic_data.npz'
        if not syn_npz.exists():
            raise FileNotFoundError(f'{method} synthetic npz not found: {syn_npz}')

        syn_data       = np.load(syn_npz)
        X_cont_syn_raw = syn_data['X_cont_raw']
        X_cat_syn      = syn_data['X_cat']

        metrics = full_metrics(X_cont_test_raw, X_cat_test,
                               X_cont_syn_raw, X_cat_syn, K_list, seed,
                               col_means=col_means, col_stds=col_stds)
        with open(out_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)

        elapsed = time.time() - t0
        print(f'  ed={metrics["energy_distance"]:.4f}  ')
        print(f'  rf={metrics["relative_frobenius"]:.4f}  ({elapsed:.0f}s)')
        return {'status': 'ok', 'metrics': metrics, 'time_s': elapsed}

    except Exception as e:
        elapsed = time.time() - t0
        print(f'  FAILED ({elapsed:.0f}s): {e}')
        return {'status': 'error', 'error': str(e)}


# ============================================================================
# Per-rep
# ============================================================================

def run_rep(
    rep, X_cont_raw, X_cat, K_list, cfg,
    device, results_dir,
    tabsyn_py, tabsyn_dir, meta_path, project_root,
    methods_to_run=None,
    dataset_name='adult',
    target_cat_col_idx=-1,
):
    seed       = cfg['start_seed'] + rep
    train_frac = cfg['train_frac']
    val_frac   = cfg.get('val_frac', 0.2)
    d_cont     = cfg['dataset']['d_cont']

    run_all = methods_to_run is None
    def should_run(m): return run_all or m in methods_to_run

    # Target column index for embedding t-SNE colouring
    tgt_idx = target_cat_col_idx if target_cat_col_idx >= 0 \
              else len(K_list) + target_cat_col_idx
    skip_tsne = cfg.get('skip_tsne', False)
    # Human-readable label for embedding t-SNE colouring
    _label_map = {'adult': 'income', 'credit': 'default payment'}
    label_name = _label_map.get(dataset_name, 'target')

    set_seed(seed)

    rep_dir = results_dir / f'rep_{rep:03d}'
    rep_dir.mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Train / test split
    # ------------------------------------------------------------------
    (X_cont_train_raw, X_cat_train,
     X_cont_test_raw,  X_cat_test) = split_data(
        X_cont_raw, X_cat, train_frac, seed
    )
    print(f'  Split: {len(X_cont_train_raw)} train / {len(X_cont_test_raw)} test')

    # ------------------------------------------------------------------
    # 2. Train_sub / val split (for lambda search)
    # ------------------------------------------------------------------
    need_lambda_search = should_run('dpa_ci') or should_run('dpa_no_ci')
    if need_lambda_search:
        (X_cont_sub_raw, X_cat_sub,
         X_cont_val_raw, X_cat_val) = split_data(
            X_cont_train_raw, X_cat_train, 1.0 - val_frac, seed + 10000
        )
        print(f'  Sub-split: {len(X_cont_sub_raw)} train_sub / {len(X_cont_val_raw)} val')
        col_means_sub, col_stds_sub = fit_scaler(X_cont_sub_raw)
    else:
        X_cont_sub_raw = X_cat_sub = X_cont_val_raw = X_cat_val = None
        col_means_sub  = col_stds_sub = None

    # ------------------------------------------------------------------
    # 3. Lambda search
    # ------------------------------------------------------------------
    no_ci_sub_state  = None
    best_lambda_cind = cfg.get('lambda_cind_grid', [0.8, 0.85, 0.9, 0.95])[0]
    if need_lambda_search:
        print('\n  === Lambda search ===')
        no_ci_sub_state, best_lambda_cind = run_lambda_search(
            X_cont_sub_raw, X_cat_sub,
            X_cont_val_raw, X_cat_val,
            col_means_sub,  col_stds_sub,
            K_list, cfg, device, seed,
        )

    # ------------------------------------------------------------------
    # 4. Scaler on full train
    # ------------------------------------------------------------------
    col_means, col_stds = fit_scaler(X_cont_train_raw)
    X_cont_train_std    = standardize(X_cont_train_raw, col_means, col_stds)
    X_cont_test_std     = standardize(X_cont_test_raw,  col_means, col_stds)

    X_cont_train_t = torch.FloatTensor(X_cont_train_std).to(device)
    X_cat_train_t  = torch.LongTensor(X_cat_train).to(device)

    np.savez(rep_dir / 'scaler.npz', col_means=col_means, col_stds=col_stds)
    train_npz = rep_dir / 'train.npz'
    test_npz  = rep_dir / 'test.npz'
    np.savez(train_npz,
             X_cont_raw=X_cont_train_raw, X_cont_std=X_cont_train_std,
             X_cat=X_cat_train, col_means=col_means, col_stds=col_stds)
    np.savez(test_npz,
             X_cont_raw=X_cont_test_raw, X_cont_std=X_cont_test_std,
             X_cat=X_cat_test)

    rep_result = {'rep': rep, 'seed': seed,
                  'n_train': len(X_cont_train_raw),
                  'n_test':  len(X_cont_test_raw),
                  'best_lambda_cind': best_lambda_cind}

    # ===================================================================
    # 5a. dpa_no_ci
    # ===================================================================
    no_ci_full_state = None
    if should_run('dpa_no_ci'):
        print('\n--- dpa_no_ci ---')
        t0 = time.time()
        try:
            set_seed(seed)
            no_ci_model   = build_split_dpa(cfg, K_list, use_ci=False, device=device)
            no_ci_trainer = make_split_trainer(no_ci_model, cfg, use_ci=False,
                                               lambda_cind_raw=0.0, device=device)
            history = train_split_dpa(no_ci_model, no_ci_trainer,
                                      X_cont_train_t, X_cat_train_t, cfg)
            no_ci_full_state = no_ci_model.state_dict()

            X_cont_syn_std, X_cat_syn = generate_split_dpa(
                no_ci_trainer, X_cont_train_t, X_cat_train_t
            )
            X_cont_syn_raw = inverse_standardize(X_cont_syn_std, col_means, col_stds)

            (rep_dir / 'dpa_no_ci').mkdir(exist_ok=True)
            np.savez(rep_dir / 'dpa_no_ci' / 'synthetic_data.npz',
                     X_cont_raw=X_cont_syn_raw, X_cat=X_cat_syn)
            with open(rep_dir / 'dpa_no_ci' / 'training_history.json', 'w') as f:
                json.dump(history, f, indent=2)
            metrics = full_metrics(X_cont_test_raw, X_cat_test,
                                   X_cont_syn_raw, X_cat_syn, K_list, seed,
                                   col_means=col_means, col_stds=col_stds)
            with open(rep_dir / 'dpa_no_ci' / 'metrics.json', 'w') as f:
                json.dump(metrics, f, indent=2)

            elapsed = time.time() - t0
            print(f'  ed={metrics["energy_distance"]:.4f}  ')
            print(f'  rf={metrics["relative_frobenius"]:.4f}  ({elapsed:.0f}s)')
            rep_result['dpa_no_ci'] = {
                'status': 'ok', 'metrics': metrics, 'time_s': elapsed
            }
            torch.save(
                {'model_state_dict': no_ci_model.state_dict(),
                 'metrics': metrics},
                rep_dir / 'dpa_no_ci' / 'model_checkpoint.pt'
            )
            run_viz('dpa_no_ci', no_ci_model, 'dpa',
                    X_cont_test_raw, X_cat_test, X_cont_syn_raw, X_cat_syn,
                    X_cont_test_std,
                    K_list, d_cont, tgt_idx, rep_dir, seed, device,
                    label_name=label_name,
                    skip_tsne=skip_tsne)
        except Exception as e:
            elapsed = time.time() - t0
            print(f'  FAILED ({elapsed:.0f}s): {e}')
            no_ci_full_state = None
            rep_result['dpa_no_ci'] = {'status': 'error', 'error': str(e)}

    # ===================================================================
    # 5b. dpa_ci
    # ===================================================================
    if should_run('dpa_ci'):
        print('\n--- dpa_ci ---')
        t0 = time.time()

        # If best_lambda_cind == 0, dpa_ci is identical to dpa_no_ci.
        # Skip retraining and copy dpa_no_ci results directly.
        if best_lambda_cind == 0 and (rep_dir / 'dpa_no_ci' / 'metrics.json').exists():
            print('  best_lambda_cind=0: copying dpa_no_ci results to dpa_ci')
            import shutil
            src_dir = rep_dir / 'dpa_no_ci'
            dst_dir = rep_dir / 'dpa_ci'
            dst_dir.mkdir(exist_ok=True)
            for fname in ['synthetic_data.npz', 'training_history.json',
                          'model_checkpoint.pt']:
                src = src_dir / fname
                if src.exists():
                    shutil.copy2(src, dst_dir / fname)
            # Copy diagnostic plots (PNG files)
            for png in src_dir.glob('*.png'):
                shutil.copy2(png, dst_dir / png.name)
            with open(src_dir / 'metrics.json') as f:
                metrics = json.load(f)
            metrics['best_lambda_cind'] = 0
            with open(dst_dir / 'metrics.json', 'w') as f:
                json.dump(metrics, f, indent=2)
            elapsed = time.time() - t0
            lc, lk, li = renorm_lambdas(
                cfg['lambda_cont_raw'], cfg['lambda_cat_raw'], 0.0
            )
            rep_result['best_lambda_cind'] = 0
            rep_result['dpa_ci'] = {
                'status': 'ok', 'metrics': metrics, 'time_s': elapsed,
                'best_lambda_cind': 0,
                'renorm_lambda_cont': lc, 'renorm_lambda_cat': lk,
                'renorm_lambda_cind': li,
                'copied_from_dpa_no_ci': True,
            }
            print(f'  copied in {elapsed:.1f}s (lambda_cind=0)')
        else:
            try:
                set_seed(seed)
                ci_model = build_split_dpa(cfg, K_list, use_ci=True, device=device)
                if no_ci_full_state is not None:
                    ci_model.load_state_dict(no_ci_full_state, strict=False)
                    print(f'  warm-start from dpa_no_ci (lambda_cind={best_lambda_cind})')
                ci_trainer = make_split_trainer(ci_model, cfg, use_ci=True,
                                                lambda_cind_raw=best_lambda_cind,
                                                device=device)
                history = train_split_dpa(ci_model, ci_trainer,
                                          X_cont_train_t, X_cat_train_t, cfg)

                X_cont_syn_std, X_cat_syn = generate_split_dpa(
                    ci_trainer, X_cont_train_t, X_cat_train_t
                )
                X_cont_syn_raw = inverse_standardize(X_cont_syn_std, col_means, col_stds)

                (rep_dir / 'dpa_ci').mkdir(exist_ok=True)
                np.savez(rep_dir / 'dpa_ci' / 'synthetic_data.npz',
                         X_cont_raw=X_cont_syn_raw, X_cat=X_cat_syn)
                with open(rep_dir / 'dpa_ci' / 'training_history.json', 'w') as f:
                    json.dump(history, f, indent=2)
                metrics = full_metrics(X_cont_test_raw, X_cat_test,
                                       X_cont_syn_raw, X_cat_syn, K_list, seed,
                                       col_means=col_means, col_stds=col_stds)
                dpa_ci_metrics = dict(metrics)
                dpa_ci_metrics['best_lambda_cind'] = best_lambda_cind
                with open(rep_dir / 'dpa_ci' / 'metrics.json', 'w') as f:
                    json.dump(dpa_ci_metrics, f, indent=2)

                elapsed = time.time() - t0
                print(f'  ed={metrics["energy_distance"]:.4f}  ')
                print(f'  rf={metrics["relative_frobenius"]:.4f}  ({elapsed:.0f}s)')
                lc, lk, li = renorm_lambdas(
                    cfg['lambda_cont_raw'], cfg['lambda_cat_raw'], best_lambda_cind
                )
                rep_result['dpa_ci'] = {
                    'status': 'ok', 'metrics': metrics, 'time_s': elapsed,
                    'best_lambda_cind': best_lambda_cind,
                    'renorm_lambda_cont': lc, 'renorm_lambda_cat': lk,
                    'renorm_lambda_cind': li,
                }
                torch.save(
                    {'model_state_dict': ci_model.state_dict(),
                     'metrics': metrics},
                    rep_dir / 'dpa_ci' / 'model_checkpoint.pt'
                )
                run_viz('dpa_ci', ci_model, 'dpa',
                        X_cont_test_raw, X_cat_test, X_cont_syn_raw, X_cat_syn,
                        X_cont_test_std,
                        K_list, d_cont, tgt_idx, rep_dir, seed, device,
                        label_name=label_name,
                    skip_tsne=skip_tsne)
            except Exception as e:
                elapsed = time.time() - t0
                print(f'  FAILED ({elapsed:.0f}s): {e}')
                rep_result['dpa_ci'] = {'status': 'error', 'error': str(e)}

    # ===================================================================
    # 5c. AE
    # ===================================================================
    if should_run('ae'):
        print('\n--- ae ---')
        t0 = time.time()
        try:
            set_seed(seed)
            ae_model = build_ae(cfg, K_list, device)
            X_cont_syn_std, X_cat_syn = train_and_generate_ae_vae(
                'ae', ae_model, X_cont_train_std, X_cat_train,
                K_list, d_cont, cfg, device,
                output_dir=rep_dir / 'ae', seed=seed,
            )
            X_cont_syn_raw = inverse_standardize(X_cont_syn_std, col_means, col_stds)
            (rep_dir / 'ae').mkdir(exist_ok=True)
            np.savez(rep_dir / 'ae' / 'synthetic_data.npz',
                     X_cont_raw=X_cont_syn_raw, X_cat=X_cat_syn)
            metrics = full_metrics(X_cont_test_raw, X_cat_test,
                                   X_cont_syn_raw, X_cat_syn, K_list, seed,
                                   col_means=col_means, col_stds=col_stds)
            with open(rep_dir / 'ae' / 'metrics.json', 'w') as f:
                json.dump(metrics, f, indent=2)
            elapsed = time.time() - t0
            print(f'  ed={metrics["energy_distance"]:.4f}  ')
            print(f'  rf={metrics["relative_frobenius"]:.4f}  ({elapsed:.0f}s)')
            rep_result['ae'] = {'status': 'ok', 'metrics': metrics, 'time_s': elapsed}
            torch.save(
                {'model_state_dict': ae_model.state_dict(),
                 'metrics': metrics},
                rep_dir / 'ae' / 'model_checkpoint.pt'
            )
            run_viz('ae', ae_model, 'ae',
                    X_cont_test_raw, X_cat_test, X_cont_syn_raw, X_cat_syn,
                    X_cont_test_std,
                    K_list, d_cont, tgt_idx, rep_dir, seed, device,
                    label_name=label_name,
                    skip_tsne=skip_tsne)
        except Exception as e:
            elapsed = time.time() - t0
            print(f'  FAILED ({elapsed:.0f}s): {e}')
            rep_result['ae'] = {'status': 'error', 'error': str(e)}

    # ===================================================================
    # 5d. VAE
    # ===================================================================
    if should_run('vae'):
        print('\n--- vae ---')
        t0 = time.time()
        try:
            set_seed(seed)
            vae_model = build_vae(cfg, K_list, device)
            X_cont_syn_std, X_cat_syn = train_and_generate_ae_vae(
                'vae', vae_model, X_cont_train_std, X_cat_train,
                K_list, d_cont, cfg, device,
                output_dir=rep_dir / 'vae', seed=seed,
            )
            X_cont_syn_raw = inverse_standardize(X_cont_syn_std, col_means, col_stds)
            (rep_dir / 'vae').mkdir(exist_ok=True)
            np.savez(rep_dir / 'vae' / 'synthetic_data.npz',
                     X_cont_raw=X_cont_syn_raw, X_cat=X_cat_syn)
            metrics = full_metrics(X_cont_test_raw, X_cat_test,
                                   X_cont_syn_raw, X_cat_syn, K_list, seed,
                                   col_means=col_means, col_stds=col_stds)
            with open(rep_dir / 'vae' / 'metrics.json', 'w') as f:
                json.dump(metrics, f, indent=2)
            elapsed = time.time() - t0
            print(f'  ed={metrics["energy_distance"]:.4f}  ')
            print(f'  rf={metrics["relative_frobenius"]:.4f}  ({elapsed:.0f}s)')
            rep_result['vae'] = {'status': 'ok', 'metrics': metrics, 'time_s': elapsed}
            torch.save(
                {'model_state_dict': vae_model.state_dict(),
                 'metrics': metrics},
                rep_dir / 'vae' / 'model_checkpoint.pt'
            )
            run_viz('vae', vae_model, 'vae',
                    X_cont_test_raw, X_cat_test, X_cont_syn_raw, X_cat_syn,
                    X_cont_test_std,
                    K_list, d_cont, tgt_idx, rep_dir, seed, device,
                    label_name=label_name,
                    skip_tsne=skip_tsne)
        except Exception as e:
            elapsed = time.time() - t0
            print(f'  FAILED ({elapsed:.0f}s): {e}')
            rep_result['vae'] = {'status': 'error', 'error': str(e)}

    # ===================================================================
    # 5e. Shen (SingleDecoder DPA)
    # ===================================================================
    if should_run('shen_single'):
        print('\n--- shen_single ---')
        t0 = time.time()
        try:
            set_seed(seed)
            shen_model = build_shen(cfg, K_list, device)
            X_cont_syn_std, X_cat_syn, history = train_and_generate_shen(
                shen_model, X_cont_train_t, X_cat_train_t, cfg, device,
            )
            X_cont_syn_raw = inverse_standardize(X_cont_syn_std, col_means, col_stds)
            (rep_dir / 'shen_single').mkdir(exist_ok=True)
            np.savez(rep_dir / 'shen_single' / 'synthetic_data.npz',
                     X_cont_raw=X_cont_syn_raw, X_cat=X_cat_syn)
            with open(rep_dir / 'shen_single' / 'training_history.json', 'w') as f:
                json.dump(history, f, indent=2)
            metrics = full_metrics(X_cont_test_raw, X_cat_test,
                                   X_cont_syn_raw, X_cat_syn, K_list, seed,
                                   col_means=col_means, col_stds=col_stds)
            with open(rep_dir / 'shen_single' / 'metrics.json', 'w') as f:
                json.dump(metrics, f, indent=2)
            elapsed = time.time() - t0
            print(f'  ed={metrics["energy_distance"]:.4f}  ')
            print(f'  rf={metrics["relative_frobenius"]:.4f}  ({elapsed:.0f}s)')
            rep_result['shen_single'] = {
                'status': 'ok', 'metrics': metrics, 'time_s': elapsed
            }
            torch.save(
                {'model_state_dict': shen_model.state_dict(),
                 'metrics': metrics},
                rep_dir / 'shen_single' / 'model_checkpoint.pt'
            )
            run_viz('shen_single', shen_model, 'shen',
                    X_cont_test_raw, X_cat_test, X_cont_syn_raw, X_cat_syn,
                    X_cont_test_std,
                    K_list, d_cont, tgt_idx, rep_dir, seed, device,
                    label_name=label_name,
                    skip_tsne=skip_tsne)
        except Exception as e:
            elapsed = time.time() - t0
            print(f'  FAILED ({elapsed:.0f}s): {e}')
            rep_result['shen_single'] = {'status': 'error', 'error': str(e)}

    # ===================================================================
    # 5f-g. TabSyn and GOGGLE
    # ===================================================================
    for ext_method in ['tabsyn', 'goggle']:
        if not should_run(ext_method):
            continue
        rep_result[ext_method] = run_external_baseline(
            method          = ext_method,
            rep             = rep,
            train_npz       = train_npz,
            test_npz        = test_npz,
            rep_dir         = rep_dir,
            meta_path       = meta_path,
            tabsyn_py       = tabsyn_py,
            tabsyn_dir      = tabsyn_dir,
            project_root    = project_root,
            X_cont_test_raw = X_cont_test_raw,
            X_cat_test      = X_cat_test,
            K_list          = K_list,
            seed            = seed,
            dataset_name    = dataset_name,
        )

    # Merge into existing metrics.json rather than overwriting,
    # so results from separate jobs (different --methods) are preserved.
    metrics_path = rep_dir / 'metrics.json'
    if metrics_path.exists():
        with open(metrics_path) as f:
            existing = json.load(f)
        # Update non-method fields
        for key in ['rep', 'seed', 'n_train', 'n_test']:
            if key in rep_result:
                existing[key] = rep_result[key]
        # Overwrite best_lambda_cind if dpa_ci ran in this job
        if 'dpa_ci' in rep_result and rep_result.get('best_lambda_cind') is not None:
            existing['best_lambda_cind'] = rep_result['best_lambda_cind']
        # Merge method results: only overwrite if new result is ok,
        # or existing entry is missing/errored
        for method in ['dpa_ci', 'dpa_no_ci', 'ae', 'vae',
                       'shen_single', 'tabsyn', 'goggle']:
            if method not in rep_result:
                continue
            new_entry      = rep_result[method]
            existing_entry = existing.get(method, {})
            if (isinstance(new_entry, dict) and new_entry.get('status') == 'ok') or                not isinstance(existing_entry, dict) or                existing_entry.get('status') != 'ok':
                existing[method] = new_entry
        rep_result = existing

    with open(metrics_path, 'w') as f:
        json.dump(rep_result, f, indent=2)

    return rep_result


# ============================================================================
# Main comparison loop
# ============================================================================

def run_comparison(config_path, methods_to_run=None, single_rep=None):
    cfg          = load_config(config_path)
    project_root = Path(__file__).resolve().parent.parent
    results_dir  = project_root / cfg['results_dir']
    results_dir.mkdir(parents=True, exist_ok=True)
    import shutil as _shutil
    _shutil.copy2(config_path, results_dir / 'config.yaml')

    data       = np.load(project_root / cfg['dataset']['path'], allow_pickle=True)
    X_cont_raw = data['X_cont'].astype(np.float32)
    X_cat      = data['X_cat'].astype(np.int32)
    K_list     = list(data['K_list'].astype(int))

    n_reps     = cfg['n_reps']
    start_seed = cfg['start_seed']

    tabsyn_py  = project_root / cfg['tabsyn']['python']
    tabsyn_dir = project_root / cfg['tabsyn']['repo_dir']

    # Derive metadata path and dataset name from dataset path
    dataset_stem = Path(cfg['dataset']['path']).stem
    meta_path    = project_root / 'data' / 'real' / f'{dataset_stem}_metadata.json'
    dataset_name = dataset_stem

    device = get_device('auto')
    print(f'Device  : {device}')
    print(f'Dataset : {X_cont_raw.shape[0]} samples  ')
    print(f'          d_cont={cfg["dataset"]["d_cont"]}  d_cat={cfg["dataset"]["d_cat"]}')
    print(f'K_list  : {K_list}')
    print(f'Reps    : {n_reps}')
    print(f'Lambda grid : {cfg.get("lambda_cind_grid", [0.8, 0.85, 0.9, 0.95])}')

    all_methods = ['dpa_ci', 'dpa_no_ci', 'ae', 'vae', 'shen_single', 'tabsyn', 'goggle']
    if methods_to_run is not None:
        invalid = set(methods_to_run) - set(all_methods)
        if invalid:
            raise ValueError(f'Unknown methods: {invalid}')
        print(f'Running methods: {methods_to_run}')
    else:
        methods_to_run = all_methods
        print(f'Running methods: all')
    print()

    all_results = []
    t_start     = time.time()

    # Determine which reps to run
    reps_to_run = [single_rep] if single_rep is not None else list(range(n_reps))

    for rep in reps_to_run:
        seed = start_seed + rep
        print('=' * 70)
        print(f'REP {rep:03d} / {n_reps}   (seed={seed})')
        print('=' * 70)

        result = run_rep(
            rep                = rep,
            X_cont_raw         = X_cont_raw,
            X_cat              = X_cat,
            K_list             = K_list,
            cfg                = cfg,
            device             = device,
            results_dir        = results_dir,
            tabsyn_py          = tabsyn_py,
            tabsyn_dir         = tabsyn_dir,
            meta_path          = meta_path,
            project_root       = project_root,
            methods_to_run     = methods_to_run,
            dataset_name       = dataset_name,
            target_cat_col_idx = cfg.get('target_cat_col_idx', -1),
        )
        all_results.append(result)

        elapsed = time.time() - t_start
        print(f'\n  Rep {rep:03d} done.  Elapsed: {elapsed / 60:.1f} min')

    # If running a single rep, skip summary aggregation —
    # run experiments/aggregate_results.py after all array jobs complete
    if single_rep is not None:
        print(f'\nSingle rep {single_rep:03d} complete.')
        return

    # ------------------------------------------------------------------
    # Overall summary
    # ------------------------------------------------------------------
    methods  = all_methods
    summary  = {
        'n_reps':           n_reps,
        'train_frac':       cfg['train_frac'],
        'val_frac':         cfg.get('val_frac', 0.2),
        'start_seed':       start_seed,
        'd_latent':         cfg['model']['d_latent'],
        'lambda_cind_grid': cfg.get('lambda_cind_grid', [0.8, 0.85, 0.9, 0.95]),
        'total_time_hours': (time.time() - t_start) / 3600,
        'results':          all_results,
    }

    key_metrics = ['energy_distance', 'relative_frobenius',
                   'ks_ks_statistics_mean', 'categorical_tv_distance_mean']
    for method in methods:
        ok_reps = [r for r in all_results
                   if isinstance(r.get(method), dict)
                   and r[method].get('status') == 'ok']
        for metric in key_metrics:
            vals = [r[method]['metrics'][metric]
                    for r in ok_reps if metric in r[method].get('metrics', {})]
            if vals:
                summary[f'{method}_{metric}_mean'] = float(np.mean(vals))
                summary[f'{method}_{metric}_std']  = float(np.std(vals, ddof=1))

    summary_path = results_dir / 'summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print('\n' + '=' * 100)
    print('FINAL RESULTS')
    print('=' * 100)
    header = f'{"Metric":<35}' + ''.join(f'{m:>18}' for m in methods)
    print(header)
    print('-' * 100)
    for metric in key_metrics:
        row = f'{metric:<35}'
        for method in methods:
            m = summary.get(f'{method}_{metric}_mean', float('nan'))
            s = summary.get(f'{method}_{metric}_std',  float('nan'))
            row += f'  {m:>6.4f}+/-{s:<8.4f}'
        print(row)

    print(f'\nSummary saved to: {summary_path}')


def main():
    parser = argparse.ArgumentParser(
        description='DPA vs AE/VAE/Shen/TabSyn/GOGGLE on UCI Adult/Credit'
    )
    parser.add_argument('--config', default='experiments/configs/adult_dpa.yaml')
    parser.add_argument(
        '--methods', nargs='+', default=None,
        help='Subset of methods to run. Default: all.')
    parser.add_argument(
        '--rep', type=int, default=None,
        help='Run a single rep index (0-based). If omitted, runs all reps.')
    args = parser.parse_args()
    run_comparison(Path(args.config), methods_to_run=args.methods,
                   single_rep=args.rep)


if __name__ == '__main__':
    main()
