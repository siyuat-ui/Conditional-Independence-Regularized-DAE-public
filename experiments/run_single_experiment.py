"""
Run a single experiment with specified configuration.
"""

import sys
import argparse
from pathlib import Path
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for cluster
import matplotlib.pyplot as plt
from typing import Optional

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from src.utils.config import ExperimentConfig
from src.utils.helpers import get_device, set_seed, ensure_dir
from src.data.data_generator import GMMDataGenerator
from src.models.split_decoder_dpa import SplitDecoderDPA
from src.models.single_decoder_dpa import SingleDecoderDPA
from src.models.autoencoder import VanillaAutoencoder
from src.models.vae import VanillaVAE
from src.training.trainer_split import SplitDecoderTrainer
from src.training.trainer_single import SingleDecoderTrainer
from src.training.trainer_ae import AETrainer
from src.training.trainer_vae import VAETrainer
from src.evaluation.metrics import (
    compute_all_metrics, print_metrics,
    create_tsne_plot, create_diagnostic_plots,
    create_embedding_tsne_plot,
)


def run_experiment(
    config: ExperimentConfig,
    output_dir: Path,
    fixed_params_path: Optional[Path] = None
):
    """
    Run a single experiment.

    Parameters:
    -----------
    config : ExperimentConfig
        Experiment configuration
    output_dir : Path
        Directory to save results
    fixed_params_path : Path, optional
        Path to fixed DGP parameters file
    """
    print("=" * 80)
    print(f"RUNNING EXPERIMENT: {config.method.upper()}")
    print("=" * 80)
    print()

    # Set device and seed
    device = get_device(config.device)
    set_seed(config.seed)
    print(f"Device: {device}")
    print(f"Seed: {config.seed}")
    print()

    # Create output directory
    ensure_dir(output_dir)

    # Save configuration
    config.to_yaml(output_dir / 'config.yaml')

    # Load fixed parameters if provided
    if fixed_params_path is not None and fixed_params_path.exists():
        print(f"Loading fixed DGP parameters from: {fixed_params_path}")
        fixed_params = GMMDataGenerator.load_fixed_params(str(fixed_params_path))
        print("✓ Using shared parameters across repetitions")
    else:
        fixed_params = None
        print("⚠ Generating new parameters (no fixed params provided)")
    print()

    # ========================================================================
    # STEP 1: Generate Data
    # ========================================================================
    print("-" * 80)
    print("STEP 1: GENERATING DATA")
    print("-" * 80)

    data_gen = GMMDataGenerator(
        n_samples          = config.data.n_samples,
        d_z                = config.data.d_z,
        d_cont             = config.data.d_cont,
        d_cat              = config.data.d_cat,
        K_list             = config.data.K_list,
        sigma_noise        = config.data.sigma_noise,
        K_z                = config.data.K_z,
        cluster_separation = config.data.cluster_separation,
        cluster_variance   = config.data.cluster_variance,
        mixing_proportions = config.data.mixing_proportions,
        seed               = config.seed,
        fixed_params       = fixed_params,
        dgp_type           = config.data.dgp_type
    )

    X_cont, X_cat, Z, cluster_labels = data_gen.generate()

    print(f"Generated {config.data.n_samples} TRAINING samples:")
    print(f"  Continuous features: {config.data.d_cont}")
    print(f"  Categorical features: {config.data.d_cat}")
    print(f"  Categories per feature: {config.data.K_list}")
    print(f"  True latent dimension (d_z): {config.data.d_z}")
    print(f"  True GMM clusters: {config.data.K_z}")
    print()

    # Generate TEST data from the same Z (different noise realization)
    print("Generating TEST data from same Z (different noise)...")
    X_cont_test = data_gen.generate_continuous(Z)
    X_cat_test  = data_gen.generate_categorical(Z)
    print(f"Generated {len(X_cont_test)} TEST samples")
    print()

    # Save training / test data if requested
    if config.save_training_data:
        np.savez(
            output_dir / 'training_data.npz',
            X_cont=X_cont, X_cat=X_cat,
            Z=Z, cluster_labels=cluster_labels
        )
        print("Saved training data")

    if config.save_test_data:
        np.savez(
            output_dir / 'test_data.npz',
            X_cont=X_cont_test, X_cat=X_cat_test,
            Z=Z
        )
        print("Saved test data")

    # ========================================================================
    # STEP 2: Create Model
    # ========================================================================
    print("-" * 80)
    print("STEP 2: CREATING MODEL")
    print("-" * 80)

    if config.method == 'ae':
        d_input = config.data.d_cont + sum(config.data.K_list)
        model   = VanillaAutoencoder(
            d_input        = d_input,
            d_latent       = config.model.d_latent,
            encoder_hidden = config.model.encoder_hidden,
            decoder_hidden = config.model.decoder_hidden
        ).to(device)
        print(f"Created Vanilla Autoencoder")
        print(f"  Input dimension: {d_input}")
        print(f"  Latent dimension: {config.model.d_latent}")
        trainer = AETrainer(model, config, device)

    elif config.method == 'vae':
        d_input = config.data.d_cont + sum(config.data.K_list)
        model   = VanillaVAE(
            d_input        = d_input,
            d_latent       = config.model.d_latent,
            encoder_hidden = config.model.encoder_hidden,
            decoder_hidden = config.model.decoder_hidden
        ).to(device)
        print(f"Created Vanilla VAE")
        print(f"  Input dimension: {d_input}")
        print(f"  Latent dimension: {config.model.d_latent}")
        print(f"  Beta (KL weight): {config.training.beta}")
        trainer = VAETrainer(model, config, device)

    elif config.method in ['ci_regularized', 'ci_regularized_oracle', 'split_no_ci']:
        use_ci = (config.method in ['ci_regularized', 'ci_regularized_oracle'])
        model  = SplitDecoderDPA(
            d_cont              = config.data.d_cont,
            d_cat               = config.data.d_cat,
            K_list              = config.data.K_list,
            d_latent            = config.model.d_latent,
            d_epsilon           = config.model.d_epsilon,
            embed_dim           = config.model.embed_dim,
            encoder_hidden      = config.model.encoder_hidden,
            decoder_cont_hidden = config.model.decoder_cont_hidden,
            decoder_cat_hidden  = config.model.decoder_cat_hidden,
            q_theta_hidden      = config.model.q_theta_hidden,
            q_psi_hidden        = config.model.q_psi_hidden,
            use_ci_regularization = use_ci
        ).to(device)
        print(f"Created Split Decoder DPA (CI regularization: {use_ci})")
        print(f"  Latent dimension: {config.model.d_latent}")
        if config.method == 'ci_regularized_oracle':
            print(f"  ✓ Oracle: d_latent={config.model.d_latent} matches true d_z={config.data.d_z}")
        trainer = SplitDecoderTrainer(
            model            = model,
            device           = device,
            learning_rate    = config.training.learning_rate,
            auditor_lr       = config.training.auditor_lr,
            beta             = config.training.beta,
            lambda_cont      = config.training.lambda_cont,
            lambda_cat       = config.training.lambda_cat,
            lambda_cind      = config.training.lambda_cind,
            m_diversity      = config.training.m_diversity,
            n_auditor_steps  = config.training.n_auditor_steps,
            grad_clip        = config.training.grad_clip,
            patience         = config.training.patience,
            min_delta        = config.training.min_delta
        )

    else:  # shen_single
        model = SingleDecoderDPA(
            d_cont         = config.data.d_cont,
            d_cat          = config.data.d_cat,
            K_list         = config.data.K_list,
            d_latent       = config.model.d_latent,
            d_epsilon      = config.model.d_epsilon,
            encoder_hidden = config.model.encoder_hidden,
            decoder_hidden = config.model.decoder_hidden
        ).to(device)
        print("Created Single Decoder DPA (Shen)")
        print(f"  Latent dimension: {config.model.d_latent}")
        trainer = SingleDecoderTrainer(
            model       = model,
            device      = device,
            learning_rate = config.training.learning_rate,
            beta        = config.training.beta,
            m_diversity = config.training.m_diversity,
            grad_clip   = config.training.grad_clip,
            patience    = config.training.patience,
            min_delta   = config.training.min_delta
        )

    print()

    # ========================================================================
    # STEP 3: Train Model
    # ========================================================================
    print("-" * 80)
    print("STEP 3: TRAINING MODEL")
    print("-" * 80)

    if config.method in ['ae', 'vae']:
        from sklearn.preprocessing import OneHotEncoder

        encoder_onehot = OneHotEncoder(
            sparse_output=False,
            categories=[range(k) for k in config.data.K_list]
        )
        X_cat_onehot = encoder_onehot.fit_transform(X_cat)
        X_combined   = np.hstack([X_cont, X_cat_onehot])

        print(f"Prepared combined input: {X_combined.shape}")
        print()

        X_combined_tensor = torch.FloatTensor(X_combined).to(device)

        if device.type == 'cuda':
            assert X_combined_tensor.device.type == 'cuda'
            print("✓ Data on GPU")
            print()

        trainer.fit(X_combined_tensor)
        trainer.save_history(output_dir / 'training_history.json')
        history = trainer.history

        # Also prepare test combined tensor for embedding step
        X_cat_test_onehot  = encoder_onehot.transform(X_cat_test)
        X_combined_test    = np.hstack([X_cont_test, X_cat_test_onehot])
        X_combined_test_t  = torch.FloatTensor(X_combined_test).to(device)

    else:
        X_cont_tensor, X_cat_tensor = data_gen.to_tensors(
            X_cont, X_cat, device, one_hot=False
        )

        print(f"Tensors on device: {X_cont_tensor.device}")
        if device.type == 'cuda':
            assert X_cont_tensor.device.type == 'cuda'
            assert X_cat_tensor.device.type == 'cuda'
            print("✓ Data on GPU")
        print()

        history = trainer.fit(
            X_cont        = X_cont_tensor,
            X_cat         = X_cat_tensor,
            n_epochs      = config.training.n_epochs,
            batch_size    = config.training.batch_size,
            report_interval = config.training.report_interval
        )

        with open(output_dir / 'training_history.json', 'w') as f:
            json.dump(history, f, indent=2)

        # Prepare test tensors for embedding step
        X_cont_test_t = torch.FloatTensor(X_cont_test).to(device)
        X_cat_test_t  = torch.LongTensor(X_cat_test).to(device)

    # ========================================================================
    # STEP 4: Generate Synthetic Data
    # ========================================================================
    print("-" * 80)
    print("STEP 4: GENERATING SYNTHETIC DATA")
    print("-" * 80)

    if config.method in ['ae', 'vae']:
        X_synthetic_combined = model.generate(X_combined_tensor).cpu().numpy()
        X_cont_syn_np        = X_synthetic_combined[:, :config.data.d_cont]
        X_cat_onehot_syn     = X_synthetic_combined[:, config.data.d_cont:]

        n_samples = len(X_cont_syn_np)
        d_cat     = config.data.d_cat

        # Sample from softmax probabilities for fair comparison with DPA methods
        # (DPA methods sample from the categorical distribution rather than argmax)
        X_cat_onehot_reshaped = X_cat_onehot_syn.reshape(n_samples, d_cat, -1)
        rng = np.random.default_rng(config.seed)
        X_cat_syn_np = np.zeros((n_samples, d_cat), dtype=np.int32)
        for j in range(d_cat):
            logits = X_cat_onehot_reshaped[:, j, :].astype(np.float64)
            probs  = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            K_j    = logits.shape[1]
            X_cat_syn_np[:, j] = np.array([rng.choice(K_j, p=p) for p in probs])

        print(f"Generated {len(X_cont_syn_np)} synthetic samples")

    else:
        X_cont_syn, X_cat_syn = trainer.generate(
            X_cont_ref          = X_cont_tensor,
            X_cat_ref           = X_cat_tensor,
            n_generate_per_sample = config.training.n_generate_per_sample
        )
        X_cont_syn_np = X_cont_syn.cpu().numpy()
        X_cat_syn_np  = X_cat_syn.cpu().numpy()

        print(f"Generated {len(X_cont_syn_np)} synthetic samples")

    print()

    if config.save_synthetic_data:
        np.savez(
            output_dir / 'synthetic_data.npz',
            X_cont=X_cont_syn_np,
            X_cat=X_cat_syn_np
        )
        print("Saved synthetic data")
        print()

    # ========================================================================
    # STEP 4.5: Embedding t-SNE (test data encoded, coloured by cluster)
    # ========================================================================
    print("-" * 80)
    print("STEP 4.5: EMBEDDING t-SNE")
    print("-" * 80)

    try:
        model.eval()
        with torch.no_grad():
            if config.method == 'ae':
                # encode() returns z directly
                Z_test = model.encode(X_combined_test_t).cpu().numpy()

            elif config.method == 'vae':
                # encode() returns (mu, logvar); use mu
                mu, _ = model.encode(X_combined_test_t)
                Z_test = mu.cpu().numpy()

            else:
                # SplitDecoderDPA and SingleDecoderDPA both expose
                # encode(X_cont, X_cat) -> z
                Z_test = model.encode(X_cont_test_t, X_cat_test_t).cpu().numpy()

        create_embedding_tsne_plot(
            Z_embedded     = Z_test,
            cluster_labels = cluster_labels,   # same Z -> same cluster assignments
            output_path    = str(output_dir / 'tsne_embeddings.png'),
            method         = config.method,
            random_state   = config.seed
        )

    except Exception as e:
        print(f"  ✗ Embedding t-SNE failed: {e}")

    print()

    # ========================================================================
    # STEP 5: Evaluate
    # ========================================================================
    print("-" * 80)
    print("STEP 5: EVALUATION")
    print("-" * 80)

    metrics = compute_all_metrics(
        X_real_cont    = X_cont_test,
        X_real_cat     = X_cat_test,
        X_syn_cont     = X_cont_syn_np,
        X_syn_cat      = X_cat_syn_np,
        K_list         = config.data.K_list,
        n_folds        = 10,
        random_state   = config.seed,
        n_permutations = config.evaluation.n_permutations
    )

    print_metrics(metrics)

    with open(output_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    # t-SNE of raw data vs synthetic
    print("\nCreating data t-SNE visualization...")
    create_tsne_plot(
        X_cont_test, X_cat_test,
        X_cont_syn_np, X_cat_syn_np,
        config.data.K_list,
        str(output_dir / 'tsne_visualization.png'),
        random_state=config.seed
    )

    # Diagnostic plots
    print("\nCreating diagnostic plots...")
    create_diagnostic_plots(
        X_real_cont = X_cont_test,
        X_real_cat  = X_cat_test,
        X_syn_cont  = X_cont_syn_np,
        X_syn_cat   = X_cat_syn_np,
        K_list      = config.data.K_list,
        output_dir  = str(output_dir),
        random_state = config.seed
    )

    # ========================================================================
    # STEP 6: Save Model (if requested)
    # ========================================================================
    if config.save_models:
        print("-" * 80)
        print("STEP 6: SAVING MODEL")
        print("-" * 80)

        checkpoint = {
            'model_state_dict': model.state_dict(),
            'config':           config.to_dict(),
            'metrics':          metrics
        }
        torch.save(checkpoint, output_dir / 'model_checkpoint.pt')
        print("Saved model checkpoint")
        print()

    print("=" * 80)
    print("EXPERIMENT COMPLETED SUCCESSFULLY")
    print("=" * 80)
    print()

    return metrics


def main():
    parser = argparse.ArgumentParser(description='Run a single DPA experiment')
    parser.add_argument(
        '--config',
        type=str,
        default='experiments/configs/default_config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--method',
        type=str,
        choices=['ae', 'vae', 'ci_regularized', 'ci_regularized_oracle',
                 'split_no_ci', 'shen_single'],
        help='Method to use (overrides config file)'
    )
    parser.add_argument('--seed',       type=int, help='Random seed (overrides config)')
    parser.add_argument('--output-dir', type=str, help='Output directory (overrides config)')

    args = parser.parse_args()

    config_path = Path(args.config)
    if config_path.exists():
        config = ExperimentConfig.from_yaml(config_path)
    else:
        print(f"Config file not found: {config_path}")
        print("Using default configuration")
        config = ExperimentConfig()

    if args.method:
        config.method = args.method
        config.__post_init__()

    if args.seed:
        config.seed = args.seed

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(config.results_dir) / config.method / f'seed_{config.seed}'

    metrics = run_experiment(config, output_dir)

    print(f"\nResults saved to: {output_dir}")


if __name__ == '__main__':
    main()
