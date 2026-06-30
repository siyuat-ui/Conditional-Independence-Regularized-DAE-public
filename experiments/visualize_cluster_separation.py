"""
Visualize GMM cluster separation for the structured simulation study
via t-SNE projection of the full mixed-type data X = [X_cont || X_cat].

Compares cluster_separation=1.0 vs 5.0 side by side.

Usage:
    python experiments/visualize_cluster_separation.py
    python experiments/visualize_cluster_separation.py --sep 1.0 5.0 3.0
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.run_scenarios_structured import StructuredGMMDataGenerator


def generate_data(sep: float, seed: int = 42) -> tuple:
    """Generate structured simulation data with given cluster_separation."""
    K_list     = [3] * 10
    n_num_only = 5
    n_cat_only = 5

    fixed_params = StructuredGMMDataGenerator.generate_fixed_params(
        d_z        = 15,
        d_cont     = 20,
        d_cat      = 10,
        K_list     = K_list,
        n_num_only = n_num_only,
        n_cat_only = n_cat_only,
        seed       = 0,
    )

    gen = StructuredGMMDataGenerator(
        n_samples          = 2000,
        d_z                = 15,
        d_cont             = 20,
        d_cat              = 10,
        K_list             = K_list,
        n_num_only         = n_num_only,
        n_cat_only         = n_cat_only,
        n_both             = 5,
        sigma_noise        = 1.0,
        K_z                = 3,
        cluster_separation = sep,
        cluster_variance   = 1.0,
        mixing_proportions = [0.1, 0.2, 0.7],
        seed               = seed,
        fixed_params       = fixed_params,
    )

    X_cont, X_cat, Z, cluster_labels = gen.generate()

    return Z.astype(np.float32), cluster_labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sep', nargs='+', type=float, default=[1.0, 5.0],
                        help='cluster_separation values to compare')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=str,
                        default='results/cluster_separation_tsne.png')
    args = parser.parse_args()

    seps    = args.sep
    n_seps  = len(seps)
    output  = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    COLORS  = ['#378ADD', '#1D9E75', '#D85A30']
    MARKERS = ['o', 's', '^']
    LABELS  = [f'Cluster {k} (π={p})' for k, p in
               enumerate([0.1, 0.2, 0.7])]

    fig, axes = plt.subplots(1, n_seps, figsize=(7 * n_seps, 6))
    if n_seps == 1:
        axes = [axes]

    for ax, sep in zip(axes, seps):
        print(f'Generating data for cluster_separation={sep}...')
        X, labels = generate_data(sep, seed=args.seed)

        print(f'  Running t-SNE (n={len(X)}, d_z={X.shape[1]})...')
        tsne  = TSNE(n_components=2, perplexity=30,
                     random_state=args.seed, max_iter=1000)
        X_2d  = tsne.fit_transform(X)

        for k in range(3):
            mask = labels == k
            ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                       c=COLORS[k], marker=MARKERS[k],
                       alpha=0.55, s=18, label=LABELS[k],
                       edgecolors='none')

        ax.set_title(f'cluster_separation = {sep}',
                     fontsize=16, fontweight='bold')
        ax.set_xlabel('t-SNE 1', fontsize=13)
        ax.set_ylabel('t-SNE 2', fontsize=13)
        ax.legend(fontsize=11, markerscale=1.5)
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        't-SNE of true latent Z  —  coloured by GMM cluster\n'
        'd_z=15, K_z=3, mixing=(0.1, 0.2, 0.7), cluster_variance=1.0, n=2000',
        fontsize=14, fontweight='bold',
    )
    plt.tight_layout()
    plt.savefig(str(output), dpi=300, bbox_inches='tight')
    plt.close()
    print(f'\nSaved: {output}')


if __name__ == '__main__':
    main()
