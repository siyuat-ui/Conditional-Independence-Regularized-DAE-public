"""
Evaluation metrics for synthetic data quality assessment.
"""

import numpy as np
from typing import Tuple, Dict
from scipy import stats


def relative_frobenius(
    X_real: np.ndarray,
    X_syn: np.ndarray
) -> float:
    """
    Compute relative Frobenius norm between covariance matrices.

    ||Cov(real) - Cov(syn)||_F / ||Cov(real)||_F
    """
    cov_real = np.cov(X_real.T)
    cov_syn  = np.cov(X_syn.T)
    frob_diff = np.linalg.norm(cov_real - cov_syn, 'fro')
    frob_real = np.linalg.norm(cov_real, 'fro')
    return frob_diff / frob_real


def energy_distance(
    X_real: np.ndarray,
    X_syn: np.ndarray,
    beta: float = 1.0,
    random_state: int = 42
) -> float:
    """
    Compute energy distance between real and synthetic data (V-statistic).

    ED(P, Q) = 2·E[||X - Y||^β] - E[||X - X'||^β] - E[||Y - Y'||^β]

    Uses V-statistic (includes diagonal) which guarantees non-negative values.
    """
    from scipy.spatial.distance import cdist

    cross_dists = cdist(X_real, X_syn, metric='euclidean')
    if beta != 1.0:
        cross_dists = cross_dists ** beta
    term1 = 2.0 * cross_dists.mean()

    real_dists = cdist(X_real, X_real, metric='euclidean')
    if beta != 1.0:
        real_dists = real_dists ** beta
    term2 = real_dists.mean()

    syn_dists = cdist(X_syn, X_syn, metric='euclidean')
    if beta != 1.0:
        syn_dists = syn_dists ** beta
    term3 = syn_dists.mean()

    return max(0.0, term1 - term2 - term3)


def ks_test_continuous(
    X_real_cont: np.ndarray,
    X_syn_cont: np.ndarray
) -> Tuple[float, float]:
    """
    Compute KS test statistics for continuous features.
    Returns mean and std of KS statistics across all continuous features.
    """
    d_cont   = X_real_cont.shape[1]
    ks_stats = []
    for j in range(d_cont):
        ks_stat, _ = stats.ks_2samp(X_real_cont[:, j], X_syn_cont[:, j])
        ks_stats.append(ks_stat)
    ks_stats = np.array(ks_stats)
    return ks_stats.mean(), ks_stats.std()


def categorical_tv_distance(
    X_real_cat: np.ndarray,
    X_syn_cat: np.ndarray,
    K_list: list
) -> Tuple[float, float]:
    """
    Compute total variation distance for categorical features.
    TV(P, Q) = 0.5 * sum_k |P(k) - Q(k)|
    Returns mean and std across all categorical features.
    """
    d_cat    = X_real_cat.shape[1]
    tv_dists = []
    for j in range(d_cat):
        K = K_list[j]
        real_counts = np.bincount(X_real_cat[:, j], minlength=K)
        syn_counts  = np.bincount(X_syn_cat[:, j],  minlength=K)
        real_probs  = real_counts / real_counts.sum()
        syn_probs   = syn_counts  / syn_counts.sum()
        tv = 0.5 * np.abs(real_probs - syn_probs).sum()
        tv_dists.append(tv)
    tv_dists = np.array(tv_dists)
    return tv_dists.mean(), tv_dists.std()


def compute_all_metrics(
    X_real_cont: np.ndarray,
    X_real_cat: np.ndarray,
    X_syn_cont: np.ndarray,
    X_syn_cat: np.ndarray,
    K_list: list,
    n_folds: int = 10,
    random_state: int = 42,
    n_permutations: int = 0,   # kept for API compatibility, ignored
) -> Dict[str, float]:
    """
    Compute all evaluation metrics.

    Parameters:
    -----------
    X_real_cont : np.ndarray, shape (n_real, d_cont)
    X_real_cat  : np.ndarray, shape (n_real, d_cat)
    X_syn_cont  : np.ndarray, shape (n_syn, d_cont)
    X_syn_cat   : np.ndarray, shape (n_syn, d_cat)
    K_list      : list of ints
    n_folds     : int  (unused, kept for API compatibility)
    random_state: int
    n_permutations : int  (unused, kept for API compatibility)

    Returns:
    --------
    metrics : dict with keys:
        relative_frobenius
        energy_distance
        ks_ks_statistics_mean
        ks_ks_statistics_std
        categorical_tv_distance_mean
        categorical_tv_distance_std
    """
    from sklearn.preprocessing import OneHotEncoder

    metrics = {}

    # One-hot encode categorical features for combined metrics
    encoder = OneHotEncoder(
        sparse_output=False,
        categories=[range(k) for k in K_list]
    )
    X_real_cat_onehot = encoder.fit_transform(X_real_cat)
    X_syn_cat_onehot  = encoder.transform(X_syn_cat)

    X_real_combined = np.hstack([X_real_cont, X_real_cat_onehot])
    X_syn_combined  = np.hstack([X_syn_cont,  X_syn_cat_onehot])

    # 1. Relative Frobenius (combined)
    print("  Computing relative Frobenius norm...")
    metrics['relative_frobenius'] = relative_frobenius(
        X_real_combined, X_syn_combined
    )

    # 2. Energy distance (combined)
    print("  Computing energy distance...")
    metrics['energy_distance'] = energy_distance(
        X_real_combined, X_syn_combined
    )

    # 3. KS test (continuous only)
    print("  Computing KS statistics...")
    ks_mean, ks_std = ks_test_continuous(X_real_cont, X_syn_cont)
    metrics['ks_ks_statistics_mean'] = ks_mean
    metrics['ks_ks_statistics_std']  = ks_std

    # 4. TV distance (categorical only)
    print("  Computing categorical TV distance...")
    tv_mean, tv_std = categorical_tv_distance(X_real_cat, X_syn_cat, K_list)
    metrics['categorical_tv_distance_mean'] = tv_mean
    metrics['categorical_tv_distance_std']  = tv_std

    # 5-8. Association matrix metrics
    assoc_metrics = compute_association_metrics(
        X_real_cont, X_real_cat, X_syn_cont, X_syn_cat, K_list
    )
    metrics.update(assoc_metrics)

    return metrics


def print_metrics(metrics: Dict[str, float]):
    """Pretty print evaluation metrics."""
    print("\n" + "=" * 60)
    print("EVALUATION METRICS")
    print("=" * 60)

    print("\nDistribution Matching (Combined):")
    print(f"  Relative Frobenius Norm : {metrics['relative_frobenius']:.6f}")
    print(f"  Energy Distance         : {metrics['energy_distance']:.6f}")

    print("\nContinuous Features (KS Test):")
    print(f"  Mean KS Statistic : {metrics['ks_ks_statistics_mean']:.6f}")
    print(f"  Std  KS Statistic : {metrics['ks_ks_statistics_std']:.6f}")

    print("\nCategorical Features (TV Distance):")
    print(f"  Mean TV Distance : {metrics['categorical_tv_distance_mean']:.6f}")
    print(f"  Std  TV Distance : {metrics['categorical_tv_distance_std']:.6f}")

    print("=" * 60 + "\n")


def create_embedding_tsne_plot(
    Z_embedded: np.ndarray,
    cluster_labels: np.ndarray,
    output_path: str,
    method: str = '',
    perplexity: int = 30,
    random_state: int = 42,
    label_name: str = 'GMM cluster',
):
    """
    t-SNE plot of encoder latent embeddings, coloured by cluster/category.

    Parameters:
    -----------
    Z_embedded     : np.ndarray, shape (n, d_latent)
    cluster_labels : np.ndarray, shape (n,)  integer cluster/category ids
    output_path    : str
    method         : str  used in plot title
    perplexity     : int
    random_state   : int
    label_name     : str  name shown in title and legend (default 'GMM cluster')
    """
    from sklearn.manifold import TSNE
    import matplotlib.pyplot as plt

    n_samples         = len(Z_embedded)
    actual_perplexity = min(perplexity, n_samples - 1)
    if actual_perplexity != perplexity:
        print(f"  Warning: Adjusted perplexity from {perplexity} to "
              f"{actual_perplexity} (n_samples={n_samples})")

    tsne    = TSNE(n_components=2, perplexity=actual_perplexity,
                   random_state=random_state)
    Z_2d    = tsne.fit_transform(Z_embedded)

    cluster_ids = np.unique(cluster_labels)
    palette     = plt.cm.get_cmap('tab10', len(cluster_ids))

    plt.figure(figsize=(8, 6))
    for k in cluster_ids:
        mask = cluster_labels == k
        plt.scatter(
            Z_2d[mask, 0], Z_2d[mask, 1],
            c=[palette(k)], alpha=0.6, s=15,
            label=f'{label_name} {k}', edgecolors='none'
        )

    plt.xlabel('t-SNE 1', fontsize=12)
    plt.ylabel('t-SNE 2', fontsize=12)
    title = f't-SNE of Encoder Embeddings (coloured by {label_name})'
    if method:
        title = f'{method} — {title}'
    plt.title(title, fontsize=12, fontweight='bold')
    plt.legend(fontsize=9, markerscale=2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Embedding t-SNE plot saved to: {output_path}")


def create_tsne_plot(
    X_real_cont: np.ndarray,
    X_real_cat: np.ndarray,
    X_syn_cont: np.ndarray,
    X_syn_cat: np.ndarray,
    K_list: list,
    output_path: str,
    perplexity: int = 30,
    random_state: int = 42
):
    """
    t-SNE visualization comparing real and synthetic data.
    Uses continuous features + one-hot encoded categorical features.
    """
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import OneHotEncoder
    import matplotlib.pyplot as plt

    encoder = OneHotEncoder(
        sparse_output=False,
        categories=[range(k) for k in K_list]
    )
    X_real_cat_onehot = encoder.fit_transform(X_real_cat)
    X_syn_cat_onehot  = encoder.transform(X_syn_cat)

    X_real_combined = np.hstack([X_real_cont, X_real_cat_onehot])
    X_syn_combined  = np.hstack([X_syn_cont,  X_syn_cat_onehot])

    X_all  = np.vstack([X_real_combined, X_syn_combined])
    labels = np.array(['Real'] * len(X_real_combined) +
                      ['Synthetic'] * len(X_syn_combined))

    n_samples         = len(X_all)
    actual_perplexity = min(perplexity, n_samples - 1)
    if actual_perplexity != perplexity:
        print(f"  Warning: Adjusted perplexity from {perplexity} to "
              f"{actual_perplexity} (n_samples={n_samples})")

    tsne       = TSNE(n_components=2, perplexity=actual_perplexity,
                      random_state=random_state)
    X_embedded = tsne.fit_transform(X_all)

    plt.figure(figsize=(10, 8))
    real_mask = labels == 'Real'
    plt.scatter(X_embedded[real_mask, 0],  X_embedded[real_mask, 1],
                c='blue', alpha=0.5, s=20, label='Real',      edgecolors='none')
    plt.scatter(X_embedded[~real_mask, 0], X_embedded[~real_mask, 1],
                c='red',  alpha=0.5, s=20, label='Synthetic', edgecolors='none')

    plt.xlabel('t-SNE Component 1', fontsize=12)
    plt.ylabel('t-SNE Component 2', fontsize=12)
    plt.title('t-SNE: Real vs Synthetic Data\n'
              '(Continuous + One-Hot Categorical)',
              fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  t-SNE plot saved to: {output_path}")


def create_diagnostic_plots(
    X_real_cont: np.ndarray,
    X_real_cat: np.ndarray,
    X_syn_cont: np.ndarray,
    X_syn_cat: np.ndarray,
    K_list: list,
    output_dir: str,
    continuous_feature_names: list = None,
    categorical_feature_names: list = None,
    pairs_per_page: int = 4,
    random_state: int = 42
):
    """
    Create diagnostic plots:
      histograms_continuous.png
      qqplots_continuous.png
      contingency_tables_categorical_page{k}.png
    """
    from pathlib import Path
    import matplotlib.pyplot as plt
    import seaborn as sns

    output_dir = Path(output_dir)
    d_cont = X_real_cont.shape[1]
    d_cat  = X_real_cat.shape[1]

    if continuous_feature_names is None:
        continuous_feature_names = [f'cont_{j}' for j in range(d_cont)]
    if categorical_feature_names is None:
        categorical_feature_names = [f'cat_{j}' for j in range(d_cat)]

    n_cols = 4
    n_rows = (d_cont + n_cols - 1) // n_cols

    # Histograms
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4 * n_cols, 3 * n_rows))
    axes = np.array(axes).flatten()
    for j in range(d_cont):
        ax = axes[j]
        ax.hist(X_real_cont[:, j], bins='auto', alpha=0.5,
                color='steelblue', label='Real',      density=True)
        ax.hist(X_syn_cont[:, j],  bins='auto', alpha=0.5,
                color='tomato',    label='Synthetic', density=True)
        ax.set_title(continuous_feature_names[j], fontsize=9)
        ax.set_xlabel('Value',   fontsize=8)
        ax.set_ylabel('Density', fontsize=8)
        if j == 0:
            ax.legend(fontsize=7)
    for j in range(d_cont, len(axes)):
        axes[j].axis('off')
    plt.suptitle('Histograms: Real vs Synthetic (Continuous)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / 'histograms_continuous.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print("  Histogram plot saved.")

    # Q-Q plots
    quantiles = np.linspace(0, 100, 200)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4 * n_cols, 3 * n_rows))
    axes = np.array(axes).flatten()
    for j in range(d_cont):
        ax     = axes[j]
        q_real = np.percentile(X_real_cont[:, j], quantiles)
        q_syn  = np.percentile(X_syn_cont[:, j],  quantiles)
        ax.scatter(q_real, q_syn, s=8, alpha=0.6, color='steelblue')
        lo = min(q_real.min(), q_syn.min())
        hi = max(q_real.max(), q_syn.max())
        ax.plot([lo, hi], [lo, hi], 'r--', linewidth=1.2, label='y=x')
        ax.set_title(continuous_feature_names[j], fontsize=9)
        ax.set_xlabel('Real quantiles',      fontsize=8)
        ax.set_ylabel('Synthetic quantiles', fontsize=8)
        if j == 0:
            ax.legend(fontsize=7)
    for j in range(d_cont, len(axes)):
        axes[j].axis('off')
    plt.suptitle('Q-Q Plots: Synthetic vs Real (Continuous)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / 'qqplots_continuous.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print("  Q-Q plot saved.")

    # Contingency tables
    pairs   = [(i, j) for i in range(d_cat) for j in range(i + 1, d_cat)]
    pages   = [pairs[k:k + pairs_per_page]
               for k in range(0, len(pairs), pairs_per_page)]
    n_pages = len(pages)

    def row_normalised_table(X_cat, i, j, Ki, Kj):
        table = np.zeros((Ki, Kj))
        for r in range(len(X_cat)):
            table[X_cat[r, i], X_cat[r, j]] += 1
        row_sums = table.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        return table / row_sums

    for page_idx, page_pairs in enumerate(pages):
        n_rows_ct = len(page_pairs)
        fig, axes = plt.subplots(n_rows_ct, 4,
                                 figsize=(5 * 4, 4 * n_rows_ct))
        axes = np.array(axes).reshape(n_rows_ct, 4)

        for row_idx, (i, j) in enumerate(page_pairs):
            Ki, Kj = K_list[i], K_list[j]
            name_i = categorical_feature_names[i]
            name_j = categorical_feature_names[j]
            real_table = row_normalised_table(X_real_cat, i, j, Ki, Kj)
            syn_table  = row_normalised_table(X_syn_cat,  i, j, Ki, Kj)

            for col_offset, (table, label) in enumerate([
                (real_table, 'Real'), (syn_table, 'Synthetic')
            ]):
                ax = axes[row_idx, col_offset * 2]
                sns.heatmap(
                    table, ax=ax, cmap='Blues', annot=True, fmt='.2f',
                    vmin=0, vmax=1, cbar=True,
                    xticklabels=[f'{name_j}={k}' for k in range(Kj)],
                    yticklabels=[f'{name_i}={k}' for k in range(Ki)]
                )
                ax.set_title(f'{label}: {name_i} × {name_j}',
                             fontsize=9, fontweight='bold')
                ax.set_xlabel(name_j, fontsize=8)
                ax.set_ylabel(name_i, fontsize=8)
                ax.tick_params(labelsize=7)

            axes[row_idx, 1].axis('off')
            axes[row_idx, 3].axis('off')

        plt.suptitle(
            f'Contingency Tables: Row-Normalised Proportions '
            f'(Page {page_idx + 1}/{n_pages})',
            fontsize=13, fontweight='bold'
        )
        plt.tight_layout()
        fname = f'contingency_tables_categorical_page{page_idx + 1}.png'
        plt.savefig(output_dir / fname, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Contingency table page {page_idx + 1}/{n_pages} saved.")

    # Association heatmaps
    create_association_plots(
        X_real_cont = X_real_cont,
        X_real_cat  = X_real_cat,
        X_syn_cont  = X_syn_cont,
        X_syn_cat   = X_syn_cat,
        K_list      = K_list,
        output_dir  = str(output_dir),
        continuous_feature_names  = continuous_feature_names,
        categorical_feature_names = categorical_feature_names,
    )


# ============================================================================
# Association matrix helpers
# ============================================================================

def _pearson_matrix(X_cont: np.ndarray) -> np.ndarray:
    """Pearson correlation matrix for continuous features. Shape (d_cont, d_cont)."""
    return np.corrcoef(X_cont.T)


def _correlation_ratio_matrix(
    X_cat: np.ndarray,
    X_cont: np.ndarray,
    K_list: list,
) -> np.ndarray:
    """
    Correlation ratio eta^2 matrix. Shape (d_cat, d_cont).
    eta^2(cat_i, cont_k) = SS_between / SS_total
                         = 1 - SS_within / SS_total

    Vectorized: for each categorical feature i, build a (n, K_i) one-hot
    weight matrix and compute group means via matrix multiplication.
    """
    n       = X_cont.shape[0]
    d_cat   = X_cat.shape[1]
    d_cont  = X_cont.shape[1]
    X_c     = X_cont.astype(np.float64)          # (n, d_cont)
    eta2    = np.zeros((d_cat, d_cont))

    # SS_total per continuous feature — shape (d_cont,)
    grand_mean = X_c.mean(axis=0)                # (d_cont,)
    ss_total   = ((X_c - grand_mean) ** 2).sum(axis=0)  # (d_cont,)

    for i in range(d_cat):
        Ki      = K_list[i]
        groups  = X_cat[:, i].astype(int)        # (n,)

        # One-hot weight matrix: W[n, Ki]
        W       = np.zeros((n, Ki), dtype=np.float64)
        W[np.arange(n), groups] = 1.0

        # Group counts: (Ki,)
        counts  = W.sum(axis=0)                  # (Ki,)
        # Guard against empty groups
        safe_counts = np.where(counts > 0, counts, 1.0)

        # Group sums of X_c: (Ki, d_cont)
        group_sums  = W.T @ X_c                  # (Ki, d_cont)

        # Group means: (Ki, d_cont)
        group_means = group_sums / safe_counts[:, None]

        # SS_within: sum_k n_k * Var_k(x)
        # = sum_i (x_i - group_mean[group_i])^2
        # Predicted value for each sample: (n, d_cont)
        x_pred     = group_means[groups, :]       # (n, d_cont)
        ss_within  = ((X_c - x_pred) ** 2).sum(axis=0)  # (d_cont,)

        # eta^2 = 1 - SS_within / SS_total
        with np.errstate(invalid='ignore', divide='ignore'):
            ratio = np.where(ss_total > 0,
                             1.0 - ss_within / ss_total,
                             0.0)
        eta2[i, :] = np.clip(ratio, 0.0, 1.0)

    return eta2


def _theils_u_matrix(X_cat: np.ndarray, K_list: list) -> np.ndarray:
    """
    Symmetrized Theil's U matrix. Shape (d_cat, d_cat).
    U_sym(i,j) = (U(i|j) + U(j|i)) / 2
    U(i|j) = (H(i) - H(i|j)) / H(i)

    Vectorized: marginal and conditional entropies computed from
    joint frequency tables using numpy operations; no Python loops
    over samples.
    """
    n     = X_cat.shape[0]
    d_cat = X_cat.shape[1]

    # Marginal entropy for each feature — shape (d_cat,)
    H = np.zeros(d_cat)
    for i in range(d_cat):
        counts = np.bincount(X_cat[:, i].astype(int), minlength=K_list[i])
        probs  = counts / n
        probs  = probs[probs > 0]
        H[i]   = -float((probs * np.log(probs)).sum())

    def _cond_entropy_vectorized(col_i: np.ndarray, Ki: int,
                                  col_j: np.ndarray, Kj: int) -> float:
        """
        H(i|j) via joint frequency table.
        H(i|j) = -sum_{i,j} p(i,j) * log p(i|j)
                = -sum_{i,j} p(i,j) * (log p(i,j) - log p(j))
        """
        # Joint counts: (Ki, Kj)
        joint = np.zeros((Ki, Kj), dtype=np.float64)
        np.add.at(joint, (col_i.astype(int), col_j.astype(int)), 1.0)
        joint /= n                              # joint probs p(i,j)

        # Marginal p(j): (Kj,)
        p_j = joint.sum(axis=0)                # (Kj,)

        # p(i|j) = p(i,j) / p(j), avoid division by zero
        with np.errstate(invalid='ignore', divide='ignore'):
            p_cond = np.where(p_j > 0, joint / p_j[None, :], 0.0)

        # H(i|j) = -sum_{i,j} p(i,j) * log p(i|j)
        with np.errstate(invalid='ignore', divide='ignore'):
            log_p_cond = np.where(p_cond > 0, np.log(p_cond), 0.0)

        return -float((joint * log_p_cond).sum())

    # Full asymmetric U matrix
    U_asym = np.eye(d_cat)
    for i in range(d_cat):
        for j in range(d_cat):
            if i == j:
                continue
            if H[i] == 0:
                U_asym[i, j] = 0.0
            else:
                h_cond        = _cond_entropy_vectorized(
                    X_cat[:, i], K_list[i],
                    X_cat[:, j], K_list[j],
                )
                U_asym[i, j] = (H[i] - h_cond) / H[i]

    # Symmetrize
    return (U_asym + U_asym.T) / 2.0


def _combined_association_matrix(
    X_cont: np.ndarray,
    X_cat:  np.ndarray,
    K_list: list,
) -> np.ndarray:
    """
    Combined association matrix of shape (d_cont+d_cat, d_cont+d_cat).
    Block structure:
      [cont×cont : Pearson r  |  cont×cat : eta^2 ]
      [cat×cont  : eta^2      |  cat×cat  : Theil's U]
    """
    d_cont = X_cont.shape[1]
    d_cat  = X_cat.shape[1]
    d      = d_cont + d_cat
    M      = np.zeros((d, d))

    # cont × cont : Pearson
    P = _pearson_matrix(X_cont)
    M[:d_cont, :d_cont] = P

    # cat × cont and cont × cat : eta^2
    E = _correlation_ratio_matrix(X_cat, X_cont, K_list)  # (d_cat, d_cont)
    M[d_cont:, :d_cont] = E
    M[:d_cont, d_cont:] = E.T

    # cat × cat : Theil's U
    U = _theils_u_matrix(X_cat, K_list)
    M[d_cont:, d_cont:] = U

    return M


def _matrix_metrics(M_real: np.ndarray, M_syn: np.ndarray, prefix: str) -> dict:
    """Frobenius and relative Frobenius between two matrices."""
    diff      = M_real - M_syn
    frob      = float(np.linalg.norm(diff, 'fro'))
    frob_real = float(np.linalg.norm(M_real, 'fro'))
    rel_frob  = frob / frob_real if frob_real > 0 else 0.0
    return {
        f'{prefix}_frobenius':          frob,
        f'{prefix}_relative_frobenius': rel_frob,
    }


# ============================================================================
# Association heatmap helper
# ============================================================================

def _save_heatmap(
    matrix:     np.ndarray,
    output_path: str,
    title:      str,
    xlabel:     str = '',
    ylabel:     str = '',
    xticklabels = None,
    yticklabels = None,
    vmin:       float = None,
    vmax:       float = None,
    cmap:       str   = 'coolwarm',
):
    """Save a single heatmap PNG (no subplots)."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    n_rows, n_cols = matrix.shape
    fig_w = max(6, n_cols * 0.55)
    fig_h = max(5, n_rows * 0.55)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(
        matrix, ax=ax, cmap=cmap,
        vmin=vmin, vmax=vmax,
        xticklabels=xticklabels if xticklabels is not None else 'auto',
        yticklabels=yticklabels if yticklabels is not None else 'auto',
        annot=(max(n_rows, n_cols) <= 15),
        fmt='.2f',
        linewidths=0.3,
        cbar=True,
    )
    ax.set_title(title, fontsize=11, fontweight='bold', pad=10)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(labelsize=7, axis='both')
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    plt.setp(ax.yaxis.get_majorticklabels(), rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def _save_association_heatmaps(
    M_real:      np.ndarray,
    M_syn:       np.ndarray,
    output_dir:  str,
    prefix:      str,
    title_prefix: str,
    xlabel:      str = '',
    ylabel:      str = '',
    xticklabels  = None,
    yticklabels  = None,
    vmin:        float = -1.0,
    vmax:        float =  1.0,
):
    """Save real, synthetic, and absolute-difference heatmaps."""
    from pathlib import Path
    out = Path(output_dir)

    _save_heatmap(
        M_real, str(out / f'{prefix}_real.png'),
        title=f'{title_prefix} — Real',
        xlabel=xlabel, ylabel=ylabel,
        xticklabels=xticklabels, yticklabels=yticklabels,
        vmin=vmin, vmax=vmax, cmap='coolwarm',
    )
    _save_heatmap(
        M_syn, str(out / f'{prefix}_syn.png'),
        title=f'{title_prefix} — Synthetic',
        xlabel=xlabel, ylabel=ylabel,
        xticklabels=xticklabels, yticklabels=yticklabels,
        vmin=vmin, vmax=vmax, cmap='coolwarm',
    )
    abs_diff = np.abs(M_real - M_syn)
    _save_heatmap(
        abs_diff, str(out / f'{prefix}_absdiff.png'),
        title=f'{title_prefix} — |Real − Synthetic|',
        xlabel=xlabel, ylabel=ylabel,
        xticklabels=xticklabels, yticklabels=yticklabels,
        vmin=0.0, vmax=None, cmap='Reds',
    )
    print(f'  Saved {prefix} heatmaps (real / syn / absdiff).')


# ============================================================================
# Public function: compute association matrices + metrics
# ============================================================================

def compute_association_metrics(
    X_real_cont: np.ndarray,
    X_real_cat:  np.ndarray,
    X_syn_cont:  np.ndarray,
    X_syn_cat:   np.ndarray,
    K_list:      list,
) -> dict:
    """
    Compute Pearson, correlation ratio, Theil's U, and combined association
    matrices for real and synthetic data, and return Frobenius / relative
    Frobenius scalars for each.

    Returns dict with 8 scalar metrics.
    """
    metrics = {}

    # 1. Pearson
    P_real = _pearson_matrix(X_real_cont)
    P_syn  = _pearson_matrix(X_syn_cont)
    metrics.update(_matrix_metrics(P_real, P_syn, 'pearson'))

    # 2. Correlation ratio
    E_real = _correlation_ratio_matrix(X_real_cat, X_real_cont, K_list)
    E_syn  = _correlation_ratio_matrix(X_syn_cat,  X_syn_cont,  K_list)
    metrics.update(_matrix_metrics(E_real, E_syn, 'correlation_ratio'))

    # 3. Theil's U
    U_real = _theils_u_matrix(X_real_cat, K_list)
    U_syn  = _theils_u_matrix(X_syn_cat,  K_list)
    metrics.update(_matrix_metrics(U_real, U_syn, 'theils_u'))

    # 4. Combined association
    C_real = _combined_association_matrix(X_real_cont, X_real_cat, K_list)
    C_syn  = _combined_association_matrix(X_syn_cont,  X_syn_cat,  K_list)
    metrics.update(_matrix_metrics(C_real, C_syn, 'combined_assoc'))

    return metrics


# ============================================================================
# Public function: save association heatmaps
# ============================================================================

def create_association_plots(
    X_real_cont: np.ndarray,
    X_real_cat:  np.ndarray,
    X_syn_cont:  np.ndarray,
    X_syn_cat:   np.ndarray,
    K_list:      list,
    output_dir:  str,
    continuous_feature_names: list = None,
    categorical_feature_names: list = None,
):
    """
    Save 12 heatmap PNGs (3 per matrix × 4 matrices) to output_dir.
    """
    d_cont = X_real_cont.shape[1]
    d_cat  = X_real_cat.shape[1]

    if continuous_feature_names is None:
        continuous_feature_names  = [f'cont_{j}' for j in range(d_cont)]
    if categorical_feature_names is None:
        categorical_feature_names = [f'cat_{j}' for j in range(d_cat)]

    all_names = continuous_feature_names + categorical_feature_names

    # 1. Pearson
    P_real = _pearson_matrix(X_real_cont)
    P_syn  = _pearson_matrix(X_syn_cont)
    _save_association_heatmaps(
        P_real, P_syn, output_dir, 'pearson_correlation',
        'Pearson Correlation',
        xlabel='Continuous feature', ylabel='Continuous feature',
        xticklabels=continuous_feature_names,
        yticklabels=continuous_feature_names,
        vmin=-1.0, vmax=1.0,
    )

    # 2. Correlation ratio
    E_real = _correlation_ratio_matrix(X_real_cat, X_real_cont, K_list)
    E_syn  = _correlation_ratio_matrix(X_syn_cat,  X_syn_cont,  K_list)
    _save_association_heatmaps(
        E_real, E_syn, output_dir, 'correlation_ratio',
        'Correlation Ratio η²',
        xlabel='Continuous feature', ylabel='Categorical feature',
        xticklabels=continuous_feature_names,
        yticklabels=categorical_feature_names,
        vmin=0.0, vmax=1.0,
    )

    # 3. Theil's U
    U_real = _theils_u_matrix(X_real_cat, K_list)
    U_syn  = _theils_u_matrix(X_syn_cat,  K_list)
    _save_association_heatmaps(
        U_real, U_syn, output_dir, 'theils_u',
        "Theil's U (symmetrized)",
        xlabel='Categorical feature', ylabel='Categorical feature',
        xticklabels=categorical_feature_names,
        yticklabels=categorical_feature_names,
        vmin=0.0, vmax=1.0,
    )

    # 4. Combined association
    C_real = _combined_association_matrix(X_real_cont, X_real_cat, K_list)
    C_syn  = _combined_association_matrix(X_syn_cont,  X_syn_cat,  K_list)
    _save_association_heatmaps(
        C_real, C_syn, output_dir, 'combined_association',
        'Combined Association Matrix',
        xlabel='Feature', ylabel='Feature',
        xticklabels=all_names,
        yticklabels=all_names,
        vmin=-1.0, vmax=1.0,
    )
