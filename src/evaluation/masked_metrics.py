"""
Evaluation metrics for the masked DPA experiment.

All metrics are computed ONLY on the unobserved coordinates (M_{i,j} = 0),
measuring how well the model recovers the missing values.

Continuous (per dimension):
  - KS statistic:        ks_2samp between true and predicted values
  - Energy score:        V-statistic energy distance

Categorical (per variable):
  - Accuracy:            fraction of correct predictions (argmax of logits)
  - Brier score:         mean squared error between predicted probabilities
                         and one-hot true labels

Summary scalars (mean across all unobserved dims/variables) are also returned
for easy logging.

File: src/evaluation/masked_metrics.py
"""

import numpy as np
from typing import Dict, List, Tuple
from scipy import stats
from scipy.spatial.distance import cdist


# ============================================================================
# Helpers
# ============================================================================

def _energy_distance_1d(x: np.ndarray, y: np.ndarray) -> float:
    """
    V-statistic energy distance between two 1-D arrays.

    ED(P, Q) = 2 E[|X - Y|] - E[|X - X'|] - E[|Y - Y'|]
    """
    x = x.reshape(-1, 1)
    y = y.reshape(-1, 1)

    cross = np.abs(x - y.T).mean()
    xx    = np.abs(x - x.T).mean()
    yy    = np.abs(y - y.T).mean()
    return float(max(0.0, 2 * cross - xx - yy))


def _brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """
    Multi-class Brier score.

    BS = (1/n) sum_i sum_k (p_{ik} - 1[y_i == k])^2

    Parameters
    ----------
    probs  : (n, K)  predicted probabilities
    labels : (n,)    integer true labels in {0, ..., K-1}
    """
    n, K = probs.shape
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(n), labels] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


# ============================================================================
# Main evaluation function
# ============================================================================

def masked_evaluation_metrics(
    X_cont_true: np.ndarray,       # (n, d_cont)   true continuous features
    X_cat_true: np.ndarray,        # (n, d_cat)    true categorical labels (int)
    X_cont_pred: np.ndarray,       # (n, d_cont)   model's continuous predictions
    cat_probs: List[np.ndarray],   # list of (n, K_j): predicted probabilities per variable
    M_cont: np.ndarray,            # (n, d_cont)   float/int binary, 1 = observed
    M_cat: np.ndarray,             # (n, d_cat)    float/int binary, 1 = observed
    K_list: List[int],
) -> Dict[str, object]:
    """
    Compute per-dimension and summary evaluation metrics on unobserved
    coordinates only (M_{i,j} = 0).

    Parameters
    ----------
    X_cont_true  : (n, d_cont)
    X_cat_true   : (n, d_cat)    integer labels
    X_cont_pred  : (n, d_cont)   point predictions from model
    cat_probs    : list of (n, K_j)  softmax probabilities from cat decoder
    M_cont       : (n, d_cont)   1 = observed, 0 = masked (unobserved)
    M_cat        : (n, d_cat)    1 = observed, 0 = masked (unobserved)
    K_list       : list of K_j values

    Returns
    -------
    metrics : dict with keys
        cont_ks_per_dim          : List[float or None]  length d_cont
        cont_energy_per_dim      : List[float or None]  length d_cont
        cat_accuracy_per_var     : List[float or None]  length d_cat
        cat_brier_per_var        : List[float or None]  length d_cat
        cont_ks_mean             : float   (mean over dims that have unobserved samples)
        cont_energy_mean         : float
        cat_accuracy_mean        : float
        cat_brier_mean           : float
        n_unobserved_cont_per_dim: List[int]
        n_unobserved_cat_per_var : List[int]

    None is stored for a dimension/variable if no sample is unobserved there.
    """
    M_cont = np.asarray(M_cont, dtype=float)
    M_cat  = np.asarray(M_cat,  dtype=float)
    unobs_cont = (M_cont == 0)   # (n, d_cont) bool
    unobs_cat  = (M_cat  == 0)   # (n, d_cat)  bool

    d_cont = X_cont_true.shape[1]
    d_cat  = X_cat_true.shape[1]

    # ----------------------------------------------------------------
    # Continuous metrics
    # ----------------------------------------------------------------
    cont_ks_per_dim     = []
    cont_energy_per_dim = []
    n_unobs_cont        = []

    for j in range(d_cont):
        mask_j = unobs_cont[:, j]
        n_j    = int(mask_j.sum())
        n_unobs_cont.append(n_j)

        if n_j < 2:
            cont_ks_per_dim.append(None)
            cont_energy_per_dim.append(None)
            continue

        true_j = X_cont_true[mask_j, j]
        pred_j = X_cont_pred[mask_j, j]

        ks_stat, _ = stats.ks_2samp(true_j, pred_j)
        cont_ks_per_dim.append(float(ks_stat))
        cont_energy_per_dim.append(_energy_distance_1d(true_j, pred_j))

    # ----------------------------------------------------------------
    # Categorical metrics
    # ----------------------------------------------------------------
    cat_accuracy_per_var = []
    cat_brier_per_var    = []
    n_unobs_cat          = []

    for k in range(d_cat):
        mask_k = unobs_cat[:, k]
        n_k    = int(mask_k.sum())
        n_unobs_cat.append(n_k)

        if n_k == 0:
            cat_accuracy_per_var.append(None)
            cat_brier_per_var.append(None)
            continue

        true_k  = X_cat_true[mask_k, k]          # (n_k,) int
        probs_k = cat_probs[k][mask_k]             # (n_k, K_k)
        pred_k  = np.argmax(probs_k, axis=1)       # (n_k,) int

        accuracy = float(np.mean(pred_k == true_k))
        brier    = _brier_score(probs_k, true_k)

        cat_accuracy_per_var.append(accuracy)
        cat_brier_per_var.append(brier)

    # ----------------------------------------------------------------
    # Summary scalars (mean over dims/vars with valid values)
    # ----------------------------------------------------------------
    def _nanmean(vals: list) -> float:
        valid = [v for v in vals if v is not None]
        return float(np.mean(valid)) if valid else float('nan')

    return {
        'cont_ks_per_dim':           cont_ks_per_dim,
        'cont_energy_per_dim':       cont_energy_per_dim,
        'cat_accuracy_per_var':      cat_accuracy_per_var,
        'cat_brier_per_var':         cat_brier_per_var,
        'cont_ks_mean':              _nanmean(cont_ks_per_dim),
        'cont_energy_mean':          _nanmean(cont_energy_per_dim),
        'cat_accuracy_mean':         _nanmean(cat_accuracy_per_var),
        'cat_brier_mean':            _nanmean(cat_brier_per_var),
        'n_unobserved_cont_per_dim': n_unobs_cont,
        'n_unobserved_cat_per_var':  n_unobs_cat,
    }


# ============================================================================
# Print helper
# ============================================================================

def print_masked_metrics(metrics: Dict[str, object]) -> None:
    """Pretty-print masked evaluation metrics."""
    print("\n" + "=" * 60)
    print("MASKED EVALUATION METRICS  (unobserved coordinates only)")
    print("=" * 60)

    print("\nContinuous Features:")
    print(f"  Mean KS statistic : {metrics['cont_ks_mean']:.6f}")
    print(f"  Mean Energy score : {metrics['cont_energy_mean']:.6f}")
    ks_vals = [
        f"{v:.4f}" if v is not None else "N/A"
        for v in metrics['cont_ks_per_dim']
    ]
    print(f"  Per-dim KS        : [{', '.join(ks_vals)}]")

    print("\nCategorical Features:")
    print(f"  Mean Accuracy     : {metrics['cat_accuracy_mean']:.6f}")
    print(f"  Mean Brier score  : {metrics['cat_brier_mean']:.6f}")
    acc_vals = [
        f"{v:.4f}" if v is not None else "N/A"
        for v in metrics['cat_accuracy_per_var']
    ]
    brier_vals = [
        f"{v:.4f}" if v is not None else "N/A"
        for v in metrics['cat_brier_per_var']
    ]
    print(f"  Per-var Accuracy  : [{', '.join(acc_vals)}]")
    print(f"  Per-var Brier     : [{', '.join(brier_vals)}]")

    print("=" * 60 + "\n")
