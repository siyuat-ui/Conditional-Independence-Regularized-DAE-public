"""
Training logic for MaskedDPA.

Loss functions mirror the base DPA trainer but all three losses are
restricted to observed coordinates via the per-sample mask.

  L_cont : energy score on observed continuous coordinates only
  L_cat  : cross-entropy on observed categorical coordinates only
  L_CInd : auditor gap on observed categorical coordinates only

File: src/training/masked_trainer.py
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Dict, Optional

from src.models.masked_dpa import MaskedDPA


# ============================================================================
# Masked energy score loss   (L_cont)
# ============================================================================

def masked_energy_score_loss(
    X_cont: torch.Tensor,       # (batch, d_cont)        true continuous features
    M_cont: torch.Tensor,       # (batch, d_cont)        float binary, 1 = observed
    cont_preds: torch.Tensor,   # (batch, m, d_cont)     m decoder samples
    beta: float = 1.0,
) -> torch.Tensor:
    """
    Energy score loss restricted to observed continuous coordinates.

    For sample i, only the dimensions j where M_{i,j}^cont = 1 contribute.
    The mask is applied element-wise before computing norms.

    L_cont = (1/n) * sum_i [
        (1/m)     * sum_j  || M_i^cont * (X_obs_i - d_j) ||^beta
      - (1/2m(m-1)) * sum_{j!=j'} || M_i^cont * (d_j - d_j') ||^beta
    ]

    where d_j = cont_preds[:, j, :].
    """
    batch, m, d_cont = cont_preds.shape

    # Expand true values and mask to (batch, m, d_cont)
    X_exp  = X_cont.unsqueeze(1).expand_as(cont_preds)    # (batch, m, d_cont)
    M_exp  = M_cont.unsqueeze(1).expand_as(cont_preds)    # (batch, m, d_cont)

    # --- Term 1: E[ || M * (X - d_j) ||^beta ]  ---
    residuals = M_exp * (X_exp - cont_preds)               # (batch, m, d_cont)
    norms_1   = torch.norm(residuals, dim=2)               # (batch, m)
    if beta != 1.0:
        norms_1 = norms_1 ** beta
    term1 = norms_1.mean(dim=1)                            # (batch,)

    # --- Term 2: E[ || M * (d_j - d_j') ||^beta ]  ---
    # All pairs j != j' via broadcasting: (batch, m, 1, d_cont) - (batch, 1, m, d_cont)
    d_a    = cont_preds.unsqueeze(2)                       # (batch, m, 1, d_cont)
    d_b    = cont_preds.unsqueeze(1)                       # (batch, 1, m, d_cont)
    M_pair = M_cont.unsqueeze(1).unsqueeze(1)              # (batch, 1, 1, d_cont)
    diff   = M_pair * (d_a - d_b)                         # (batch, m, m, d_cont)
    norms_2 = torch.norm(diff, dim=3)                      # (batch, m, m)
    if beta != 1.0:
        norms_2 = norms_2 ** beta

    # Zero out diagonal (j == j') and average over off-diagonal pairs
    eye    = torch.eye(m, device=cont_preds.device).unsqueeze(0)  # (1, m, m)
    norms_2 = norms_2 * (1.0 - eye)
    if m > 1:
        term2 = norms_2.sum(dim=(1, 2)) / (m * (m - 1))   # (batch,)
    else:
        term2 = torch.zeros(batch, device=cont_preds.device)

    loss = (term1 - 0.5 * term2).mean()
    return loss


# ============================================================================
# Masked categorical cross-entropy loss   (L_cat)
# ============================================================================

def masked_cat_loss(
    X_cat: torch.Tensor,              # (batch, d_cat)         long, true labels
    M_cat: torch.Tensor,              # (batch, d_cat)         float binary
    cat_logits: List[torch.Tensor],   # list of (batch, K_j)
) -> torch.Tensor:
    """
    Cross-entropy loss restricted to observed categorical coordinates.

    L_cat = -(1/n) * sum_i sum_k M_{i,k}^cat * log d_k^cat(X_{i,k} | z_i)
    """
    total_loss = torch.tensor(0.0, device=X_cat.device)
    d_cat = len(cat_logits)

    for k in range(d_cat):
        # Per-sample CE for variable k, shape (batch,)
        ce_k   = F.cross_entropy(cat_logits[k], X_cat[:, k], reduction='none')
        mask_k = M_cat[:, k]                 # (batch,) float
        total_loss = total_loss + (mask_k * ce_k).mean()

    return total_loss


# ============================================================================
# Masked CI regularization loss   (L_CInd)
# ============================================================================

def masked_cind_loss(
    X_cat: torch.Tensor,                # (batch, d_cat)         long
    M_cat: torch.Tensor,                # (batch, d_cat)         float binary
    theta_logits: List[torch.Tensor],   # list of (batch, K_j)  from q_theta
    psi_logits: List[torch.Tensor],     # list of (batch, K_j)  from q_psi
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Masked CI regularization loss.

    L_CInd = -sup_theta  (1/n) sum_i sum_k M_{i,k}^cat log q_{theta,k}(X_{i,k} | z)
             +sup_psi    (1/n) sum_i sum_k M_{i,k}^cat log q_{psi,k}(X_{i,k} | z, X_cont_obs)

    Returns:
        cind_loss    : scalar  (for the main model — minimised)
        theta_loss   : scalar  (for auditor theta — maximised, returned as negative for .backward())
        psi_loss     : scalar  (for auditor psi   — maximised, returned as negative for .backward())
    """
    d_cat = len(theta_logits)

    theta_ll = torch.tensor(0.0, device=X_cat.device)
    psi_ll   = torch.tensor(0.0, device=X_cat.device)

    for k in range(d_cat):
        mask_k   = M_cat[:, k]
        ce_theta = F.cross_entropy(theta_logits[k], X_cat[:, k], reduction='none')
        ce_psi   = F.cross_entropy(psi_logits[k],   X_cat[:, k], reduction='none')
        theta_ll = theta_ll + (mask_k * ce_theta).mean()
        psi_ll   = psi_ll   + (mask_k * ce_psi).mean()

    # Main model minimises L_CInd = theta_ll - psi_ll
    # (wants q_theta to do well and q_psi to NOT have extra advantage)
    cind_loss  = theta_ll - psi_ll

    # Auditor training: each auditor maximises its own log-likelihood
    # i.e. minimises CE -> we return the positive CE as the loss to .backward()
    theta_loss = theta_ll   # minimise to maximise log-likelihood
    psi_loss   = psi_ll     # minimise to maximise log-likelihood

    return cind_loss, theta_loss, psi_loss


# ============================================================================
# MaskedTrainer
# ============================================================================

class MaskedTrainer:
    """
    Trainer for MaskedDPA.

    Training loop mirrors the base DPA trainer:
      - Auditor phase : update q_theta and q_psi for n_auditor_steps
      - Main phase    : update encoder + decoders with total loss

    Parameters
    ----------
    model           : MaskedDPA
    device          : torch.device
    learning_rate   : float
    auditor_lr      : float
    beta            : float         energy score exponent (default 1.0)
    lambda_cont     : float         weight for L_cont
    lambda_cat      : float         weight for L_cat
    lambda_cind     : float         weight for L_CInd
    n_auditor_steps : int           auditor gradient steps per main step
    grad_clip       : float         gradient clipping norm
    m_samples       : int           number of epsilon samples for energy score
    """

    def __init__(
        self,
        model: MaskedDPA,
        device: torch.device,
        learning_rate: float = 1e-3,
        auditor_lr: float = 1e-3,
        beta: float = 1.0,
        lambda_cont: float = 1.0,
        lambda_cat: float = 1.0,
        lambda_cind: float = 1.0,
        n_auditor_steps: int = 5,
        grad_clip: float = 5.0,
        m_samples: int = 10,
    ):
        self.model           = model
        self.device          = device
        self.beta            = beta
        self.lambda_cont     = lambda_cont
        self.lambda_cat      = lambda_cat
        self.lambda_cind     = lambda_cind
        self.n_auditor_steps = n_auditor_steps
        self.grad_clip       = grad_clip
        self.m_samples       = m_samples

        # Main optimizer: encoder + both decoders
        main_params = (
            list(model.encoder.parameters())
            + list(model.cont_decoder.parameters())
            + list(model.cat_decoder.parameters())
        )
        self.optimizer_main = torch.optim.Adam(main_params, lr=learning_rate)

        # Auditor optimizers (separate, maximise their own log-likelihoods)
        self.optimizer_theta = torch.optim.Adam(
            model.auditor_theta.parameters(), lr=auditor_lr
        )
        self.optimizer_psi = torch.optim.Adam(
            model.auditor_psi.parameters(), lr=auditor_lr
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _sample_epsilons(self, batch_size: int) -> torch.Tensor:
        """Sample epsilon ~ N(0, I), shape (batch, m, d_epsilon)."""
        return torch.randn(
            batch_size, self.m_samples, self.model.d_epsilon,
            device=self.device,
        )

    def _split_mask(
        self, M: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Split full mask M into M_cont and M_cat."""
        d_cont = self.model.d_cont
        return M[:, :d_cont], M[:, d_cont:]

    # ------------------------------------------------------------------
    # Single batch step
    # ------------------------------------------------------------------

    def _forward(
        self,
        X_cont_obs: torch.Tensor,
        X_cat_masked: torch.Tensor,
        M: torch.Tensor,
        X_cont: torch.Tensor,
        X_cat: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward + loss computation.

        Returns dict of individual losses and the total main loss.
        """
        epsilons = self._sample_epsilons(X_cont.shape[0])

        _, cont_preds, cat_logits, theta_logits, psi_logits = self.model(
            X_cont_obs, X_cat_masked, M, epsilons
        )

        M_cont, M_cat = self._split_mask(M)

        loss_cont = masked_energy_score_loss(X_cont, M_cont, cont_preds, self.beta)
        loss_cat  = masked_cat_loss(X_cat, M_cat, cat_logits)
        cind_loss, theta_loss, psi_loss = masked_cind_loss(
            X_cat, M_cat, theta_logits, psi_logits
        )

        total_loss = (
            self.lambda_cont * loss_cont
            + self.lambda_cat  * loss_cat
            + self.lambda_cind * cind_loss
        )

        return {
            'total': total_loss,
            'cont':  loss_cont,
            'cat':   loss_cat,
            'cind':  cind_loss,
            'theta': theta_loss,
            'psi':   psi_loss,
        }

    def train_step(
        self,
        X_cont_obs: torch.Tensor,
        X_cat_masked: torch.Tensor,
        M: torch.Tensor,
        X_cont: torch.Tensor,
        X_cat: torch.Tensor,
    ) -> Dict[str, float]:
        """
        One training step (auditor phase + main phase).

        Returns scalar loss values for logging.
        """
        self.model.train()

        # ----------------------------------------------------------------
        # Auditor phase: update q_theta and q_psi
        # (encoder is frozen — latent z is detached inside auditor inputs)
        # ----------------------------------------------------------------
        for _ in range(self.n_auditor_steps):
            with torch.no_grad():
                z = self.model.encode(X_cont_obs, X_cat_masked, M)

            M_cont, M_cat = self._split_mask(M)

            # q_theta update
            self.optimizer_theta.zero_grad()
            theta_logits = self.model.auditor_theta(z.detach())
            _, theta_loss, _ = masked_cind_loss(
                X_cat, M_cat, theta_logits,
                self.model.auditor_psi(z.detach(), X_cont_obs)
            )
            theta_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.auditor_theta.parameters(), self.grad_clip
            )
            self.optimizer_theta.step()

            # q_psi update
            self.optimizer_psi.zero_grad()
            psi_logits = self.model.auditor_psi(z.detach(), X_cont_obs)
            _, _, psi_loss = masked_cind_loss(
                X_cat, M_cat,
                self.model.auditor_theta(z.detach()),
                psi_logits,
            )
            psi_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.auditor_psi.parameters(), self.grad_clip
            )
            self.optimizer_psi.step()

        # ----------------------------------------------------------------
        # Main phase: update encoder + decoders
        # ----------------------------------------------------------------
        self.optimizer_main.zero_grad()
        losses = self._forward(X_cont_obs, X_cat_masked, M, X_cont, X_cat)
        losses['total'].backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.model.encoder.parameters())
            + list(self.model.cont_decoder.parameters())
            + list(self.model.cat_decoder.parameters()),
            self.grad_clip,
        )
        self.optimizer_main.step()

        return {k: v.item() for k, v in losses.items()}

    # ------------------------------------------------------------------
    # Full training loop
    # ------------------------------------------------------------------

    def train(
        self,
        X_cont_obs: torch.Tensor,    # (n, d_cont)   full dataset, mean-imputed
        X_cat_masked: torch.Tensor,  # (n, d_cat)    full dataset, MASK tokens applied
        M: torch.Tensor,             # (n, d_cont+d_cat) fixed mask for entire experiment
        X_cont: torch.Tensor,        # (n, d_cont)   true continuous features
        X_cat: torch.Tensor,         # (n, d_cat)    true categorical labels
        n_epochs: int,
        batch_size: int,
        patience: int = 20,
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        """
        Full training loop with early stopping on total training loss.

        Returns history dict with per-epoch mean losses.
        """
        n = X_cont_obs.shape[0]
        history: Dict[str, List[float]] = {
            'total': [], 'cont': [], 'cat': [], 'cind': []
        }

        best_loss  = float('inf')
        patience_counter = 0
        best_state = None

        for epoch in range(n_epochs):
            # Shuffle indices
            perm = torch.randperm(n, device=self.device)

            epoch_losses: Dict[str, List[float]] = {
                'total': [], 'cont': [], 'cat': [], 'cind': []
            }

            for start in range(0, n, batch_size):
                idx = perm[start: start + batch_size]

                step_losses = self.train_step(
                    X_cont_obs[idx],
                    X_cat_masked[idx],
                    M[idx],
                    X_cont[idx],
                    X_cat[idx],
                )
                for k in epoch_losses:
                    epoch_losses[k].append(step_losses[k])

            mean_losses = {k: float(np.mean(v)) for k, v in epoch_losses.items()}
            for k in history:
                history[k].append(mean_losses[k])

            if verbose and (epoch + 1) % 10 == 0:
                print(
                    f"  Epoch {epoch+1:4d}/{n_epochs} | "
                    f"total={mean_losses['total']:.4f}  "
                    f"cont={mean_losses['cont']:.4f}  "
                    f"cat={mean_losses['cat']:.4f}  "
                    f"cind={mean_losses['cind']:.4f}"
                )

            # Early stopping on total loss
            if mean_losses['total'] < best_loss:
                best_loss = mean_losses['total']
                patience_counter = 0
                best_state = {
                    k: v.cpu().clone()
                    for k, v in self.model.state_dict().items()
                }
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    if verbose:
                        print(f"  Early stopping at epoch {epoch+1}.")
                    break

        # Restore best weights
        if best_state is not None:
            self.model.load_state_dict(
                {k: v.to(self.device) for k, v in best_state.items()}
            )

        return history
