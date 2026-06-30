"""
Trainer for Split Decoder DPA with optional Conditional Independence Regularization.

CORRECTED VERSION - Fixes:
1. No detach in compute_ci_loss (gradients must flow to encoder during main update)
2. Detach only during auditor training (encoder frozen)
3. Theta and Psi computed at same time as CInd
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple, Dict, List, Optional
from torch.cuda.amp import autocast, GradScaler
from pathlib import Path
import time

from ..models.split_decoder_dpa import SplitDecoderDPA
from ..utils.helpers import move_to_device, format_time


class SplitDecoderTrainer:
    """Trainer for Split Decoder DPA."""
    
    def __init__(
        self,
        model: SplitDecoderDPA,
        device: torch.device,
        learning_rate: float = 0.001,
        auditor_lr: float = 0.001,
        beta: float = 1.0,
        lambda_cont: float = 0.12,
        lambda_cat: float = 0.08,
        lambda_cind: float = 0.8,
        m_diversity: int = 100,
        n_auditor_steps: int = 200,
        grad_clip: float = 5.0,
        separate_grad_clip: bool = False,
        patience: int = 20,
        min_delta: float = 0.0001
    ):
        """
        Initialize trainer.
        
        Parameters:
        -----------
        model : SplitDecoderDPA
            Model to train
        device : torch.device
            Device to train on
        learning_rate : float
            Learning rate for main model
        auditor_lr : float
            Learning rate for auditor networks
        beta : float
            Beta parameter for energy score
        lambda_cont : float
            Weight for continuous loss
        lambda_cat : float
            Weight for categorical loss
        lambda_cind : float
            Weight for conditional independence loss
        m_diversity : int
            Number of diversity samples for energy score
        n_auditor_steps : int
            Number of auditor update steps per main update
        grad_clip : float
            Gradient clipping threshold
        separate_grad_clip : bool
            If True, clip encoder, decoder_cont and decoder_cat independently.
            If False (default), clip all parameters jointly (direction-preserving).
        patience : int
            Early stopping patience
        min_delta : float
            Minimum improvement for early stopping
        """
        self.model = model
        self.device = device
        self.beta = beta
        self.lambda_cont = lambda_cont
        self.lambda_cat = lambda_cat
        self.lambda_cind = lambda_cind
        self.m_diversity = m_diversity
        self.n_auditor_steps = n_auditor_steps
        self.grad_clip = grad_clip
        self.separate_grad_clip = separate_grad_clip
        self.patience = patience
        self.min_delta = min_delta
        
        # Optimizers
        self.optimizer_main = optim.Adam(
            list(model.encoder.parameters()) + 
            list(model.decoder_cont.parameters()) + 
            list(model.decoder_cat.parameters()),
            lr=learning_rate
        )
        
        # Optimizers for auditors (if using CI regularization)
        if model.use_ci_regularization:
            self.optimizer_theta = optim.Adam(
                model.auditor_theta.parameters(), lr=auditor_lr
            )
            self.optimizer_psi = optim.Adam(
                model.auditor_psi.parameters(), lr=auditor_lr
            )
        else:
            self.optimizer_theta = None
            self.optimizer_psi = None
        
        # Training history
        self.history = {
            'loss_total': [],
            'loss_cont': [],
            'loss_cat': [],
            'loss_cind': [],
            'loss_theta': [],
            'loss_psi': []
        }

        # Mixed precision training
        self.use_amp = device.type == 'cuda'  # Only use AMP on CUDA
        if self.use_amp:
            self.scaler_main = GradScaler()
            if model.use_ci_regularization:
                self.scaler_theta = GradScaler()
                self.scaler_psi = GradScaler()
        else:
            self.scaler_main = None
            self.scaler_theta = None
            self.scaler_psi = None
            
        # Early stopping
        self.best_loss = float('inf')
        self.patience_counter = 0
        self.should_stop = False
    
    def compute_continuous_loss(
        self,
        X_cont: torch.Tensor,
        latent: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute energy score loss for continuous variables.
        
        L_cont = E[||X_cont - d_cont(e(X), ε)||^β] - 0.5 * E[||d_cont(e(X), ε) - d_cont(e(X), ε')||^β]
        """
        batch_size = X_cont.shape[0]
        
        # Expand latent for diversity sampling
        latent_expanded = latent.unsqueeze(1).expand(-1, self.m_diversity, -1)
        
        # Generate diverse samples
        epsilon = torch.randn(batch_size, self.m_diversity, 
                            self.model.decoder_cont.d_epsilon, 
                            device=self.device)
        X_cont_pred = self.model.decoder_cont(latent_expanded, epsilon)
        
        # First term: E[||X_cont - d_cont||^β]
        X_cont_expanded = X_cont.unsqueeze(1).expand(-1, self.m_diversity, -1)
        diff1 = torch.norm(X_cont_expanded - X_cont_pred, p=2, dim=2) ** self.beta
        term1 = diff1.mean()
        
        # Second term: E[||d_cont - d_cont'||^β]
        # Compute pairwise differences
        X_cont_pred_i = X_cont_pred.unsqueeze(2)  # (batch, m, 1, d_cont)
        X_cont_pred_j = X_cont_pred.unsqueeze(1)  # (batch, 1, m, d_cont)
        diff2 = torch.norm(X_cont_pred_i - X_cont_pred_j, p=2, dim=3) ** self.beta
        
        # Average over all pairs (excluding diagonal)
        mask = ~torch.eye(self.m_diversity, dtype=torch.bool, device=self.device)
        term2 = diff2[:, mask].mean()
        
        loss = term1 - 0.5 * term2
        return loss
    
    def compute_categorical_loss(
        self,
        X_cat: torch.Tensor,
        latent: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute cross-entropy loss for categorical variables.
        
        L_cat = -E[log d_cat(X_cat | e(X))]
        """
        logits_list = self.model.decoder_cat(latent)
        
        loss = 0
        for j in range(self.model.d_cat):
            loss += nn.functional.cross_entropy(logits_list[j], X_cat[:, j])
        
        return loss / self.model.d_cat
    
    def compute_ci_loss_with_components(
        self,
        X_cont: torch.Tensor,
        X_cat: torch.Tensor,
        latent: torch.Tensor
    ) -> Tuple[torch.Tensor, float, float]:
        """
        Compute conditional independence loss with components.
        
        L_CInd = theta_loss - psi_loss
        
        CRITICAL: latent is NOT detached here! We WANT gradients to flow back
        through the auditors to the encoder during main network update.
        This is how the encoder learns to achieve conditional independence.
        
        Returns:
        --------
        loss_cind : torch.Tensor
            CI loss (with gradients)
        loss_theta : float
            Theta component (for logging)
        loss_psi : float
            Psi component (for logging)
        """
        # Compute theta loss: -log q_θ(X_cat | e(X))
        # NO DETACH - gradients must flow to encoder!
        logits_theta = self.model.auditor_theta(latent)
        theta_loss = 0
        for j in range(self.model.d_cat):
            theta_loss += nn.functional.cross_entropy(logits_theta[j], X_cat[:, j])
        theta_loss = theta_loss / self.model.d_cat
        
        # Compute psi loss: -log q_ψ(X_cat | e(X), X_cont)
        # NO DETACH - gradients must flow to encoder!
        x_psi = torch.cat([latent, X_cont], dim=1)
        logits_psi = self.model.auditor_psi(x_psi)
        psi_loss = 0
        for j in range(self.model.d_cat):
            psi_loss += nn.functional.cross_entropy(logits_psi[j], X_cat[:, j])
        psi_loss = psi_loss / self.model.d_cat
        
        # CI loss = theta - psi
        # When this approaches 0, X_cont doesn't help predict X_cat beyond e(X)
        loss_cind = theta_loss - psi_loss
        
        return loss_cind, theta_loss.item(), psi_loss.item()
    
    def train_auditors(
        self,
        X_cont: torch.Tensor,
        X_cat: torch.Tensor,
        latent: torch.Tensor
    ) -> Tuple[float, float]:
        """
        Train auditor networks to maximize log probabilities.
        
        During auditor training, the encoder is FROZEN (latent is detached).
        """
        # DETACH here - freeze encoder during auditor training
        latent_detached = latent.detach()
        
        theta_losses = []
        psi_losses = []
        
        for _ in range(self.n_auditor_steps):
            # Train q_θ to maximize log q_θ(X_cat | e(X))
            # i.e., minimize cross-entropy
            self.optimizer_theta.zero_grad()
            
            if self.use_amp:
                with autocast():
                    logits_theta = self.model.auditor_theta(latent_detached)
                    loss_theta = 0
                    for j in range(self.model.d_cat):
                        loss_theta += nn.functional.cross_entropy(logits_theta[j], X_cat[:, j])
                    loss_theta = loss_theta / self.model.d_cat
                
                self.scaler_theta.scale(loss_theta).backward()
                self.scaler_theta.unscale_(self.optimizer_theta)
                torch.nn.utils.clip_grad_norm_(
                    self.model.auditor_theta.parameters(), 
                    self.grad_clip
                )
                self.scaler_theta.step(self.optimizer_theta)
                self.scaler_theta.update()
            else:
                logits_theta = self.model.auditor_theta(latent_detached)
                loss_theta = 0
                for j in range(self.model.d_cat):
                    loss_theta += nn.functional.cross_entropy(logits_theta[j], X_cat[:, j])
                loss_theta = loss_theta / self.model.d_cat
                
                loss_theta.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.auditor_theta.parameters(), 
                    self.grad_clip
                )
                self.optimizer_theta.step()
            
            theta_losses.append(loss_theta.item())
            
            # Train q_ψ to maximize log q_ψ(X_cat | e(X), X_cont)
            # i.e., minimize cross-entropy
            self.optimizer_psi.zero_grad()
            
            if self.use_amp:
                with autocast():
                    x_psi = torch.cat([latent_detached, X_cont], dim=1)
                    logits_psi = self.model.auditor_psi(x_psi)
                    loss_psi = 0
                    for j in range(self.model.d_cat):
                        loss_psi += nn.functional.cross_entropy(logits_psi[j], X_cat[:, j])
                    loss_psi = loss_psi / self.model.d_cat
                
                self.scaler_psi.scale(loss_psi).backward()
                self.scaler_psi.unscale_(self.optimizer_psi)
                torch.nn.utils.clip_grad_norm_(
                    self.model.auditor_psi.parameters(), 
                    self.grad_clip
                )
                self.scaler_psi.step(self.optimizer_psi)
                self.scaler_psi.update()
            else:
                x_psi = torch.cat([latent_detached, X_cont], dim=1)
                logits_psi = self.model.auditor_psi(x_psi)
                loss_psi = 0
                for j in range(self.model.d_cat):
                    loss_psi += nn.functional.cross_entropy(logits_psi[j], X_cat[:, j])
                loss_psi = loss_psi / self.model.d_cat
                
                loss_psi.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.auditor_psi.parameters(), 
                    self.grad_clip
                )
                self.optimizer_psi.step()
            
            psi_losses.append(loss_psi.item())
        
        return np.mean(theta_losses), np.mean(psi_losses)
    
    def train_step(
        self,
        X_cont: torch.Tensor,
        X_cat: torch.Tensor
    ) -> Dict[str, float]:
        """Single training step."""

        # DEVICE CHECK (only log first batch)
        if not hasattr(self, '_device_checked'):
            print(f"  [Training] Batch device: X_cont={X_cont.device}, X_cat={X_cat.device}")
            self._device_checked = True

        # Forward pass
        latent = self.model.encode(X_cont, X_cat)
        
        # Train auditors first (if using CI regularization)
        if self.model.use_ci_regularization and self.lambda_cind > 0:
            # Train auditors but don't use their losses for reporting
            # (they'll be recomputed after training for consistency)
            _ = self.train_auditors(X_cont, X_cat, latent)
        
        # Compute losses for main model (with mixed precision)
        if self.use_amp:
            with autocast():
                loss_cont = self.compute_continuous_loss(X_cont, latent)
                loss_cat = self.compute_categorical_loss(X_cat, latent)
                
                if self.model.use_ci_regularization and self.lambda_cind > 0:
                    loss_cind, loss_theta, loss_psi = self.compute_ci_loss_with_components(
                        X_cont, X_cat, latent
                    )
                else:
                    loss_cind = torch.tensor(0.0, device=self.device)
                    loss_theta, loss_psi = 0.0, 0.0
                
                # Total loss
                loss_total = (
                    self.lambda_cont * loss_cont + 
                    self.lambda_cat * loss_cat + 
                    self.lambda_cind * loss_cind
                )
            
            # Backward pass with gradient scaling
            self.optimizer_main.zero_grad()
            self.scaler_main.scale(loss_total).backward()
            self.scaler_main.unscale_(self.optimizer_main)
            if self.separate_grad_clip:
                torch.nn.utils.clip_grad_norm_(
                    self.model.encoder.parameters(), self.grad_clip)
                torch.nn.utils.clip_grad_norm_(
                    self.model.decoder_cont.parameters(), self.grad_clip)
                torch.nn.utils.clip_grad_norm_(
                    self.model.decoder_cat.parameters(), self.grad_clip)
            else:
                torch.nn.utils.clip_grad_norm_(
                    list(self.model.encoder.parameters()) +
                    list(self.model.decoder_cont.parameters()) +
                    list(self.model.decoder_cat.parameters()),
                    self.grad_clip
                )
            self.scaler_main.step(self.optimizer_main)
            self.scaler_main.update()
        else:
            # Original non-AMP path
            loss_cont = self.compute_continuous_loss(X_cont, latent)
            loss_cat = self.compute_categorical_loss(X_cat, latent)
            
            if self.model.use_ci_regularization and self.lambda_cind > 0:
                loss_cind, loss_theta, loss_psi = self.compute_ci_loss_with_components(
                    X_cont, X_cat, latent
                )
            else:
                loss_cind = torch.tensor(0.0, device=self.device)
                loss_theta, loss_psi = 0.0, 0.0
            
            # Total loss
            loss_total = (
                self.lambda_cont * loss_cont + 
                self.lambda_cat * loss_cat + 
                self.lambda_cind * loss_cind
            )
            
            # Backward pass for main model
            self.optimizer_main.zero_grad()
            loss_total.backward()
            if self.separate_grad_clip:
                torch.nn.utils.clip_grad_norm_(
                    self.model.encoder.parameters(), self.grad_clip)
                torch.nn.utils.clip_grad_norm_(
                    self.model.decoder_cont.parameters(), self.grad_clip)
                torch.nn.utils.clip_grad_norm_(
                    self.model.decoder_cat.parameters(), self.grad_clip)
            else:
                torch.nn.utils.clip_grad_norm_(
                    list(self.model.encoder.parameters()) +
                    list(self.model.decoder_cont.parameters()) +
                    list(self.model.decoder_cat.parameters()),
                    self.grad_clip
                )
            self.optimizer_main.step()
        
        return {
            'loss_total': loss_total.item(),
            'loss_cont': loss_cont.item(),
            'loss_cat': loss_cat.item(),
            'loss_cind': loss_cind.item() if isinstance(loss_cind, torch.Tensor) else loss_cind,
            'loss_theta': loss_theta,
            'loss_psi': loss_psi
        }
    
    def train_epoch(
        self,
        X_cont: torch.Tensor,
        X_cat: torch.Tensor,
        batch_size: int
    ) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        n_samples = X_cont.shape[0]
        indices = torch.randperm(n_samples, device=X_cont.device)
        
        epoch_losses = {
            'loss_total': [],
            'loss_cont': [],
            'loss_cat': [],
            'loss_cind': [],
            'loss_theta': [],
            'loss_psi': []
        }
        
        for i in range(0, n_samples, batch_size):
            batch_indices = indices[i:min(i + batch_size, n_samples)]
            
            X_cont_batch = X_cont[batch_indices]
            X_cat_batch = X_cat[batch_indices]
            
            losses = self.train_step(X_cont_batch, X_cat_batch)
            
            for key, value in losses.items():
                epoch_losses[key].append(value)
        
        # Average losses
        return {key: np.mean(values) for key, values in epoch_losses.items()}
    
    def fit(
        self,
        X_cont: torch.Tensor,
        X_cat: torch.Tensor,
        n_epochs: int,
        batch_size: int,
        report_interval: int = 20
    ) -> Dict[str, List[float]]:
        """
        Train the model.
        
        Returns:
        --------
        history : Dict[str, List[float]]
            Training history
        """

        print("Starting training...")
        print(f"  Method: {'CI-Regularized' if self.model.use_ci_regularization else 'Split-No-CI'}")
        print(f"  Epochs: {n_epochs}")
        print(f"  Batch size: {batch_size}")

        # ADD DEVICE DEBUGGING:
        print(f"  Device: {self.device}")
        print(f"  Model device: {next(self.model.parameters()).device}")
        print(f"  Data device: X_cont={X_cont.device}, X_cat={X_cat.device}")
        if self.device.type == 'cuda':
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
            print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

        print(f"  lambda_cont: {self.lambda_cont:.4f}")
        print(f"  lambda_cat: {self.lambda_cat:.4f}")
        print(f"  lambda_cind: {self.lambda_cind:.4f}")
        if self.model.use_ci_regularization:
            print(f"  n_auditor_steps: {self.n_auditor_steps}")
        print()

        start_time = time.time()
        
        for epoch in range(n_epochs):
            epoch_start = time.time()
            
            # Train for one epoch
            losses = self.train_epoch(X_cont, X_cat, batch_size)
            
            # Update history
            for key, value in losses.items():
                self.history[key].append(value)
            
            # Check early stopping
            current_loss = losses['loss_total']
            if current_loss < self.best_loss - self.min_delta:
                self.best_loss = current_loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            if self.patience_counter >= self.patience:
                print(f"\nEarly stopping at epoch {epoch + 1}")
                self.should_stop = True
            
            # Report progress
            if (epoch + 1) % report_interval == 0 or epoch == 0 or self.should_stop:
                epoch_time = time.time() - epoch_start
                elapsed = time.time() - start_time
                
                print(f"Epoch {epoch + 1}/{n_epochs} ({format_time(epoch_time)}):")
                print(f"  Total: {losses['loss_total']:.6f}")
                print(f"  Cont:  {losses['loss_cont']:.6f}")
                print(f"  Cat:   {losses['loss_cat']:.6f}")
                if self.model.use_ci_regularization:
                    print(f"  CInd:  {losses['loss_cind']:.6f}")
                    print(f"  Theta: {losses['loss_theta']:.6f}")
                    print(f"  Psi:   {losses['loss_psi']:.6f}")
                    # Verify CInd = Theta - Psi
                    diff = abs(losses['loss_cind'] - (losses['loss_theta'] - losses['loss_psi']))
                    if diff > 1e-5:
                        print(f"  WARNING: CInd != Theta - Psi (diff = {diff:.6f})")
                print(f"  Patience: {self.patience_counter}/{self.patience}")
                print()
            
            if self.should_stop:
                break
        
        total_time = time.time() - start_time
        print(f"Training completed in {format_time(total_time)}")
        print(f"Best loss: {self.best_loss:.6f}")
        print()
        
        return self.history
    
    def generate(
        self,
        X_cont_ref: torch.Tensor,
        X_cat_ref: torch.Tensor,
        n_generate_per_sample: int = 1
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate synthetic samples.
        
        Parameters:
        -----------
        X_cont_ref : torch.Tensor
            Reference continuous features
        X_cat_ref : torch.Tensor
            Reference categorical features
        n_generate_per_sample : int
            Number of samples to generate per reference sample
        
        Returns:
        --------
        X_cont_gen : torch.Tensor
            Generated continuous features
        X_cat_gen : torch.Tensor
            Generated categorical features
        """
        self.model.eval()
        
        with torch.no_grad():
            # Encode reference data
            latent = self.model.encode(X_cont_ref, X_cat_ref)
            
            if n_generate_per_sample > 1:
                # Expand latent for multiple generations per sample
                latent = latent.unsqueeze(1).expand(-1, n_generate_per_sample, -1)
                latent = latent.reshape(-1, latent.shape[-1])
            
            # Generate continuous features
            X_cont_gen = self.model.decode_continuous(latent)
            
            # Generate categorical features
            X_cat_gen = self.model.sample_categorical(latent)
        
        return X_cont_gen, X_cat_gen
