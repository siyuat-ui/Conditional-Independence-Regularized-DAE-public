"""
Trainer for Single Decoder DPA (Shen's method).
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple, Dict, List, Optional
from torch.cuda.amp import autocast, GradScaler
from pathlib import Path
import time

from ..models.single_decoder_dpa import SingleDecoderDPA
from ..utils.helpers import move_to_device, format_time


class SingleDecoderTrainer:
    """Trainer for Single Decoder DPA."""
    
    def __init__(
        self,
        model: SingleDecoderDPA,
        device: torch.device,
        learning_rate: float = 0.001,
        beta: float = 1.0,
        m_diversity: int = 100,
        grad_clip: float = 5.0,
        patience: int = 20,
        min_delta: float = 0.0001
    ):
        """
        Initialize trainer.
        
        Parameters:
        -----------
        model : SingleDecoderDPA
            Model to train
        device : torch.device
            Device to train on
        learning_rate : float
            Learning rate
        beta : float
            Beta parameter for energy score
        m_diversity : int
            Number of diversity samples for energy score
        grad_clip : float
            Gradient clipping threshold
        patience : int
            Early stopping patience
        min_delta : float
            Minimum improvement for early stopping
        """
        self.model = model
        self.device = device
        self.beta = beta
        self.m_diversity = m_diversity
        self.grad_clip = grad_clip
        self.patience = patience
        self.min_delta = min_delta
        
        # Optimizer
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        
        # Training history
        self.history = {
            'loss_total': []
        }
        
        # Mixed precision training
        self.use_amp = device.type == 'cuda'  # Only use AMP on CUDA
        if self.use_amp:
            self.scaler = GradScaler()
        else:
            self.scaler = None
        
        # Early stopping
        self.best_loss = float('inf')
        self.patience_counter = 0
        self.should_stop = False
    
    def compute_energy_score_loss(
        self,
        X_combined: torch.Tensor,
        latent: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute energy score loss for all variables (continuous + one-hot categorical).
        
        L = E[||X - d(e(X), ε)||^β] - 0.5 * E[||d(e(X), ε) - d(e(X), ε')||^β]
        """
        batch_size = X_combined.shape[0]
        
        # Expand latent for diversity sampling
        latent_expanded = latent.unsqueeze(1).expand(-1, self.m_diversity, -1)
        
        # Generate diverse samples
        epsilon = torch.randn(batch_size, self.m_diversity, 
                            self.model.decoder.d_epsilon, 
                            device=self.device)
        X_pred = self.model.decoder(latent_expanded, epsilon)
        
        # First term: E[||X - d||^β]
        X_expanded = X_combined.unsqueeze(1).expand(-1, self.m_diversity, -1)
        diff1 = torch.norm(X_expanded - X_pred, p=2, dim=2) ** self.beta
        term1 = diff1.mean()
        
        # Second term: E[||d - d'||^β]
        # Compute pairwise differences
        X_pred_i = X_pred.unsqueeze(2)  # (batch, m, 1, d_total)
        X_pred_j = X_pred.unsqueeze(1)  # (batch, 1, m, d_total)
        diff2 = torch.norm(X_pred_i - X_pred_j, p=2, dim=3) ** self.beta
        
        # Average over all pairs (excluding diagonal)
        mask = ~torch.eye(self.m_diversity, dtype=torch.bool, device=self.device)
        term2 = diff2[:, mask].mean()
        
        loss = term1 - 0.5 * term2
        return loss
    
    def train_step(
        self,
        X_cont: torch.Tensor,
        X_cat: torch.Tensor
    ) -> Dict[str, float]:
        """Single training step."""

        # Add at beginning (after line ~210)
        if not hasattr(self, '_device_checked'):
            print(f"  [Training] Batch device: X_cont={X_cont.device}, X_cat={X_cat.device}")
            self._device_checked = True

        # One-hot encode categorical features
        X_cat_onehot = self.model.one_hot_encode(X_cat)
        
        # Combine continuous and one-hot categorical
        X_combined = torch.cat([X_cont, X_cat_onehot], dim=1)

        if self.use_amp:
            # Mixed precision forward pass
            with autocast():
                latent = self.model.encode(X_cont, X_cat)
                loss_total = self.compute_energy_score_loss(X_combined, latent)

            # Backward pass with gradient scaling
            self.optimizer.zero_grad()
            self.scaler.scale(loss_total).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            # Original non-AMP path
            latent = self.model.encode(X_cont, X_cat)
            loss_total = self.compute_energy_score_loss(X_combined, latent)

            # Backward pass
            self.optimizer.zero_grad()
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

        return {
            'loss_total': loss_total.item()
        }

        if self.use_amp:
            # Mixed precision forward pass
            with autocast():
                latent = self.model.encode(X_cont, X_cat)
                loss_total = self.compute_energy_score_loss(X_combined, latent)
            
            # Backward pass with gradient scaling
            self.optimizer.zero_grad()
            self.scaler.scale(loss_total).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            # Original non-AMP path
            latent = self.model.encode(X_cont, X_cat)
            loss_total = self.compute_energy_score_loss(X_combined, latent)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
        
        return {
            'loss_total': loss_total.item()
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
            'loss_total': []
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
        print(f"  Method: Single Decoder (Shen)")
        print(f"  Epochs: {n_epochs}")
        print(f"  Batch size: {batch_size}")
        print(f"  Beta: {self.beta}")
        print(f"  Diversity samples: {self.m_diversity}")
        print()
        
        print(f"  Device: {self.device}")
        print(f"  Model device: {next(self.model.parameters()).device}")
        print(f"  Data device: X_cont={X_cont.device}, X_cat={X_cat.device}")
        if self.device.type == 'cuda':
            print(f"  GPU: {torch.cuda.get_device_name(0)}")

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
                print(f"  Total Loss: {losses['loss_total']:.6f}")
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
            
            # Generate combined features
            X_combined_pred = self.model.decode(latent)
            
            # Split into continuous and categorical
            X_cont_gen, _ = self.model.split_continuous_categorical(X_combined_pred)
            
            # Convert one-hot to categorical
            X_cat_gen = self.model.decode_to_categorical(X_combined_pred)
        
        return X_cont_gen, X_cat_gen
