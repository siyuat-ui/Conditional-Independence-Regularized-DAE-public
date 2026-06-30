"""
Trainer for vanilla VAE.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import json


class VAETrainer:
    """Trainer for vanilla VAE."""
    
    def __init__(
        self,
        model: nn.Module,
        config,
        device: torch.device
    ):
        """
        Initialize trainer.
        
        Parameters:
        -----------
        model : nn.Module
            VAE model
        config : ExperimentConfig
            Experiment configuration
        device : torch.device
            Device to train on
        """
        self.model = model
        self.config = config
        self.device = device
        
        # Optimizer
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config.training.learning_rate
        )
        
        # Reconstruction loss (MSE)
        self.recon_criterion = nn.MSELoss(reduction='sum')
        
        # Beta for KL weighting
        self.beta = config.training.beta
        
        # Mixed precision training (if CUDA)
        self.use_amp = device.type == 'cuda'
        if self.use_amp:
            from torch.cuda.amp import GradScaler
            self.scaler = GradScaler()
        
        # Early stopping
        self.best_loss = float('inf')
        self.patience_counter = 0
        
        # Training history
        self.history = {
            'loss': [],
            'recon_loss': [],
            'kl_loss': [],
            'val_loss': []
        }
    
    def loss_function(self, x_recon, x, mu, logvar):
        """
        VAE loss = Reconstruction + β * KL divergence.
        
        Parameters:
        -----------
        x_recon : torch.Tensor
            Reconstructed data
        x : torch.Tensor
            Original data
        mu : torch.Tensor
            Mean of latent distribution
        logvar : torch.Tensor
            Log variance of latent distribution
        
        Returns:
        --------
        loss : torch.Tensor
            Total loss
        recon_loss : torch.Tensor
            Reconstruction loss
        kl_loss : torch.Tensor
            KL divergence
        """
        batch_size = x.size(0)
        
        # Reconstruction loss (MSE)
        recon_loss = self.recon_criterion(x_recon, x) / batch_size
        
        # KL divergence: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch_size
        
        # Total loss
        loss = recon_loss + self.beta * kl_loss
        
        return loss, recon_loss, kl_loss
    
    def train_epoch(self, X: torch.Tensor) -> dict:
        """Train for one epoch."""
        self.model.train()
        
        n_samples = len(X)
        batch_size = self.config.training.batch_size
        
        # Shuffle data
        indices = torch.randperm(n_samples, device=self.device)
        
        epoch_loss = 0.0
        epoch_recon_loss = 0.0
        epoch_kl_loss = 0.0
        n_batches = 0
        
        for i in range(0, n_samples, batch_size):
            batch_indices = indices[i:i + batch_size]
            X_batch = X[batch_indices]
            
            self.optimizer.zero_grad()
            
            # Forward pass
            if self.use_amp:
                from torch.cuda.amp import autocast
                with autocast():
                    X_recon, mu, logvar = self.model(X_batch)
                    loss, recon_loss, kl_loss = self.loss_function(
                        X_recon, X_batch, mu, logvar
                    )
                
                # Backward with gradient scaling
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.grad_clip
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                X_recon, mu, logvar = self.model(X_batch)
                loss, recon_loss, kl_loss = self.loss_function(
                    X_recon, X_batch, mu, logvar
                )
                
                # Backward
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.grad_clip
                )
                self.optimizer.step()
            
            epoch_loss += loss.item()
            epoch_recon_loss += recon_loss.item()
            epoch_kl_loss += kl_loss.item()
            n_batches += 1
        
        return {
            'loss': epoch_loss / n_batches,
            'recon_loss': epoch_recon_loss / n_batches,
            'kl_loss': epoch_kl_loss / n_batches
        }
    
    def validate(self, X: torch.Tensor) -> float:
        """Validate on data."""
        self.model.eval()
        
        with torch.no_grad():
            X_recon, mu, logvar = self.model(X)
            loss, _, _ = self.loss_function(X_recon, X, mu, logvar)
        
        return loss.item()
    
    def fit(self, X_train: torch.Tensor, X_val: torch.Tensor = None):
        """
        Train the model.
        
        Parameters:
        -----------
        X_train : torch.Tensor
            Training data (combined continuous + one-hot categorical)
        X_val : torch.Tensor, optional
            Validation data
        """
        print("\nTraining Vanilla VAE...")
        print(f"  Input dimension: {self.model.d_input}")
        print(f"  Latent dimension: {self.model.d_latent}")
        print(f"  Beta (KL weight): {self.beta}")
        print(f"  Training samples: {len(X_train)}")
        print()
        
        # Use training data for validation if not provided
        if X_val is None:
            X_val = X_train
        
        for epoch in range(self.config.training.n_epochs):
            # Train
            train_metrics = self.train_epoch(X_train)
            
            # Validate
            val_loss = self.validate(X_val)
            
            # Record history
            self.history['loss'].append(train_metrics['loss'])
            self.history['recon_loss'].append(train_metrics['recon_loss'])
            self.history['kl_loss'].append(train_metrics['kl_loss'])
            self.history['val_loss'].append(val_loss)
            
            # Report
            if (epoch + 1) % self.config.training.report_interval == 0:
                print(f"Epoch {epoch + 1}/{self.config.training.n_epochs}")
                print(f"  Total Loss: {train_metrics['loss']:.6f}")
                print(f"  Recon Loss: {train_metrics['recon_loss']:.6f}")
                print(f"  KL Loss: {train_metrics['kl_loss']:.6f}")
                print(f"  Val Loss: {val_loss:.6f}")
            
            # Early stopping
            if val_loss < self.best_loss - self.config.training.min_delta:
                self.best_loss = val_loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            if self.patience_counter >= self.config.training.patience:
                print(f"\nEarly stopping at epoch {epoch + 1}")
                break
        
        print(f"\nTraining completed!")
        print(f"  Best validation loss: {self.best_loss:.6f}")
    
    def save_history(self, path: Path):
        """Save training history."""
        with open(path, 'w') as f:
            json.dump(self.history, f, indent=2)