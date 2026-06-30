"""
Trainer for vanilla Autoencoder.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import json


class AETrainer:
    """Trainer for vanilla autoencoder."""
    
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
            Autoencoder model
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
        
        # Loss function (MSE)
        self.criterion = nn.MSELoss()
        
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
            'val_loss': []
        }
    
    def train_epoch(self, X: torch.Tensor) -> float:
        """Train for one epoch."""
        self.model.train()
        
        n_samples = len(X)
        batch_size = self.config.training.batch_size
        
        # Shuffle data
        indices = torch.randperm(n_samples, device=self.device)
        
        epoch_loss = 0.0
        n_batches = 0
        
        for i in range(0, n_samples, batch_size):
            batch_indices = indices[i:i + batch_size]
            X_batch = X[batch_indices]
            
            self.optimizer.zero_grad()
            
            # Forward pass
            if self.use_amp:
                from torch.cuda.amp import autocast
                with autocast():
                    X_recon, _ = self.model(X_batch)
                    loss = self.criterion(X_recon, X_batch)
                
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
                X_recon, _ = self.model(X_batch)
                loss = self.criterion(X_recon, X_batch)
                
                # Backward
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.grad_clip
                )
                self.optimizer.step()
            
            epoch_loss += loss.item()
            n_batches += 1
        
        return epoch_loss / n_batches
    
    def validate(self, X: torch.Tensor) -> float:
        """Validate on data."""
        self.model.eval()
        
        with torch.no_grad():
            X_recon, _ = self.model(X)
            loss = self.criterion(X_recon, X)
        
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
        print("\nTraining Vanilla Autoencoder...")
        print(f"  Input dimension: {self.model.d_input}")
        print(f"  Latent dimension: {self.model.d_latent}")
        print(f"  Training samples: {len(X_train)}")
        print()
        
        # Use training data for validation if not provided
        if X_val is None:
            X_val = X_train
        
        for epoch in range(self.config.training.n_epochs):
            # Train
            train_loss = self.train_epoch(X_train)
            
            # Validate
            val_loss = self.validate(X_val)
            
            # Record history
            self.history['loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            
            # Report
            if (epoch + 1) % self.config.training.report_interval == 0:
                print(f"Epoch {epoch + 1}/{self.config.training.n_epochs}")
                print(f"  Train Loss: {train_loss:.6f}")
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