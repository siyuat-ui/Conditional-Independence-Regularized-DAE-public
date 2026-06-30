"""
Split Decoder DPA Model with optional Conditional Independence Regularization.

This model supports:
1. CI-Regularized DPA (lambda_cind > 0, n_auditor_steps > 1)
2. Split Decoder without CI (lambda_cind = 0, n_auditor_steps = 1)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


class MLP(nn.Module):
    """Multi-layer perceptron with configurable architecture."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        activation: str = 'relu',
        use_batch_norm: bool = False,
        dropout: float = 0.0
    ):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            if activation == 'relu':
                layers.append(nn.ReLU())
            elif activation == 'leaky_relu':
                layers.append(nn.LeakyReLU(0.2))
            elif activation == 'tanh':
                layers.append(nn.Tanh())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class Encoder(nn.Module):
    """Encoder network: e(X) -> latent representation."""
    
    def __init__(
        self,
        d_cont: int,
        d_cat: int,
        K_list: List[int],
        embed_dim: int,
        hidden_dims: List[int],
        d_latent: int
    ):
        super().__init__()
        
        self.d_cont = d_cont
        self.d_cat = d_cat
        self.K_list = K_list
        self.embed_dim = embed_dim
        
        # Embedding tables for categorical features
        self.embeddings = nn.ModuleList([
            nn.Embedding(K, embed_dim) for K in K_list
        ])
        
        # Input dimension: continuous + embedded categorical
        input_dim = d_cont + d_cat * embed_dim
        
        # MLP encoder
        self.encoder_net = MLP(input_dim, hidden_dims, d_latent)
    
    def forward(self, X_cont: torch.Tensor, X_cat: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Parameters:
        -----------
        X_cont : torch.Tensor, shape (batch_size, d_cont)
            Continuous features
        X_cat : torch.Tensor, shape (batch_size, d_cat)
            Categorical features (integer encoded)
        
        Returns:
        --------
        latent : torch.Tensor, shape (batch_size, d_latent)
            Latent representation
        """
        # Embed categorical features
        cat_embeds = [self.embeddings[j](X_cat[:, j]) for j in range(self.d_cat)]
        cat_embedded = torch.cat(cat_embeds, dim=1)
        
        # Concatenate with continuous features
        x = torch.cat([X_cont, cat_embedded], dim=1)
        
        # Encode
        latent = self.encoder_net(x)
        return latent


class ContinuousDecoder(nn.Module):
    """Decoder for continuous features: d_cont(e(X), ε) -> X_cont."""
    
    def __init__(
        self,
        d_latent: int,
        d_epsilon: int,
        hidden_dims: List[int],
        d_cont: int
    ):
        super().__init__()
        
        self.d_epsilon = d_epsilon
        
        # Input: latent + noise
        input_dim = d_latent + d_epsilon
        
        self.decoder_net = MLP(input_dim, hidden_dims, d_cont)
    
    def forward(
        self, 
        latent: torch.Tensor, 
        epsilon: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Parameters:
        -----------
        latent : torch.Tensor, shape (batch_size, d_latent) or (batch_size, m, d_latent)
            Latent representation
        epsilon : Optional[torch.Tensor], shape (batch_size, d_epsilon) or (batch_size, m, d_epsilon)
            Noise input (if None, sample from N(0, I))
        
        Returns:
        --------
        X_cont_pred : torch.Tensor, shape (batch_size, d_cont) or (batch_size, m, d_cont)
            Predicted continuous features
        """
        batch_shape = latent.shape[:-1]
        device = latent.device
        
        if epsilon is None:
            epsilon = torch.randn(*batch_shape, self.d_epsilon, device=device)
        
        # Concatenate latent and noise
        x = torch.cat([latent, epsilon], dim=-1)
        
        # Decode
        X_cont_pred = self.decoder_net(x)
        return X_cont_pred


class CategoricalDecoder(nn.Module):
    """Decoder for categorical features: d_cat(e(X)) -> pmf for each categorical."""
    
    def __init__(
        self,
        d_latent: int,
        hidden_dims: List[int],
        K_list: List[int]
    ):
        super().__init__()
        
        self.K_list = K_list
        self.d_cat = len(K_list)
        
        # Separate output head for each categorical variable
        self.decoders = nn.ModuleList([
            MLP(d_latent, hidden_dims, K) for K in K_list
        ])
    
    def forward(self, latent: torch.Tensor) -> List[torch.Tensor]:
        """
        Forward pass.
        
        Parameters:
        -----------
        latent : torch.Tensor, shape (batch_size, d_latent)
            Latent representation
        
        Returns:
        --------
        logits_list : List[torch.Tensor]
            List of logits for each categorical variable
            Each tensor has shape (batch_size, K_j)
        """
        logits_list = [decoder(latent) for decoder in self.decoders]
        return logits_list
    
    def log_prob(
        self, 
        latent: torch.Tensor, 
        X_cat: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute log probability of categorical observations.
        
        Parameters:
        -----------
        latent : torch.Tensor, shape (batch_size, d_latent)
            Latent representation
        X_cat : torch.Tensor, shape (batch_size, d_cat)
            Categorical features (integer encoded)
        
        Returns:
        --------
        log_prob : torch.Tensor, shape (batch_size,)
            Log probability
        """
        logits_list = self.forward(latent)
        
        log_prob = 0
        for j in range(self.d_cat):
            log_prob += F.cross_entropy(
                logits_list[j], 
                X_cat[:, j], 
                reduction='none'
            )
        
        return -log_prob  # Return log probability (not loss)


class AuditorNetwork(nn.Module):
    """
    Auditor network for conditional independence regularization.
    
    Two variants:
    - q_θ(X_cat | e(X)): uses only encoder output
    - q_ψ(X_cat | e(X), X_cont): uses encoder output and continuous features
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        K_list: List[int]
    ):
        super().__init__()
        
        self.K_list = K_list
        self.d_cat = len(K_list)
        
        # Separate output head for each categorical variable
        self.networks = nn.ModuleList([
            MLP(input_dim, hidden_dims, K) for K in K_list
        ])
    
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Forward pass.
        
        Parameters:
        -----------
        x : torch.Tensor, shape (batch_size, input_dim)
            Input features (either just latent or latent + continuous)
        
        Returns:
        --------
        logits_list : List[torch.Tensor]
            List of logits for each categorical variable
        """
        logits_list = [network(x) for network in self.networks]
        return logits_list
    
    def log_prob(self, x: torch.Tensor, X_cat: torch.Tensor) -> torch.Tensor:
        """
        Compute log probability of categorical observations.
        
        Parameters:
        -----------
        x : torch.Tensor, shape (batch_size, input_dim)
            Input features
        X_cat : torch.Tensor, shape (batch_size, d_cat)
            Categorical features (integer encoded)
        
        Returns:
        --------
        log_prob : torch.Tensor, shape (batch_size,)
            Log probability
        """
        logits_list = self.forward(x)
        
        log_prob = 0
        for j in range(self.d_cat):
            log_prob += F.cross_entropy(
                logits_list[j], 
                X_cat[:, j], 
                reduction='none'
            )
        
        return -log_prob  # Return log probability (not loss)


class SplitDecoderDPA(nn.Module):
    """
    DPA with split decoder for continuous and categorical features.
    Supports optional conditional independence regularization.
    """
    
    def __init__(
        self,
        d_cont: int,
        d_cat: int,
        K_list: List[int],
        d_latent: int,
        d_epsilon: int,
        embed_dim: int,
        encoder_hidden: List[int],
        decoder_cont_hidden: List[int],
        decoder_cat_hidden: List[int],
        q_theta_hidden: Optional[List[int]] = None,
        q_psi_hidden: Optional[List[int]] = None,
        use_ci_regularization: bool = True
    ):
        super().__init__()
        
        self.d_cont = d_cont
        self.d_cat = d_cat
        self.K_list = K_list
        self.d_latent = d_latent
        self.use_ci_regularization = use_ci_regularization
        
        # Encoder
        self.encoder = Encoder(
            d_cont, d_cat, K_list, embed_dim, 
            encoder_hidden, d_latent
        )
        
        # Decoders
        self.decoder_cont = ContinuousDecoder(
            d_latent, d_epsilon, decoder_cont_hidden, d_cont
        )
        self.decoder_cat = CategoricalDecoder(
            d_latent, decoder_cat_hidden, K_list
        )
        
        # Auditor networks (only if using CI regularization)
        if use_ci_regularization:
            # q_θ(X_cat | e(X))
            self.auditor_theta = AuditorNetwork(
                d_latent, q_theta_hidden, K_list
            )
            
            # q_ψ(X_cat | e(X), X_cont)
            self.auditor_psi = AuditorNetwork(
                d_latent + d_cont, q_psi_hidden, K_list
            )
        else:
            self.auditor_theta = None
            self.auditor_psi = None
    
    def encode(self, X_cont: torch.Tensor, X_cat: torch.Tensor) -> torch.Tensor:
        """Encode inputs to latent representation."""
        return self.encoder(X_cont, X_cat)
    
    def decode_continuous(
        self, 
        latent: torch.Tensor, 
        epsilon: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Decode latent to continuous features."""
        return self.decoder_cont(latent, epsilon)
    
    def decode_categorical(self, latent: torch.Tensor) -> List[torch.Tensor]:
        """Decode latent to categorical logits."""
        return self.decoder_cat(latent)
    
    def sample_categorical(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Sample categorical features from decoder output.
        
        Parameters:
        -----------
        latent : torch.Tensor, shape (batch_size, d_latent)
            Latent representation
        
        Returns:
        --------
        X_cat_sample : torch.Tensor, shape (batch_size, d_cat)
            Sampled categorical features
        """
        logits_list = self.decode_categorical(latent)
        
        X_cat_sample = torch.zeros(latent.shape[0], self.d_cat, 
                                   dtype=torch.long, device=latent.device)
        
        for j in range(self.d_cat):
            # Clamp logits to prevent float32 overflow/underflow in softmax
            logits = torch.clamp(logits_list[j], min=-50.0, max=50.0)
            probs  = F.softmax(logits, dim=1)
            # Replace any remaining nan/inf rows with uniform distribution
            bad = ~torch.isfinite(probs).all(dim=1)
            if bad.any():
                probs[bad] = 1.0 / self.K_list[j]
            X_cat_sample[:, j] = torch.multinomial(probs, 1).squeeze(1)
        
        return X_cat_sample
    
    def forward(
        self, 
        X_cont: torch.Tensor, 
        X_cat: torch.Tensor,
        epsilon: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """
        Full forward pass.
        
        Returns:
        --------
        latent : torch.Tensor
            Latent representation
        X_cont_pred : torch.Tensor
            Predicted continuous features
        logits_list : List[torch.Tensor]
            Categorical logits
        """
        latent = self.encode(X_cont, X_cat)
        X_cont_pred = self.decode_continuous(latent, epsilon)
        logits_list = self.decode_categorical(latent)
        
        return latent, X_cont_pred, logits_list
