"""
Single Decoder DPA Model (Shen's method).

This model treats all variables as continuous:
- Categorical variables are one-hot encoded
- Single unified decoder generates all features
- Energy score loss for all variables

Changes from original:
  - TabularEmbedder replaces raw [X_cont || one_hot] concatenation in encode()
    when embed_dim is provided (real-data experiments).
  - decode_to_categorical() now samples from softmax instead of argmax,
    for fair comparison with DPA split-decoder methods.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional
import numpy as np


class MLP(nn.Module):
    """Multi-layer perceptron with configurable architecture."""

    def __init__(
        self,
        input_dim:      int,
        hidden_dims:    List[int],
        output_dim:     int,
        activation:     str   = 'relu',
        use_batch_norm: bool  = False,
        dropout:        float = 0.0
    ):
        super().__init__()

        layers   = []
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


class SingleDecoderEncoder(nn.Module):
    """Encoder network for single decoder DPA."""

    def __init__(self, d_total: int, hidden_dims: List[int], d_latent: int):
        super().__init__()
        self.encoder_net = MLP(d_total, hidden_dims, d_latent)

    def forward(self, X_combined: torch.Tensor) -> torch.Tensor:
        return self.encoder_net(X_combined)


class SingleDecoder(nn.Module):
    """Single unified decoder that generates all features as continuous."""

    def __init__(
        self,
        d_latent:    int,
        d_epsilon:   int,
        hidden_dims: List[int],
        d_total:     int
    ):
        super().__init__()

        self.d_epsilon = d_epsilon
        self.d_total   = d_total

        input_dim        = d_latent + d_epsilon
        self.decoder_net = MLP(input_dim, hidden_dims, d_total)

    def forward(
        self,
        latent:  torch.Tensor,
        epsilon: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch_shape = latent.shape[:-1]
        device      = latent.device

        if epsilon is None:
            epsilon = torch.randn(*batch_shape, self.d_epsilon, device=device)

        x      = torch.cat([latent, epsilon], dim=-1)
        X_pred = self.decoder_net(x)
        return X_pred


class SingleDecoderDPA(nn.Module):
    """
    DPA with single unified decoder.
    All variables (continuous + one-hot categorical) are treated as continuous.

    Parameters
    ----------
    embed_dim : int, optional
        If provided, a TabularEmbedder replaces raw [X_cont || one_hot]
        concatenation in encode().  Encoder input becomes
        (d_cont + d_cat) * embed_dim instead of d_cont + sum(K_list).
        Default None preserves the original behaviour (no embedding).
    """

    def __init__(
        self,
        d_cont:         int,
        d_cat:          int,
        K_list:         List[int],
        d_latent:       int,
        d_epsilon:      int,
        encoder_hidden: List[int],
        decoder_hidden: List[int],
        embed_dim:      Optional[int] = None,
    ):
        super().__init__()

        self.d_cont   = d_cont
        self.d_cat    = d_cat
        self.K_list   = K_list
        self.d_latent = d_latent
        self.d_total  = d_cont + sum(K_list)

        # ---- Optional TabularEmbedder ----
        if embed_dim is not None:
            from src.models.tabular_embedder import TabularEmbedder
            self.embedder         = TabularEmbedder(d_cont, d_cat, K_list, embed_dim)
            self.use_embedder     = True
            encoder_input_dim     = self.embedder.output_dim
        else:
            self.embedder         = None
            self.use_embedder     = False
            encoder_input_dim     = self.d_total

        # Encoder
        self.encoder = SingleDecoderEncoder(encoder_input_dim, encoder_hidden, d_latent)

        # Single decoder (output always d_total = d_cont + sum(K_list))
        self.decoder = SingleDecoder(d_latent, d_epsilon, decoder_hidden, self.d_total)

        # Offsets for categorical variables in one-hot representation
        self.cat_offsets = [0]
        for K in K_list:
            self.cat_offsets.append(self.cat_offsets[-1] + K)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def one_hot_encode(self, X_cat: torch.Tensor) -> torch.Tensor:
        batch_size      = X_cat.shape[0]
        device          = X_cat.device
        X_cat_onehot    = torch.zeros(batch_size, sum(self.K_list), device=device)
        for j in range(self.d_cat):
            offset = self.cat_offsets[j]
            X_cat_onehot[torch.arange(batch_size), offset + X_cat[:, j].long()] = 1
        return X_cat_onehot

    def decode_to_categorical(
        self,
        X_combined_pred: torch.Tensor,
        seed:            Optional[int] = None,
    ) -> torch.Tensor:
        """
        Convert predicted one-hot logits to integer category codes.

        Samples from the softmax distribution (not argmax) for fair
        comparison with the split-decoder DPA methods.

        Parameters
        ----------
        X_combined_pred : (batch, d_total) or (batch, m, d_total)
        seed : optional RNG seed

        Returns
        -------
        X_cat : same leading dims, shape (..., d_cat), dtype long
        """
        shape       = X_combined_pred.shape
        batch_shape = shape[:-1]
        device      = X_combined_pred.device

        X_cat = torch.zeros(*batch_shape, self.d_cat,
                            dtype=torch.long, device=device)

        rng = np.random.default_rng(seed)

        for j in range(self.d_cat):
            start  = self.d_cont + self.cat_offsets[j]
            end    = self.d_cont + self.cat_offsets[j + 1]
            logits = X_combined_pred[..., start:end].detach().cpu().numpy().astype(np.float64)

            # Stable softmax
            logits -= logits.max(axis=-1, keepdims=True)
            probs   = np.exp(logits)
            probs  /= probs.sum(axis=-1, keepdims=True)

            K_j     = end - start
            flat_probs = probs.reshape(-1, K_j)
            samples    = np.array([rng.choice(K_j, p=p) for p in flat_probs])
            X_cat[..., j] = torch.from_numpy(
                samples.reshape(batch_shape)
            ).to(device)

        return X_cat

    def split_continuous_categorical(
        self, X_combined: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return X_combined[..., :self.d_cont], X_combined[..., self.d_cont:]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def encode(self, X_cont: torch.Tensor, X_cat: torch.Tensor) -> torch.Tensor:
        """Encode (X_cont, X_cat) → latent z."""
        if self.use_embedder:
            inp = self.embedder(X_cont, X_cat)
        else:
            X_cat_onehot = self.one_hot_encode(X_cat)
            inp = torch.cat([X_cont, X_cat_onehot], dim=1)
        return self.encoder(inp)

    def decode(
        self,
        latent:  torch.Tensor,
        epsilon: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.decoder(latent, epsilon)

    def forward(
        self,
        X_cont:  torch.Tensor,
        X_cat:   torch.Tensor,
        epsilon: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        latent         = self.encode(X_cont, X_cat)
        X_combined_pred = self.decode(latent, epsilon)
        return latent, X_combined_pred

    def generate(
        self,
        n_samples:      int,
        device:         torch.device,
        reference_data: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        seed:           Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate synthetic samples.

        Categorical features are sampled from the softmax distribution
        (not argmax) for consistency with split-decoder DPA methods.
        """
        self.eval()
        with torch.no_grad():
            if reference_data is not None:
                X_cont_ref, X_cat_ref = reference_data
                latent = self.encode(X_cont_ref, X_cat_ref)
            else:
                latent = torch.randn(n_samples, self.d_latent, device=device)

            X_combined_pred = self.decode(latent)
            X_cont_gen, _   = self.split_continuous_categorical(X_combined_pred)
            X_cat_gen       = self.decode_to_categorical(X_combined_pred, seed=seed)

        return X_cont_gen, X_cat_gen
