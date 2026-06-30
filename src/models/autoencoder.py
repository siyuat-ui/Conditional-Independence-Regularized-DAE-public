"""
Vanilla Autoencoder for mixed-type data.

Supports two interfaces:
  - Old (simulation): d_input = d_cont + sum(K_list), flat one-hot input
  - New (real data):  d_cont + d_cat + K_list + embed_dim, TabularEmbedder input
"""

import torch
import torch.nn as nn
from typing import List, Optional


class VanillaAutoencoder(nn.Module):
    """
    Simple autoencoder with unified architecture.

    When d_cont / d_cat / K_list / embed_dim are provided, uses a
    TabularEmbedder to embed continuous and categorical features before
    the encoder.  The decoder always outputs the flat
    [X_cont_std || one_hot(X_cat)] space (d_cont + sum(K_list) dims).

    When only d_input is provided (legacy interface), behaves as before:
    takes flat combined input directly.
    """

    def __init__(
        self,
        d_latent:       int,
        encoder_hidden: List[int],
        decoder_hidden: List[int],
        # Legacy flat-input interface
        d_input:        Optional[int]       = None,
        # New per-feature embedding interface
        d_cont:         Optional[int]       = None,
        d_cat:          Optional[int]       = None,
        K_list:         Optional[List[int]] = None,
        embed_dim:      int                 = 4,
    ):
        super().__init__()

        self.d_latent = d_latent

        if d_cont is not None:
            # ---- New interface: TabularEmbedder ----
            assert d_cat is not None and K_list is not None
            from src.models.tabular_embedder import TabularEmbedder

            self.use_embedder = True
            self.d_cont       = d_cont
            self.d_cat        = d_cat
            self.K_list       = K_list

            self.embedder     = TabularEmbedder(d_cont, d_cat, K_list, embed_dim)
            encoder_input_dim = self.embedder.output_dim
            # Decoder outputs flat [X_cont_std || one_hot] (unchanged)
            self.d_output     = d_cont + sum(K_list)
            self.d_input      = self.d_output  # trainer compat: flat output dim

            # Offset table for splitting one-hot blocks (used in encode)
            self._cat_offsets = []
            offset = 0
            for k in K_list:
                self._cat_offsets.append(offset)
                offset += k

        else:
            # ---- Legacy interface: flat input ----
            assert d_input is not None
            self.use_embedder = False
            self.d_cont       = None
            encoder_input_dim = d_input
            self.d_output     = d_input
            self.d_input      = d_input  # kept for trainer compatibility

        # Encoder
        encoder_layers = []
        prev_dim = encoder_input_dim
        for h in encoder_hidden:
            encoder_layers.extend([nn.Linear(prev_dim, h), nn.ReLU(), nn.BatchNorm1d(h)])
            prev_dim = h
        encoder_layers.append(nn.Linear(prev_dim, d_latent))
        self.encoder = nn.Sequential(*encoder_layers)

        # Decoder
        decoder_layers = []
        prev_dim = d_latent
        for h in decoder_hidden:
            decoder_layers.extend([nn.Linear(prev_dim, h), nn.ReLU(), nn.BatchNorm1d(h)])
            prev_dim = h
        decoder_layers.append(nn.Linear(prev_dim, self.d_output))
        self.decoder = nn.Sequential(*decoder_layers)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply TabularEmbedder to flat combined input.

        Splits flat x into X_cont_std and X_cat_int, then embeds.
        """
        X_cont_std = x[:, :self.d_cont]

        # Recover integer codes from one-hot blocks
        X_cat_int = torch.zeros(x.size(0), self.d_cat,
                                dtype=torch.long, device=x.device)
        for j, (k, off) in enumerate(zip(self.K_list, self._cat_offsets)):
            block = x[:, self.d_cont + off: self.d_cont + off + k]
            X_cat_int[:, j] = block.argmax(dim=1)

        return self.embedder(X_cont_std, X_cat_int)

    # ------------------------------------------------------------------
    # Public API (mirrors original interface)
    # ------------------------------------------------------------------

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode flat combined input to latent representation."""
        h = self._embed(x) if self.use_embedder else x
        return self.encoder(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent representation to flat combined output."""
        return self.decoder(z)

    def forward(self, x: torch.Tensor):
        z      = self.encode(x)
        x_recon = self.decode(z)
        return x_recon, z

    def generate(self, x: torch.Tensor) -> torch.Tensor:
        """Encode then decode — returns flat combined synthetic data."""
        with torch.no_grad():
            z = self.encode(x)
            return self.decode(z)
