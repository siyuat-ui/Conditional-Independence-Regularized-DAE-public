"""
MaskedDPA: Deep Probabilistic Autoencoder with random coordinate masking.

Key differences from the base DPA:
  1. Encoder receives [X_cont_obs | cat_embeds | M] — the full binary mask M
     is concatenated so the encoder always knows which coordinates are observed.
  2. Each categorical embedding table has K_j + 1 entries.
     Index K_j is the <MASK> token, used when M_{i,j}^cat = 0.
  3. Completely separate class — the base DPA code is not touched.

Architecture (mirrors base DPA parameter names for easy config sharing):
  Encoder     : [d_cont + d_cat * embed_dim + d_cont + d_cat] -> encoder_hidden -> d_latent
  ContDecoder : [d_latent + d_epsilon] -> decoder_cont_hidden -> d_cont
  CatDecoder  : [d_latent] -> decoder_cat_hidden -> K_j logits per variable j
  Auditor q_θ : [d_latent] -> q_theta_hidden -> K_j logits per variable j
  Auditor q_ψ : [d_latent + d_cont] -> q_psi_hidden -> K_j logits per variable j

File: src/models/masked_dpa.py
"""

import torch
import torch.nn as nn
from typing import List


# ============================================================================
# Helper: build MLP
# ============================================================================

def _build_mlp(
    input_dim: int,
    hidden_dims: List[int],
    output_dim: int,
) -> nn.Sequential:
    """ReLU MLP; no activation on the final layer."""
    layers = []
    prev = input_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ReLU())
        prev = h
    layers.append(nn.Linear(prev, output_dim))
    return nn.Sequential(*layers)


# ============================================================================
# Encoder:  e(X_obs_i, M_i)
# ============================================================================

class MaskedEncoder(nn.Module):
    """
    Encoder that receives the masked observation AND the binary mask.

    Input construction:
        [X_cont_obs (d_cont) | cat_embeds (d_cat * embed_dim) | M (d_cont + d_cat)]

    where:
      - X_cont_obs: mean-imputed continuous features (0 for unobserved coords)
      - cat_embeds: embedding of each categorical variable; unobserved positions
                    use the dedicated <MASK> token at index K_j
      - M:          full binary mask, shape (d_cont + d_cat,), so the encoder
                    always knows which coordinates are observed

    Output: latent z of shape (batch, d_latent)
    """

    def __init__(
        self,
        d_cont: int,
        d_cat: int,
        embed_dim: int,
        K_list: List[int],
        hidden_dims: List[int],
        d_latent: int,
    ):
        super().__init__()
        self.d_cont = d_cont
        self.d_cat  = d_cat

        # Each embedding table has K_j + 1 entries.
        # Index K_j is the <MASK> token (used when M_{i,j}^cat = 0).
        self.embeddings = nn.ModuleList([
            nn.Embedding(K_j + 1, embed_dim) for K_j in K_list
        ])

        input_dim = (
            d_cont               # mean-imputed continuous features
            + d_cat * embed_dim  # categorical embeddings
            + d_cont + d_cat     # binary mask M_i
        )
        self.mlp = _build_mlp(input_dim, hidden_dims, d_latent)

    def forward(
        self,
        X_cont_obs: torch.Tensor,    # (batch, d_cont)        float, mean-imputed
        X_cat_masked: torch.Tensor,  # (batch, d_cat)         long,  MASK token at masked positions
        M: torch.Tensor,             # (batch, d_cont+d_cat)  float binary
    ) -> torch.Tensor:               # (batch, d_latent)

        cat_emb = torch.cat(
            [self.embeddings[j](X_cat_masked[:, j]) for j in range(self.d_cat)],
            dim=1,
        )  # (batch, d_cat * embed_dim)

        x = torch.cat([X_cont_obs, cat_emb, M], dim=1)
        return self.mlp(x)


# ============================================================================
# Continuous decoder:  d_cont(z, epsilon)
# ============================================================================

class MaskedContDecoder(nn.Module):
    """
    Continuous decoder. Identical architecture to the base DPA continuous decoder.

    Input:  [z (d_latent) | epsilon (d_epsilon)]
    Output: X_cont_hat  shape (batch, d_cont)

    The mask is NOT applied inside the decoder. Instead, M^cont is applied
    element-wise to decoder outputs inside the loss function so that only
    observed coordinates contribute to the energy score.
    """

    def __init__(
        self,
        d_latent: int,
        d_epsilon: int,
        hidden_dims: List[int],
        d_cont: int,
    ):
        super().__init__()
        self.mlp = _build_mlp(d_latent + d_epsilon, hidden_dims, d_cont)

    def forward(
        self,
        z: torch.Tensor,        # (batch, d_latent)
        epsilon: torch.Tensor,  # (batch, d_epsilon)
    ) -> torch.Tensor:          # (batch, d_cont)
        return self.mlp(torch.cat([z, epsilon], dim=1))


# ============================================================================
# Categorical decoder:  d_cat(z)
# ============================================================================

class MaskedCatDecoder(nn.Module):
    """
    Categorical decoder. Identical architecture to the base DPA categorical decoder.

    Shared MLP trunk followed by one linear head per categorical variable.
    Each head outputs K_j logits (not K_j + 1 — the MASK token is only for
    the encoder; the decoder always predicts over the real K_j categories).

    Input:  z  shape (batch, d_latent)
    Output: list of length d_cat, each element (batch, K_j) raw logits
    """

    def __init__(
        self,
        d_latent: int,
        hidden_dims: List[int],
        K_list: List[int],
    ):
        super().__init__()
        self.d_cat = len(K_list)

        # Shared trunk
        trunk_out_dim = hidden_dims[-1] if hidden_dims else d_latent
        self.trunk = _build_mlp(d_latent, hidden_dims[:-1] if len(hidden_dims) > 1
                                 else [], hidden_dims[-1] if hidden_dims else d_latent)

        # Per-variable output heads
        self.heads = nn.ModuleList([
            nn.Linear(trunk_out_dim, K_j) for K_j in K_list
        ])

    def forward(
        self,
        z: torch.Tensor,  # (batch, d_latent)
    ) -> List[torch.Tensor]:  # list of (batch, K_j)
        h = self.trunk(z)
        return [head(h) for head in self.heads]


# ============================================================================
# Auditor q_theta:  q_theta(X_cat | z)
# ============================================================================

class MaskedAuditorTheta(nn.Module):
    """
    Auditor that predicts X_cat from z only (no access to X_cont).

    Input:  z  shape (batch, d_latent)
    Output: list of length d_cat, each element (batch, K_j) raw logits
    """

    def __init__(
        self,
        d_latent: int,
        hidden_dims: List[int],
        K_list: List[int],
    ):
        super().__init__()
        self.d_cat = len(K_list)
        trunk_out = hidden_dims[-1] if hidden_dims else d_latent
        self.trunk = _build_mlp(d_latent, hidden_dims[:-1] if len(hidden_dims) > 1
                                  else [], trunk_out)
        self.heads = nn.ModuleList([
            nn.Linear(trunk_out, K_j) for K_j in K_list
        ])

    def forward(self, z: torch.Tensor) -> List[torch.Tensor]:
        h = self.trunk(z)
        return [head(h) for head in self.heads]


# ============================================================================
# Auditor q_psi:  q_psi(X_cat | z, X_cont_obs)
# ============================================================================

class MaskedAuditorPsi(nn.Module):
    """
    Auditor that predicts X_cat from z AND the observed continuous features.

    Input:  [z (d_latent) | X_cont_obs (d_cont)]
    Output: list of length d_cat, each element (batch, K_j) raw logits
    """

    def __init__(
        self,
        d_latent: int,
        d_cont: int,
        hidden_dims: List[int],
        K_list: List[int],
    ):
        super().__init__()
        self.d_cat = len(K_list)
        trunk_out = hidden_dims[-1] if hidden_dims else d_latent + d_cont
        self.trunk = _build_mlp(
            d_latent + d_cont,
            hidden_dims[:-1] if len(hidden_dims) > 1 else [],
            trunk_out,
        )
        self.heads = nn.ModuleList([
            nn.Linear(trunk_out, K_j) for K_j in K_list
        ])

    def forward(
        self,
        z: torch.Tensor,            # (batch, d_latent)
        X_cont_obs: torch.Tensor,   # (batch, d_cont)
    ) -> List[torch.Tensor]:
        h = self.trunk(torch.cat([z, X_cont_obs], dim=1))
        return [head(h) for head in self.heads]


# ============================================================================
# Full MaskedDPA
# ============================================================================

class MaskedDPA(nn.Module):
    """
    Full MaskedDPA model combining encoder, decoders, and auditors.

    Parameters
    ----------
    d_cont              : int
    d_cat               : int
    K_list              : List[int]   — categories per variable (length d_cat)
    d_latent            : int
    d_epsilon           : int
    embed_dim           : int
    encoder_hidden      : List[int]
    decoder_cont_hidden : List[int]
    decoder_cat_hidden  : List[int]
    q_theta_hidden      : List[int]
    q_psi_hidden        : List[int]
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
        q_theta_hidden: List[int],
        q_psi_hidden: List[int],
    ):
        super().__init__()

        self.d_cont    = d_cont
        self.d_cat     = d_cat
        self.d_latent  = d_latent
        self.d_epsilon = d_epsilon
        self.K_list    = K_list

        self.encoder = MaskedEncoder(
            d_cont=d_cont,
            d_cat=d_cat,
            embed_dim=embed_dim,
            K_list=K_list,
            hidden_dims=encoder_hidden,
            d_latent=d_latent,
        )
        self.cont_decoder = MaskedContDecoder(
            d_latent=d_latent,
            d_epsilon=d_epsilon,
            hidden_dims=decoder_cont_hidden,
            d_cont=d_cont,
        )
        self.cat_decoder = MaskedCatDecoder(
            d_latent=d_latent,
            hidden_dims=decoder_cat_hidden,
            K_list=K_list,
        )
        self.auditor_theta = MaskedAuditorTheta(
            d_latent=d_latent,
            hidden_dims=q_theta_hidden,
            K_list=K_list,
        )
        self.auditor_psi = MaskedAuditorPsi(
            d_latent=d_latent,
            d_cont=d_cont,
            hidden_dims=q_psi_hidden,
            K_list=K_list,
        )

    def encode(
        self,
        X_cont_obs: torch.Tensor,    # (batch, d_cont)
        X_cat_masked: torch.Tensor,  # (batch, d_cat)   long
        M: torch.Tensor,             # (batch, d_cont + d_cat)
    ) -> torch.Tensor:               # (batch, d_latent)
        return self.encoder(X_cont_obs, X_cat_masked, M)

    def decode_cont(
        self,
        z: torch.Tensor,        # (batch, d_latent)
        epsilon: torch.Tensor,  # (batch, d_epsilon)
    ) -> torch.Tensor:          # (batch, d_cont)
        return self.cont_decoder(z, epsilon)

    def decode_cat(
        self,
        z: torch.Tensor,   # (batch, d_latent)
    ) -> List[torch.Tensor]:  # list of (batch, K_j)
        return self.cat_decoder(z)

    def forward(
        self,
        X_cont_obs: torch.Tensor,    # (batch, d_cont)
        X_cat_masked: torch.Tensor,  # (batch, d_cat)   long
        M: torch.Tensor,             # (batch, d_cont + d_cat)
        epsilons: torch.Tensor,      # (batch, m, d_epsilon)  m noise samples
    ):
        """
        Full forward pass. Returns:
          z           : (batch, d_latent)
          cont_preds  : (batch, m, d_cont)    — m continuous reconstructions
          cat_logits  : list of (batch, K_j)  — categorical logits
          theta_logits: list of (batch, K_j)  — auditor q_theta logits
          psi_logits  : list of (batch, K_j)  — auditor q_psi logits
        """
        z = self.encode(X_cont_obs, X_cat_masked, M)

        m = epsilons.shape[1]
        batch = z.shape[0]

        # Expand z to (batch * m, d_latent) for vectorised decoding
        z_expanded = z.unsqueeze(1).expand(-1, m, -1).reshape(batch * m, self.d_latent)
        eps_flat   = epsilons.reshape(batch * m, self.d_epsilon)

        cont_flat  = self.cont_decoder(z_expanded, eps_flat)  # (batch*m, d_cont)
        cont_preds = cont_flat.reshape(batch, m, self.d_cont)

        cat_logits   = self.cat_decoder(z)
        theta_logits = self.auditor_theta(z)
        psi_logits   = self.auditor_psi(z, X_cont_obs)

        return z, cont_preds, cat_logits, theta_logits, psi_logits
