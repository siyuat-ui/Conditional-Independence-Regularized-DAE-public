"""
TabularEmbedder: per-feature embedding layer for mixed-type tabular data.

For continuous features: linear tokenizer  R^1 -> R^{embed_dim}  (one per feature)
For categorical features: lookup table     {0..K_j-1} -> R^{embed_dim}

Output: flattened concatenation of all embeddings
        shape (n, (d_cont + d_cat) * embed_dim)

Used by all methods (each instantiates its own copy with independent parameters).
"""

import torch
import torch.nn as nn
from typing import List


class TabularEmbedder(nn.Module):
    """
    Per-feature embedding for mixed-type tabular data.

    Parameters
    ----------
    d_cont : int
        Number of continuous features.
    d_cat : int
        Number of categorical features.
    K_list : List[int]
        Number of categories for each categorical feature.
    embed_dim : int
        Embedding dimension for every feature (continuous and categorical).
    """

    def __init__(
        self,
        d_cont:    int,
        d_cat:     int,
        K_list:    List[int],
        embed_dim: int = 4,
    ):
        super().__init__()
        assert len(K_list) == d_cat

        self.d_cont    = d_cont
        self.d_cat     = d_cat
        self.embed_dim = embed_dim
        self.output_dim = (d_cont + d_cat) * embed_dim

        # Continuous: one linear tokenizer per feature (bias=True)
        self.cont_embedders = nn.ModuleList([
            nn.Linear(1, embed_dim) for _ in range(d_cont)
        ])

        # Categorical: one lookup table per feature
        self.cat_embedders = nn.ModuleList([
            nn.Embedding(K_j, embed_dim) for K_j in K_list
        ])

    def forward(self, X_cont: torch.Tensor, X_cat: torch.LongTensor) -> torch.Tensor:
        """
        Parameters
        ----------
        X_cont : (n, d_cont) float tensor   — standardized continuous features
        X_cat  : (n, d_cat)  long tensor    — integer-coded categorical features

        Returns
        -------
        emb : (n, (d_cont + d_cat) * embed_dim) float tensor
        """
        cont_embs = [
            self.cont_embedders[j](X_cont[:, j].unsqueeze(1))   # (n, embed_dim)
            for j in range(self.d_cont)
        ]
        cat_embs = [
            self.cat_embedders[j](X_cat[:, j])                  # (n, embed_dim)
            for j in range(self.d_cat)
        ]
        return torch.cat(cont_embs + cat_embs, dim=1)           # (n, output_dim)
