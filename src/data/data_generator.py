"""
Data generator for mixed-type synthetic data with GMM latent structure.

UPDATED VERSION:
- Supports fixed DGP parameters (b, A1, A2, W_cat, b_cat) shared across repetitions
- Uses softmax-based categorical generation (logistic regression style)
"""

import numpy as np
import torch
from typing import Tuple, List, Optional, Dict


class GMMDataGenerator:
    """
    Generate synthetic mixed continuous-categorical data with GMM latent structure.
    
    Data generation process:
    1. Z ~ GMM(K_z clusters) - latent factors
    2. X_cont = b + A1*Z + sin(A2*Z) + N(0, σ²I) - continuous features
    3. X_cat[j] ~ Categorical(softmax(W_j @ Z + b_j)) - categorical features
       using logistic regression mechanism
    
    Fixed Parameters (shared across repetitions):
    - b, A1, A2: Continuous feature parameters
    - W_cat, b_cat: Categorical feature parameters
    """
    
    def __init__(
        self, 
        n_samples: int,
        d_z: int, 
        d_cont: int, 
        d_cat: int, 
        K_list: List[int],
        sigma_noise: float = 1.0,
        K_z: int = 3,
        cluster_separation: float = 5.0,
        cluster_variance: float = 1.0,
        mixing_proportions: Optional[List[float]] = None,
        seed: int = 42,
        fixed_params: Optional[Dict] = None,
        dgp_type: str = 'nonlinear'
    ):
        """
        Initialize data generator.
        
        Parameters:
        -----------
        n_samples : int
            Number of samples to generate
        d_z : int
            Dimension of latent factors
        d_cont : int
            Number of continuous features
        d_cat : int
            Number of categorical features
        K_list : List[int]
            Number of categories for each categorical feature
        sigma_noise : float
            Standard deviation of noise for continuous variables
        K_z : int
            Number of GMM clusters
        cluster_separation : float
            Distance between cluster centers
        cluster_variance : float
            Within-cluster variance
        mixing_proportions : List[float], optional
            GMM mixing proportions (must sum to 1)
        seed : int
            Random seed for data sampling (not parameter generation)
        fixed_params : Dict, optional
            Fixed DGP parameters (b, A1, A2, W_cat, b_cat)
            If provided, these are used instead of generating new ones
        """
        self.n_samples = n_samples
        self.d_z = d_z
        self.d_cont = d_cont
        self.d_cat = d_cat
        self.K_list = K_list
        self.sigma_noise = sigma_noise
        self.K_z = K_z
        self.cluster_separation = cluster_separation
        self.cluster_variance = cluster_variance
        self.seed = seed
        self.dgp_type = dgp_type
        
        # Set random seed
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        # GMM mixing proportions
        if mixing_proportions is None:
            self.mixing_proportions = np.ones(K_z) / K_z
        else:
            self.mixing_proportions = np.array(mixing_proportions)
            assert len(self.mixing_proportions) == K_z
            assert np.abs(self.mixing_proportions.sum() - 1.0) < 1e-6
        
        # Create well-separated cluster centers
        self.cluster_centers = self._create_cluster_centers()
        
        # DGP Parameters: Use fixed params if provided, otherwise generate
        if fixed_params is not None:
            # Use provided fixed parameters (shared across repetitions)
            self.b = fixed_params['b']
            self.A1 = fixed_params['A1']
            self.A2 = fixed_params['A2']
            self.W_cat = fixed_params['W_cat']
            self.b_cat = fixed_params['b_cat']
        else:
            # Generate new parameters (for backwards compatibility / testing)
            self.b = np.random.randn(d_cont) * 2
            self.A1 = np.random.randn(d_cont, d_z)
            self.A2 = np.random.randn(d_cont, d_z) * 0.5
            
            # Categorical: W_j has shape (d_z, K_j), b_j has shape (K_j,)
            self.W_cat = [np.random.randn(d_z, K) * 0.5 for K in K_list]
            self.b_cat = [np.random.randn(K) for K in K_list]
    
    def _create_cluster_centers(self) -> np.ndarray:
        """Create well-separated cluster centers for GMM."""
        centers = np.zeros((self.K_z, self.d_z))
        
        if self.K_z == 1:
            return centers
        
        # Place clusters along different axes with separation
        for k in range(self.K_z):
            angle = 2 * np.pi * k / self.K_z
            centers[k, 0] = self.cluster_separation * np.cos(angle)
            if self.d_z > 1:
                centers[k, 1] = self.cluster_separation * np.sin(angle)
        
        # Center at origin
        centers -= centers.mean(axis=0)
        
        return centers
    
    def generate_latent_z(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate latent factors Z from GMM.
        
        Returns:
        --------
        Z : np.ndarray, shape (n_samples, d_z)
            Latent factors
        cluster_labels : np.ndarray, shape (n_samples,)
            Cluster assignments
        """
        # Sample cluster assignments
        cluster_labels = np.random.choice(
            self.K_z, 
            size=self.n_samples, 
            p=self.mixing_proportions
        )
        
        # Sample Z from GMM
        cluster_means = self.cluster_centers[cluster_labels]
        Z = cluster_means + np.random.randn(self.n_samples, self.d_z) * np.sqrt(self.cluster_variance)
        
        return Z, cluster_labels
    
    def generate_continuous(self, Z: np.ndarray) -> np.ndarray:
        """
        Generate continuous features.
        
        X_cont = b + A1*Z + sin(A2*Z) + N(0, σ²I)
        
        Parameters:
        -----------
        Z : np.ndarray, shape (n_samples, d_z)
            Latent factors
        
        Returns:
        --------
        X_cont : np.ndarray, shape (n_samples, d_cont)
            Continuous features
        """
        n = Z.shape[0]
        
        if self.dgp_type == 'linear':
            X_cont = (
                self.b[np.newaxis, :] +
                Z @ self.A1.T +
                np.random.randn(n, self.d_cont) * self.sigma_noise
            )
        else:  # 'nonlinear'
            X_cont = (
                self.b[np.newaxis, :] +
                Z @ self.A1.T +
                np.sin(Z @ self.A2.T) +
                np.random.randn(n, self.d_cont) * self.sigma_noise
            )
        
        return X_cont
    
    def generate_categorical(self, Z: np.ndarray) -> np.ndarray:
        """
        Generate categorical features using logistic regression mechanism.
        
        For each categorical variable j:
        logits = Z @ W_j + b_j
        pmf = softmax(logits)
        X_cat[:, j] ~ Categorical(pmf)
        
        Parameters:
        -----------
        Z : np.ndarray, shape (n_samples, d_z)
            Latent factors
        
        Returns:
        --------
        X_cat : np.ndarray, shape (n_samples, d_cat)
            Categorical features (integer encoded)
        """
        n = Z.shape[0]
        X_cat = np.zeros((n, self.d_cat), dtype=np.int64)
        
        for j in range(self.d_cat):
            # Compute logits: Z @ W_j + b_j
            logits = Z @ self.W_cat[j] + self.b_cat[j]  # Shape: (n, K_j)
            
            # Apply softmax to get probabilities
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)  # Numerical stability
            pmf = exp_logits / exp_logits.sum(axis=1, keepdims=True)  # Shape: (n, K_j)
            
            # Sample category for each sample
            for i in range(n):
                X_cat[i, j] = np.random.choice(self.K_list[j], p=pmf[i])
        
        return X_cat
    
    def generate(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate complete dataset.
        
        Returns:
        --------
        X_cont : np.ndarray, shape (n_samples, d_cont)
            Continuous features
        X_cat : np.ndarray, shape (n_samples, d_cat)
            Categorical features (integer encoded)
        Z : np.ndarray, shape (n_samples, d_z)
            Latent factors
        cluster_labels : np.ndarray, shape (n_samples,)
            GMM cluster assignments
        """
        # Generate latent factors
        Z, cluster_labels = self.generate_latent_z()
        
        # Generate features
        X_cont = self.generate_continuous(Z)
        X_cat = self.generate_categorical(Z)
        
        return X_cont, X_cat, Z, cluster_labels
    
    def one_hot_encode_categorical(self, X_cat: np.ndarray) -> np.ndarray:
        """
        One-hot encode categorical features.
        
        Parameters:
        -----------
        X_cat : np.ndarray, shape (n_samples, d_cat)
            Categorical features (integer encoded)
        
        Returns:
        --------
        X_cat_onehot : np.ndarray, shape (n_samples, sum(K_list))
            One-hot encoded categorical features
        """
        n = X_cat.shape[0]
        X_cat_onehot = np.zeros((n, sum(self.K_list)))
        
        offset = 0
        for j in range(self.d_cat):
            K_j = self.K_list[j]
            for i in range(n):
                X_cat_onehot[i, offset + X_cat[i, j]] = 1
            offset += K_j
        
        return X_cat_onehot
    
    def to_tensors(
        self, 
        X_cont: np.ndarray, 
        X_cat: np.ndarray, 
        device: torch.device,
        one_hot: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convert numpy arrays to PyTorch tensors.
        
        Parameters:
        -----------
        X_cont : np.ndarray
            Continuous features
        X_cat : np.ndarray
            Categorical features
        device : torch.device
            Device to move tensors to
        one_hot : bool
            Whether to one-hot encode categorical features
        
        Returns:
        --------
        X_cont_tensor : torch.Tensor
            Continuous features tensor
        X_cat_tensor : torch.Tensor
            Categorical features tensor (one-hot if requested)
        """
        X_cont_tensor = torch.FloatTensor(X_cont).to(device)
        
        if one_hot:
            X_cat_onehot = self.one_hot_encode_categorical(X_cat)
            X_cat_tensor = torch.FloatTensor(X_cat_onehot).to(device)
        else:
            X_cat_tensor = torch.LongTensor(X_cat).to(device)
        
        return X_cont_tensor, X_cat_tensor
    
    # ========================================================================
    # Static methods for fixed parameter management
    # ========================================================================
    
    @staticmethod
    def generate_fixed_params(
        d_z: int,
        d_cont: int,
        d_cat: int,
        K_list: List[int],
        seed: int = 0
    ) -> Dict:
        """
        Generate fixed DGP parameters (shared across all repetitions).
        
        Parameters:
        -----------
        d_z : int
            Latent dimension
        d_cont : int
            Number of continuous features
        d_cat : int
            Number of categorical features
        K_list : List[int]
            Number of categories for each categorical feature
        seed : int
            Random seed for parameter generation
        
        Returns:
        --------
        params : Dict
            Dictionary containing fixed parameters:
            - 'b': bias for continuous features
            - 'A1': linear coefficient matrix for continuous
            - 'A2': sin coefficient matrix for continuous
            - 'W_cat': list of weight matrices for categorical (d_z, K_j)
            - 'b_cat': list of bias vectors for categorical (K_j,)
        """
        np.random.seed(seed)
        
        params = {
            # Continuous parameters
            'b': np.random.randn(d_cont) * 2,
            'A1': np.random.randn(d_cont, d_z),
            'A2': np.random.randn(d_cont, d_z) * 0.5,
            
            # Categorical parameters (logistic regression style)
            'W_cat': [np.random.randn(d_z, K) * 0.5 for K in K_list],
            'b_cat': [np.random.randn(K) for K in K_list]
        }
        
        return params
    
    @staticmethod
    def save_fixed_params(params: Dict, filepath: str):
        """
        Save fixed parameters to file.
        
        Parameters:
        -----------
        params : Dict
            Fixed parameters dictionary
        filepath : str
            Path to save file (.npz format)
        """
        # Save each W_j and b_j separately with unique keys
        save_dict = {
            'b': params['b'],
            'A1': params['A1'],
            'A2': params['A2'],
            'd_cat': len(params['W_cat'])  # Save number of categorical vars
        }
        
        # Save each W_j and b_j with indexed keys
        for j, (W_j, b_j) in enumerate(zip(params['W_cat'], params['b_cat'])):
            save_dict[f'W_cat_{j}'] = W_j
            save_dict[f'b_cat_{j}'] = b_j
        
        np.savez(filepath, **save_dict)

    @staticmethod
    def load_fixed_params(filepath: str) -> Dict:
        """
        Load fixed parameters from file.
        
        Parameters:
        -----------
        filepath : str
            Path to parameter file
        
        Returns:
        --------
        params : Dict
            Fixed parameters dictionary
        """
        data = np.load(filepath)
        
        # Load number of categorical variables
        d_cat = int(data['d_cat'])
        
        # Reconstruct W_cat and b_cat lists
        W_cat = []
        b_cat = []
        for j in range(d_cat):
            W_cat.append(data[f'W_cat_{j}'])
            b_cat.append(data[f'b_cat_{j}'])
        
        params = {
            'b': data['b'],
            'A1': data['A1'],
            'A2': data['A2'],
            'W_cat': W_cat,
            'b_cat': b_cat
        }
        
        return params