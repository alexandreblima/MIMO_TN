#!/usr/bin/env python3
"""
core/tensor_ops_torch.py
Operações tensoriais com PyTorch - suporte CPU/MPS/CUDA.
"""

import torch
import numpy as np
from typing import Tuple, List, Optional
from dataclasses import dataclass


# =============================================================================
# Device management
# =============================================================================

def get_device(prefer_gpu: bool = True) -> torch.device:
    """
    Seleciona dispositivo disponível.
    Prioridade: MPS (Apple Silicon) > CUDA > CPU
    """
    if prefer_gpu:
        if torch.backends.mps.is_available():
            return torch.device("mps")
        elif torch.cuda.is_available():
            return torch.device("cuda")
    return torch.device("cpu")


def to_torch(x: np.ndarray, device: torch.device = None) -> torch.Tensor:
    """Converte numpy array para torch tensor."""
    if device is None:
        device = get_device()
    
    # PyTorch não suporta complex64 em MPS, usar complex128
    if np.iscomplexobj(x):
        x = x.astype(np.complex128)
    
    return torch.from_numpy(x).to(device)


def to_numpy(x: torch.Tensor) -> np.ndarray:
    """Converte torch tensor para numpy array."""
    return x.detach().cpu().numpy()


# =============================================================================
# Operações básicas de tensor
# =============================================================================

def unfold_torch(X: torch.Tensor, mode: int) -> torch.Tensor:
    """
    Mode-n unfolding (matricização) de tensor 3D.
    """
    I0, I1, I2 = X.shape
    
    if mode == 0:
        return X.reshape(I0, I1 * I2)
    elif mode == 1:
        return X.permute(1, 0, 2).reshape(I1, I0 * I2)
    elif mode == 2:
        return X.permute(2, 0, 1).reshape(I2, I0 * I1)
    else:
        raise ValueError("mode deve ser 0, 1 ou 2")


def fold_torch(X_mat: torch.Tensor, mode: int, shape: Tuple[int, int, int]) -> torch.Tensor:
    """Inverso do unfolding."""
    I0, I1, I2 = shape
    
    if mode == 0:
        return X_mat.reshape(I0, I1, I2)
    elif mode == 1:
        return X_mat.reshape(I1, I0, I2).permute(1, 0, 2)
    elif mode == 2:
        return X_mat.reshape(I2, I0, I1).permute(1, 2, 0)
    else:
        raise ValueError("mode deve ser 0, 1 ou 2")


def mode_n_product_torch(X: torch.Tensor, U: torch.Tensor, mode: int) -> torch.Tensor:
    """Produto modo-n: Y = X ×_n U"""
    if mode == 0:
        return torch.tensordot(U, X, dims=([1], [0]))
    elif mode == 1:
        Y = torch.tensordot(U, X, dims=([1], [1]))
        return Y.permute(1, 0, 2)
    elif mode == 2:
        Y = torch.tensordot(U, X, dims=([1], [2]))
        return Y.permute(1, 2, 0)
    else:
        raise ValueError("mode deve ser 0, 1 ou 2")


def khatri_rao_torch(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Khatri-Rao product (column-wise Kronecker) - vetorizado.
    A: (I, R), B: (J, R) -> (I*J, R)
    """
    I, R = A.shape
    J, _ = B.shape
    
    # Vetorizado: outer product por coluna
    # A[:, r] ⊗ B[:, r] = A[:, r].unsqueeze(1) * B[:, r].unsqueeze(0)
    # Resultado: (I, J, R) -> reshape para (I*J, R)
    result = A.unsqueeze(1) * B.unsqueeze(0)  # (I, J, R)
    return result.reshape(I * J, R)


# =============================================================================
# Tucker / HOSVD - PyTorch
# =============================================================================

@dataclass
class TuckerDecompositionTorch:
    """Resultado da decomposição Tucker em PyTorch."""
    core: torch.Tensor
    factors: List[torch.Tensor]
    ranks: Tuple[int, int, int]
    
    def reconstruct(self) -> torch.Tensor:
        """Reconstrói tensor."""
        X = self.core
        for mode, U in enumerate(self.factors):
            X = mode_n_product_torch(X, U, mode)
        return X
    
    def to_numpy(self):
        """Converte para numpy."""
        from .tensor_ops import TuckerDecomposition
        return TuckerDecomposition(
            core=to_numpy(self.core),
            factors=[to_numpy(U) for U in self.factors],
            ranks=self.ranks
        )


def hosvd_torch(X: torch.Tensor, ranks: Tuple[int, int, int]) -> TuckerDecompositionTorch:
    """
    HOSVD truncado em PyTorch.
    """
    r0, r1, r2 = ranks
    factors = []
    
    for mode, r in enumerate([r0, r1, r2]):
        X_mat = unfold_torch(X, mode)
        # SVD - torch.linalg.svd é mais estável
        U, S, Vh = torch.linalg.svd(X_mat, full_matrices=False)
        factors.append(U[:, :r])
    
    # Core tensor
    G = X.clone()
    for mode, U in enumerate(factors):
        G = mode_n_product_torch(G, U.conj().T, mode)
    
    return TuckerDecompositionTorch(core=G, factors=factors, ranks=ranks)


def hosvd_truncate_torch(X: torch.Tensor, ranks: Tuple[int, int, int]) -> torch.Tensor:
    """HOSVD truncado - retorna tensor reconstruído."""
    decomp = hosvd_torch(X, ranks)
    return decomp.reconstruct()


def tucker_completion_torch(
    Y: torch.Tensor,
    mask: torch.Tensor,
    ranks: Tuple[int, int, int],
    n_iters: int = 20,
    tol: float = 1e-6
) -> torch.Tensor:
    """
    Tensor completion via projeção alternada (PyTorch).
    """
    X = Y.clone()
    prev_norm = float('inf')
    
    for it in range(n_iters):
        X = hosvd_truncate_torch(X, ranks)
        X[mask] = Y[mask]
        
        curr_norm = torch.norm(X).item()
        rel_change = abs(curr_norm - prev_norm) / (prev_norm + 1e-12)
        
        if rel_change < tol:
            break
        prev_norm = curr_norm
    
    return X


# =============================================================================
# CP-ALS - PyTorch (vetorizado)
# =============================================================================

@dataclass
class CPDecompositionTorch:
    """Resultado da decomposição CP em PyTorch."""
    weights: torch.Tensor
    factors: List[torch.Tensor]
    rank: int
    
    def reconstruct(self) -> torch.Tensor:
        """Reconstrói tensor usando einsum (rápido)."""
        A, B, C = self.factors
        # X[i,j,k] = Σ_r weights[r] * A[i,r] * B[j,r] * C[k,r]
        # Usando einsum para vetorização completa
        return torch.einsum('r,ir,jr,kr->ijk', self.weights, A, B, C)
    
    def to_numpy(self):
        """Converte para numpy."""
        from .tensor_ops import CPDecomposition
        return CPDecomposition(
            weights=to_numpy(self.weights),
            factors=[to_numpy(f) for f in self.factors],
            rank=self.rank
        )


def cp_als_torch(
    X: torch.Tensor,
    rank: int,
    n_iters: int = 100,
    tol: float = 1e-6,
    init: str = 'svd'
) -> CPDecompositionTorch:
    """
    CP-ALS em PyTorch - totalmente vetorizado.
    """
    I, J, K = X.shape
    R = rank
    device = X.device
    dtype = X.dtype
    
    # Inicialização
    if init == 'svd':
        U0, _, _ = torch.linalg.svd(unfold_torch(X, 0), full_matrices=False)
        U1, _, _ = torch.linalg.svd(unfold_torch(X, 1), full_matrices=False)
        U2, _, _ = torch.linalg.svd(unfold_torch(X, 2), full_matrices=False)
        A = U0[:, :R].clone()
        B = U1[:, :R].clone()
        C = U2[:, :R].clone()
    else:
        A = torch.randn(I, R, dtype=dtype, device=device)
        B = torch.randn(J, R, dtype=dtype, device=device)
        C = torch.randn(K, R, dtype=dtype, device=device)
    
    # Normalizar
    A = A / (torch.norm(A, dim=0, keepdim=True) + 1e-12)
    B = B / (torch.norm(B, dim=0, keepdim=True) + 1e-12)
    C = C / (torch.norm(C, dim=0, keepdim=True) + 1e-12)
    
    prev_fit = -float('inf')
    reg = 1e-10 * torch.eye(R, dtype=dtype, device=device)
    
    for it in range(n_iters):
        # Update A
        CB = khatri_rao_torch(C, B)
        X0 = unfold_torch(X, 0)
        G = (C.conj().T @ C) * (B.conj().T @ B) + reg
        A = X0 @ CB.conj() @ torch.linalg.pinv(G)
        
        # Update B
        CA = khatri_rao_torch(C, A)
        X1 = unfold_torch(X, 1)
        G = (C.conj().T @ C) * (A.conj().T @ A) + reg
        B = X1 @ CA.conj() @ torch.linalg.pinv(G)
        
        # Update C
        BA = khatri_rao_torch(B, A)
        X2 = unfold_torch(X, 2)
        G = (B.conj().T @ B) * (A.conj().T @ A) + reg
        C = X2 @ BA.conj() @ torch.linalg.pinv(G)
        
        # Normalizar e extrair pesos
        norm_a = torch.norm(A, dim=0)
        norm_b = torch.norm(B, dim=0)
        norm_c = torch.norm(C, dim=0)
        
        weights = norm_a * norm_b * norm_c
        A = A / (norm_a + 1e-12)
        B = B / (norm_b + 1e-12)
        C = C / (norm_c + 1e-12)
        
        # Checar convergência
        X_rec = torch.einsum('r,ir,jr,kr->ijk', weights, A, B, C)
        residual = torch.norm(X - X_rec).item()
        norm_X = torch.norm(X).item() + 1e-12
        fit = 1.0 - residual / norm_X
        
        if abs(fit - prev_fit) < tol:
            break
        prev_fit = fit
    
    return CPDecompositionTorch(weights=weights.real, factors=[A, B, C], rank=R)


def cp_completion_torch(
    Y: torch.Tensor,
    mask: torch.Tensor,
    rank: int,
    n_iters: int = 30,
    als_iters: int = 10,
    tol: float = 1e-6
) -> torch.Tensor:
    """Tensor completion via CP com projeção alternada (PyTorch)."""
    X = Y.clone()
    prev_norm = float('inf')
    
    for it in range(n_iters):
        decomp = cp_als_torch(X, rank=rank, n_iters=als_iters, tol=tol)
        X = decomp.reconstruct()
        X[mask] = Y[mask]
        
        curr_norm = torch.norm(X).item()
        if abs(curr_norm - prev_norm) / (prev_norm + 1e-12) < tol:
            break
        prev_norm = curr_norm
    
    return X


# =============================================================================
# Estimadores PyTorch
# =============================================================================

class TuckerEstimatorTorch:
    """Estimador Tucker em PyTorch."""
    
    def __init__(self, ranks: Tuple[int, int, int] = (4, 4, 6),
                 n_iters: int = 20, device: torch.device = None):
        self.ranks = ranks
        self.n_iters = n_iters
        self.device = device or get_device()
    
    def estimate(self, Y: np.ndarray, mask: np.ndarray) -> np.ndarray:
        Y_t = to_torch(Y, self.device)
        mask_t = torch.from_numpy(mask).to(self.device)
        
        H_est = tucker_completion_torch(Y_t, mask_t, self.ranks, self.n_iters)
        
        return to_numpy(H_est)
    
    @property
    def name(self) -> str:
        return f"Tucker{self.ranks}[{self.device.type}]"


class CPEstimatorTorch:
    """Estimador CP em PyTorch."""
    
    def __init__(self, rank: int = 5, n_iters: int = 30, 
                 als_iters: int = 10, device: torch.device = None):
        self.rank = rank
        self.n_iters = n_iters
        self.als_iters = als_iters
        self.device = device or get_device()
    
    def estimate(self, Y: np.ndarray, mask: np.ndarray) -> np.ndarray:
        Y_t = to_torch(Y, self.device)
        mask_t = torch.from_numpy(mask).to(self.device)
        
        H_est = cp_completion_torch(Y_t, mask_t, self.rank, 
                                     self.n_iters, self.als_iters)
        
        return to_numpy(H_est)
    
    @property
    def name(self) -> str:
        return f"CP(R={self.rank})[{self.device.type}]"


# =============================================================================
# Benchmark utility
# =============================================================================

def benchmark_devices(Nr=32, Nt=32, Nf=128, ranks=(4, 4, 6), n_runs=5):
    """
    Compara performance entre CPU e GPU (MPS/CUDA).
    """
    import time
    
    print(f"Benchmark: Tucker HOSVD ({Nr}×{Nt}×{Nf}), ranks={ranks}")
    print("=" * 50)
    
    # Gerar tensor de teste
    np.random.seed(42)
    X_np = (np.random.randn(Nr, Nt, Nf) + 1j * np.random.randn(Nr, Nt, Nf)).astype(np.complex128)
    
    results = {}
    
    for device_name in ['cpu', 'mps', 'cuda']:
        if device_name == 'mps' and not torch.backends.mps.is_available():
            continue
        if device_name == 'cuda' and not torch.cuda.is_available():
            continue
        
        device = torch.device(device_name)
        X_t = to_torch(X_np, device)
        
        # Warmup
        _ = hosvd_truncate_torch(X_t, ranks)
        
        # Timing
        times = []
        for _ in range(n_runs):
            if device_name != 'cpu':
                torch.mps.synchronize() if device_name == 'mps' else torch.cuda.synchronize()
            
            t0 = time.perf_counter()
            _ = hosvd_truncate_torch(X_t, ranks)
            
            if device_name != 'cpu':
                torch.mps.synchronize() if device_name == 'mps' else torch.cuda.synchronize()
            
            times.append(time.perf_counter() - t0)
        
        mean_time = np.mean(times) * 1000  # ms
        std_time = np.std(times) * 1000
        results[device_name] = mean_time
        
        print(f"  {device_name:5s}: {mean_time:7.2f} ± {std_time:.2f} ms")
    
    # Speedup
    if 'cpu' in results:
        print("-" * 50)
        for dev, t in results.items():
            if dev != 'cpu':
                speedup = results['cpu'] / t
                print(f"  {dev} speedup: {speedup:.1f}×")
    
    return results
