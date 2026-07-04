#!/usr/bin/env python3
"""
core/tensor_ops.py
Operações tensoriais: unfolding, mode-n product, decomposições.
"""

import numpy as np
from typing import Tuple, List, Optional
from dataclasses import dataclass


# =============================================================================
# Operações básicas de tensor
# =============================================================================

def unfold(X: np.ndarray, mode: int) -> np.ndarray:
    """
    Mode-n unfolding (matricização) de tensor 3D.
    
    Args:
        X: Tensor 3D (I0, I1, I2)
        mode: Modo de unfolding (0, 1, ou 2)
        
    Returns:
        Matriz unfolded
    """
    if X.ndim != 3:
        raise ValueError("Apenas tensores 3D suportados")
    
    I0, I1, I2 = X.shape
    
    if mode == 0:
        return X.reshape(I0, I1 * I2)
    elif mode == 1:
        return np.transpose(X, (1, 0, 2)).reshape(I1, I0 * I2)
    elif mode == 2:
        return np.transpose(X, (2, 0, 1)).reshape(I2, I0 * I1)
    else:
        raise ValueError("mode deve ser 0, 1 ou 2")


def fold(X_mat: np.ndarray, mode: int, shape: Tuple[int, int, int]) -> np.ndarray:
    """
    Inverso do unfolding.
    
    Args:
        X_mat: Matriz unfolded
        mode: Modo usado no unfolding
        shape: Shape original (I0, I1, I2)
        
    Returns:
        Tensor 3D reconstruído
    """
    I0, I1, I2 = shape
    
    if mode == 0:
        return X_mat.reshape(I0, I1, I2)
    elif mode == 1:
        return np.transpose(X_mat.reshape(I1, I0, I2), (1, 0, 2))
    elif mode == 2:
        return np.transpose(X_mat.reshape(I2, I0, I1), (1, 2, 0))
    else:
        raise ValueError("mode deve ser 0, 1 ou 2")


def mode_n_product(X: np.ndarray, U: np.ndarray, mode: int) -> np.ndarray:
    """
    Produto modo-n: Y = X ×_n U
    
    Args:
        X: Tensor 3D
        U: Matriz (J, I_mode)
        mode: Modo do produto
        
    Returns:
        Tensor com dimensão mode substituída por J
    """
    if X.ndim != 3:
        raise ValueError("Apenas tensores 3D")
    
    if mode == 0:
        return np.tensordot(U, X, axes=(1, 0))
    elif mode == 1:
        Y = np.tensordot(U, X, axes=(1, 1))
        return np.transpose(Y, (1, 0, 2))
    elif mode == 2:
        Y = np.tensordot(U, X, axes=(1, 2))
        return np.transpose(Y, (1, 2, 0))
    else:
        raise ValueError("mode deve ser 0, 1 ou 2")


# =============================================================================
# Decomposição Tucker / HOSVD
# =============================================================================

@dataclass
class TuckerDecomposition:
    """Resultado da decomposição Tucker."""
    core: np.ndarray          # Tensor núcleo G
    factors: List[np.ndarray] # Matrizes de fatores [U0, U1, U2]
    ranks: Tuple[int, int, int]
    
    def reconstruct(self) -> np.ndarray:
        """Reconstrói tensor a partir da decomposição."""
        X = self.core
        for mode, U in enumerate(self.factors):
            X = mode_n_product(X, U, mode)
        return X
    
    @property
    def compression_ratio(self) -> float:
        """Razão de compressão."""
        original = np.prod([U.shape[0] for U in self.factors])
        compressed = np.prod(self.ranks) + sum(
            U.shape[0] * U.shape[1] for U in self.factors
        )
        return original / compressed


def hosvd(X: np.ndarray, ranks: Optional[Tuple[int, int, int]] = None,
          energy_threshold: float = 0.99) -> TuckerDecomposition:
    """
    Higher-Order SVD (HOSVD) truncado.
    
    Args:
        X: Tensor 3D
        ranks: Ranks de truncamento (r0, r1, r2). Se None, usa energy_threshold.
        energy_threshold: Fração de energia a preservar (se ranks=None)
        
    Returns:
        TuckerDecomposition com core e fatores
    """
    factors = []
    computed_ranks = []
    
    for mode in range(3):
        X_mat = unfold(X, mode)
        U, S, _ = np.linalg.svd(X_mat, full_matrices=False)
        
        if ranks is not None:
            r = ranks[mode]
        else:
            # Determinar rank por energia
            energy = np.cumsum(S**2) / (np.sum(S**2) + 1e-12)
            r = int(np.searchsorted(energy, energy_threshold) + 1)
            r = min(r, len(S))
        
        factors.append(U[:, :r])
        computed_ranks.append(r)
    
    # Calcular core
    G = X.copy()
    for mode, U in enumerate(factors):
        G = mode_n_product(G, np.conj(U).T, mode)
    
    return TuckerDecomposition(
        core=G,
        factors=factors,
        ranks=tuple(computed_ranks)
    )


def hosvd_truncate(X: np.ndarray, ranks: Tuple[int, int, int]) -> np.ndarray:
    """
    HOSVD truncado one-shot (reconstrução direta).
    
    Args:
        X: Tensor 3D
        ranks: Ranks de truncamento
        
    Returns:
        Tensor reconstruído de baixo rank
    """
    decomp = hosvd(X, ranks)
    return decomp.reconstruct()


# =============================================================================
# Tensor Completion via Projeção Alternada
# =============================================================================

def tucker_completion_ap(
    Y: np.ndarray,
    mask: np.ndarray,
    ranks: Tuple[int, int, int],
    n_iters: int = 20,
    tol: float = 1e-6,
    verbose: bool = False
) -> np.ndarray:
    """
    Tensor completion via projeção alternada (HOSVD + enforce Ω).
    
    Algoritmo:
        1. Inicializa com Y (zero-fill)
        2. Projeta no espaço Tucker de baixo rank
        3. Enforce observações em Ω
        4. Repete até convergência
    
    Args:
        Y: Observações (zeros onde não observado)
        mask: Máscara booleana de posições observadas
        ranks: Tucker ranks
        n_iters: Número máximo de iterações
        tol: Tolerância para convergência
        verbose: Se True, imprime progresso
        
    Returns:
        Tensor completado
    """
    X = Y.copy()
    prev_norm = None

    for it in range(n_iters):
        # Projeção low-rank
        X = hosvd_truncate(X, ranks)
        
        # Enforce observações
        X[mask] = Y[mask]
        
        # Checar convergência
        curr_norm = np.linalg.norm(X)
        if prev_norm is None:
            rel_change = np.inf
        else:
            rel_change = abs(curr_norm - prev_norm) / (prev_norm + 1e-12)
        
        if verbose and (it % 5 == 0 or it == n_iters - 1):
            print(f"  Iter {it+1:3d}: ||X||={curr_norm:.4e}, rel_change={rel_change:.4e}")
        
        if prev_norm is not None and rel_change < tol:
            if verbose:
                print(f"  Convergiu em {it+1} iterações")
            break
            
        prev_norm = curr_norm
    
    return X


# =============================================================================
# Decomposição CP (PARAFAC) - Para expansão futura
# =============================================================================

@dataclass
class CPDecomposition:
    """Resultado da decomposição CP."""
    weights: np.ndarray       # Pesos λ
    factors: List[np.ndarray] # Matrizes de fatores [A, B, C]
    rank: int
    
    def reconstruct(self) -> np.ndarray:
        """Reconstrói tensor: X = Σᵣ λᵣ aᵣ ⊗ bᵣ ⊗ cᵣ"""
        A, B, C = self.factors
        I, J, K = A.shape[0], B.shape[0], C.shape[0]
        
        X = np.zeros((I, J, K), dtype=A.dtype)
        for r in range(self.rank):
            X += self.weights[r] * np.einsum('i,j,k->ijk', A[:,r], B[:,r], C[:,r])
        return X


def _khatri_rao(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Produto Khatri-Rao (column-wise Kronecker) de duas matrizes.
    
    A: (I, R), B: (J, R) -> C: (I*J, R)
    """
    I, R = A.shape
    J, _ = B.shape
    
    C = np.zeros((I * J, R), dtype=A.dtype)
    for r in range(R):
        C[:, r] = np.outer(A[:, r], B[:, r]).ravel()
    
    return C


def cp_als(
    X: np.ndarray, 
    rank: int, 
    n_iters: int = 100,
    tol: float = 1e-6, 
    seed: int = 0,
    init: str = 'random',
    verbose: bool = False
) -> CPDecomposition:
    """
    CP decomposition via ALS (Alternating Least Squares).
    
    Decompõe X ≈ Σᵣ λᵣ · aᵣ ⊗ bᵣ ⊗ cᵣ
    
    Algoritmo:
        1. Inicializa A, B, C
        2. Fixa B, C → resolve A via LS
        3. Fixa A, C → resolve B via LS
        4. Fixa A, B → resolve C via LS
        5. Repete até convergência
    
    Args:
        X: Tensor 3D (I, J, K)
        rank: Rank CP (R)
        n_iters: Número máximo de iterações
        tol: Tolerância para convergência
        seed: Semente para inicialização
        init: 'random', 'svd', ou 'hosvd'
        verbose: Se True, imprime progresso
        
    Returns:
        CPDecomposition com weights e factors
    """
    rng = np.random.default_rng(seed)
    I, J, K = X.shape
    dtype = X.dtype
    R = rank
    
    # Inicialização
    if init == 'random':
        A = (rng.standard_normal((I, R)) + 1j * rng.standard_normal((I, R))).astype(dtype)
        B = (rng.standard_normal((J, R)) + 1j * rng.standard_normal((J, R))).astype(dtype)
        C = (rng.standard_normal((K, R)) + 1j * rng.standard_normal((K, R))).astype(dtype)
    elif init == 'svd' or init == 'hosvd':
        # Inicialização via SVD dos unfoldings
        X0 = unfold(X, 0)
        X1 = unfold(X, 1)
        X2 = unfold(X, 2)
        
        U0, _, _ = np.linalg.svd(X0, full_matrices=False)
        U1, _, _ = np.linalg.svd(X1, full_matrices=False)
        U2, _, _ = np.linalg.svd(X2, full_matrices=False)
        
        A = U0[:, :R].astype(dtype)
        B = U1[:, :R].astype(dtype)
        C = U2[:, :R].astype(dtype)
    else:
        raise ValueError(f"init desconhecido: {init}")
    
    # Normalizar colunas iniciais
    for r in range(R):
        A[:, r] /= (np.linalg.norm(A[:, r]) + 1e-12)
        B[:, r] /= (np.linalg.norm(B[:, r]) + 1e-12)
        C[:, r] /= (np.linalg.norm(C[:, r]) + 1e-12)
    
    # ALS iterations
    prev_fit = -np.inf
    weights = np.ones(R, dtype=np.float64)
    
    for it in range(n_iters):
        A_prev = A.copy()
        B_prev = B.copy()
        C_prev = C.copy()
        weights_prev = weights.copy()

        # Update A: X_(0) ≈ A ((B ⊙ C) diag(λ))^T
        BC = _khatri_rao(B, C) * weights[np.newaxis, :]
        X0 = unfold(X, 0)
        G = np.conj(BC).T @ BC + 1e-10 * np.eye(R, dtype=dtype)
        A = X0 @ np.conj(BC) @ np.linalg.pinv(G)
        for r in range(R):
            norm_a = np.linalg.norm(A[:, r]) + 1e-12
            A[:, r] /= norm_a
            weights[r] *= norm_a

        # Update B: X_(1) ≈ B ((A ⊙ C) diag(λ))^T
        AC = _khatri_rao(A, C) * weights[np.newaxis, :]
        X1 = unfold(X, 1)
        G = np.conj(AC).T @ AC + 1e-10 * np.eye(R, dtype=dtype)
        B = X1 @ np.conj(AC) @ np.linalg.pinv(G)
        for r in range(R):
            norm_b = np.linalg.norm(B[:, r]) + 1e-12
            B[:, r] /= norm_b
            weights[r] *= norm_b

        # Update C: X_(2) ≈ C ((A ⊙ B) diag(λ))^T
        AB = _khatri_rao(A, B) * weights[np.newaxis, :]
        X2 = unfold(X, 2)
        G = np.conj(AB).T @ AB + 1e-10 * np.eye(R, dtype=dtype)
        C = X2 @ np.conj(AB) @ np.linalg.pinv(G)
        for r in range(R):
            norm_c = np.linalg.norm(C[:, r]) + 1e-12
            C[:, r] /= norm_c
            weights[r] *= norm_c

        # Guarda numérica: evita propagação de NaN/Inf
        if (not np.all(np.isfinite(A)) or not np.all(np.isfinite(B)) or
                not np.all(np.isfinite(C)) or not np.all(np.isfinite(weights))):
            if verbose:
                print(f"  [CP-ALS] Instabilidade numérica em it={it+1}; revertendo último passo.")
            A, B, C, weights = A_prev, B_prev, C_prev, weights_prev
            break
        
        # Calcular fit
        X_rec = _cp_reconstruct(weights.astype(dtype), [A, B, C])
        residual = np.linalg.norm(X - X_rec)
        norm_X = np.linalg.norm(X) + 1e-12
        fit = 1.0 - residual / norm_X
        
        if verbose and (it % 10 == 0 or it == n_iters - 1):
            print(f"  CP-ALS iter {it+1:3d}: fit = {fit:.6f}, residual = {residual:.4e}")
        
        # Convergência
        if abs(fit - prev_fit) < tol:
            if verbose:
                print(f"  Convergiu em {it+1} iterações")
            break
        
        prev_fit = fit

    # Segurança final: re-normaliza fatores sem perder escala acumulada em λ
    for r in range(R):
        norm_a = np.linalg.norm(A[:, r]) + 1e-12
        norm_b = np.linalg.norm(B[:, r]) + 1e-12
        norm_c = np.linalg.norm(C[:, r]) + 1e-12
        A[:, r] /= norm_a
        B[:, r] /= norm_b
        C[:, r] /= norm_c
        weights[r] *= (norm_a * norm_b * norm_c)
    
    return CPDecomposition(
        weights=weights.astype(dtype),
        factors=[A, B, C],
        rank=R
    )


def _cp_reconstruct(weights: np.ndarray, factors: List[np.ndarray]) -> np.ndarray:
    """Reconstrói tensor a partir de decomposição CP."""
    A, B, C = factors
    I, R = A.shape
    J = B.shape[0]
    K = C.shape[0]
    
    X = np.zeros((I, J, K), dtype=A.dtype)
    for r in range(R):
        X += weights[r] * np.einsum('i,j,k->ijk', A[:, r], B[:, r], C[:, r])
    
    return X


def cp_reconstruct(decomp: CPDecomposition) -> np.ndarray:
    """Reconstrói tensor a partir de CPDecomposition."""
    return _cp_reconstruct(decomp.weights, decomp.factors)


def cp_completion_als(
    Y: np.ndarray,
    mask: np.ndarray,
    rank: int,
    n_iters: int = 50,
    n_inner: int = 5,
    tol: float = 1e-6,
    seed: int = 0,
    verbose: bool = False
) -> np.ndarray:
    """
    Tensor completion com CP-ALS + projeção de consistência nos dados.

    Algoritmo:
      1) Inicializa X com zero-fill (Y).
      2) Ajusta CP de rank fixo em X via ALS (n_inner iterações internas).
      3) Reconstrói X_cp e impõe X_cp[mask] = Y[mask] (data consistency).
      4) Repete até convergência em norma relativa.
    
    Args:
        Y: Observações (zeros onde não observado)
        mask: Máscara booleana de posições observadas
        rank: Rank CP desejado
        n_iters: Iterações externas (projection loops)
        n_inner: Iterações ALS internas por loop
        tol: Tolerância
        seed: Semente
        verbose: Se True, imprime progresso
        
    Returns:
        Tensor completado
    """
    X = Y.copy()
    denom = np.linalg.norm(X.ravel()) + 1e-12

    for it in range(max(1, int(n_iters))):
        decomp = cp_als(
            X,
            rank=rank,
            n_iters=max(1, int(n_inner)),
            tol=tol,
            seed=int(seed) + 53 * it,
            init="svd" if it == 0 else "random",
            verbose=False,
        )
        X_new = cp_reconstruct(decomp)
        if not np.all(np.isfinite(X_new)):
            if verbose:
                print(f"  [CP-proj] Non-finite reconstruction at iter {it+1}; keeping previous iterate.")
            X_new = X.copy()
        else:
            x_norm = np.linalg.norm(X_new.ravel())
            y_norm = np.linalg.norm(Y.ravel()) + 1e-12
            max_ratio = 1e6
            if x_norm > max_ratio * y_norm:
                scale = (max_ratio * y_norm) / (x_norm + 1e-12)
                X_new = X_new * scale
                if verbose:
                    print(f"  [CP-proj] Clipped reconstruction norm at iter {it+1} (scale={scale:.3e}).")
        X_new[mask] = Y[mask]

        rel_change = np.linalg.norm((X_new - X).ravel()) / denom
        if verbose and (it % 5 == 0 or it == n_iters - 1):
            print(f"  CP-proj iter {it+1:3d}: rel_change = {rel_change:.4e}")

        X = X_new
        if rel_change < tol:
            if verbose:
                print(f"  Convergiu em {it+1} iterações")
            break

    return X


def cp_weighted_als(
    Y: np.ndarray,
    W: np.ndarray,
    rank: int,
    n_iters: int = 100,
    tol: float = 1e-6,
    seed: int = 0,
    verbose: bool = False
) -> CPDecomposition:
    """
    CP-WALS: Weighted ALS para tensor completion.
    
    Minimiza: ||W ⊙ (Y - X̂)||² onde X̂ = Σᵣ λᵣ aᵣ ⊗ bᵣ ⊗ cᵣ
    
    W[i,j,k] = 1 se observado, 0 caso contrário.
    
    Mais preciso que projeção alternada, mas mais lento.
    
    Args:
        Y: Observações
        W: Pesos (máscara como float)
        rank: Rank CP
        n_iters: Iterações máximas
        tol: Tolerância
        seed: Semente
        verbose: Se True, imprime progresso
        
    Returns:
        CPDecomposition
    """
    rng = np.random.default_rng(seed)
    I, J, K = Y.shape
    dtype = Y.dtype
    R = rank
    
    # Inicialização HOSVD
    Y_filled = Y.copy()
    Y_filled[W < 0.5] = 0  # zero-fill
    
    X0 = unfold(Y_filled, 0)
    X1 = unfold(Y_filled, 1)
    X2 = unfold(Y_filled, 2)
    
    U0, _, _ = np.linalg.svd(X0, full_matrices=False)
    U1, _, _ = np.linalg.svd(X1, full_matrices=False)
    U2, _, _ = np.linalg.svd(X2, full_matrices=False)
    
    A = U0[:, :R].astype(dtype)
    B = U1[:, :R].astype(dtype)
    C = U2[:, :R].astype(dtype)
    
    weights = np.ones(R, dtype=np.float64)
    prev_loss = np.inf
    
    for it in range(n_iters):
        # Update A: resolver para cada linha i
        for i in range(I):
            # Y[i,:,:] ≈ Σᵣ λᵣ A[i,r] (B[:,r] ⊗ C[:,r])
            # Weighted: W[i,:,:] ⊙ (Y[i,:,:] - ...)
            
            w_slice = W[i, :, :]
            y_slice = Y[i, :, :]
            
            # Construir sistema linear para A[i,:]
            # Khatri-Rao B ⊙ C: (J*K, R)
            BC = _khatri_rao(B, C)
            BC = BC * weights[np.newaxis, :]
            
            # Aplicar pesos
            w_vec = w_slice.ravel()
            y_vec = y_slice.ravel()
            
            # (W ⊙ BC)^H (W ⊙ BC) A[i,:] = (W ⊙ BC)^H (W ⊙ y)
            WBC = BC * w_vec[:, np.newaxis]
            
            G = np.conj(WBC).T @ WBC + 1e-10 * np.eye(R)
            rhs = np.conj(WBC).T @ (w_vec * y_vec)
            
            A[i, :] = np.linalg.solve(G, rhs)
        
        # Normalizar A e absorver escala em λ
        for r in range(R):
            norm_a = np.linalg.norm(A[:, r]) + 1e-12
            A[:, r] /= norm_a
            weights[r] *= norm_a
        
        # Update B
        for j in range(J):
            w_slice = W[:, j, :]
            y_slice = Y[:, j, :]
            
            AC = _khatri_rao(A, C)
            AC = AC * weights[np.newaxis, :]
            w_vec = w_slice.ravel()
            y_vec = y_slice.ravel()
            
            WAC = AC * w_vec[:, np.newaxis]
            G = np.conj(WAC).T @ WAC + 1e-10 * np.eye(R)
            rhs = np.conj(WAC).T @ (w_vec * y_vec)
            
            B[j, :] = np.linalg.solve(G, rhs)
        
        # Normalizar B e absorver escala em λ
        for r in range(R):
            norm_b = np.linalg.norm(B[:, r]) + 1e-12
            B[:, r] /= norm_b
            weights[r] *= norm_b
        
        # Update C
        for k in range(K):
            w_slice = W[:, :, k]
            y_slice = Y[:, :, k]
            
            AB = _khatri_rao(A, B)
            AB = AB * weights[np.newaxis, :]
            w_vec = w_slice.ravel()
            y_vec = y_slice.ravel()
            
            WAB = AB * w_vec[:, np.newaxis]
            G = np.conj(WAB).T @ WAB + 1e-10 * np.eye(R)
            rhs = np.conj(WAB).T @ (w_vec * y_vec)
            
            C[k, :] = np.linalg.solve(G, rhs)
        
        # Normalizar C e absorver escala em λ
        for r in range(R):
            norm_c = np.linalg.norm(C[:, r]) + 1e-12
            C[:, r] /= norm_c
            weights[r] *= norm_c
        
        # Calcular loss
        X_rec = _cp_reconstruct(weights, [A, B, C])
        loss = np.linalg.norm(W * (Y - X_rec)) ** 2
        
        if verbose and (it % 10 == 0 or it == n_iters - 1):
            print(f"  CP-WALS iter {it+1:3d}: loss = {loss:.4e}")
        
        # Convergência (pula na 1a iteração: prev_loss = inf)
        if np.isfinite(prev_loss):
            rel_change = abs(loss - prev_loss) / (abs(prev_loss) + 1e-12)
            if rel_change < tol:
                if verbose:
                    print(f"  Convergiu em {it+1} iterações")
                break
        
        prev_loss = loss

    # Segurança final: re-normaliza colunas sem perder escala acumulada em λ
    for r in range(R):
        norm_a = np.linalg.norm(A[:, r]) + 1e-12
        norm_b = np.linalg.norm(B[:, r]) + 1e-12
        norm_c = np.linalg.norm(C[:, r]) + 1e-12
        A[:, r] /= norm_a
        B[:, r] /= norm_b
        C[:, r] /= norm_c
        weights[r] *= (norm_a * norm_b * norm_c)
    
    return CPDecomposition(weights=weights.astype(dtype), factors=[A, B, C], rank=R)


# =============================================================================
# Tensor Train (TT) - Para expansão futura
# =============================================================================

@dataclass  
class TTDecomposition:
    """Resultado da decomposição Tensor Train."""
    cores: List[np.ndarray]  # Lista de cores TT
    ranks: List[int]         # TT-ranks
    
    def reconstruct(self) -> np.ndarray:
        """Reconstrói tensor a partir dos cores TT."""
        raise NotImplementedError("TT reconstruct será implementado")


def tt_svd(X: np.ndarray, max_rank: int = None, 
           tol: float = 1e-6) -> TTDecomposition:
    """
    TT-SVD decomposition.
    
    Placeholder para implementação futura.
    """
    raise NotImplementedError("TT-SVD será implementado no próximo passo")
