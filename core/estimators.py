#!/usr/bin/env python3
"""
core/estimators.py
Estimadores de canal: LS, Tucker, (futuro: NN-based).
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any, Optional, Iterable
from dataclasses import dataclass

from .tensor_ops import (
    hosvd_truncate, tucker_completion_ap, TuckerDecomposition,
    cp_als, cp_completion_als, cp_weighted_als, cp_reconstruct, CPDecomposition
)
from .tucker_completion import riemannian_vandermonde_tucker_completion
from .metrics import nmse_observed
from .channel import ula_steering


@dataclass
class EstimationResult:
    """Resultado de estimação de canal."""
    H_est: np.ndarray           # Canal estimado
    method: str                  # Nome do método
    params: Dict[str, Any]       # Parâmetros usados
    iterations: Optional[int] = None  # Iterações (se iterativo)
    
    def nmse(self, H_true: np.ndarray) -> float:
        """Calcula NMSE em relação ao canal verdadeiro."""
        num = np.linalg.norm((self.H_est - H_true).ravel()) ** 2
        den = np.linalg.norm(H_true.ravel()) ** 2 + 1e-12
        return float(np.real(num / den))


class ChannelEstimator(ABC):
    """Classe base para estimadores de canal."""
    
    @abstractmethod
    def estimate(self, Y: np.ndarray, mask: np.ndarray, 
                 **kwargs) -> EstimationResult:
        """
        Estima canal a partir de observações.
        
        Args:
            Y: Observações (zeros onde não observado)
            mask: Máscara booleana de pilotos
            **kwargs: Parâmetros adicionais
            
        Returns:
            EstimationResult com canal estimado
        """
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Nome do estimador."""
        pass


class LSEstimator(ChannelEstimator):
    """
    Estimador Least Squares (zero-fill baseline).
    
    Simplesmente retorna as observações com zeros nas posições não observadas.
    """
    
    def estimate(self, Y: np.ndarray, mask: np.ndarray, 
                 **kwargs) -> EstimationResult:
        return EstimationResult(
            H_est=Y.copy(),
            method=self.name,
            params={}
        )
    
    @property
    def name(self) -> str:
        return "LS (zero-fill)"


# =============================================================================
# LMMSE helper + estimator
# =============================================================================

def estimate_lmmse_covariance(samples: Iterable[np.ndarray]) -> np.ndarray:
    """
    Estima covariância espacial R = E[h h^H] a partir de amostras H.

    Cada H deve ter shape (Nr, Nt, Nf). A covariância é calculada sobre o vetor
    espacial h (Nr*Nt) e média em todas as subportadoras e amostras.
    """
    R = None
    count = 0

    for H in samples:
        if H.ndim != 3:
            raise ValueError(f"Expected H with 3 dims (Nr,Nt,Nf), got {H.shape}")
        Nr, Nt, Nf = H.shape
        N = Nr * Nt
        Hs = H.reshape(N, Nf)
        if R is None:
            R = np.zeros((N, N), dtype=H.dtype)
        R += Hs @ Hs.conj().T
        count += Nf

    if R is None or count == 0:
        raise ValueError("No samples provided for covariance estimation.")

    R = R / float(count)
    return R


def estimate_lmmse_frequency_covariance(samples: Iterable[np.ndarray]) -> np.ndarray:
    """
    Estima covariância em frequência Rf = E[h_f h_f^H].

    Cada H deve ter shape (Nr, Nt, Nf). Para cada amostra, empilha o eixo
    espacial em Ns=Nr*Nt e acumula Hs^H Hs / Ns.
    """
    Rf = None
    count = 0

    for H in samples:
        if H.ndim != 3:
            raise ValueError(f"Expected H with 3 dims (Nr,Nt,Nf), got {H.shape}")
        Nr, Nt, Nf = H.shape
        Ns = Nr * Nt
        Hs = H.reshape(Ns, Nf)
        if Rf is None:
            Rf = np.zeros((Nf, Nf), dtype=H.dtype)
        Rf += Hs.conj().T @ Hs
        count += Ns

    if Rf is None or count == 0:
        raise ValueError("No samples provided for frequency covariance estimation.")

    Rf = Rf / float(count)
    return Rf


def regularize_covariance(R: np.ndarray, shrinkage: float = 0.0, diag_load: float = 0.0) -> np.ndarray:
    """
    Regulariza covariância via shrinkage + diagonal loading.

    shrinkage: mistura com identidade (Ledoit-Wolf style) em [0,1].
    diag_load: termo adicional na diagonal (escala relativa ao traço).
    """
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError(f"Covariance must be square; got {R.shape}")

    N = R.shape[0]
    R_reg = R.copy()

    if shrinkage > 0.0:
        mu = np.trace(R_reg) / float(N)
        R_reg = (1.0 - shrinkage) * R_reg + shrinkage * mu * np.eye(N, dtype=R_reg.dtype)

    if diag_load > 0.0:
        mu = np.trace(R_reg) / float(N)
        R_reg = R_reg + diag_load * mu * np.eye(N, dtype=R_reg.dtype)

    return R_reg


class LMMSEEstimator(ChannelEstimator):
    """
    Estimador LMMSE com covariância espacial estimada.

    Modelo por subportadora:
        y_obs = S h + n
        h_hat = R_h S^H (S R_h S^H + sigma^2 I)^{-1} y_obs
    """

    def __init__(
        self,
        cov: np.ndarray,
        shrinkage: float = 0.0,
        diag_load: float = 0.0,
        noise_var: Optional[float] = None,
    ):
        if cov is None:
            raise ValueError("LMMSEEstimator requires a covariance matrix.")
        self.cov_raw = cov
        self.cov = regularize_covariance(cov, shrinkage=shrinkage, diag_load=diag_load)
        self.shrinkage = float(shrinkage)
        self.diag_load = float(diag_load)
        self.noise_var = noise_var

    def estimate(self, Y: np.ndarray, mask: np.ndarray, snr_db: Optional[float] = None,
                 noise_var: Optional[float] = None, **kwargs) -> EstimationResult:
        Nr, Nt, Nf = Y.shape
        N = Nr * Nt
        if self.cov.shape[0] != N:
            raise ValueError(
                f"LMMSE cov dimension mismatch: cov is {self.cov.shape}, "
                f"but channel spatial size is {N}."
            )

        # Noise variance (if not supplied, estimate from observed Y + snr_db)
        sigma2 = noise_var if noise_var is not None else self.noise_var
        if sigma2 is None:
            if snr_db is None:
                raise ValueError("LMMSE requires snr_db or noise_var.")
            obs = Y[mask]
            if obs.size == 0:
                sigma2 = 0.0
            else:
                p_y = np.mean(np.abs(obs) ** 2) + 1e-12
                snr_lin = 10.0 ** (float(snr_db) / 10.0)
                sigma2 = p_y / (snr_lin + 1.0)

        H_est = np.zeros_like(Y)
        fallback_count = 0

        for f in range(Nf):
            y = Y[:, :, f].reshape(-1)
            m = mask[:, :, f].reshape(-1).astype(bool)
            idx = np.flatnonzero(m)
            if idx.size == 0:
                continue

            y_obs = y[idx]
            R_oo = self.cov[np.ix_(idx, idx)]
            R_ho = self.cov[:, idx]
            A = R_oo + sigma2 * np.eye(idx.size, dtype=self.cov.dtype)

            try:
                x = np.linalg.solve(A, y_obs)
            except np.linalg.LinAlgError:
                x = np.linalg.lstsq(A, y_obs, rcond=None)[0]

            # Safety: avoid propagating NaN/Inf in degenerate cases
            if not np.all(np.isfinite(x)):
                h_hat = y.copy()
                h_hat[~m] = 0.0
                H_est[:, :, f] = h_hat.reshape(Nr, Nt)
                fallback_count += 1
                continue

            h_hat = R_ho @ x
            if not np.all(np.isfinite(h_hat)):
                h_hat = y.copy()
                h_hat[~m] = 0.0
                fallback_count += 1
            H_est[:, :, f] = h_hat.reshape(Nr, Nt)

        return EstimationResult(
            H_est=H_est,
            method=self.name,
            params={
                "shrinkage": self.shrinkage,
                "diag_load": self.diag_load,
                "fallback_subcarriers": int(fallback_count),
                "fallback_ratio": float(fallback_count) / float(max(1, Nf)),
            },
        )

    @property
    def name(self) -> str:
        return "LMMSE"


def _hermitian_inverse_psd(R: np.ndarray, eig_floor_rel: float = 1e-6) -> np.ndarray:
    """
    Inversa estável para matriz Hermitiana PSD via eigendecomposition.
    """
    Rh = 0.5 * (R + R.conj().T)
    w, V = np.linalg.eigh(Rh)
    w = np.real(w)
    w_max = float(np.max(w)) if w.size else 1.0
    floor = max(float(eig_floor_rel) * (w_max + 1e-12), 1e-12)
    w_clip = np.maximum(w, floor)
    inv_w = 1.0 / w_clip
    R_inv = (V * inv_w[np.newaxis, :]) @ V.conj().T
    return R_inv.astype(R.dtype, copy=False)


class LMMSEKroneckerEstimator(ChannelEstimator):
    """
    LMMSE/MAP com prior separável espacial+frequência (Kronecker):
        R = Rf ⊗ Rs

    Resolve o sistema normal no tensor matricizado Hs (Ns, Nf):
        M ⊙ Hs + sigma2 * (Rs^{-1} Hs Rf^{-1}) = M ⊙ Y
    via conjugate gradient.

    Esta implementação explora correlação em frequência (ausente no LMMSE
    per-subcarrier), mantendo memória viável sem formar covariância 3D densa.
    """

    def __init__(
        self,
        cov_spatial: np.ndarray,
        cov_freq: np.ndarray,
        shrinkage_spatial: float = 0.0,
        diag_load_spatial: float = 0.0,
        shrinkage_freq: float = 0.0,
        diag_load_freq: float = 0.0,
        noise_var: Optional[float] = None,
        prior_weight: float = 0.1,
        cg_max_iters: int = 20,
        cg_tol: float = 1e-5,
        eig_floor_rel: float = 1e-6,
    ):
        if cov_spatial is None or cov_freq is None:
            raise ValueError("LMMSEKroneckerEstimator requires cov_spatial and cov_freq.")

        self.cov_spatial = regularize_covariance(
            cov_spatial, shrinkage=shrinkage_spatial, diag_load=diag_load_spatial
        )
        self.cov_freq = regularize_covariance(
            cov_freq, shrinkage=shrinkage_freq, diag_load=diag_load_freq
        )
        self.rs_inv = _hermitian_inverse_psd(self.cov_spatial, eig_floor_rel=eig_floor_rel)
        self.rf_inv = _hermitian_inverse_psd(self.cov_freq, eig_floor_rel=eig_floor_rel)

        self.shrinkage_spatial = float(shrinkage_spatial)
        self.diag_load_spatial = float(diag_load_spatial)
        self.shrinkage_freq = float(shrinkage_freq)
        self.diag_load_freq = float(diag_load_freq)
        self.noise_var = noise_var
        self.prior_weight = float(prior_weight)
        self.cg_max_iters = int(cg_max_iters)
        self.cg_tol = float(cg_tol)
        self.eig_floor_rel = float(eig_floor_rel)

    def _cg_solve(self, B: np.ndarray, M: np.ndarray, sigma2: float) -> tuple[np.ndarray, int, float]:
        """
        Solve A(X)=B with A(X)=M⊙X + sigma2 * (Rs^{-1} X Rf^{-1}).
        """
        X = B.copy()

        def A_op(Z: np.ndarray) -> np.ndarray:
            return M * Z + (self.prior_weight * sigma2) * (self.rs_inv @ Z @ self.rf_inv)

        R = B - A_op(X)
        P = R.copy()
        rr = np.vdot(R.ravel(), R.ravel())
        bnorm = float(np.sqrt(np.real(np.vdot(B.ravel(), B.ravel())) + 1e-24))
        rel_res = float(np.sqrt(np.real(rr)) / bnorm)
        if rel_res < self.cg_tol:
            return X, 0, rel_res

        it_done = 0
        for it in range(max(1, self.cg_max_iters)):
            AP = A_op(P)
            denom = np.vdot(P.ravel(), AP.ravel())
            if abs(denom) < 1e-24:
                break
            alpha = rr / denom
            X = X + alpha * P
            R = R - alpha * AP
            rr_new = np.vdot(R.ravel(), R.ravel())
            rel_res = float(np.sqrt(np.real(rr_new)) / bnorm)
            it_done = it + 1
            if rel_res < self.cg_tol:
                rr = rr_new
                break
            beta = rr_new / (rr + 1e-24)
            P = R + beta * P
            rr = rr_new

        return X, it_done, rel_res

    def estimate(
        self,
        Y: np.ndarray,
        mask: np.ndarray,
        snr_db: Optional[float] = None,
        noise_var: Optional[float] = None,
        **kwargs,
    ) -> EstimationResult:
        Nr, Nt, Nf = Y.shape
        Ns = Nr * Nt
        if self.cov_spatial.shape[0] != Ns:
            raise ValueError(
                f"LMMSE-Kron spatial cov mismatch: cov_spatial is {self.cov_spatial.shape}, "
                f"expected ({Ns},{Ns})."
            )
        if self.cov_freq.shape[0] != Nf:
            raise ValueError(
                f"LMMSE-Kron freq cov mismatch: cov_freq is {self.cov_freq.shape}, "
                f"expected ({Nf},{Nf})."
            )

        sigma2 = noise_var if noise_var is not None else self.noise_var
        if sigma2 is None:
            if snr_db is None:
                raise ValueError("LMMSE-Kron requires snr_db or noise_var.")
            obs = Y[mask]
            if obs.size == 0:
                sigma2 = 0.0
            else:
                p_y = np.mean(np.abs(obs) ** 2) + 1e-12
                snr_lin = 10.0 ** (float(snr_db) / 10.0)
                sigma2 = p_y / (snr_lin + 1.0)

        Y2 = Y.reshape(Ns, Nf)
        M2 = mask.reshape(Ns, Nf).astype(Y2.real.dtype, copy=False)
        B = M2 * Y2
        X, iters, rel_res = self._cg_solve(B, M2, float(np.real(sigma2)))

        return EstimationResult(
            H_est=X.reshape(Nr, Nt, Nf),
            method=self.name,
            params={
                "shrinkage_spatial": self.shrinkage_spatial,
                "diag_load_spatial": self.diag_load_spatial,
                "shrinkage_freq": self.shrinkage_freq,
                "diag_load_freq": self.diag_load_freq,
                "prior_weight": self.prior_weight,
                "cg_max_iters": self.cg_max_iters,
                "cg_tol": self.cg_tol,
                "cg_iters_done": int(iters),
                "cg_rel_res": float(rel_res),
                "eig_floor_rel": self.eig_floor_rel,
            },
            iterations=int(iters),
        )

    @property
    def name(self) -> str:
        return "LMMSE-Kron"


class TuckerEstimator(ChannelEstimator):
    """
    Estimador baseado em decomposição Tucker.
    
    Usa HOSVD truncado + projeção alternada para completion.
    """
    
    def __init__(self, ranks: Tuple[int, int, int] = (4, 4, 6),
                 n_iters: int = 20, tol: float = 1e-6):
        """
        Args:
            ranks: Tucker ranks (r_r, r_t, r_f)
            n_iters: Número de iterações
            tol: Tolerância para convergência
        """
        self.ranks = ranks
        self.n_iters = n_iters
        self.tol = tol
    
    def estimate(self, Y: np.ndarray, mask: np.ndarray,
                 verbose: bool = False, **kwargs) -> EstimationResult:
        
        H_est = tucker_completion_ap(
            Y=Y,
            mask=mask,
            ranks=self.ranks,
            n_iters=self.n_iters,
            tol=self.tol,
            verbose=verbose
        )
        
        return EstimationResult(
            H_est=H_est,
            method=self.name,
            params={'ranks': self.ranks, 'n_iters': self.n_iters},
            iterations=self.n_iters
        )
    
    @property
    def name(self) -> str:
        return f"Tucker{self.ranks}"


class RiemannianVandermondeEstimator(ChannelEstimator):
    """
    Two-stage estimator:
      1) Vandermonde-structured Tucker warm start.
      2) Riemannian Tucker refinement on fixed-rank manifold.
    """

    def __init__(
        self,
        ranks: Tuple[int, int, int] = (4, 4, 6),
        stage1_iters: int = 300,
        stage2_iters: int = 200,
        lr_stage1: float = 1e-3,
        lr_stage2: float = 1e-4,
        lambda_reg: float = 1e-4,
        tol: float = 1e-6,
        line_search: bool = True,
        base_seed: int = 42,
        rx_antenna_shape: Optional[Tuple[int, ...]] = None,
        tx_antenna_shape: Optional[Tuple[int, ...]] = None,
    ):
        self.ranks = tuple(int(r) for r in ranks)
        self.stage1_iters = int(stage1_iters)
        self.stage2_iters = int(stage2_iters)
        self.lr_stage1 = float(lr_stage1)
        self.lr_stage2 = float(lr_stage2)
        self.lambda_reg = float(lambda_reg)
        self.tol = float(tol)
        self.line_search = bool(line_search)
        self.base_seed = int(base_seed)
        self.rx_antenna_shape = tuple(rx_antenna_shape) if rx_antenna_shape is not None else None
        self.tx_antenna_shape = tuple(tx_antenna_shape) if tx_antenna_shape is not None else None

    def estimate(self, Y: np.ndarray, mask: np.ndarray, seed: int = 42, **kwargs) -> EstimationResult:
        Nr, Nt, Nf = Y.shape
        H_est, diagnostics = riemannian_vandermonde_tucker_completion(
            y_obs=Y,
            mask=mask,
            Nr=Nr,
            Nt=Nt,
            Nf=Nf,
            ranks=self.ranks,
            stage1_iters=self.stage1_iters,
            stage2_iters=self.stage2_iters,
            lr_stage1=self.lr_stage1,
            lr_stage2=self.lr_stage2,
            lambda_reg=self.lambda_reg,
            tol=self.tol,
            rx_antenna_shape=self.rx_antenna_shape,
            tx_antenna_shape=self.tx_antenna_shape,
            base_seed=int(seed) if seed is not None else self.base_seed,
            stage2_line_search=self.line_search,
        )

        return EstimationResult(
            H_est=H_est,
            method=self.name,
            params={
                "ranks": self.ranks,
                "stage1_iters": self.stage1_iters,
                "stage2_iters": self.stage2_iters,
                "lr_stage1": self.lr_stage1,
                "lr_stage2": self.lr_stage2,
                "lambda_reg": self.lambda_reg,
                "tol": self.tol,
                "line_search": self.line_search,
                "rx_antenna_shape": self.rx_antenna_shape,
                "tx_antenna_shape": self.tx_antenna_shape,
                "stage1_iters_done": diagnostics.get("stage1_iters_done", self.stage1_iters),
                "stage2_iters_done": diagnostics.get("stage2_iters_done", self.stage2_iters),
            },
            iterations=int(diagnostics.get("stage1_iters_done", 0)) + int(diagnostics.get("stage2_iters_done", 0)),
        )

    @property
    def name(self) -> str:
        return f"RiemannianVandermonde{self.ranks}"


class OracleEstimator(ChannelEstimator):
    """
    Estimador Oracle (conhece H verdadeiro).
    
    Útil como lower bound teórico. Projeta H verdadeiro no espaço Tucker.
    """
    
    def __init__(self, ranks: Tuple[int, int, int] = (4, 4, 6)):
        self.ranks = ranks
    
    def estimate(self, Y: np.ndarray, mask: np.ndarray,
                 H_true: np.ndarray = None, **kwargs) -> EstimationResult:
        
        if H_true is None:
            raise ValueError("OracleEstimator requer H_true")
        
        # Projeta H verdadeiro no espaço low-rank
        H_est = hosvd_truncate(H_true, self.ranks)
        
        return EstimationResult(
            H_est=H_est,
            method=self.name,
            params={'ranks': self.ranks}
        )
    
    @property
    def name(self) -> str:
        return f"Oracle{self.ranks}"


class CPEstimator(ChannelEstimator):
    """
    Estimador baseado em decomposição CP (CANDECOMP/PARAFAC).
    
    Representa o canal como soma de R componentes de rank-1:
        H ≈ Σᵣ λᵣ · aᵣ ⊗ bᵣ ⊗ cᵣ
    
    Para missing data, suporta:
      - projection: CP-ALS com projeção de consistência (enforce Ω).
      - weighted (CP-WALS): minimização ponderada apenas em Ω.
    """
    
    def __init__(self, rank: int = 5, n_iters: int = 50, 
                 n_inner: int = 5, tol: float = 1e-6,
                 method: str = 'projection', n_restarts: int = 1):
        """
        Args:
            rank: Rank CP (idealmente = número de paths L)
            n_iters: Iterações externas
            n_inner: Iterações ALS internas por ciclo
            tol: Tolerância para convergência
            method: 'projection' ou 'weighted'
        """
        self.rank = rank
        self.n_iters = n_iters
        self.n_inner = n_inner
        self.tol = tol
        self.method = method
        self.n_restarts = max(1, int(n_restarts))
    
    def estimate(self, Y: np.ndarray, mask: np.ndarray,
                 verbose: bool = False, seed: int = 0, 
                 **kwargs) -> EstimationResult:
        
        def _run_cp(run_seed: int) -> np.ndarray:
            if self.method == 'projection':
                return cp_completion_als(
                    Y=Y,
                    mask=mask,
                    rank=self.rank,
                    n_iters=self.n_iters,
                    n_inner=self.n_inner,
                    tol=self.tol,
                    seed=run_seed,
                    verbose=verbose
                )
            if self.method in ('weighted', 'wopt'):
                W = mask.astype(np.float32)
                decomp = cp_weighted_als(
                    Y=Y,
                    W=W,
                    rank=self.rank,
                    n_iters=self.n_iters,
                    tol=self.tol,
                    seed=run_seed,
                    verbose=verbose
                )
                return cp_reconstruct(decomp)
            raise ValueError(f"Método desconhecido: {self.method}")

        best_H = None
        best_score = float("inf")
        for r in range(self.n_restarts):
            run_seed = int(seed) + 997 * r
            H_est = _run_cp(run_seed)
            score = nmse_observed(H_est, Y, mask)
            if score < best_score:
                best_score = score
                best_H = H_est

        H_est = best_H
        if self.method == 'projection':
            iterations = self.n_restarts * self.n_iters * self.n_inner
        else:
            iterations = self.n_restarts * self.n_iters
        
        return EstimationResult(
            H_est=H_est,
            method=self.name,
            params={
                'rank': self.rank, 
                'n_iters': self.n_iters,
                'method': self.method,
                'n_restarts': self.n_restarts
            },
            iterations=iterations
        )
    
    @property
    def name(self) -> str:
        return f"CP-R{self.rank}"


# =============================================================================
# Factory para criar estimadores
# =============================================================================

def create_estimator(method: str, **kwargs) -> ChannelEstimator:
    """
    Factory para criar estimadores.
    
    Args:
        method: 'ls', 'tucker', 'cp', 'riemannian_vandermonde', 'oracle'
        **kwargs: Parâmetros específicos do método
        
    Returns:
        Instância do estimador
    """
    method = method.lower()
    
    if method == 'ls':
        return LSEstimator()
    
    elif method == 'tucker':
        ranks = kwargs.get('ranks', (4, 4, 6))
        n_iters = kwargs.get('n_iters', 20)
        tol = kwargs.get('tol', 1e-6)
        return TuckerEstimator(ranks=ranks, n_iters=n_iters, tol=tol)
    
    elif method == 'cp':
        rank = kwargs.get('rank', 5)
        n_iters = kwargs.get('n_iters', 50)
        n_inner = kwargs.get('n_inner', 5)
        tol = kwargs.get('tol', 1e-6)
        cp_method = kwargs.get('cp_method', 'projection')
        n_restarts = kwargs.get('n_restarts', 1)
        return CPEstimator(
            rank=rank, n_iters=n_iters, n_inner=n_inner, 
            tol=tol, method=cp_method, n_restarts=n_restarts
        )

    elif method == 'riemannian_vandermonde':
        ranks = kwargs.get('ranks', (4, 4, 6))
        stage1_iters = kwargs.get('stage1_iters', 300)
        stage2_iters = kwargs.get('stage2_iters', 200)
        lr_stage1 = kwargs.get('lr_stage1', 1e-3)
        lr_stage2 = kwargs.get('lr_stage2', 1e-4)
        lambda_reg = kwargs.get('lambda_reg', 1e-4)
        tol = kwargs.get('tol', 1e-6)
        line_search = kwargs.get('line_search', True)
        base_seed = kwargs.get('base_seed', 42)
        rx_antenna_shape = kwargs.get('rx_antenna_shape', None)
        tx_antenna_shape = kwargs.get('tx_antenna_shape', None)
        return RiemannianVandermondeEstimator(
            ranks=ranks,
            stage1_iters=stage1_iters,
            stage2_iters=stage2_iters,
            lr_stage1=lr_stage1,
            lr_stage2=lr_stage2,
            lambda_reg=lambda_reg,
            tol=tol,
            line_search=line_search,
            base_seed=base_seed,
            rx_antenna_shape=rx_antenna_shape,
            tx_antenna_shape=tx_antenna_shape,
        )
    
    elif method == 'oracle':
        ranks = kwargs.get('ranks', (4, 4, 6))
        return OracleEstimator(ranks=ranks)
    
    elif method == 'tensor_nn':
        model_path = kwargs.get('model_path', None)
        low_rank_method = kwargs.get('low_rank_method', 'tucker')
        tucker_ranks = kwargs.get('tucker_ranks', (4, 4, 4))
        cp_rank = kwargs.get('cp_rank', 5)
        cp_method = kwargs.get('cp_method', 'projection')
        include_mask = kwargs.get('include_mask', False)
        include_low_rank_input = kwargs.get('include_low_rank_input', None)
        residual_scale_mode = kwargs.get('residual_scale_mode', 'none')
        residual_scale_min = kwargs.get('residual_scale_min', 0.0)
        residual_scale_max = kwargs.get('residual_scale_max', 2.0)
        base_channels = kwargs.get('base_channels', 16)
        return TensorNNEstimator(
            model_path=model_path,
            low_rank_method=low_rank_method,
            tucker_ranks=tucker_ranks,
            cp_rank=cp_rank,
            cp_method=cp_method,
            include_mask=include_mask,
            include_low_rank_input=include_low_rank_input,
            residual_scale_mode=residual_scale_mode,
            residual_scale_min=residual_scale_min,
            residual_scale_max=residual_scale_max,
            base_channels=base_channels,
        )

    elif method == 'omp':
        n_grid_rx = kwargs.get('n_grid_rx', 32)
        n_grid_tx = kwargs.get('n_grid_tx', 32)
        sparsity = kwargs.get('sparsity', 4)
        mode = kwargs.get('mode', 'joint')
        return OMPEstimator(
            n_grid_rx=n_grid_rx,
            n_grid_tx=n_grid_tx,
            sparsity=sparsity,
            mode=mode,
        )

    elif method == 'resnet':
        model_path = kwargs.get('model_path', None)
        base_channels = kwargs.get('base_channels', 32)
        num_blocks = kwargs.get('num_blocks', 4)
        include_mask = kwargs.get('include_mask', False)
        return ResNetEstimator(
            model_path=model_path,
            base_channels=base_channels,
            num_blocks=num_blocks,
            include_mask=include_mask,
        )

    elif method == 'lmmse':
        cov = kwargs.get('cov', None)
        shrinkage = kwargs.get('shrinkage', 0.0)
        diag_load = kwargs.get('diag_load', 0.0)
        noise_var = kwargs.get('noise_var', None)
        return LMMSEEstimator(
            cov=cov,
            shrinkage=shrinkage,
            diag_load=diag_load,
            noise_var=noise_var,
        )
    
    elif method == 'lmmse_kron':
        cov_spatial = kwargs.get('cov_spatial', None)
        cov_freq = kwargs.get('cov_freq', None)
        shrinkage_spatial = kwargs.get('shrinkage_spatial', 0.0)
        diag_load_spatial = kwargs.get('diag_load_spatial', 0.0)
        shrinkage_freq = kwargs.get('shrinkage_freq', 0.0)
        diag_load_freq = kwargs.get('diag_load_freq', 0.0)
        noise_var = kwargs.get('noise_var', None)
        prior_weight = kwargs.get('prior_weight', 0.1)
        cg_max_iters = kwargs.get('cg_max_iters', 20)
        cg_tol = kwargs.get('cg_tol', 1e-5)
        eig_floor_rel = kwargs.get('eig_floor_rel', 1e-6)
        return LMMSEKroneckerEstimator(
            cov_spatial=cov_spatial,
            cov_freq=cov_freq,
            shrinkage_spatial=shrinkage_spatial,
            diag_load_spatial=diag_load_spatial,
            shrinkage_freq=shrinkage_freq,
            diag_load_freq=diag_load_freq,
            noise_var=noise_var,
            prior_weight=prior_weight,
            cg_max_iters=cg_max_iters,
            cg_tol=cg_tol,
            eig_floor_rel=eig_floor_rel,
        )
    
    else:
        raise ValueError(f"Método desconhecido: {method}")


# =============================================================================
# Placeholder para estimadores futuros
# =============================================================================

class NNEstimator(ChannelEstimator):
    """
    Estimador baseado em rede neural.
    
    Placeholder para implementação futura.
    """
    
    def __init__(self, model_path: str = None):
        self.model_path = model_path
        self.model = None
    
    def estimate(self, Y: np.ndarray, mask: np.ndarray,
                 **kwargs) -> EstimationResult:
        raise NotImplementedError("NN estimator será implementado")
    
    @property
    def name(self) -> str:
        return "NN"


class TensorNNEstimator(ChannelEstimator):
    """
    Estimador híbrido: NN com prior tensorial.
    
    Ideia: NN aprende resíduos, estrutura Tucker captura prior.
    
    Usa modelo treinado salvo em checkpoint (PyTorch).
    """
    
    def __init__(
        self,
        model_path: str,
        low_rank_method: str = "tucker",
        tucker_ranks: Tuple[int, int, int] = (4, 4, 4),
        cp_rank: int = 5,
        cp_method: str = "projection",
        include_mask: Optional[bool] = None,
        include_low_rank_input: Optional[bool] = None,
        residual_scale_mode: str = "none",
        residual_scale_min: float = 0.0,
        residual_scale_max: float = 2.0,
        base_channels: int = 16,
    ):
        if model_path is None or model_path == "":
            raise ValueError("TensorNNEstimator requer model_path")
        self.model_path = model_path
        self.low_rank_method = low_rank_method
        self.tucker_ranks = tucker_ranks
        self.cp_rank = cp_rank
        self.cp_method = cp_method
        self.include_mask = include_mask
        self.include_low_rank_input = include_low_rank_input
        self.residual_scale_mode = residual_scale_mode
        self.residual_scale_min = float(residual_scale_min)
        self.residual_scale_max = float(residual_scale_max)
        self.base_channels = base_channels

        # Lazy import to avoid torch dependency when unused
        from .hybrid_tn_nn import load_hybrid_model, HybridEstimatorConfig

        model, est_cfg = load_hybrid_model(self.model_path)
        # Override estimator config if provided explicitly
        if low_rank_method:
            est_cfg.low_rank_method = low_rank_method
        if tucker_ranks:
            est_cfg.tucker_ranks = tucker_ranks
        if cp_rank:
            est_cfg.cp_rank = cp_rank
        if cp_method:
            est_cfg.cp_method = str(cp_method)
        if include_mask is not None:
            est_cfg.include_mask = bool(include_mask)
        if include_low_rank_input is not None:
            est_cfg.include_low_rank_input = bool(include_low_rank_input)
        est_cfg.residual_scale_mode = str(residual_scale_mode)
        est_cfg.residual_scale_min = float(residual_scale_min)
        est_cfg.residual_scale_max = float(residual_scale_max)

        from .hybrid_tn_nn import HybridTNNEstimator
        self._estimator = HybridTNNEstimator(model, est_cfg)
    
    def estimate(self, Y: np.ndarray, mask: np.ndarray,
                 **kwargs) -> EstimationResult:
        H_est = self._estimator.estimate(Y, mask)
        return EstimationResult(
            H_est=H_est,
            method=self.name,
            params={
                "model_path": self.model_path,
                "low_rank_method": self.low_rank_method,
                "tucker_ranks": self.tucker_ranks,
                "cp_rank": self.cp_rank,
                "cp_method": self.cp_method,
                "include_mask": self.include_mask,
                "include_low_rank_input": self.include_low_rank_input,
                "residual_scale_mode": self.residual_scale_mode,
                "residual_scale_min": self.residual_scale_min,
                "residual_scale_max": self.residual_scale_max,
                "base_channels": self.base_channels,
            },
        )
    
    @property
    def name(self) -> str:
        return "Tensor-NN"


def _build_steering_dict(N: int, n_grid: int) -> np.ndarray:
    grid = np.linspace(-np.pi / 2, np.pi / 2, n_grid, dtype=np.float32)
    A = np.stack([ula_steering(N, th) for th in grid], axis=1)
    return A


def _omp(y: np.ndarray, A: np.ndarray, sparsity: int, tol: float = 1e-6) -> np.ndarray:
    """Simple OMP solver for y ≈ A x (complex)."""
    if y.size == 0 or A.size == 0:
        return np.zeros(A.shape[1], dtype=A.dtype)

    r = y.copy()
    support = []
    x_s = np.zeros(0, dtype=A.dtype)

    for _ in range(max(1, int(sparsity))):
        corr = A.conj().T @ r
        idx = int(np.argmax(np.abs(corr)))
        if idx in support:
            break
        support.append(idx)
        A_s = A[:, support]
        x_s, *_ = np.linalg.lstsq(A_s, y, rcond=None)
        r = y - A_s @ x_s
        if np.linalg.norm(r) < tol:
            break

    x = np.zeros(A.shape[1], dtype=A.dtype)
    if support:
        x[support] = x_s
    return x


def _somp(
    y_list: Iterable[np.ndarray],
    A_list: Iterable[np.ndarray],
    sparsity: int,
    tol: float = 1e-6,
) -> np.ndarray:
    """
    Simultaneous OMP (MMV) with shared support across snapshots/subcarriers.

    Args:
        y_list: lista de vetores observados por subportadora
        A_list: lista de dicionários observados por subportadora
        sparsity: tamanho máximo do suporte comum
        tol: critério de parada por norma residual agregada

    Returns:
        Coeficientes X com shape (n_atoms, n_subcarriers)
    """
    y_seq = list(y_list)
    A_seq = list(A_list)
    if len(y_seq) == 0:
        return np.zeros((0, 0), dtype=np.complex64)

    n_sub = len(y_seq)
    n_atoms = A_seq[0].shape[1]
    dtype = A_seq[0].dtype
    support: list[int] = []
    residuals = [y.copy() for y in y_seq]

    for _ in range(max(1, int(sparsity))):
        proxy = np.zeros(n_atoms, dtype=np.float64)
        for y_f, A_f, r_f in zip(y_seq, A_seq, residuals):
            if y_f.size == 0:
                continue
            corr = A_f.conj().T @ r_f
            proxy += np.abs(corr)

        idx = int(np.argmax(proxy))
        if idx in support or proxy[idx] <= 1e-12:
            break
        support.append(idx)

        agg_res = 0.0
        for i, (y_f, A_f) in enumerate(zip(y_seq, A_seq)):
            if y_f.size == 0:
                residuals[i] = y_f
                continue
            A_s = A_f[:, support]
            x_s, *_ = np.linalg.lstsq(A_s, y_f, rcond=None)
            residuals[i] = y_f - A_s @ x_s
            agg_res += float(np.linalg.norm(residuals[i]) ** 2)

        if np.sqrt(agg_res) < tol:
            break

    X = np.zeros((n_atoms, n_sub), dtype=dtype)
    if not support:
        return X

    for f, (y_f, A_f) in enumerate(zip(y_seq, A_seq)):
        if y_f.size == 0:
            continue
        A_s = A_f[:, support]
        x_s, *_ = np.linalg.lstsq(A_s, y_f, rcond=None)
        X[support, f] = x_s
    return X


class OMPEstimator(ChannelEstimator):
    """
    OMP baseline using angular dictionary (ULA steering).

    Modes:
      - per_subcarrier: OMP independente por subportadora.
      - joint: SOMP com suporte comum entre subportadoras.
    """

    def __init__(
        self,
        n_grid_rx: int = 32,
        n_grid_tx: int = 32,
        sparsity: int = 4,
        mode: str = "joint",
    ):
        self.n_grid_rx = int(n_grid_rx)
        self.n_grid_tx = int(n_grid_tx)
        self.sparsity = int(sparsity)
        self.mode = str(mode).lower()
        if self.mode not in ("joint", "per_subcarrier"):
            raise ValueError(f"OMP mode inválido: {mode}")
        self._dict = None

    def _get_dict(self, Nr: int, Nt: int) -> np.ndarray:
        if self._dict is not None and self._dict.shape[0] == Nr * Nt:
            return self._dict
        Ar = _build_steering_dict(Nr, self.n_grid_rx)
        At = _build_steering_dict(Nt, self.n_grid_tx)
        # vec(a_r a_t^H) = conj(a_t) ⊗ a_r
        A = np.kron(np.conj(At), Ar)
        self._dict = A
        return A

    def estimate(self, Y: np.ndarray, mask: np.ndarray, **kwargs) -> EstimationResult:
        Nr, Nt, Nf = Y.shape
        A = self._get_dict(Nr, Nt)
        H_est = np.zeros_like(Y)

        y_obs_list = []
        A_obs_list = []
        for f in range(Nf):
            y = Y[:, :, f].reshape(-1)
            m = mask[:, :, f].reshape(-1).astype(bool)
            y_obs_list.append(y[m])
            A_obs_list.append(A[m, :])

        if self.mode == "joint":
            X = _somp(y_obs_list, A_obs_list, self.sparsity)
            for f in range(Nf):
                h_vec = A @ X[:, f]
                H_est[:, :, f] = h_vec.reshape(Nr, Nt)
        else:
            for f in range(Nf):
                x = _omp(y_obs_list[f], A_obs_list[f], self.sparsity)
                h_vec = A @ x
                H_est[:, :, f] = h_vec.reshape(Nr, Nt)

        return EstimationResult(
            H_est=H_est,
            method=self.name,
            params={
                "n_grid_rx": self.n_grid_rx,
                "n_grid_tx": self.n_grid_tx,
                "sparsity": self.sparsity,
                "mode": self.mode,
            },
        )

    @property
    def name(self) -> str:
        return "SOMP" if self.mode == "joint" else "OMP"


class ResNetEstimator(ChannelEstimator):
    """
    Baseline ResNet (3D) estimator trained to map observations to channel.
    """

    def __init__(
        self,
        model_path: str,
        base_channels: int = 32,
        num_blocks: int = 4,
        include_mask: bool = False,
    ):
        if model_path is None or model_path == "":
            raise ValueError("ResNetEstimator requer model_path")
        self.model_path = model_path
        self.base_channels = base_channels
        self.num_blocks = num_blocks
        self.include_mask = include_mask

        from .resnet_baseline import load_resnet_model, ResNetEstimatorConfig, ResNetNN

        model, est_cfg = load_resnet_model(self.model_path)
        # Override estimator config if provided explicitly
        if base_channels:
            est_cfg.base_channels = base_channels
        if num_blocks:
            est_cfg.num_blocks = num_blocks
        if include_mask is not None:
            est_cfg.include_mask = include_mask

        self._estimator = ResNetNN(model, est_cfg)

    def estimate(self, Y: np.ndarray, mask: np.ndarray, **kwargs) -> EstimationResult:
        H_est = self._estimator.estimate(Y, mask)
        return EstimationResult(
            H_est=H_est,
            method=self.name,
            params={
                "model_path": self.model_path,
                "base_channels": self.base_channels,
                "num_blocks": self.num_blocks,
                "include_mask": self.include_mask,
            },
        )

    @property
    def name(self) -> str:
        return "ResNet"
