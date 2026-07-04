#!/usr/bin/env python3
"""
core/metrics.py
Métricas para avaliação de estimação de canal.
"""

import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass, field


def nmse(H_est: np.ndarray, H_true: np.ndarray) -> float:
    """
    Normalized Mean Square Error.
    
    NMSE = ||Ĥ - H||² / ||H||²
    """
    num = np.linalg.norm((H_est - H_true).ravel()) ** 2
    den = np.linalg.norm(H_true.ravel()) ** 2 + 1e-12
    return float(np.real(num / den))


def nmse_observed(H_est: np.ndarray, Y: np.ndarray, mask: np.ndarray) -> float:
    """
    NMSE nas posições observadas (pilotos).
    Usa Y como referência (com ruído).
    """
    diff = (H_est - Y) * mask
    num = np.linalg.norm(diff.ravel()) ** 2
    den = np.linalg.norm((Y * mask).ravel()) ** 2 + 1e-12
    return float(np.real(num / den))


def nmse_db(H_est: np.ndarray, H_true: np.ndarray) -> float:
    """NMSE em dB."""
    return 10.0 * np.log10(nmse(H_est, H_true) + 1e-12)


def mse(H_est: np.ndarray, H_true: np.ndarray) -> float:
    """Mean Square Error."""
    return float(np.mean(np.abs(H_est - H_true) ** 2))


def relative_error(H_est: np.ndarray, H_true: np.ndarray) -> float:
    """Erro relativo Frobenius."""
    return float(np.linalg.norm(H_est - H_true) / (np.linalg.norm(H_true) + 1e-12))


def cosine_similarity(H_est: np.ndarray, H_true: np.ndarray) -> float:
    """Similaridade de cosseno (média sobre slices de frequência)."""
    H_est_flat = H_est.reshape(-1)
    H_true_flat = H_true.reshape(-1)
    
    num = np.abs(np.vdot(H_est_flat, H_true_flat))
    den = np.linalg.norm(H_est_flat) * np.linalg.norm(H_true_flat) + 1e-12
    
    return float(num / den)


def spectral_efficiency(H: np.ndarray, snr_db: float, 
                        Nt_rf: int = None) -> float:
    """
    Eficiência espectral aproximada (bits/s/Hz).
    
    SE = log2(det(I + SNR/Nt * H H^H)) (simplificado)
    
    Args:
        H: Canal (Nr, Nt, Nf) - usa média sobre frequências
        snr_db: SNR em dB
        Nt_rf: Número de RF chains (default: Nt)
    """
    Nr, Nt, Nf = H.shape
    if Nt_rf is None:
        Nt_rf = Nt
    
    snr_lin = 10.0 ** (snr_db / 10.0)
    
    # Média sobre subportadoras
    se_total = 0.0
    for k in range(Nf):
        Hk = H[:, :, k]
        HHh = Hk @ np.conj(Hk).T
        I = np.eye(Nr, dtype=H.dtype)
        se_k = np.real(np.log2(np.linalg.det(I + (snr_lin / Nt_rf) * HHh) + 1e-12))
        se_total += max(0, se_k)
    
    return float(se_total / Nf)


@dataclass
class MetricsResult:
    """Container para múltiplas métricas."""
    nmse: float
    nmse_db: float
    relative_error: float
    cosine_similarity: float
    mse: float
    
    @classmethod
    def compute(cls, H_est: np.ndarray, H_true: np.ndarray) -> 'MetricsResult':
        return cls(
            nmse=nmse(H_est, H_true),
            nmse_db=nmse_db(H_est, H_true),
            relative_error=relative_error(H_est, H_true),
            cosine_similarity=cosine_similarity(H_est, H_true),
            mse=mse(H_est, H_true)
        )
    
    def to_dict(self) -> Dict[str, float]:
        return {
            'nmse': self.nmse,
            'nmse_db': self.nmse_db,
            'relative_error': self.relative_error,
            'cosine_similarity': self.cosine_similarity,
            'mse': self.mse
        }


@dataclass
class ExperimentStats:
    """Estatísticas de múltiplas runs de um experimento."""
    values: List[float] = field(default_factory=list)
    
    def add(self, value: float):
        self.values.append(value)
    
    @property
    def mean(self) -> float:
        return float(np.mean(self.values)) if self.values else 0.0
    
    @property
    def std(self) -> float:
        return float(np.std(self.values)) if len(self.values) > 1 else 0.0
    
    @property
    def min(self) -> float:
        return float(np.min(self.values)) if self.values else 0.0
    
    @property
    def max(self) -> float:
        return float(np.max(self.values)) if self.values else 0.0
    
    @property
    def median(self) -> float:
        return float(np.median(self.values)) if self.values else 0.0
    
    def confidence_interval(self, confidence: float = 0.95) -> Tuple[float, float]:
        """Intervalo de confiança (assumindo normalidade)."""
        if len(self.values) < 2:
            return (self.mean, self.mean)
        
        from scipy import stats
        n = len(self.values)
        se = self.std / np.sqrt(n)
        h = se * stats.t.ppf((1 + confidence) / 2, n - 1)
        return (self.mean - h, self.mean + h)
    
    def summary(self) -> Dict[str, float]:
        return {
            'mean': self.mean,
            'std': self.std,
            'min': self.min,
            'max': self.max,
            'median': self.median,
            'n_samples': len(self.values)
        }
