#!/usr/bin/env python3
"""
core/channel.py
Geração de canais MIMO-OFDM mmWave com estrutura tensorial.
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional


@dataclass
class ChannelConfig:
    """Configuração do canal MIMO-OFDM."""
    Nr: int = 32          # Antenas RX
    Nt: int = 32          # Antenas TX
    Nf: int = 128         # Subportadoras OFDM
    L: int = 5            # Número de paths
    d_over_lambda: float = 0.5  # Espaçamento normalizado
    dtype: type = np.complex64
    # Clustered channel options (optional)
    n_clusters: Optional[int] = None
    rays_per_cluster: int = 1
    ang_spread_deg: float = 0.0
    delay_spread: float = 0.0
    
    @property
    def shape(self) -> Tuple[int, int, int]:
        return (self.Nr, self.Nt, self.Nf)
    
    @property
    def size(self) -> int:
        return self.Nr * self.Nt * self.Nf


def ula_steering(N: int, theta: float, d_over_lambda: float = 0.5, 
                 dtype=np.complex64) -> np.ndarray:
    """
    ULA steering vector a(θ) ∈ ℂ^N.
    
    Args:
        N: Número de antenas
        theta: Ângulo em radianos (broadside = 0)
        d_over_lambda: Espaçamento normalizado (d/λ)
        dtype: Tipo de dado
        
    Returns:
        Steering vector normalizado
    """
    n = np.arange(N, dtype=np.float32)
    phase = 2.0 * np.pi * d_over_lambda * n * np.sin(theta)
    a = np.exp(1j * phase).astype(dtype)
    return a / np.sqrt(N)


def generate_mmwave_channel(
    config: ChannelConfig,
    seed: int = 0,
    return_params: bool = False
) -> np.ndarray:
    """
    Gera tensor de canal mmWave H ∈ ℂ^{Nr × Nt × Nf}.
    
    Modelo:
        H[:,:,k] = Σₗ αₗ · aᵣ(θᵣₗ) · aₜ(θₜₗ)ᴴ · e^{-j2πk·τₗ/Nf}
    
    Args:
        config: Configuração do canal
        seed: Semente para reprodutibilidade
        return_params: Se True, retorna também os parâmetros do canal
        
    Returns:
        H: Tensor de canal (Nr, Nt, Nf)
        params: (opcional) Dicionário com AoA, AoD, gains, delays
    """
    rng = np.random.default_rng(seed)
    Nr, Nt, Nf, L = config.Nr, config.Nt, config.Nf, config.L
    dtype = config.dtype

    # Parâmetros aleatórios (uniforme ou clusterizado)
    if config.n_clusters is not None and int(config.n_clusters) > 0:
        n_clusters = int(config.n_clusters)
        rays_per_cluster = max(1, int(config.rays_per_cluster))
        L = n_clusters * rays_per_cluster

        ang_spread = np.deg2rad(float(config.ang_spread_deg))
        delay_spread = float(config.delay_spread)

        mu_r = rng.uniform(-np.pi/2, np.pi/2, size=n_clusters).astype(np.float32)
        mu_t = rng.uniform(-np.pi/2, np.pi/2, size=n_clusters).astype(np.float32)
        mu_tau = rng.uniform(0.0, 1.0, size=n_clusters).astype(np.float32)

        # Cluster powers (normalized)
        cluster_pow = rng.exponential(scale=1.0, size=n_clusters).astype(np.float32)
        cluster_pow = cluster_pow / (np.sum(cluster_pow) + 1e-12)

        thetas_r = np.zeros(L, dtype=np.float32)
        thetas_t = np.zeros(L, dtype=np.float32)
        tau = np.zeros(L, dtype=np.float32)
        alpha = np.zeros(L, dtype=dtype)

        idx = 0
        for c in range(n_clusters):
            for _ in range(rays_per_cluster):
                if ang_spread > 0.0:
                    thetas_r[idx] = rng.normal(mu_r[c], ang_spread)
                    thetas_t[idx] = rng.normal(mu_t[c], ang_spread)
                else:
                    thetas_r[idx] = mu_r[c]
                    thetas_t[idx] = mu_t[c]

                if delay_spread > 0.0:
                    tau[idx] = rng.normal(mu_tau[c], delay_spread)
                else:
                    tau[idx] = mu_tau[c]

                gain = (rng.standard_normal() + 1j * rng.standard_normal())
                gain = gain * np.sqrt(cluster_pow[c] / rays_per_cluster)
                alpha[idx] = gain.astype(dtype)
                idx += 1

        thetas_r = np.clip(thetas_r, -np.pi/2, np.pi/2)
        thetas_t = np.clip(thetas_t, -np.pi/2, np.pi/2)
        tau = np.clip(tau, 0.0, 1.0)
        alpha = alpha / (np.sqrt(np.sum(np.abs(alpha)**2)) + 1e-12)
    else:
        # Parâmetros aleatórios (uniforme)
        thetas_r = rng.uniform(-np.pi/2, np.pi/2, size=L).astype(np.float32)
        thetas_t = rng.uniform(-np.pi/2, np.pi/2, size=L).astype(np.float32)

        alpha = (rng.standard_normal(L) + 1j * rng.standard_normal(L)).astype(dtype)
        alpha = alpha / (np.sqrt(np.sum(np.abs(alpha)**2)) + 1e-12)

        tau = rng.uniform(0.0, 1.0, size=L).astype(np.float32)
    
    # Steering vectors
    Ar = [ula_steering(Nr, thetas_r[l], config.d_over_lambda, dtype) for l in range(L)]
    At = [ula_steering(Nt, thetas_t[l], config.d_over_lambda, dtype) for l in range(L)]
    
    # Construir tensor
    H = np.zeros((Nr, Nt, Nf), dtype=dtype)
    k = np.arange(Nf, dtype=np.float32)
    
    for l in range(L):
        ph = np.exp(-1j * 2.0 * np.pi * k * tau[l]).astype(dtype)
        spatial = np.outer(Ar[l], np.conj(At[l])).astype(dtype)
        for fi in range(Nf):
            H[:, :, fi] += alpha[l] * spatial * ph[fi]
    
    if return_params:
        params = {
            'AoA': thetas_r,
            'AoD': thetas_t,
            'gains': alpha,
            'delays': tau,
            'n_clusters': config.n_clusters,
            'rays_per_cluster': config.rays_per_cluster,
            'ang_spread_deg': config.ang_spread_deg,
            'delay_spread': config.delay_spread
        }
        return H, params
    
    return H


def add_awgn(H: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    """
    Adiciona ruído AWGN ao canal.
    
    Args:
        H: Canal limpo
        snr_db: SNR em dB
        seed: Semente
        
    Returns:
        H + N: Canal com ruído
    """
    rng = np.random.default_rng(seed)
    
    full_mask = np.ones(H.shape, dtype=bool)
    noise_pow = compute_noise_variance(
        H=H,
        mask=full_mask,
        snr_db=snr_db,
        snr_reference="global",
    )
    
    N = np.sqrt(noise_pow/2) * (rng.standard_normal(H.shape) + 
                                 1j * rng.standard_normal(H.shape))
    
    return (H + N).astype(H.dtype)


def compute_noise_variance(
    H: np.ndarray,
    mask: np.ndarray,
    snr_db: float,
    snr_reference: str = "global",
) -> float:
    """
    Compute AWGN variance from SNR reference.

    Args:
        H: Canal verdadeiro
        mask: Máscara booleana de observações (Ω)
        snr_db: SNR em dB
        snr_reference: 'global' (Eq.16) ou 'observed' (apenas Ω)

    Returns:
        sigma_n^2: Variância do ruído complexo
    """
    ref = str(snr_reference).lower()
    if ref not in ("global", "observed"):
        raise ValueError(f"snr_reference inválido: {snr_reference}. Use 'global' ou 'observed'.")

    if ref == "global":
        sig_pow = np.mean(np.abs(H) ** 2) + 1e-12
    else:
        H_obs = H[mask]
        sig_pow = np.mean(np.abs(H_obs) ** 2) + 1e-12 if H_obs.size > 0 else 1e-12

    snr_lin = 10.0 ** (float(snr_db) / 10.0)
    noise_pow = sig_pow / snr_lin
    return float(np.real(noise_pow))


class PilotMask:
    """Gerenciador de máscaras de pilotos."""
    
    def __init__(self, shape: Tuple[int, int, int], pilot_ratio: float, 
                 seed: int = 0, pattern: str = 'random'):
        """
        Args:
            shape: Dimensões do tensor (Nr, Nt, Nf)
            pilot_ratio: Fração de entradas observadas
            seed: Semente
            pattern: 'random', 'regular', 'comb'
        """
        self.shape = shape
        self.pilot_ratio = pilot_ratio
        self.seed = seed
        self.pattern = pattern
        self._mask = None
        
    @property
    def mask(self) -> np.ndarray:
        if self._mask is None:
            self._mask = self._generate_mask()
        return self._mask
    
    def _generate_mask(self) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        
        if self.pattern == 'random':
            return rng.random(self.shape) < self.pilot_ratio
        
        elif self.pattern == 'regular':
            # Pilotos em grade regular
            mask = np.zeros(self.shape, dtype=bool)
            step = int(1.0 / self.pilot_ratio ** (1/3))
            mask[::step, ::step, ::step] = True
            return mask
        
        elif self.pattern == 'comb':
            # Comb pattern na frequência
            mask = np.zeros(self.shape, dtype=bool)
            Nf = self.shape[2]
            n_pilots_f = int(Nf * self.pilot_ratio)
            pilot_idx = np.linspace(0, Nf-1, n_pilots_f, dtype=int)
            mask[:, :, pilot_idx] = True
            return mask
        
        else:
            raise ValueError(f"Pattern desconhecido: {self.pattern}")
    
    @property
    def n_pilots(self) -> int:
        return int(np.sum(self.mask))
    
    @property
    def actual_ratio(self) -> float:
        return self.n_pilots / np.prod(self.shape)


def observe_channel(
    H: np.ndarray,
    mask: np.ndarray,
    snr_db: float,
    seed: int = 0,
    snr_reference: str = "global",
) -> np.ndarray:
    """
    Observa canal em posições de pilotos com ruído.
    
    Args:
        H: Canal verdadeiro
        mask: Máscara de pilotos (boolean)
        snr_db: SNR em dB
        seed: Semente
        snr_reference: Referência de SNR ('global' ou 'observed')
        
    Returns:
        Y: Observações (zeros onde não há piloto)
    """
    rng = np.random.default_rng(seed)
    
    noise_pow = compute_noise_variance(
        H=H,
        mask=mask,
        snr_db=snr_db,
        snr_reference=snr_reference,
    )
    
    N = np.sqrt(noise_pow/2) * (rng.standard_normal(H.shape) + 
                                 1j * rng.standard_normal(H.shape))
    N = N.astype(H.dtype)
    
    Y = np.zeros_like(H)
    Y[mask] = H[mask] + N[mask]
    
    return Y
