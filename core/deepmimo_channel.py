#!/usr/bin/env python3
"""
core/deepmimo_channel.py
Wrapper para canais realistas via DeepMIMO (v4).

Correções aplicadas:
- Usa selected_subcarriers para dimensão de frequência correta
- Filtra apenas usuários LOS (com canal válido)
- Normaliza canais para potência unitária
- Otimizado para carregar apenas usuários necessários
"""

from dataclasses import dataclass
from typing import Optional, List, Tuple
import numpy as np

HAS_DEEPMIMO = False
try:
    import deepmimo as dm
    HAS_DEEPMIMO = True
except ImportError:
    dm = None
    try:
        import DeepMIMOv3 as dm
        HAS_DEEPMIMO = True
    except ImportError:
        dm = None


@dataclass
class DeepMIMOConfig:
    """Configuração para geração de canais DeepMIMO."""
    scenario: str = "asu_campus_3p5"
    
    # Dimensões do canal de saída
    Nr: int = 16          # Antenas RX (UE)
    Nt: int = 32          # Antenas TX (BS)
    Nf: int = 128         # Subcarriers
    
    # Configuração de antenas (shape 2D para DeepMIMO)
    bs_antenna_shape: Optional[Tuple[int, int, int]] = None   # Se None, infere de Nt
    ue_antenna_shape: Optional[Tuple[int, int, int]] = None   # Se None, infere de Nr
    
    # OFDM
    bandwidth: float = 100e6  # Hz
    ofdm_subcarriers: int = 512  # Total de subcarriers (deve ser > Nf)
    
    # Seleção de usuários
    max_users: int = 1000      # Máximo de usuários a usar
    los_only: bool = True      # Filtrar apenas usuários LOS
    min_power: float = 1e-20   # Power mínimo para considerar válido
    
    # Campos legados para compatibilidade com runner
    active_bs: Optional[List[int]] = None
    ue_idxs: Optional[List[int]] = None  # índices globais opcionais de UEs
    subcarrier_idxs: Optional[List[int]] = None
    tx_ant_idxs: Optional[List[int]] = None
    rx_ant_idxs: Optional[List[int]] = None


class DeepMIMOChannelGenerator:
    """
    Gerador de tensores H (Nr, Nt, Nf) a partir de DeepMIMO v4.
    
    Uso:
        cfg = DeepMIMOConfig(Nr=16, Nt=32, Nf=128)
        gen = DeepMIMOChannelGenerator(cfg)
        H = gen.get_channel(seed=42)  # Shape: (16, 32, 128), complex, power=1.0
    """

    def __init__(self, cfg: DeepMIMOConfig, download_if_missing: bool = True, verbose: bool = True):
        if not HAS_DEEPMIMO:
            raise ImportError("DeepMIMO não instalado. Use: pip install deepmimo")
        
        self.cfg = cfg
        self.verbose = verbose
        self.dataset = None
        self.valid_indices: np.ndarray = np.array([])
        self._subset_global_indices: np.ndarray = np.array([])
        self._channels_computed = False
        self._subset_applied = False
        
        self._load_and_setup()

    def _log(self, msg: str):
        if self.verbose:
            print(msg)

    def _infer_antenna_shape(self, n_ant: int) -> List[int]:
        """Infere shape 2D para número de antenas."""
        # Tenta achar fator mais quadrado
        for a in range(int(np.sqrt(n_ant)), 0, -1):
            if n_ant % a == 0:
                return [a, n_ant // a]
        return [n_ant, 1]

    def _load_and_setup(self):
        """Carrega dataset e prepara índices válidos."""
        self._log(f"[DeepMIMO] Loading scenario: {self.cfg.scenario}")
        self.dataset = dm.load(self.cfg.scenario)
        self._log(f"[DeepMIMO] Total users: {self.dataset.n_ue}")
        
        # Filtrar índices válidos (LOS)
        self._filter_valid_users()
        self._log(f"[DeepMIMO] Valid users (LOS): {len(self.valid_indices)}")

        # Restrição explícita de UEs (opcional)
        if self.cfg.ue_idxs is not None:
            requested = np.asarray(self.cfg.ue_idxs, dtype=np.int64).ravel()
            requested = requested[(requested >= 0) & (requested < int(self.dataset.n_ue))]
            if requested.size == 0:
                raise ValueError("DeepMIMOConfig.ue_idxs provided but no valid UE index found.")

            valid_mask = np.zeros(int(self.dataset.n_ue), dtype=bool)
            valid_mask[self.valid_indices] = True
            requested = requested[valid_mask[requested]]
            if requested.size == 0:
                raise ValueError("None of the requested ue_idxs satisfy LOS/valid filtering.")

            self.valid_indices = np.unique(requested)
            self._log(f"[DeepMIMO] Restricted to {len(self.valid_indices)} requested UEs")

        # Limitar número de usuários
        if self.cfg.ue_idxs is None and len(self.valid_indices) > self.cfg.max_users:
            # Amostrar uniformemente
            step = len(self.valid_indices) // self.cfg.max_users
            self.valid_indices = self.valid_indices[::step][:self.cfg.max_users]

        self._log(f"[DeepMIMO] Using {len(self.valid_indices)} users")
        self._subset_global_indices = self.valid_indices.copy()
        
        # OTIMIZAÇÃO: reduzir dataset ANTES de compute_channels
        # DeepMIMO v4 usa trim(); versões antigas podem ter subset()
        self._subset_applied = False
        def _has_attr(obj, name: str) -> bool:
            try:
                getattr(obj, name)
                return True
            except Exception:
                return False

        if _has_attr(self.dataset, "trim"):
            try:
                self.dataset = self.dataset.trim(idxs=self.valid_indices)
                self._subset_applied = True
                n_ue = getattr(self.dataset, "n_ue", len(self.valid_indices))
                self._log(f"[DeepMIMO] Dataset trim applied (n_ue={n_ue})")
            except Exception as e:
                self._log(f"[DeepMIMO] trim() failed: {e}")
        if not self._subset_applied and _has_attr(self.dataset, "subset"):
            try:
                self.dataset = self.dataset.subset(self.valid_indices)
                self._subset_applied = True
                n_ue = getattr(self.dataset, "n_ue", len(self.valid_indices))
                self._log(f"[DeepMIMO] Dataset subset applied (n_ue={n_ue})")
            except Exception as e:
                self._log(f"[DeepMIMO] subset() not available: {e}")
                self._subset_applied = False

        self.n_samples = getattr(self.dataset, "n_ue", len(self.valid_indices)) if self._subset_applied else len(self.valid_indices)
        
        # Alias para compatibilidade
        self.bs_list = [0]
        self.ue_list = list(range(len(self.valid_indices))) if self._subset_applied else list(self.valid_indices)

    def _filter_valid_users(self):
        """Filtra usuários com LOS ou power válido."""
        if self.cfg.los_only and hasattr(self.dataset, 'los'):
            los = np.array(self.dataset.los)
            self.valid_indices = np.where(los > 0)[0]
        else:
            # Fallback: todos os usuários
            self.valid_indices = np.arange(self.dataset.n_ue)

    def _ensure_channels_computed(self):
        """Computa canais sob demanda."""
        if self._channels_computed:
            return
        
        self._log(f"[DeepMIMO] Computing channels...")
        
        # Configurar ChannelParameters
        params = dm.ChannelParameters()
        
        # Antenas - inferir shape se não especificado
        if self.cfg.bs_antenna_shape is not None:
            bs_shape = list(self.cfg.bs_antenna_shape)[:2]
        else:
            bs_shape = self._infer_antenna_shape(self.cfg.Nt)
        
        if self.cfg.ue_antenna_shape is not None:
            ue_shape = list(self.cfg.ue_antenna_shape)[:2]
        else:
            ue_shape = self._infer_antenna_shape(self.cfg.Nr)
        
        params.bs_antenna.shape = bs_shape
        params.ue_antenna.shape = ue_shape
        
        # OFDM - CRÍTICO: usar selected_subcarriers
        params.ofdm.subcarriers = self.cfg.ofdm_subcarriers
        params.ofdm.selected_subcarriers = np.arange(self.cfg.Nf)
        params.ofdm.bandwidth = self.cfg.bandwidth
        
        self._log(f"[DeepMIMO] Config: TX={np.prod(bs_shape)}, "
                  f"RX={np.prod(ue_shape)}, Nf={self.cfg.Nf}")
        
        # Computar
        self.dataset.compute_channels(params)
        self._channels_computed = True
        
        self._log(f"[DeepMIMO] Channel shape: {self.dataset.channel.shape}")

    def _resolve_user_index(self, ue_idx: int) -> int:
        """Resolve índice de UE aceitando índice local (subset) ou global."""
        ue_idx = int(ue_idx)

        if self._subset_applied:
            # Preferir índice local 0..n_samples-1
            if 0 <= ue_idx < int(self.n_samples):
                return ue_idx
            # Fallback: permitir índice global original
            if self._subset_global_indices.size > 0:
                matches = np.flatnonzero(self._subset_global_indices == ue_idx)
                if matches.size > 0:
                    return int(matches[0])
            raise ValueError(
                f"ue_idx={ue_idx} not found in subset. "
                f"Valid local range: [0, {int(self.n_samples)-1}]"
            )

        # Sem subset: preferir índice global
        # Preferir índice local relativo à lista valid_indices (0..n_valid-1)
        if 0 <= ue_idx < len(self.valid_indices):
            return int(self.valid_indices[ue_idx])
        # Fallback: aceitar índice global direto
        if np.any(self.valid_indices == ue_idx):
            return ue_idx
        raise ValueError("ue_idx not found in valid user indices.")

    def get_channel(self, seed: int = 0, bs_idx: Optional[int] = None, ue_idx: Optional[int] = None) -> np.ndarray:
        """
        Retorna canal H normalizado com shape (Nr, Nt, Nf).
        
        Args:
            seed: Seed para seleção aleatória do usuário
            bs_idx: Ignorado (mantido para compatibilidade)
            ue_idx: Índice específico do usuário (opcional)
            
        Returns:
            H: np.ndarray complexo com shape (Nr, Nt, Nf), potência unitária
        """
        self._ensure_channels_computed()
        
        # Selecionar usuário
        if ue_idx is not None:
            idx = self._resolve_user_index(int(ue_idx))
        else:
            rng = np.random.default_rng(seed)
            if self._subset_applied:
                # Após subset, índices são 0..n_samples-1
                idx = rng.integers(0, self.n_samples)
            else:
                # Sem subset, usa índices globais originais
                idx = rng.choice(self.valid_indices)
        
        # Extrair canal: shape (n_rx, n_tx, n_subcarriers)
        H = np.array(self.dataset.channel[idx])
        
        # Recortar para dimensões desejadas
        Nr, Nt, Nf = self.cfg.Nr, self.cfg.Nt, self.cfg.Nf
        H = H[:Nr, :Nt, :Nf].astype(np.complex64)
        
        # Normalizar para potência unitária
        power = np.mean(np.abs(H)**2)
        if power > self.cfg.min_power:
            H = H / np.sqrt(power)
        else:
            # Canal inválido - gerar sintético como fallback
            self._log(f"[DeepMIMO] Warning: User {idx} has zero power, using synthetic")
            H = self._generate_synthetic_fallback(seed)
        
        return H

    def _generate_synthetic_fallback(self, seed: int) -> np.ndarray:
        """Gera canal sintético se DeepMIMO falhar."""
        rng = np.random.default_rng(seed)
        Nr, Nt, Nf = self.cfg.Nr, self.cfg.Nt, self.cfg.Nf
        
        # Canal Rayleigh simples normalizado
        H = (rng.standard_normal((Nr, Nt, Nf)) + 
             1j * rng.standard_normal((Nr, Nt, Nf))) / np.sqrt(2)
        H = H / np.sqrt(np.mean(np.abs(H)**2))
        
        return H.astype(np.complex64)

    def get_batch(self, n_channels: int, base_seed: int = 0) -> np.ndarray:
        """
        Retorna batch de canais.
        
        Args:
            n_channels: Número de canais
            base_seed: Seed base
            
        Returns:
            H_batch: Shape (n_channels, Nr, Nt, Nf)
        """
        channels = []
        for i in range(n_channels):
            H = self.get_channel(seed=base_seed + i)
            channels.append(H)
        return np.stack(channels, axis=0)


def generate_deepmimo_channel(
    scenario: str = "asu_campus_3p5",
    seed: int = 0,
    Nr: int = 16,
    Nt: int = 32,
    Nf: int = 128,
    active_bs: Optional[List[int]] = None,
    ue_idxs: Optional[List[int]] = None,
    subcarrier_idxs: Optional[List[int]] = None,
    verbose: bool = False,
) -> np.ndarray:
    """
    Função helper para gerar um canal DeepMIMO.
    
    Returns:
        H: np.ndarray com shape (Nr, Nt, Nf), potência unitária
    """
    cfg = DeepMIMOConfig(
        scenario=scenario,
        Nr=Nr, Nt=Nt, Nf=Nf,
        active_bs=active_bs,
        ue_idxs=ue_idxs,
    )
    gen = DeepMIMOChannelGenerator(cfg, verbose=verbose)
    return gen.get_channel(seed=seed)


# =============================================================================
# Quick test
# =============================================================================
if __name__ == "__main__":
    print("="*60)
    print("Teste rápido do DeepMIMOChannelGenerator")
    print("="*60)
    
    cfg = DeepMIMOConfig(
        scenario="asu_campus_3p5",
        Nr=16, Nt=32, Nf=64,
        max_users=500,
    )
    
    gen = DeepMIMOChannelGenerator(cfg, verbose=True)
    
    print("\n--- Gerando 5 canais ---")
    for seed in range(5):
        H = gen.get_channel(seed=seed)
        power = np.mean(np.abs(H)**2)
        print(f"  Seed {seed}: shape={H.shape}, power={power:.4f}")
    
    print("\n✓ Teste concluído!")
