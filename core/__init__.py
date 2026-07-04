#!/usr/bin/env python3
"""
TN-MIMO Core Module

Tensor Network methods for MIMO channel estimation.
"""

from .channel import (
    ChannelConfig,
    ula_steering,
    generate_mmwave_channel,
    add_awgn,
    compute_noise_variance,
    PilotMask,
    observe_channel
)

from .tensor_ops import (
    unfold,
    fold,
    mode_n_product,
    TuckerDecomposition,
    hosvd,
    hosvd_truncate,
    tucker_completion_ap,
    CPDecomposition,
    cp_als,
    cp_completion_als,
    cp_weighted_als,
    cp_reconstruct,
    TTDecomposition
)

from .tucker_completion import (
    RiemannianTuckerCompletion,
    VandermondeStructuredTucker,
    riemannian_vandermonde_tucker_completion,
)

from .estimators import (
    EstimationResult,
    ChannelEstimator,
    LSEstimator,
    TuckerEstimator,
    RiemannianVandermondeEstimator,
    CPEstimator,
    OracleEstimator,
    LMMSEEstimator,
    LMMSEKroneckerEstimator,
    estimate_lmmse_covariance,
    estimate_lmmse_frequency_covariance,
    regularize_covariance,
    TensorNNEstimator,
    OMPEstimator,
    ResNetEstimator,
    create_estimator
)

from .metrics import (
    nmse,
    nmse_observed,
    nmse_db,
    mse,
    relative_error,
    cosine_similarity,
    spectral_efficiency,
    MetricsResult,
    ExperimentStats
)

# PyTorch backend (opcional)
try:
    from .tensor_ops_torch import (
        get_device,
        to_torch,
        to_numpy,
        hosvd_torch,
        hosvd_truncate_torch,
        tucker_completion_torch,
        cp_als_torch,
        cp_completion_torch,
        TuckerEstimatorTorch,
        CPEstimatorTorch,
        benchmark_devices
    )
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# DeepMIMO ray-tracing channels (opcional)
try:
    from .deepmimo_channel import (
        DeepMIMOConfig,
        DeepMIMOChannelGenerator,
        generate_deepmimo_channel,
        list_available_scenarios,
        download_scenario,
        DEEPMIMO_AVAILABLE
    )
    HAS_DEEPMIMO = DEEPMIMO_AVAILABLE
except ImportError:
    HAS_DEEPMIMO = False

__version__ = '0.3.0'
__all__ = [
    # Channel - Synthetic
    'ChannelConfig', 'ula_steering', 'generate_mmwave_channel',
    'add_awgn', 'compute_noise_variance', 'PilotMask', 'observe_channel',
    # Channel - DeepMIMO
    'DeepMIMOConfig', 'DeepMIMOChannelGenerator', 'generate_deepmimo_channel',
    'list_available_scenarios', 'download_scenario', 'HAS_DEEPMIMO',
    # Tensor ops - Tucker
    'unfold', 'fold', 'mode_n_product',
    'TuckerDecomposition', 'hosvd', 'hosvd_truncate', 'tucker_completion_ap',
    'RiemannianTuckerCompletion', 'VandermondeStructuredTucker',
    'riemannian_vandermonde_tucker_completion',
    # Tensor ops - CP
    'CPDecomposition', 'cp_als', 'cp_completion_als', 'cp_weighted_als', 'cp_reconstruct',
    # Tensor ops - TT (placeholder)
    'TTDecomposition',
    # Estimators
    'EstimationResult', 'ChannelEstimator', 'LSEstimator',
    'TuckerEstimator', 'CPEstimator', 'OracleEstimator',
    'RiemannianVandermondeEstimator',
    'LMMSEEstimator', 'LMMSEKroneckerEstimator',
    'estimate_lmmse_covariance', 'estimate_lmmse_frequency_covariance',
    'regularize_covariance', 'create_estimator',
    'TensorNNEstimator', 'OMPEstimator', 'ResNetEstimator',
    # Metrics
    'nmse', 'nmse_observed', 'nmse_db', 'mse', 'relative_error', 'cosine_similarity',
    'spectral_efficiency', 'MetricsResult', 'ExperimentStats',
    # Backend flags
    'HAS_TORCH'
]
