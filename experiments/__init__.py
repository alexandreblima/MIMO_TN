#!/usr/bin/env python3
"""
TN-MIMO Experiments Module
"""

from .runner import (
    ExperimentConfig,
    ExperimentResult,
    ExperimentRunner,
    run_from_config
)

from .plotting import (
    plot_nmse_vs_sweep,
    plot_comparison_matrix,
    plot_channel_tensor,
    plot_singular_values,
    plot_convergence,
    load_and_plot_results,
    METHOD_STYLES
)

# DeepMIMO runner (opcional)
try:
    from .runner_deepmimo import (
        DeepMIMOExperimentConfig,
        DeepMIMOExperimentRunner,
        run_deepmimo_experiment,
        compare_synthetic_vs_deepmimo
    )
    HAS_DEEPMIMO_RUNNER = True
except ImportError:
    HAS_DEEPMIMO_RUNNER = False

__all__ = [
    # Base runner
    'ExperimentConfig', 'ExperimentResult', 'ExperimentRunner', 'run_from_config',
    # DeepMIMO runner
    'DeepMIMOExperimentConfig', 'DeepMIMOExperimentRunner', 
    'run_deepmimo_experiment', 'compare_synthetic_vs_deepmimo',
    # Plotting
    'plot_nmse_vs_sweep', 'plot_comparison_matrix', 'plot_channel_tensor',
    'plot_singular_values', 'plot_convergence', 'load_and_plot_results',
    'METHOD_STYLES'
]
