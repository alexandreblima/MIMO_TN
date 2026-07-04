# MIMO_TN Paper Reproduction Package (Lite)

This directory contains the minimal code, configs, data, and checkpoints required to reproduce the experimental results reported in the paper:

`Structure-Informed Estimation for Pilot-Limited MIMO Channels via Tensor Decomposition`

## Included

- `core/` and `experiments/`: execution code for the estimators and experiment runners.
- `configs/`: only the YAML files used by the paper experiments, including the sample-complexity grid configs under `configs/sample_complexity/`.
- `results/`: only the three pretrained checkpoints needed to reproduce the DeepMIMO curves without retraining.
- Top-level scripts to run the synthetic, DeepMIMO, and sample-complexity experiments.

## What Is Different In The Lite Version

This `lite` package does **not** include the DeepMIMO scenario folder in order to keep the repository small enough for GitHub.

Before running any DeepMIMO-based experiment, download the required scenario once:

```bash
python download_deepmimo_scenario.py
```

This populates:

```bash
deepmimo_scenarios/asu_campus_3p5
```

## Installation

Create an environment and install the Python dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --pre deepmimo
```

If you want CPU-only execution, install the CPU build of PyTorch appropriate to your platform.

## Reproducing The Paper Results

Main paper experiments:

```bash
bash run_paper_figs_500mc.sh
```

This runs:

- `exp1_pilots` (synthetic, pilot-ratio sweep)
- `exp4_tucker_vs_cp` (synthetic, SNR sweep)
- `exp14_deepmimo_hybrid_eval_strong_ft` (DeepMIMO, pilot-ratio sweep with Tensor-NN(Tucker), Tensor-NN(CP), and ResNet)

For the `lite` package, run `python download_deepmimo_scenario.py` first.

Sample-complexity experiment:

```bash
bash run_sample_complexity_all.sh
```

This runs the three sample-complexity grids for `SNR = 10, 20, 30 dB` and then post-processes them into the curves, heatmaps, and threshold tables used in the paper discussion.

Run everything:

```bash
bash reproduce_paper_all.sh
```

## Reproducing The Neural Models From Scratch

The package already includes the checkpoints used by the paper:

- `results/hybrid_tn_nn_deepmimo_tnguided_globalsnr.pt`
- `results/hybrid_tn_nn_deepmimo_tnguided_cp_globalsnr.pt`
- `results/resnet_deepmimo_pure_mask_globalsnr.pt`

If you still want to retrain them, use:

```bash
python train_hybrid_tn_nn.py --config configs/exp14_deepmimo_hybrid_eval_strong_ft.yaml --channel-source deepmimo --baseline-strong --include-low-rank-input --pilot-loss-weight 0.1 --early-stop-patience 5 --early-stop-min-delta 1e-4 --save results/hybrid_tn_nn_deepmimo_tnguided_globalsnr.pt

python train_hybrid_tn_nn.py --config configs/exp14_deepmimo_hybrid_eval_strong_ft.yaml --channel-source deepmimo --baseline-strong --low-rank-method cp --cp-method weighted --include-low-rank-input --pilot-loss-weight 0.1 --early-stop-patience 5 --early-stop-min-delta 1e-4 --init-from results/hybrid_tn_nn_deepmimo_tnguided_globalsnr.pt --save results/hybrid_tn_nn_deepmimo_tnguided_cp_globalsnr.pt

python train_resnet_baseline.py --config configs/exp14_deepmimo_hybrid_eval_strong_ft.yaml --channel-source deepmimo --baseline-strong --include-mask --save results/resnet_deepmimo_pure_mask_globalsnr.pt
```

## Notes

- The package is intentionally curated. It does not include the paper source, legacy experiments, benchmarks, unrelated configs, or old result dumps.
- The `lite` package omits the DeepMIMO scenario on purpose. Use `python download_deepmimo_scenario.py` to fetch it into `deepmimo_scenarios/`.
- After downloading the scenario locally, the generated files remain outside the intended Git-tracked subset thanks to `.gitignore`.
