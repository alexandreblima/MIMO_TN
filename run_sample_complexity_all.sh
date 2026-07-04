#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${PYTHON:-}" ]]; then
  PY="${PYTHON}"
else
  PY="python3"
fi

LOG_DIR="results"
mkdir -p "$LOG_DIR"

"$PY" run_grid_experiments.py --config configs/sample_complexity/sample_complexity_snr10.yaml \
  > "$LOG_DIR/sample_complexity_snr10.log" 2>&1

"$PY" run_grid_experiments.py --config configs/sample_complexity/sample_complexity_snr20.yaml \
  > "$LOG_DIR/sample_complexity_snr20.log" 2>&1

"$PY" run_grid_experiments.py --config configs/sample_complexity/sample_complexity_snr30.yaml \
  > "$LOG_DIR/sample_complexity_snr30.log" 2>&1

"$PY" sample_complexity_analysis.py \
  --grid-json "$LOG_DIR/sample_complexity_snr10_grid.json" \
              "$LOG_DIR/sample_complexity_snr20_grid.json" \
              "$LOG_DIR/sample_complexity_snr30_grid.json" \
  --success-threshold 1e-2 \
  --band ci --ci 0.95 \
  --C 5 \
  > "$LOG_DIR/sample_complexity_post.log" 2>&1

echo "Sample-complexity pipeline completed."
