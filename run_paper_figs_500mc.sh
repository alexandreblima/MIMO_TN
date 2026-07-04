#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${PYTHON:-}" ]]; then
  PY="${PYTHON}"
else
  PY="python3"
fi

LOG="results/paper_figs_500mc.log"
SCEN_DIR="deepmimo_scenarios/asu_campus_3p5"

mkdir -p results

{
  echo "Starting paper experiments 1-3 with 500 MC runs..."
  date

  echo "[Exp1] exp1_pilots"
  "$PY" run_experiments.py exp1_pilots

  echo "[Exp2] exp4_tucker_vs_cp"
  "$PY" run_experiments.py exp4_tucker_vs_cp

  if [[ ! -d "$SCEN_DIR" ]]; then
    echo "Missing DeepMIMO scenario at $SCEN_DIR"
    echo "Run: $PY download_deepmimo_scenario.py"
    exit 1
  fi

  echo "[Exp3] exp14_deepmimo_hybrid_eval_strong_ft"
  "$PY" run_deepmimo_experiments.py --config configs/exp14_deepmimo_hybrid_eval_strong_ft.yaml

  echo "Done."
  date
} | tee "$LOG"
