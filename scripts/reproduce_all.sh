#!/usr/bin/env bash
# One-command reproduction: data -> train -> eval -> figures.
# Phases fill in as they land (docs/PROJECT_PLAN.md). Fails fast.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "==> leakage + splitter tests (gate)"
python -m pytest -q

echo "==> data"
python scripts/download_data.py

# echo "==> train baselines (Phase 3-4)"
# python -m src.train experiment=E3_prediction model=pca
# echo "==> train lieflow (Phase 5)"
# python -m src.train experiment=E1_symmetry model=lieflow
# echo "==> figures"
# python -m src.viz.make_figures

echo "==> done"
