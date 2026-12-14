#!/usr/bin/env bash
# Regenerate EVERYTHING in the paper from the raw results, in order. Run after all training finished.
#   bash scripts/make_all_paper_assets.sh
set -euo pipefail
cd "$(dirname "$0")/.."
echo "1/4  Unit and pipeline tests"
python -m pytest -q tests
echo "2/4  Policy analyses (noise structure, latent noise share, reference baselines)"
python scripts/analyse_policies.py
python scripts/analyse_latent_share.py
echo "3/4  Figures, tables, numbers, hypotheses (stops if any run is missing or invalid)"
python scripts/build_paper_assets.py
echo "4/4  Arm renderings (seed 0, evaluation episode 1, every method; dense and hold-25)"
for cond in dense hold25; do
  for m in ppo ppo_small lattice lattice_sde; do
    python scripts/render_arm.py "results/raw/${cond}_${m}_s0" --episode 1 --video
  done
done
echo "Done. Check results/summary/integrity.md and results/summary/hypotheses.md first."
