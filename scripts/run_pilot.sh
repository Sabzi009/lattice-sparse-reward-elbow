#!/usr/bin/env bash
# Pilot (seed 100 only, never reported as a main result). Answers three questions:
#   1. Which Lattice version reproduces the paper's Elbow Pose result (dense_lattice vs dense_lattice_sde)?
#   2. Is the hardest condition (hold 25 steps) learnable within the budget?
#   3. How long does one run take on this machine?
# Runs the five configs in parallel and logs each to results/raw/pilot_logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/raw/pilot_logs
for c in dense_ppo dense_lattice dense_lattice_sde hold25_ppo hold25_lattice_sde; do
  echo "starting $c"
  nohup python scripts/train.py --config "configs/$c.yaml" --seed 100 \
    > "results/raw/pilot_logs/$c.log" 2>&1 &
done
echo "All five pilot runs started in the background. Check progress with:"
echo "  tail -n 2 results/raw/pilot_logs/*.log"
echo "  wc -l results/raw/*_s100/eval_curve.csv"
wait
echo "Pilot finished."
