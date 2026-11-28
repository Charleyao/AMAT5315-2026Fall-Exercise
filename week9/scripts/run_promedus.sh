#!/usr/bin/env bash
# Reproduce the Promedus_14 exact and BP benchmark sequentially.
set -euo pipefail

export CARGO_BUILD_JOBS=1
export RAYON_NUM_THREADS=2
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2

cd "$(dirname "$0")/.."

echo "== available memory =="
free -h

echo "== install =="
cargo +1.96.0 install --locked --path . --jobs 1

echo "== data validation =="
uv sync
uv run python scripts/validate_promedus_data.py

echo "== exact inference (Greedy + TreeSA) =="
promedus exact \
  --model promedus/Promedus_14.uai \
  --evidence promedus/Promedus_14.uai.evid \
  --pr promedus/Promedus_14.uai.PR \
  --mar promedus/Promedus_14.uai.MAR \
  --out artifacts --greedy-runs 12 --tree-seed 42 --memory-limit-mib 2048

echo "== belief propagation =="
promedus bp \
  --model promedus/Promedus_14.uai \
  --evidence promedus/Promedus_14.uai.evid \
  --pr promedus/Promedus_14.uai.PR \
  --mar promedus/Promedus_14.uai.MAR \
  --exact artifacts/promedus-greedy/run.json \
  --out artifacts/promedus-bp \
  --damping 0.5 --tolerance 1e-10 --max-sweeps 1000

echo "== independent verification =="
uv run python scripts/verify_promedus.py

echo "== evidence figures =="
uv run python scripts/plot_promedus.py

echo "== tests =="
cargo +1.96.0 test --release --jobs 1

echo "Promedus_14 reproduction complete."
