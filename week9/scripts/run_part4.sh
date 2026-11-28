#!/usr/bin/env bash
# Reproduce Week 9 Part 4 loopy BP experiments and evidence figure.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "== install =="
cargo +1.96.0 install --locked --path .

echo "== belief propagation =="
infer --model asia.uai --evidence prior --method bp --damping 0.5 --tolerance 1e-10 --max-sweeps 1000 --out artifacts/bp-prior
infer --model asia.uai --evidence AD --method bp --damping 0.5 --tolerance 1e-10 --max-sweeps 1000 --out artifacts/bp-AD
infer --model asia.uai --evidence ADX --method bp --damping 0.5 --tolerance 1e-10 --max-sweeps 1000 --out artifacts/bp-ADX

echo "== Python environment =="
uv sync

echo "== independent verification =="
uv run python scripts/verify_bp.py

echo "== evidence figure =="
uv run python scripts/plot_bp.py

echo "== Rust tests =="
cargo +1.96.0 test --release

echo "Part 4 reproduction complete."
