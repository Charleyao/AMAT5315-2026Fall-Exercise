#!/usr/bin/env bash
# Reproduce Week 9 Part 2 from a clean checkout of week9/.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "== install =="
cargo +1.96.0 install --locked --path .

echo "== infer =="
mkdir -p runs
infer --model asia.uai --evidence prior --out artifacts/prior | tee runs/prior.txt
infer --model asia.uai --evidence AD --out artifacts/AD | tee runs/AD.txt
infer --model asia.uai --evidence ADX --out artifacts/ADX | tee runs/ADX.txt

echo "== Python environment =="
uv sync

echo "== independent NumPy validation =="
uv run python scripts/validate_numpy.py

echo "== plots =="
uv run python scripts/plot_evidence.py
uv run python scripts/plot_graph.py

echo "== Rust tests =="
cargo +1.96.0 test --release

echo "Part 2 reproduction complete."
