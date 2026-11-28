#!/usr/bin/env bash
# Reproduce Week 9 Part 3 contraction-order experiments and evidence figure.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "== install =="
cargo +1.96.0 install --locked --path .

echo "== order experiments =="
infer --model asia.uai --evidence AD --order random --seed 42 --out runs/random
infer --model asia.uai --evidence AD --order greedy --out runs/greedy
infer --model asia.uai --evidence AD --analyze runs/random/order.json --out runs/analysis
infer --model asia.uai --evidence AD --plan runs/greedy/order.json --out runs/replay

echo "== Python environment =="
uv sync

echo "== evidence figure and independent verification =="
uv run python scripts/plot_orders.py
uv run python scripts/verify_orders.py

echo "== Rust tests =="
cargo +1.96.0 test --release

echo "Part 3 reproduction complete."
