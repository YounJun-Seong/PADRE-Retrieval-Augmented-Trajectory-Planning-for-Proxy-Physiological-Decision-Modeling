#!/bin/bash
# Full pipeline: preprocess → train → build bank → experiment
set -e

GPU=${1:-1}
echo "=== CIKM_MCTS Full Pipeline (GPU=$GPU) ==="

echo ""
echo "[1/4] Training LSTM state estimator..."
python train_lstm.py --gpu $GPU

echo ""
echo "[2/4] Training MLP baseline..."
python train_mlp.py --gpu $GPU

echo ""
echo "[3/4] Building trajectory bank..."
python build_bank.py --gpu $GPU

echo ""
echo "[4/4] Running ablation experiment (test set)..."
python run_experiment.py --mode test --gpu $GPU

echo ""
echo "=== Done. Results in results/metrics_test.json ==="
