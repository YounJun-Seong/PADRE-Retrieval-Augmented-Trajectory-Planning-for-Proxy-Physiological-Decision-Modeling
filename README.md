# PADRE: Retrieval-Augmented Hierarchical Planning for Temporally Coherent Sensor-Driven Intervention

Official implementation of **PADRE** — a retrieval-augmented hierarchical planning framework for real-time physiological signal-driven intervention.

## Overview

PADRE integrates four components:
1. **LSTM State Estimator** — calibrated 5-class risk estimation from wrist E4 signals
2. **Trajectory Bank (RAG)** — retrieves trajectory-action associations from training folds
3. **Uncertainty-Aware Hierarchical MCTS** — 4-level planner with λ-scaled UCT exploration
4. **Late Decision Mechanism (LDM)** — prevents premature action commitment

## Dataset

Experiments use [WESAD](https://archive.ics.uci.edu/dataset/465/wesad) (Wearable Stress and Affect Detection), collected from 15 participants under controlled stress conditions.

Download WESAD and update `WESAD_DIR` in `config.py`:
```python
WESAD_DIR = Path("/path/to/your/WESAD")
```

## Installation

```bash
pip install -r requirements.txt
```

## Reproducing Results

All experiments use Leave-One-Subject-Out (LOSO) cross-validation.

```bash
# Step 1: Full LOSO evaluation (all baselines, ~1 hour)
python run_loso.py --gpu 0

# Step 2: kNN-Trajectory baseline
python run_knn_loso.py --gpu 0

# Step 3: Extra baselines (Shuffled-Bank, Random-Retrieval, Majority)
python run_extra_baselines.py --gpu 0

# Step 4: Significance tests (Wilcoxon + Cohen's d)
python analyze_loso.py

# Step 5: Additional analyses
python run_label_sensitivity.py --gpu 0
python run_robustness.py --gpu 0
python run_latency.py --gpu 0 --windows 200
python analyze_retrieval.py
python run_bank_sensitivity.py --gpu 0
```

## Project Structure

```
PADRE/
├── config.py                  # All hyperparameters and paths
├── evaluate.py                # Metrics: accuracy, consistency, diversity, jump
├── analyze_loso.py            # Wilcoxon significance tests
├── analyze_retrieval.py       # Retrieval quality analysis
├── data/
│   ├── preprocessor.py        # WESAD feature extraction (wrist E4)
│   └── dataset.py             # PyTorch datasets
├── models/
│   ├── lstm_estimator.py      # 2-layer LSTM + self-attention (52k params)
│   └── temperature_scaling.py # Post-hoc calibration
├── rag/
│   └── trajectory_bank.py     # Trajectory bank: build, retrieve, aggregate
├── mcts/
│   ├── mcts_planner.py        # Uncertainty-aware hierarchical MCTS
│   └── reward.py              # Multi-objective reward function
├── decision/
│   └── late_decision.py       # Late Decision Mechanism (LDM)
├── run_loso.py                # Main LOSO evaluation
├── run_knn_loso.py            # kNN-Trajectory baseline
├── run_extra_baselines.py     # Shuffled-Bank, Random-Retrieval, Majority
├── run_label_sensitivity.py   # Label scheme sensitivity analysis
├── run_robustness.py          # Noise & missing data robustness
├── run_latency.py             # Latency breakdown
├── run_bank_sensitivity.py    # Retrieval K sensitivity
├── run_lambda_sweep.py        # λ hyperparameter sweep
├── run_hyperp_ablation.py     # Prior mixture & similarity weight ablation
├── train_lstm.py              # Standalone LSTM training
└── train_mlp.py               # MLP baseline training
```

## Key Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `MCTS_ITERATIONS` | 130 | MCTS rollout budget |
| `MCTS_UNCERTAINTY_LAMBDA` | 0.1 | UCT uncertainty scaling |
| `SIM_TRAJ_W` | 0.8 | Trajectory similarity weight |
| `TOPK` | 7 | Retrieved cases per query |
| `LSTM_HIDDEN` | 64 | LSTM hidden size |
| `LSTM_SEQ_LEN` | 5 | Input sequence length (windows) |

## UCT Formula

```
UCT(v) = Q(v) + C · (1 + λ · uncertainty) · √(ln N(parent) / N(v))
uncertainty = 1 - max(softmax confidence)
λ = 0.1
```

## License

MIT
