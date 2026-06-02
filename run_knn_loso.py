"""
kNN Nearest-Trajectory Policy — LOSO evaluation.

Baseline: retrieve top-K cases from trajectory bank, select action by
reward×similarity-weighted majority vote. No MCTS, no LSTM confidence.

Purpose: disentangle RAG retrieval value from MCTS planning value.
  PADRE > kNN  →  MCTS adds value on top of RAG retrieval alone.

Reuses the exact same per-fold LSTM + bank setup as run_loso.py,
then evaluates kNN-Trajectory alongside it.

Results are merged into results/loso_per_subject.json and
results/loso_summary.json, then stats re-run.

Usage: python run_knn_loso.py [--gpu 1] [--topk 7]
"""
import argparse
import json
import pickle
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import (
    ALL_SUBJECTS, LSTM_SEQ_LEN, BATCH_SIZE, EPOCHS, PATIENCE,
    LEARNING_RATE, N_CLASSES, GPU_ID, RANDOM_SEED,
    TRAJ_LEN, CKPT_DIR, RESULTS_DIR, MCTS_ITERATIONS, TOPK,
)
from data.preprocessor import load_subject, compute_norm_bounds
from data.dataset import WESADSequenceDataset
from models.lstm_estimator import LSTMEstimator
from models.temperature_scaling import TemperatureScaler
from mcts.mcts_planner import MCTSPlanner
from mcts.reward import compute_reward
from rag.trajectory_bank import TrajectoryBank
from evaluate import compute_metrics, loso_summary

# Re-use training helpers from run_loso
from run_loso import set_seed, train_lstm_fold, build_bank_fold


def log(msg):
    print(msg, flush=True)


# ── kNN policy ───────────────────────────────────────────────────────────────

def knn_trajectory_action(trajectory, features_norm, bank, exclude_subject, top_k):
    """
    Retrieve top-K cases; select action by reward×similarity weighted vote.
    Falls back to action=1 (baseline) if bank is empty.
    """
    cases = bank.retrieve(trajectory, features_norm,
                          top_k=top_k, exclude_subject=exclude_subject)
    if not cases:
        return 1

    votes = defaultdict(float)
    for c in cases:
        weight = c["reward"] * c["similarity"]
        votes[c["action"]] += weight

    return max(votes, key=votes.get)


# ── Per-fold kNN evaluation ───────────────────────────────────────────────────

def run_knn_fold(test_wins, bank, test_sid, top_k):
    actions, latencies, truths = [], [], []
    risk_history = []

    for i, w in enumerate(test_wins):
        risk_history.append(w["risk_level"])
        trajectory = risk_history[-TRAJ_LEN:]
        truths.append(w["risk_level"])
        t0 = time.perf_counter()

        action = knn_trajectory_action(
            trajectory, w["features_norm"], bank, test_sid, top_k
        )
        actions.append(action)
        latencies.append((time.perf_counter() - t0) * 1000)

    return actions, latencies, truths


# ── Main ─────────────────────────────────────────────────────────────────────

def main(args):
    set_seed()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    top_k = args.topk
    system_name = f"kNN-Trajectory(K={top_k})"

    log(f"kNN LOSO | device={device} | K={top_k} | subjects={len(ALL_SUBJECTS)}")

    norm_bounds = compute_norm_bounds(ALL_SUBJECTS)

    # Load existing LOSO results to merge into
    per_subject_path = RESULTS_DIR / "loso_per_subject.json"
    if per_subject_path.exists():
        with open(per_subject_path) as f:
            per_subject = json.load(f)
    else:
        per_subject = {}

    for fold_i, test_sid in enumerate(ALL_SUBJECTS):
        t_fold = time.time()
        remaining = [s for s in ALL_SUBJECTS if s != test_sid]
        val_subjects   = sorted(remaining)[-2:]
        train_subjects = [s for s in remaining if s not in val_subjects]

        log(f"\n[Fold {fold_i+1:2d}/15] test={test_sid}")

        train_wins = []
        for sid in train_subjects:
            train_wins += load_subject(sid, norm_bounds)
        val_wins = []
        for sid in val_subjects:
            val_wins += load_subject(sid, norm_bounds)
        test_wins = sorted(load_subject(test_sid, norm_bounds),
                           key=lambda x: x["window_idx"])

        # Retrain LSTM (needed for bank building)
        model, scaler = train_lstm_fold(train_wins, val_wins, device)
        if model is None:
            log("  SKIP (empty dataset)")
            continue

        # Rebuild bank (same procedure as LOSO)
        bank = build_bank_fold(train_wins, model, scaler, device,
                               n_iterations=MCTS_ITERATIONS)
        log(f"  Bank: {len(bank)} entries | action_dist={bank.stats()['action_dist']}")

        # kNN evaluation
        acts, lats, truths = run_knn_fold(test_wins, bank, test_sid, top_k)
        metrics = compute_metrics([{"actions": acts, "latencies": lats}], [truths])

        log(f"  {system_name:<30} acc={metrics.get('accuracy',0):.3f} "
            f"cons={metrics.get('consistency',0):.3f} "
            f"div={metrics.get('diversity',0):.3f}")

        # Merge into existing per_subject dict
        if test_sid not in per_subject:
            per_subject[test_sid] = {}
        per_subject[test_sid][system_name] = metrics
        log(f"  Fold done in {time.time()-t_fold:.0f}s")

    # Update loso_per_subject.json
    with open(per_subject_path, "w") as f:
        json.dump(per_subject, f, indent=2)
    log(f"\nMerged → {per_subject_path}")

    # Update loso_summary.json
    summary_path = RESULTS_DIR / "loso_summary.json"
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)
    else:
        summary = {}

    subject_metrics = {sid: per_subject[sid][system_name]
                       for sid in per_subject
                       if system_name in per_subject.get(sid, {})}
    summary[system_name] = loso_summary(subject_metrics)

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    log(f"Updated → {summary_path}")

    # Print summary row
    m = summary[system_name]
    log(f"\n{'System':<32} {'Acc':>8} {'F1':>7} {'Cons':>7} {'Div':>7}")
    log("-" * 58)
    log(f"{system_name:<32} "
        f"{m.get('accuracy_mean',0):>8.4f} "
        f"{m.get('macro_f1_mean',0):>7.4f} "
        f"{m.get('consistency_mean',0):>7.4f} "
        f"{m.get('diversity_mean',0):>7.4f}")

    log("\nDone. Re-run analyze_loso.py to get PADRE vs kNN significance test.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu",  type=int, default=GPU_ID)
    p.add_argument("--topk", type=int, default=TOPK)
    main(p.parse_args())
