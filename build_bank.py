"""
Build Trajectory Bank from training episodes (Phase 3).

Loads trained LSTM, runs it over training windows to generate
(trajectory, features, action, reward) tuples, then stores them in the bank.

Usage:
  python build_bank.py [--gpu 1]

Requires:
  checkpoints/lstm_best.pt
  checkpoints/temperature.pt
  checkpoints/norm_bounds.pkl

Saves:
  bank/trajectory_bank.pkl
"""
import argparse
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from config import (
    TRAIN_SUBJECTS, LSTM_SEQ_LEN, GPU_ID, N_CLASSES,
    TRAJ_LEN, CKPT_DIR, BANK_DIR,
)
from data.preprocessor import load_all
from data.dataset import WESADSequenceDataset
from models.lstm_estimator import LSTMEstimator
from models.temperature_scaling import TemperatureScaler
from mcts.mcts_planner import MCTSPlanner
from mcts.reward import compute_reward
from rag.trajectory_bank import TrajectoryBank


def build_bank(args):
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load preprocessing bounds ─────────────────────────────────────────────
    with open(CKPT_DIR / "norm_bounds.pkl", "rb") as f:
        norm_bounds = pickle.load(f)

    # ── Load model ────────────────────────────────────────────────────────────
    model = LSTMEstimator().to(device)
    model.load_state_dict(torch.load(CKPT_DIR / "lstm_best.pt", map_location=device))
    model.eval()

    scaler = TemperatureScaler()
    scaler.load_state_dict(torch.load(CKPT_DIR / "temperature.pt", map_location=device))
    scaler.to(device).eval()

    # ── Load training windows ─────────────────────────────────────────────────
    print("Loading training windows...")
    print("  Train subjects:")
    train_wins = load_all(TRAIN_SUBJECTS, norm_bounds)

    # Group by subject, sorted by window_idx
    by_subject = defaultdict(list)
    for w in train_wins:
        by_subject[w["subject"]].append(w)
    for sid in by_subject:
        by_subject[sid].sort(key=lambda x: x["window_idx"])

    # ── Build bank ────────────────────────────────────────────────────────────
    bank    = TrajectoryBank()
    planner = MCTSPlanner(use_rag=False, use_uncertainty=True)  # no RAG while building

    print("\nBuilding trajectory bank...")
    total_entries = 0

    for sid, wins in by_subject.items():
        print(f"  Processing {sid} ({len(wins)} windows)...", end=" ")
        risk_history: list = []

        for i, w in enumerate(wins):
            # Build sequence for LSTM (pad with first window if needed)
            seq_start = max(0, i - LSTM_SEQ_LEN + 1)
            seq_wins  = wins[seq_start: i + 1]
            # Pad to seq_len
            while len(seq_wins) < LSTM_SEQ_LEN:
                seq_wins = [seq_wins[0]] + seq_wins
            feat_seq = np.stack([sw["features_norm"] for sw in seq_wins], axis=0)

            x = torch.from_numpy(feat_seq).float().unsqueeze(0).to(device)
            with torch.no_grad():
                logits, raw_conf = model(x)
                cal_logits = scaler(logits)
                import torch.nn.functional as F
                conf = F.softmax(cal_logits, dim=-1).squeeze(0).cpu().numpy()

            risk_history.append(w["risk_level"])
            trajectory = risk_history[-TRAJ_LEN:]

            # MCTS to pick action
            action, _, _ = planner.search(
                features_norm=w["features_norm"],
                lstm_conf=conf,
                trajectory=trajectory,
            )

            # Reward for this (state, action) pair
            path = planner._action_to_path(action)
            reward = compute_reward(
                features_norm=w["features_norm"],
                path=path,
                trajectory=trajectory,
                retrieved_reward=0.0,
            )

            bank.add(
                trajectory=trajectory,
                features=w["features_norm"],
                action=action,
                reward=reward,
                subject=sid,
            )
            total_entries += 1

        print(f"done ({total_entries} total)")

    # ── Save ──────────────────────────────────────────────────────────────────
    bank_path = BANK_DIR / "trajectory_bank.pkl"
    bank.save(bank_path)

    stats = bank.stats()
    print("\nBank statistics:")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=GPU_ID)
    build_bank(p.parse_args())
