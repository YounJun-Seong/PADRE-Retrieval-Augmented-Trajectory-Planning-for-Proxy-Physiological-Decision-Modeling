"""
Train LSTM State Estimator (Phase 2).

Usage:
  python train_lstm.py [--epochs 50] [--gpu 1] [--seed 42]

Saves:
  checkpoints/lstm_best.pt          — best val-loss checkpoint
  checkpoints/temperature.pt        — calibrated temperature scaler
  checkpoints/norm_bounds.pkl       — training-set normalization bounds
"""
import argparse
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import (
    TRAIN_SUBJECTS, VAL_SUBJECTS,
    LSTM_SEQ_LEN, BATCH_SIZE, EPOCHS, PATIENCE,
    LEARNING_RATE, N_CLASSES, GPU_ID, RANDOM_SEED, CKPT_DIR,
)
from data.preprocessor import load_all, compute_norm_bounds
from data.dataset import WESADSequenceDataset
from models.lstm_estimator import LSTMEstimator
from models.temperature_scaling import TemperatureScaler


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits, _ = model(x)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct    += (logits.argmax(-1) == y).sum().item()
        total      += len(y)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * len(y)
        correct    += (logits.argmax(-1) == y).sum().item()
        total      += len(y)
    return total_loss / total, correct / total


def main(args):
    set_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Step 1: Compute norm bounds from training set ─────────────────────────
    print("\n[1/4] Computing normalisation bounds from training set...")
    norm_bounds = compute_norm_bounds(TRAIN_SUBJECTS)
    with open(CKPT_DIR / "norm_bounds.pkl", "wb") as f:
        pickle.dump(norm_bounds, f)
    print(f"  Bounds computed for {len(norm_bounds)} features")
    for k, v in norm_bounds.items():
        print(f"    {k}: [{v[0]:.3f}, {v[1]:.3f}]")

    # ── Step 2: Load windows ──────────────────────────────────────────────────
    print("\n[2/4] Loading training windows...")
    print("  Train subjects:")
    train_wins = load_all(TRAIN_SUBJECTS, norm_bounds)
    print("  Val subjects:")
    val_wins   = load_all(VAL_SUBJECTS,   norm_bounds)

    train_ds = WESADSequenceDataset(train_wins, seq_len=LSTM_SEQ_LEN)
    val_ds   = WESADSequenceDataset(val_wins,   seq_len=LSTM_SEQ_LEN)

    print(f"  Train sequences: {len(train_ds)}")
    print(f"  Val   sequences: {len(val_ds)}")

    class_w = train_ds.class_weights().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_w)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # ── Step 3: Train LSTM ────────────────────────────────────────────────────
    print("\n[3/4] Training LSTM estimator...")
    model = LSTMEstimator().to(device)
    print(f"  Parameters: {model.n_params():,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    best_val_loss = float("inf")
    wait = 0
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step(va_loss)

        print(f"  Ep {epoch:3d} | tr_loss={tr_loss:.4f} tr_acc={tr_acc:.3f} | "
              f"va_loss={va_loss:.4f} va_acc={va_acc:.3f}")

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(model.state_dict(), CKPT_DIR / "lstm_best.pt")
            wait = 0
        else:
            wait += 1
            if wait >= args.patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    # ── Step 4: Temperature scaling calibration ───────────────────────────────
    print("\n[4/4] Calibrating temperature scaling on val set...")
    model.load_state_dict(torch.load(CKPT_DIR / "lstm_best.pt", map_location=device))
    scaler = TemperatureScaler()
    temp   = scaler.calibrate(model, val_loader, device)
    torch.save(scaler.state_dict(), CKPT_DIR / "temperature.pt")
    print(f"  Calibrated temperature: {temp:.4f}")
    print(f"\nDone. Best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",    type=int,   default=EPOCHS)
    p.add_argument("--lr",        type=float, default=LEARNING_RATE)
    p.add_argument("--batch_size",type=int,   default=BATCH_SIZE)
    p.add_argument("--patience",  type=int,   default=PATIENCE)
    p.add_argument("--gpu",       type=int,   default=GPU_ID)
    p.add_argument("--seed",      type=int,   default=RANDOM_SEED)
    main(p.parse_args())
