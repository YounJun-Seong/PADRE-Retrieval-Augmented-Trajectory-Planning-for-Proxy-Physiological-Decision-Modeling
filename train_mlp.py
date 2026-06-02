"""
Train MLP baseline (single-window, no temporal context).
Saves: checkpoints/mlp_best.pt

Usage: python train_mlp.py [--gpu 1]
"""
import argparse
import pickle
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import (
    TRAIN_SUBJECTS, VAL_SUBJECTS, BATCH_SIZE, EPOCHS, PATIENCE,
    LEARNING_RATE, N_CLASSES, GPU_ID, RANDOM_SEED, CKPT_DIR,
)
from data.preprocessor import load_all
from data.dataset import WESADWindowDataset
from models.lstm_estimator import MLPEstimator


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def main(args):
    set_seed(RANDOM_SEED)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    with open(CKPT_DIR / "norm_bounds.pkl", "rb") as f:
        norm_bounds = pickle.load(f)

    print("Loading data...")
    print("  Train:"); train_wins = load_all(TRAIN_SUBJECTS, norm_bounds)
    print("  Val:");   val_wins   = load_all(VAL_SUBJECTS,   norm_bounds)

    train_ds = WESADWindowDataset(train_wins)
    val_ds   = WESADWindowDataset(val_wins)
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    class_w = train_ds.class_weights() if hasattr(train_ds, 'class_weights') else None

    def class_weights_window(ds):
        import numpy as np
        counts = np.bincount(ds.labels, minlength=N_CLASSES).astype(float)
        counts = np.where(counts == 0, 1.0, counts)
        w = 1.0 / counts; w = w / w.sum() * N_CLASSES
        return torch.tensor(w, dtype=torch.float32)

    class_w = class_weights_window(train_ds).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_w)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    model = MLPEstimator().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    best_val_loss, wait = float("inf"), 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits, _ = model(x)
            criterion(logits, y).backward()
            optimizer.step()

        model.eval(); val_loss = 0.0; total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits, _ = model(x)
                val_loss += criterion(logits, y).item() * len(y)
                total    += len(y)
        val_loss /= total
        scheduler.step(val_loss)

        if epoch % 10 == 0:
            print(f"  Ep {epoch:3d} | val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), CKPT_DIR / "mlp_best.pt")
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"  Early stopping at epoch {epoch}")
                break

    print(f"Done. Best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=GPU_ID)
    main(p.parse_args())
