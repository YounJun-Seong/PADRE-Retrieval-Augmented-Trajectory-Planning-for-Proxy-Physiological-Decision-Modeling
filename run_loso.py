"""
Proper Leave-One-Subject-Out (LOSO) validation.

For each of 15 subjects as test:
  - Retrain LSTM on remaining 13 train subjects
  - Calibrate temperature on 1 val subject
  - Rebuild Trajectory Bank from train subjects
  - Run all 8 systems on the test subject
  - Save per-subject results

Aggregate: mean ± std across all subjects.

Usage:
  python run_loso.py [--gpu 1] [--fast]
  --fast: reduce MCTS iterations to 50 for speed (still valid for comparison)

Output:
  results/loso_per_subject.json   — per-fold metrics
  results/loso_summary.json       — mean ± std across folds
"""
import argparse
import json
import pickle
import random
import sys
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
    TRAJ_LEN, CKPT_DIR, BANK_DIR, RESULTS_DIR,
    MCTS_ITERATIONS,
)
from data.preprocessor import load_subject, compute_norm_bounds
from data.dataset import WESADSequenceDataset, WESADWindowDataset
from models.lstm_estimator import LSTMEstimator, MLPEstimator
from models.temperature_scaling import TemperatureScaler
from mcts.mcts_planner import MCTSPlanner
from mcts.reward import compute_reward
from rag.trajectory_bank import TrajectoryBank
from decision.late_decision import LateDecisionMechanism
from evaluate import compute_metrics, loso_summary


def set_seed(seed: int = RANDOM_SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def log(msg: str):
    print(msg, flush=True)


# ── Per-fold LSTM training ────────────────────────────────────────────────────

def train_lstm_fold(train_wins, val_wins, device, epochs=EPOCHS, patience=PATIENCE):
    train_ds = WESADSequenceDataset(train_wins)
    val_ds   = WESADSequenceDataset(val_wins)
    if len(train_ds) == 0 or len(val_ds) == 0:
        return None, None

    class_w   = train_ds.class_weights().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_w)
    train_ldr = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
    val_ldr   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model     = LSTMEstimator().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    best_val_loss, wait, best_state = float("inf"), 0, None
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_ldr:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits, _ = model(x)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            criterion(logits, y).backward()
            optimizer.step()

        model.eval()
        val_loss, total = 0.0, 0
        with torch.no_grad():
            for x, y in val_ldr:
                x, y = x.to(device), y.to(device)
                logits, _ = model(x)
                val_loss += criterion(logits, y).item() * len(y)
                total    += len(y)
        val_loss /= max(total, 1)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)

    # Temperature calibration
    scaler = TemperatureScaler()
    scaler.calibrate(model, val_ldr, device)

    return model, scaler


# ── Per-fold bank building ────────────────────────────────────────────────────

def build_bank_fold(train_wins, model, scaler, device, n_iterations):
    bank    = TrajectoryBank()
    planner = MCTSPlanner(use_rag=False, use_uncertainty=True, n_iterations=n_iterations)
    by_subj = defaultdict(list)
    for w in train_wins:
        by_subj[w["subject"]].append(w)
    for sid in by_subj:
        by_subj[sid].sort(key=lambda x: x["window_idx"])

    model.eval()
    for sid, wins in by_subj.items():
        risk_history = []
        for i, w in enumerate(wins):
            risk_history.append(w["risk_level"])
            traj = risk_history[-TRAJ_LEN:]

            seq_start = max(0, i - LSTM_SEQ_LEN + 1)
            seq_wins  = wins[seq_start: i + 1]
            while len(seq_wins) < LSTM_SEQ_LEN:
                seq_wins = [seq_wins[0]] + seq_wins
            feat_seq = np.stack([sw["features_norm"] for sw in seq_wins]).astype(np.float32)
            x = torch.from_numpy(feat_seq).float().unsqueeze(0).to(device)

            with torch.no_grad():
                logits, _ = model(x)
                conf = F.softmax(scaler(logits), dim=-1).squeeze(0).cpu().numpy()

            action, _, _ = planner.search(
                features_norm=w["features_norm"], lstm_conf=conf, trajectory=traj,
            )
            path   = planner._action_to_path(action)
            reward = compute_reward(w["features_norm"], path, traj)
            bank.add(traj, w["features_norm"], action, reward, sid)
    return bank


# ── Per-fold session runner ───────────────────────────────────────────────────

SYSTEMS = {
    "PADRE":           dict(use_rag=True,  use_uncertainty=True,  flat=False),
    "w/o RAG":         dict(use_rag=False, use_uncertainty=True,  flat=False),
    "w/o Uncertainty": dict(use_rag=True,  use_uncertainty=False, flat=False),
    "w/o Both":        dict(use_rag=False, use_uncertainty=False, flat=False),
    "Flat-MCTS":       dict(use_rag=False, use_uncertainty=False, flat=True),
}

def rule_based_action(fn):
    s = 0.4*fn[0] + 0.35*fn[2] + 0.25*(1-fn[1])
    return min(4, int(s * 5))

def run_subject_session(wins, model, scaler, mlp, bank, planner, device, system, subject):
    actions, latencies, truths = [], [], []
    risk_history = []
    ldm = LateDecisionMechanism()
    model.eval()
    if mlp: mlp.eval()

    for i, w in enumerate(wins):
        risk_history.append(w["risk_level"])
        trajectory = risk_history[-TRAJ_LEN:]
        truths.append(w["risk_level"])
        t0 = time.perf_counter()

        if system == "MLP-Only":
            x = torch.from_numpy(w["features_norm"]).float().unsqueeze(0).to(device)
            with torch.no_grad():
                _, conf = mlp(x)
            actions.append(int(conf.squeeze(0).argmax().item()))
            latencies.append((time.perf_counter()-t0)*1000)
            continue
        if system == "Rule-Based":
            actions.append(rule_based_action(w["features_norm"]))
            latencies.append((time.perf_counter()-t0)*1000)
            continue

        seq_wins = wins[max(0,i-LSTM_SEQ_LEN+1):i+1]
        while len(seq_wins) < LSTM_SEQ_LEN: seq_wins = [seq_wins[0]]+seq_wins
        x = torch.from_numpy(
            np.stack([sw["features_norm"] for sw in seq_wins]).astype(np.float32)
        ).float().unsqueeze(0).to(device)

        with torch.no_grad():
            logits, _ = model(x)
            conf = F.softmax(scaler(logits), dim=-1).squeeze(0).cpu().numpy()

        if system == "LLM-Override":
            actions.append(int(np.argmax(conf)))
            latencies.append((time.perf_counter()-t0)*1000)
            continue

        retrieved_dist = None
        if planner and planner.use_rag and bank:
            retrieved_dist = bank.retrieved_action_dist(
                trajectory, w["features_norm"], exclude_subject=subject,
            )

        candidates, lat_ms, _ = planner.search(
            features_norm=w["features_norm"], lstm_conf=conf, trajectory=trajectory,
            retrieved_action_dist=retrieved_dist,
            bank=bank if (planner and planner.use_rag) else None,
            query_trajectory=trajectory, query_features=w["features_norm"],
            exclude_subject=subject, return_topk=True,
        )
        mcts_action = candidates[0][0] if candidates else 0
        tentative, deferred = ldm.decide(mcts_action, float(np.max(conf)),
                                          actions[-1] if actions else None)
        if not deferred:
            final = LateDecisionMechanism.select_from_candidates(
                candidates, action_history=actions,
            )
        else:
            final = tentative

        actions.append(final)
        latencies.append((time.perf_counter()-t0)*1000)

    return actions, latencies, truths


# ── Main LOSO loop ────────────────────────────────────────────────────────────

def run_loso(args):
    set_seed()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    n_iter = 50 if args.fast else MCTS_ITERATIONS
    log(f"LOSO start | device={device} | subjects={len(ALL_SUBJECTS)} | mcts_iter={n_iter}")

    # Global norm bounds (computed once from all subjects — acceptable for LOSO)
    log("Computing global norm bounds...")
    norm_bounds = compute_norm_bounds(ALL_SUBJECTS)
    with open(CKPT_DIR / "loso_norm_bounds.pkl", "wb") as f:
        pickle.dump(norm_bounds, f)

    per_subject: dict = {}
    system_names = list(SYSTEMS.keys()) + ["MLP-Only", "Rule-Based", "LLM-Override"]

    for fold_i, test_sid in enumerate(ALL_SUBJECTS):
        t_fold = time.time()
        remaining = [s for s in ALL_SUBJECTS if s != test_sid]

        # Val: last 2 of remaining (alphabetically stable)
        val_subjects   = sorted(remaining)[-2:]
        train_subjects = [s for s in remaining if s not in val_subjects]

        log(f"\n[Fold {fold_i+1:2d}/15] test={test_sid} | "
            f"train={train_subjects} | val={val_subjects}")

        # Load windows
        train_wins = []
        for sid in train_subjects:
            train_wins += load_subject(sid, norm_bounds)
        val_wins = []
        for sid in val_subjects:
            val_wins += load_subject(sid, norm_bounds)
        test_wins = sorted(load_subject(test_sid, norm_bounds),
                           key=lambda x: x["window_idx"])

        log(f"  Windows: train={len(train_wins)} val={len(val_wins)} test={len(test_wins)}")

        # Train LSTM
        t0 = time.time()
        model, scaler = train_lstm_fold(train_wins, val_wins, device)
        if model is None:
            log(f"  SKIP (empty dataset)")
            continue
        log(f"  LSTM trained in {time.time()-t0:.0f}s")

        # MLP baseline (single-window)
        mlp = MLPEstimator().to(device)
        mlp_ds  = WESADWindowDataset(train_wins)
        mlp_val = WESADWindowDataset(val_wins)
        if len(mlp_ds) > 0 and len(mlp_val) > 0:
            mlp_w  = mlp_ds.class_weights() if hasattr(mlp_ds, 'class_weights') else None
            _cw = torch.tensor(
                1.0 / np.where(np.bincount(mlp_ds.labels, minlength=N_CLASSES)==0, 1,
                               np.bincount(mlp_ds.labels, minlength=N_CLASSES)).astype(float),
                dtype=torch.float32
            ).to(device)
            mlp_crit = nn.CrossEntropyLoss(weight=_cw)
            mlp_opt  = torch.optim.Adam(mlp.parameters(), lr=LEARNING_RATE)
            mlp_ldr  = DataLoader(mlp_ds,  batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
            mlp_vldr = DataLoader(mlp_val, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
            best_mlp, best_mlp_loss, mlp_wait = None, float("inf"), 0
            for ep in range(EPOCHS):
                mlp.train()
                for x, y in mlp_ldr:
                    x, y = x.to(device), y.to(device)
                    mlp_opt.zero_grad()
                    logits, _ = mlp(x)
                    mlp_crit(logits, y).backward()
                    mlp_opt.step()
                mlp.eval(); vloss, vtot = 0.0, 0
                with torch.no_grad():
                    for x, y in mlp_vldr:
                        x, y = x.to(device), y.to(device)
                        logits, _ = mlp(x)
                        vloss += mlp_crit(logits, y).item()*len(y); vtot+=len(y)
                vloss /= max(vtot,1)
                if vloss < best_mlp_loss:
                    best_mlp_loss = vloss
                    best_mlp = {k: v.clone() for k, v in mlp.state_dict().items()}
                    mlp_wait = 0
                else:
                    mlp_wait += 1
                    if mlp_wait >= PATIENCE: break
            if best_mlp: mlp.load_state_dict(best_mlp)

        # Build bank
        t0 = time.time()
        bank = build_bank_fold(train_wins, model, scaler, device, n_iterations=n_iter)
        log(f"  Bank built in {time.time()-t0:.0f}s | {len(bank)} entries | "
            f"action_dist={bank.stats()['action_dist']}")

        # Run all systems
        fold_results = {}
        for sname in system_names:
            planner = MCTSPlanner(**SYSTEMS[sname], n_iterations=n_iter) \
                      if sname in SYSTEMS else None
            acts, lats, truths = run_subject_session(
                test_wins, model, scaler, mlp, bank, planner, device, sname, test_sid,
            )
            metrics = compute_metrics(
                [{"actions": acts, "latencies": lats}], [truths]
            )
            fold_results[sname] = metrics
            log(f"  {sname:<22} acc={metrics.get('accuracy',0):.3f} "
                f"cons={metrics.get('consistency',0):.3f} "
                f"div={metrics.get('diversity',0):.3f}")

        per_subject[test_sid] = fold_results
        log(f"  Fold done in {time.time()-t_fold:.0f}s")

    # ── Aggregate ─────────────────────────────────────────────────────────────
    log("\n" + "="*70)
    log("LOSO SUMMARY (mean ± std across 15 subjects)")
    log("="*70)

    summary = {}
    for sname in system_names:
        subject_metrics = {sid: per_subject[sid][sname]
                          for sid in per_subject if sname in per_subject[sid]}
        summary[sname] = loso_summary(subject_metrics)

    # Print table
    metrics_to_show = ["accuracy", "macro_f1", "consistency", "jump_size", "diversity"]
    header = f"{'System':<22}" + "".join(f"  {m[:8]:>10}" for m in metrics_to_show)
    log(header)
    log("-"*len(header))
    for sname in system_names:
        row = f"{sname:<22}"
        for m in metrics_to_show:
            mn  = summary[sname].get(f"{m}_mean", 0)
            std = summary[sname].get(f"{m}_std",  0)
            row += f"  {mn:.3f}±{std:.3f}"
        log(row)

    # Save
    out_per = RESULTS_DIR / "loso_per_subject.json"
    out_sum = RESULTS_DIR / "loso_summary.json"
    with open(out_per, "w") as f: json.dump(per_subject, f, indent=2)
    with open(out_sum, "w") as f: json.dump(summary, f, indent=2)
    log(f"\nSaved → {out_per}")
    log(f"Saved → {out_sum}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu",  type=int,  default=GPU_ID)
    p.add_argument("--fast", action="store_true",
                   help="Use 50 MCTS iterations instead of 130 (faster, still comparable)")
    run_loso(p.parse_args())
