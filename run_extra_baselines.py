"""
Extra LOSO baselines: Shuffled-Bank, Random-Retrieval, Majority.

Shuffled-Bank:    PADRE with randomly permuted action labels in the bank.
                  Tests whether trajectory-action associations (not just action-frequency
                  priors) drive PADRE's retrieval gains.
Random-Retrieval: PADRE with uniformly sampled bank entries instead of top-K similarity.
                  Tests whether nearest-neighbor retrieval matters vs. arbitrary priors.
Majority:         Always predict the most frequent training-fold risk label.
                  Tests whether high accuracy reflects class imbalance.

Usage:
  python run_extra_baselines.py [--gpu 1]
"""
import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from config import (
    ALL_SUBJECTS, GPU_ID, RANDOM_SEED,
    TRAJ_LEN, TOPK, RESULTS_DIR, MCTS_ITERATIONS,
)
from data.preprocessor import load_subject, compute_norm_bounds
from rag.trajectory_bank import TrajectoryBank
from mcts.mcts_planner import MCTSPlanner
from evaluate import compute_metrics, loso_summary
from run_loso import set_seed, train_lstm_fold, build_bank_fold, run_subject_session


def log(msg: str) -> None:
    print(msg, flush=True)


# ── Modified banks ────────────────────────────────────────────────────────────

class ShuffledTrajectoryBank(TrajectoryBank):
    """
    Trajectory bank with action labels randomly permuted within the fold.
    Trajectory and feature similarity remain unchanged; only the action
    associations are broken. A gap vs. PADRE shows that retrieval gains
    depend on meaningful trajectory-action pairs, not action-frequency priors.
    """
    def __init__(self, base_bank: TrajectoryBank, seed: int = RANDOM_SEED):
        super().__init__()
        self._entries = [dict(e) for e in base_bank._entries]
        rng = np.random.default_rng(seed)
        actions = [e["action"] for e in self._entries]
        rng.shuffle(actions)
        for e, a in zip(self._entries, actions):
            e["action"] = int(a)


class RandomRetrievalBank(TrajectoryBank):
    """
    Trajectory bank that returns K uniformly sampled entries instead of
    top-K by similarity. Trajectory-action associations are preserved;
    only the retrieval selection mechanism is randomized.
    A gap vs. PADRE shows that similarity-based retrieval matters.
    """
    def retrieve(self, query_trajectory, query_features,
                 top_k: int = TOPK, exclude_subject=None):
        candidates = [e for e in self._entries
                      if not exclude_subject or e["subject"] != exclude_subject]
        if not candidates:
            return []
        k = min(top_k, len(candidates))
        sampled = random.sample(candidates, k)
        uniform_sim = 1.0 / k
        result = []
        for e in sampled:
            entry = dict(e)
            entry["similarity"] = uniform_sim
            result.append(entry)
        return result


# ── Session runners ───────────────────────────────────────────────────────────

def _run_mcts_session(test_wins, model, scaler, bank, device, subject, planner):
    """Run a PADRE-style MCTS session with the given bank."""
    acts, lats, truths = run_subject_session(
        test_wins, model, scaler, None, bank, planner, device, "PADRE", subject
    )
    return acts, lats, truths


def _run_majority_session(test_wins, train_wins):
    """Always predict most frequent training-fold risk label."""
    counts = Counter(w["risk_level"] for w in train_wins)
    maj = counts.most_common(1)[0][0]
    truths = [w["risk_level"] for w in test_wins]
    return [maj] * len(test_wins), [0.0] * len(test_wins), truths


# ── Main ─────────────────────────────────────────────────────────────────────

def main(args):
    set_seed()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    log(f"Extra baselines | device={device} | subjects={len(ALL_SUBJECTS)}")

    norm_bounds = compute_norm_bounds(ALL_SUBJECTS)

    per_subject_path = RESULTS_DIR / "loso_per_subject.json"
    per_subject = (json.loads(per_subject_path.read_text())
                   if per_subject_path.exists() else {})

    planner = MCTSPlanner(use_rag=True, use_uncertainty=True)

    for fold_i, test_sid in enumerate(ALL_SUBJECTS):
        t_fold = time.time()
        remaining      = [s for s in ALL_SUBJECTS if s != test_sid]
        val_subjects   = sorted(remaining)[-2:]
        train_subjects = [s for s in remaining if s not in val_subjects]

        log(f"\n[Fold {fold_i+1:2d}/15] test={test_sid}")

        train_wins = [w for sid in train_subjects for w in load_subject(sid, norm_bounds)]
        val_wins   = [w for sid in val_subjects   for w in load_subject(sid, norm_bounds)]
        test_wins  = sorted(load_subject(test_sid, norm_bounds),
                            key=lambda x: x["window_idx"])

        # ── Majority (no LSTM needed) ──────────────────────────────────────
        maj_acts, maj_lats, truths = _run_majority_session(test_wins, train_wins)
        maj_m = compute_metrics([{"actions": maj_acts, "latencies": maj_lats}], [truths])
        log(f"  {'Majority':25s}  acc={maj_m.get('accuracy',0):.3f}  "
            f"cons={maj_m.get('consistency',0):.3f}  div={maj_m.get('diversity',0):.3f}")

        # ── Train LSTM + build bank ────────────────────────────────────────
        model, scaler = train_lstm_fold(train_wins, val_wins, device)
        if model is None:
            log("  SKIP (empty dataset)")
            continue
        bank = build_bank_fold(train_wins, model, scaler, device, MCTS_ITERATIONS)
        log(f"  Bank: {len(bank)} entries | action_dist={bank.stats()['action_dist']}")

        # ── Shuffled-Bank ──────────────────────────────────────────────────
        sh_bank = ShuffledTrajectoryBank(bank)
        sh_acts, sh_lats, _ = _run_mcts_session(
            test_wins, model, scaler, sh_bank, device, test_sid, planner
        )
        sh_m = compute_metrics([{"actions": sh_acts, "latencies": sh_lats}], [truths])
        log(f"  {'Shuffled-Bank':25s}  acc={sh_m.get('accuracy',0):.3f}  "
            f"cons={sh_m.get('consistency',0):.3f}  div={sh_m.get('diversity',0):.3f}")

        # ── Random-Retrieval ───────────────────────────────────────────────
        rr_bank = RandomRetrievalBank()
        rr_bank._entries = [dict(e) for e in bank._entries]
        rr_acts, rr_lats, _ = _run_mcts_session(
            test_wins, model, scaler, rr_bank, device, test_sid, planner
        )
        rr_m = compute_metrics([{"actions": rr_acts, "latencies": rr_lats}], [truths])
        log(f"  {'Random-Retrieval':25s}  acc={rr_m.get('accuracy',0):.3f}  "
            f"cons={rr_m.get('consistency',0):.3f}  div={rr_m.get('diversity',0):.3f}")

        # ── Store ──────────────────────────────────────────────────────────
        per_subject.setdefault(test_sid, {}).update({
            "Shuffled-Bank":    sh_m,
            "Random-Retrieval": rr_m,
            "Majority":         maj_m,
        })
        log(f"  Fold done in {time.time()-t_fold:.0f}s")

    # Save
    per_subject_path.write_text(json.dumps(per_subject, indent=2))
    log(f"\nMerged → {per_subject_path}")

    summary_path = RESULTS_DIR / "loso_summary.json"
    summary = (json.loads(summary_path.read_text())
               if summary_path.exists() else {})

    for name in ("Shuffled-Bank", "Random-Retrieval", "Majority"):
        subject_metrics = {sid: per_subject[sid][name]
                           for sid in per_subject if name in per_subject.get(sid, {})}
        if subject_metrics:
            summary[name] = loso_summary(subject_metrics)

    summary_path.write_text(json.dumps(summary, indent=2))
    log(f"Updated → {summary_path}")

    log(f"\n{'System':30s} {'Acc':>8} {'F1':>7} {'Cons':>7} {'Div':>7} {'Jump':>7}")
    log("-" * 68)
    for name in ("Shuffled-Bank", "Random-Retrieval", "Majority"):
        m = summary.get(name, {})
        log(f"{name:30s} {m.get('accuracy_mean', 0):>8.4f} "
            f"{m.get('macro_f1_mean', 0):>7.4f} "
            f"{m.get('consistency_mean', 0):>7.4f} "
            f"{m.get('diversity_mean', 0):>7.4f} "
            f"{m.get('jump_size_mean', 0):>7.4f}")

    log("\nDone. Re-run analyze_loso.py to get significance tests.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=GPU_ID)
    main(p.parse_args())
