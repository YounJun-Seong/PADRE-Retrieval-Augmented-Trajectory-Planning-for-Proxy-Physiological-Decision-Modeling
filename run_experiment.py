"""
Phase 7: Full Experiment Pipeline — PADRE ablation study.

Systems:
  PADRE          — RAG + Uncertainty + Hierarchy  (full)
  w/o RAG        — Uncertainty only
  w/o Uncertainty— RAG only
  w/o Both       — plain hierarchical MCTS (CIKM baseline)
  MLP-Only       — single-window MLP, no MCTS
  Rule-Based     — threshold rule on EDA+HR
  Flat-MCTS      — flat action selection, no hierarchy
  LLM-Override   — always selects highest-confidence LSTM action

Usage:
  python run_experiment.py [--mode test|loso] [--gpu 1]

Output: results/metrics_<mode>.json
"""
import argparse
import json
import pickle
import time
from collections import defaultdict
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from config import (
    TEST_SUBJECTS, ALL_SUBJECTS, TRAIN_SUBJECTS, VAL_SUBJECTS,
    LSTM_SEQ_LEN, GPU_ID, TRAJ_LEN, N_CLASSES, CKPT_DIR, BANK_DIR, RESULTS_DIR,
    ACTION_INTENSITY,
)
from data.preprocessor import load_all, load_subject
from models.lstm_estimator import LSTMEstimator, MLPEstimator
from models.temperature_scaling import TemperatureScaler
from mcts.mcts_planner import MCTSPlanner
from rag.trajectory_bank import TrajectoryBank
from decision.late_decision import LateDecisionMechanism
from evaluate import compute_metrics, loso_summary, print_metrics


# ── System definitions ────────────────────────────────────────────────────────

SYSTEMS = {
    "PADRE":            dict(use_rag=True,  use_uncertainty=True,  flat=False),
    "w/o RAG":          dict(use_rag=False, use_uncertainty=True,  flat=False),
    "w/o Uncertainty":  dict(use_rag=True,  use_uncertainty=False, flat=False),
    "w/o Both":         dict(use_rag=False, use_uncertainty=False, flat=False),
    "Flat-MCTS":        dict(use_rag=False, use_uncertainty=False, flat=True),
}


# ── Rule-based baseline ───────────────────────────────────────────────────────

def rule_based_action(features_norm: np.ndarray) -> int:
    """Threshold rule on normalized HR + EDA."""
    hr  = float(features_norm[0])
    eda = float(features_norm[2])
    hrv = float(features_norm[1])
    stress = 0.4 * hr + 0.35 * eda + 0.25 * (1.0 - hrv)
    if stress >= 0.80: return 4
    if stress >= 0.65: return 3
    if stress >= 0.45: return 2
    if stress >= 0.25: return 1
    return 0


# ── LLM-Override baseline: always pick argmax(LSTM) ──────────────────────────

def llm_override_action(conf: np.ndarray) -> int:
    return int(np.argmax(conf))


# ── Session runner ────────────────────────────────────────────────────────────

def run_session(
    wins:    List[Dict],
    model:   LSTMEstimator,
    scaler:  TemperatureScaler,
    mlp:     Optional[MLPEstimator],
    bank:    Optional[TrajectoryBank],
    planner: Optional[MCTSPlanner],
    device:  torch.device,
    system:  str,
    subject: str,
) -> Tuple[List[int], List[float], List[int]]:
    """
    Run a single subject session through the system.
    Returns (actions, latencies, ground_truth_risks).
    """
    actions, latencies, truths = [], [], []
    risk_history: List[int] = []
    ldm = LateDecisionMechanism()

    model.eval()
    if mlp:
        mlp.eval()

    for i, w in enumerate(wins):
        risk_history.append(w["risk_level"])
        trajectory = risk_history[-TRAJ_LEN:]
        truths.append(w["risk_level"])

        t0 = time.perf_counter()

        # ── MLP-Only ──────────────────────────────────────────────────────────
        if system == "MLP-Only":
            x = torch.from_numpy(w["features_norm"]).float().unsqueeze(0).to(device)
            with torch.no_grad():
                _, conf = mlp(x)
            action = int(conf.squeeze(0).argmax().item())
            latency_ms = (time.perf_counter() - t0) * 1000
            actions.append(action)
            latencies.append(latency_ms)
            continue

        # ── Rule-Based ────────────────────────────────────────────────────────
        if system == "Rule-Based":
            action = rule_based_action(w["features_norm"])
            latency_ms = (time.perf_counter() - t0) * 1000
            actions.append(action)
            latencies.append(latency_ms)
            continue

        # ── LSTM confidence ───────────────────────────────────────────────────
        seq_start = max(0, i - LSTM_SEQ_LEN + 1)
        seq_wins  = wins[seq_start: i + 1]
        while len(seq_wins) < LSTM_SEQ_LEN:
            seq_wins = [seq_wins[0]] + seq_wins
        feat_seq = np.stack([sw["features_norm"] for sw in seq_wins], axis=0)
        x = torch.from_numpy(feat_seq).float().unsqueeze(0).to(device)

        with torch.no_grad():
            logits, _ = model(x)
            cal_logits = scaler(logits)
            conf = F.softmax(cal_logits, dim=-1).squeeze(0).cpu().numpy()

        # ── LLM-Override ──────────────────────────────────────────────────────
        if system == "LLM-Override":
            action = llm_override_action(conf)
            latency_ms = (time.perf_counter() - t0) * 1000
            actions.append(action)
            latencies.append(latency_ms)
            continue

        # ── MCTS-based systems ────────────────────────────────────────────────
        retrieved_dist = None
        if planner and planner.use_rag and bank:
            retrieved_dist = bank.retrieved_action_dist(
                query_trajectory=trajectory,
                query_features=w["features_norm"],
                exclude_subject=subject,
            )

        # Stage 1: MCTS returns top-K candidates
        candidates, lat_ms, stats = planner.search(
            features_norm=w["features_norm"],
            lstm_conf=conf,
            trajectory=trajectory,
            retrieved_action_dist=retrieved_dist,
            bank=bank if (planner and planner.use_rag) else None,
            query_trajectory=trajectory,
            query_features=w["features_norm"],
            exclude_subject=subject,
            return_topk=True,
        )
        mcts_action = candidates[0][0] if candidates else 0

        # LDM Stage-1: confidence-based deferral
        max_conf = float(np.max(conf))
        prev_action = actions[-1] if actions else None
        tentative, deferred = ldm.decide(mcts_action, max_conf, prev_action)

        # Stage 2: feasibility filter on candidates using current risk
        current_risk = risk_history[-1] if risk_history else 0
        final_action = LateDecisionMechanism.select_from_candidates(
            candidates=candidates,
            current_risk=current_risk,
            action_history=actions,
        ) if not deferred else tentative

        latency_ms = (time.perf_counter() - t0) * 1000
        actions.append(final_action)
        latencies.append(latency_ms)

    return actions, latencies, truths


# ── Main experiment ───────────────────────────────────────────────────────────

def run_experiment(args):
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load artefacts ────────────────────────────────────────────────────────
    with open(CKPT_DIR / "norm_bounds.pkl", "rb") as f:
        norm_bounds = pickle.load(f)

    model = LSTMEstimator().to(device)
    model.load_state_dict(torch.load(CKPT_DIR / "lstm_best.pt", map_location=device))
    model.eval()

    scaler = TemperatureScaler()
    scaler.load_state_dict(torch.load(CKPT_DIR / "temperature.pt", map_location=device))
    scaler.to(device).eval()

    # MLP baseline (train separately or use lightweight version)
    mlp = MLPEstimator().to(device)
    mlp_ckpt = CKPT_DIR / "mlp_best.pt"
    if mlp_ckpt.exists():
        mlp.load_state_dict(torch.load(mlp_ckpt, map_location=device))
    else:
        print("[WARN] mlp_best.pt not found, MLP-Only will use random weights")

    bank = None
    bank_path = BANK_DIR / "trajectory_bank.pkl"
    if bank_path.exists():
        bank = TrajectoryBank.from_file(bank_path)
        print(f"Bank loaded: {len(bank)} entries")
    else:
        print("[WARN] trajectory_bank.pkl not found — RAG disabled for all systems")

    # ── Subject splits ────────────────────────────────────────────────────────
    if args.mode == "test":
        test_subjects = TEST_SUBJECTS
    elif args.mode == "loso":
        # Leave-one-out over all subjects (excluding S12 which is missing)
        test_subjects = ALL_SUBJECTS
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    # ── Run all systems ────────────────────────────────────────────────────────
    all_results = {}

    systems_to_run = list(SYSTEMS.items()) + [
        ("MLP-Only",     None),
        ("Rule-Based",   None),
        ("LLM-Override", None),
    ]

    for system_name, planner_cfg in systems_to_run:
        print(f"\n{'─'*60}")
        print(f"System: {system_name}")
        print(f"{'─'*60}")

        if planner_cfg is not None:
            planner = MCTSPlanner(**planner_cfg)
        else:
            planner = None

        per_subject_sessions: Dict[str, Dict] = {}

        for sid in test_subjects:
            if args.mode == "loso":
                # In LOSO, train subjects = all except current test subject
                loso_train = [s for s in ALL_SUBJECTS if s != sid]
                wins = load_subject(sid, norm_bounds)
            else:
                wins = load_subject(sid, norm_bounds)

            if not wins:
                continue

            wins.sort(key=lambda x: x["window_idx"])
            actions, latencies, truths = run_session(
                wins, model, scaler, mlp, bank, planner, device, system_name, sid,
            )

            per_subject_sessions[sid] = {
                "sessions": [{"actions": actions, "latencies": latencies}],
                "labels":   [truths],
                "subject":  sid,
            }
            print(f"  {sid}: {len(actions)} windows, "
                  f"actions={set(actions)}, "
                  f"mean_latency={sum(latencies)/max(1,len(latencies)):.1f}ms")

        # Aggregate
        all_sessions, all_labels = [], []
        for sid, d in per_subject_sessions.items():
            all_sessions.extend(d["sessions"])
            all_labels.extend(d["labels"])

        metrics = compute_metrics(all_sessions, all_labels)
        all_results[system_name] = metrics
        print_metrics(system_name, metrics)

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path = RESULTS_DIR / f"metrics_{args.mode}.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved → {out_path}")

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print(f"{'System':<22} {'Consist.':>9} {'JumpSz':>8} {'Diversity':>10} {'Acc':>7} {'F1':>7}")
    print("="*70)
    for sname, m in all_results.items():
        print(
            f"{sname:<22} "
            f"{m.get('consistency', 0):.4f}  "
            f"{m.get('jump_size', 0):.4f}  "
            f"{m.get('diversity', 0):.4f}    "
            f"{m.get('accuracy', 0):.4f}  "
            f"{m.get('macro_f1', 0):.4f}"
        )
    print("="*70)

    return all_results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["test", "loso"], default="test")
    p.add_argument("--gpu",  type=int, default=GPU_ID)
    run_experiment(p.parse_args())
