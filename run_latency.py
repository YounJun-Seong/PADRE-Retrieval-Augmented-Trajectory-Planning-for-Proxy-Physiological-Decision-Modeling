"""
Latency breakdown analysis.

Breaks PADRE's total latency into:
  LSTM inference   — forward pass through LSTMEstimator
  RAG retrieval    — bank.retrieve() call
  MCTS search      — tree expansion + rollout (excluding LSTM/RAG)
  LDM              — confidence check + candidate selection
  Total            — end-to-end per window

Also computes PADRE vs w/o RAG latency difference to quantify RAG overhead.

Output: results/latency_breakdown.json

Usage: python run_latency.py [--gpu 1] [--windows 100]
"""
import argparse, json, pickle, time
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F

from config import (
    TEST_SUBJECTS, LSTM_SEQ_LEN, GPU_ID, TRAJ_LEN, CKPT_DIR, RESULTS_DIR,
)
from data.preprocessor import load_subject
from models.lstm_estimator import LSTMEstimator
from models.temperature_scaling import TemperatureScaler
from mcts.mcts_planner import MCTSPlanner
from rag.trajectory_bank import TrajectoryBank
from decision.late_decision import LateDecisionMechanism


def measure_breakdown(wins: List[dict], model, scaler, bank, device,
                      n_windows: int = 100) -> dict:
    """
    Run PADRE on up to n_windows windows and collect per-component timings.
    """
    planner = MCTSPlanner(use_rag=True, use_uncertainty=True)
    planner_no_rag = MCTSPlanner(use_rag=False, use_uncertainty=True)
    ldm = LateDecisionMechanism()

    t_lstm, t_rag, t_mcts, t_ldm, t_total = [], [], [], [], []
    t_mcts_no_rag = []

    risk_history, actions = [], []
    model.eval()

    for i, w in enumerate(wins[:n_windows]):
        risk_history.append(w["risk_level"])
        trajectory = risk_history[-TRAJ_LEN:]

        seq_wins = wins[max(0, i - LSTM_SEQ_LEN + 1): i + 1]
        while len(seq_wins) < LSTM_SEQ_LEN:
            seq_wins = [seq_wins[0]] + seq_wins
        feat_seq = np.stack([sw["features_norm"] for sw in seq_wins]).astype(np.float32)
        x = torch.from_numpy(feat_seq).float().unsqueeze(0).to(device)

        t0_total = time.perf_counter()

        # 1. LSTM inference
        t0 = time.perf_counter()
        with torch.no_grad():
            logits, _ = model(x)
            conf = F.softmax(scaler(logits), dim=-1).squeeze(0).cpu().numpy()
        t_lstm.append((time.perf_counter() - t0) * 1000)

        # 2. RAG retrieval (isolated)
        t0 = time.perf_counter()
        retrieved_dist = bank.retrieved_action_dist(
            trajectory, w["features_norm"], exclude_subject=w["subject"],
        )
        t_rag.append((time.perf_counter() - t0) * 1000)

        # 3. MCTS with RAG (subtract LSTM + RAG time already paid)
        t0 = time.perf_counter()
        candidates, _, _ = planner.search(
            features_norm=w["features_norm"], lstm_conf=conf,
            trajectory=trajectory, retrieved_action_dist=retrieved_dist,
            bank=bank, query_trajectory=trajectory,
            query_features=w["features_norm"],
            exclude_subject=w["subject"], return_topk=True,
        )
        t_mcts.append((time.perf_counter() - t0) * 1000)

        # 3b. MCTS without RAG (to isolate pure search cost)
        t0 = time.perf_counter()
        planner_no_rag.search(
            features_norm=w["features_norm"], lstm_conf=conf,
            trajectory=trajectory, return_topk=False,
        )
        t_mcts_no_rag.append((time.perf_counter() - t0) * 1000)

        # 4. LDM
        t0 = time.perf_counter()
        mcts_action = candidates[0][0] if candidates else 0
        tentative, deferred = ldm.decide(mcts_action, float(np.max(conf)),
                                          actions[-1] if actions else None)
        if not deferred:
            final = LateDecisionMechanism.select_from_candidates(
                candidates, action_history=actions,
            )
        else:
            final = tentative
        t_ldm.append((time.perf_counter() - t0) * 1000)

        t_total.append((time.perf_counter() - t0_total) * 1000)
        actions.append(final)

    def stats(arr):
        a = np.array(arr)
        return {"mean": float(np.mean(a)), "std": float(np.std(a)),
                "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95))}

    return {
        "lstm_ms":         stats(t_lstm),
        "rag_retrieval_ms": stats(t_rag),
        "mcts_with_rag_ms": stats(t_mcts),
        "mcts_no_rag_ms":  stats(t_mcts_no_rag),
        "ldm_ms":          stats(t_ldm),
        "total_ms":        stats(t_total),
        "rag_overhead_ms": {
            "mean": float(np.mean(t_mcts) - np.mean(t_mcts_no_rag) + np.mean(t_rag)),
        },
        "n_windows": len(t_lstm),
    }


def main(args):
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    with open(CKPT_DIR / "norm_bounds.pkl", "rb") as f:
        nb = pickle.load(f)

    model = LSTMEstimator().to(device)
    model.load_state_dict(torch.load(CKPT_DIR / "lstm_best.pt", map_location=device))
    model.eval()

    scaler = TemperatureScaler()
    scaler.load_state_dict(torch.load(CKPT_DIR / "temperature.pt", map_location=device))
    scaler.to(device).eval()

    bank = TrajectoryBank.from_file(CKPT_DIR.parent / "bank" / "trajectory_bank.pkl")

    # Pool all test windows
    wins = []
    for sid in TEST_SUBJECTS:
        ws = sorted(load_subject(sid, nb), key=lambda x: x["window_idx"])
        wins.extend(ws)

    print(f"Measuring on {min(args.windows, len(wins))} windows...")
    breakdown = measure_breakdown(wins, model, scaler, bank, device, args.windows)

    print("\n── Latency breakdown (PADRE, mean ± std ms) ──")
    components = [
        ("LSTM inference",    "lstm_ms"),
        ("RAG retrieval",     "rag_retrieval_ms"),
        ("MCTS search+RAG",   "mcts_with_rag_ms"),
        ("MCTS search only",  "mcts_no_rag_ms"),
        ("LDM",               "ldm_ms"),
        ("Total",             "total_ms"),
    ]
    for label, key in components:
        s = breakdown[key]
        print(f"  {label:<22}: {s['mean']:6.2f} ± {s['std']:5.2f}ms  "
              f"(p50={s['p50']:.1f}ms, p95={s['p95']:.1f}ms)")

    rag_oh = breakdown["rag_overhead_ms"]["mean"]
    mcts_only = breakdown["mcts_no_rag_ms"]["mean"]
    pct = 100 * rag_oh / (mcts_only + rag_oh + 1e-8)
    print(f"\n  RAG overhead vs pure MCTS: +{rag_oh:.2f}ms ({pct:.1f}% of search cost)")

    out = RESULTS_DIR / "latency_breakdown.json"
    with open(out, "w") as f:
        json.dump(breakdown, f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu",     type=int, default=GPU_ID)
    p.add_argument("--windows", type=int, default=200)
    main(p.parse_args())
