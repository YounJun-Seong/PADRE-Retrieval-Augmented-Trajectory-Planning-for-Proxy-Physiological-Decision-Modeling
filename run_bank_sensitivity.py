"""
Bank size (top-K) sensitivity analysis (순위 5).

Varies top-K retrieved cases: K ∈ {3, 5, 7, 10, 15, 20}
Current default K=7.

Output: results/bank_sensitivity.json

Usage: python run_bank_sensitivity.py [--gpu 1]
"""
import argparse, json, pickle, time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from config import (
    TEST_SUBJECTS, LSTM_SEQ_LEN, GPU_ID, TRAJ_LEN, CKPT_DIR, RESULTS_DIR, TOPK,
)
from data.preprocessor import load_subject
from models.lstm_estimator import LSTMEstimator
from models.temperature_scaling import TemperatureScaler
from mcts.mcts_planner import MCTSPlanner
from rag.trajectory_bank import TrajectoryBank
from decision.late_decision import LateDecisionMechanism
from evaluate import compute_metrics

K_VALUES = [3, 5, 7, 10, 15, 20]


def run_k(wins_by_subj, model, scaler, bank, device, k: int):
    planner = MCTSPlanner(use_rag=True, use_uncertainty=True)
    all_sessions, all_labels = [], []

    for sid, wins in wins_by_subj.items():
        actions, latencies, truths = [], [], []
        risk_history = []
        ldm = LateDecisionMechanism()
        model.eval()

        for i, w in enumerate(wins):
            risk_history.append(w["risk_level"])
            traj = risk_history[-TRAJ_LEN:]
            truths.append(w["risk_level"])
            t0 = time.perf_counter()

            seq_wins = wins[max(0, i-LSTM_SEQ_LEN+1): i+1]
            while len(seq_wins) < LSTM_SEQ_LEN:
                seq_wins = [seq_wins[0]] + seq_wins
            feat_seq = np.stack([sw["features_norm"] for sw in seq_wins]).astype(np.float32)
            x = torch.from_numpy(feat_seq).float().unsqueeze(0).to(device)

            with torch.no_grad():
                logits, _ = model(x)
                conf = F.softmax(scaler(logits), dim=-1).squeeze(0).cpu().numpy()

            retrieved_dist = bank.retrieved_action_dist(
                traj, w["features_norm"], top_k=k, exclude_subject=sid,
            )
            candidates, lat_ms, _ = planner.search(
                features_norm=w["features_norm"], lstm_conf=conf,
                trajectory=traj, retrieved_action_dist=retrieved_dist,
                bank=bank, query_trajectory=traj,
                query_features=w["features_norm"],
                exclude_subject=sid, return_topk=True,
            )
            mcts_action = candidates[0][0] if candidates else 0
            tentative, deferred = ldm.decide(mcts_action, float(np.max(conf)),
                                              actions[-1] if actions else None)
            final = (LateDecisionMechanism.select_from_candidates(
                        candidates, action_history=actions)
                     if not deferred else tentative)

            actions.append(final)
            latencies.append((time.perf_counter()-t0)*1000)

        all_sessions.append({"actions": actions, "latencies": latencies})
        all_labels.append(truths)

    return compute_metrics(all_sessions, all_labels)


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

    wins_by_subj = {}
    for sid in TEST_SUBJECTS:
        wins_by_subj[sid] = sorted(load_subject(sid, nb), key=lambda x: x["window_idx"])

    results = {}
    print(f"Current default K={TOPK}\n")
    print(f"{'K':>4}  {'Accuracy':>9} {'Macro F1':>9} {'Consistency':>12} "
          f"{'JumpSize':>9} {'Diversity':>9} {'Latency':>9}")
    print("-" * 70)

    for k in K_VALUES:
        m = run_k(wins_by_subj, model, scaler, bank, device, k)
        results[str(k)] = m
        marker = " ← default" if k == TOPK else ""
        print(f"  K={k:<3} {m.get('accuracy',0):>9.4f} {m.get('macro_f1',0):>9.4f} "
              f"{m.get('consistency',0):>12.4f} {m.get('jump_size',0):>9.4f} "
              f"{m.get('diversity',0):>9.4f} {m.get('latency_ms',0):>8.1f}ms{marker}")

    out = RESULTS_DIR / "bank_sensitivity.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=GPU_ID)
    main(p.parse_args())
