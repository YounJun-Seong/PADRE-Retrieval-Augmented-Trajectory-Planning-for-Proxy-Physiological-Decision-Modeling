"""
Retrieval quality analysis (순위 4).

Shows that RAG retrieves context-appropriate cases:
  - Rising trajectory  → retrieved cases favor high-intensity actions
  - Stable trajectory  → retrieved cases mirror current risk
  - Falling trajectory → retrieved cases favor low-intensity actions

Also: similarity score distribution by trajectory type.

Output: results/retrieval_quality.json  + printed table.

Usage: python analyze_retrieval.py
"""
import json, pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from config import RESULTS_DIR, CKPT_DIR, TEST_SUBJECTS, TRAJ_LEN
from data.preprocessor import load_subject
from rag.trajectory_bank import TrajectoryBank, _classify_trend


def analyze():
    with open(CKPT_DIR / "norm_bounds.pkl", "rb") as f:
        nb = pickle.load(f)

    bank = TrajectoryBank.from_file(CKPT_DIR.parent / "bank" / "trajectory_bank.pkl")
    print(f"Bank size: {len(bank)} entries")

    # Gather test windows with trajectories
    results_by_trend = defaultdict(lambda: defaultdict(list))
    sim_by_trend     = defaultdict(list)

    wins_all = []
    for sid in TEST_SUBJECTS:
        wins = sorted(load_subject(sid, nb), key=lambda x: x["window_idx"])
        wins_all.append((sid, wins))

    for sid, wins in wins_all:
        risk_hist = []
        for i, w in enumerate(wins):
            risk_hist.append(w["risk_level"])
            traj = risk_hist[-TRAJ_LEN:]
            trend = _classify_trend(traj)

            cases = bank.retrieve(traj, w["features_norm"],
                                  top_k=7, exclude_subject=sid)
            if not cases:
                continue

            for c in cases:
                results_by_trend[trend]["actions"].append(c["action"])
                results_by_trend[trend]["rewards"].append(c["reward"])
                sim_by_trend[trend].append(c["similarity"])

    output = {}
    print("\n── Retrieved action distribution by query trajectory trend ──")
    print(f"{'Trend':<12} {'N_queries':>9} {'sim_mean':>9}  "
          f"{'act0':>6} {'act1':>6} {'act2':>6} {'act3':>6} {'act4':>6}  {'mean_act':>8}")
    print("-" * 80)

    for trend in ["rising", "stable", "falling"]:
        d = results_by_trend[trend]
        if not d["actions"]:
            continue
        acts = np.array(d["actions"])
        sims = np.array(sim_by_trend[trend])
        n = len(acts)
        counts = np.bincount(acts, minlength=5)
        pcts   = counts / counts.sum() * 100
        mean_a = float(np.mean(acts))
        mean_s = float(np.mean(sims))

        print(f"{trend:<12} {n:>9}  {mean_s:>8.3f}  "
              + "".join(f" {p:5.1f}%" for p in pcts)
              + f"  {mean_a:>8.2f}")

        output[trend] = {
            "n_retrieved":   n,
            "mean_sim":      mean_s,
            "action_dist_%": pcts.tolist(),
            "mean_action":   mean_a,
            "mean_reward":   float(np.mean(d["rewards"])),
        }

    # Also: bank trend composition
    print("\n── Bank composition by trend ──")
    bank_by_trend = defaultdict(list)
    for e in bank._entries:
        bank_by_trend[e["trend"]].append(e["action"])
    for trend, acts in sorted(bank_by_trend.items()):
        ac = np.bincount(acts, minlength=5)
        print(f"  {trend:<10}: {len(acts):4d} entries, "
              f"action_dist={dict(enumerate(ac.tolist()))}, "
              f"mean_action={np.mean(acts):.2f}")
        output[f"bank_{trend}"] = {
            "count": len(acts), "mean_action": float(np.mean(acts)),
            "action_dist": ac.tolist(),
        }

    out = RESULTS_DIR / "retrieval_quality.json"
    with open(out, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved → {out}")
    return output


if __name__ == "__main__":
    analyze()
