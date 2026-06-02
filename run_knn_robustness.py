"""
kNN-Trajectory robustness under noise + missing data.

Mirrors run_robustness.py conditions, adds kNN-Trajectory as a system,
then merges results into results/robustness.json.

kNN policy: bank.retrieve(trajectory, corrupted_features) →
            reward×similarity weighted majority vote.

Usage: python run_knn_robustness.py
"""
import json, pickle, time
from collections import defaultdict
from pathlib import Path

import numpy as np

from config import TEST_SUBJECTS, TRAJ_LEN, CKPT_DIR, RESULTS_DIR, TOPK
from data.preprocessor import load_subject
from rag.trajectory_bank import TrajectoryBank
from evaluate import compute_metrics

# Same conditions as run_robustness.py
CONDITIONS = {
    "clean":          {"sigma": 0.0, "missing": 0.0},
    "noise_01":       {"sigma": 0.1, "missing": 0.0},
    "noise_03":       {"sigma": 0.3, "missing": 0.0},
    "missing_15":     {"sigma": 0.0, "missing": 0.15},
    "missing_30":     {"sigma": 0.0, "missing": 0.30},
    "noise03_miss30": {"sigma": 0.3, "missing": 0.30},
}


def add_noise(features, sigma, rng):
    return np.clip(features + rng.normal(0, sigma, size=features.shape).astype(np.float32), 0.0, 1.0)


def add_missing(features, rate, rng):
    corrupted = features.copy()
    corrupted[rng.random(size=features.shape) < rate] = 0.0
    return corrupted


def corrupt(features, condition, rng):
    fn = features.copy()
    if condition["sigma"] > 0:
        fn = add_noise(fn, condition["sigma"], rng)
    if condition["missing"] > 0:
        fn = add_missing(fn, condition["missing"], rng)
    return fn


def knn_action(trajectory, features_norm, bank, exclude_subject, top_k=TOPK):
    cases = bank.retrieve(trajectory, features_norm,
                          top_k=top_k, exclude_subject=exclude_subject)
    if not cases:
        return 1
    votes = defaultdict(float)
    for c in cases:
        votes[c["action"]] += c["reward"] * c["similarity"]
    return max(votes, key=votes.get)


def run_knn_condition(wins_by_subj, bank, condition, rng):
    all_sessions, all_labels = [], []
    for sid, wins in wins_by_subj.items():
        actions, latencies, truths = [], [], []
        risk_history = []
        for w in wins:
            risk_history.append(w["risk_level"])
            traj = risk_history[-TRAJ_LEN:]
            truths.append(w["risk_level"])
            t0 = time.perf_counter()
            corrupted_fn = corrupt(w["features_norm"], condition, rng)
            action = knn_action(traj, corrupted_fn, bank, sid)
            actions.append(action)
            latencies.append((time.perf_counter() - t0) * 1000)
        all_sessions.append({"actions": actions, "latencies": latencies})
        all_labels.append(truths)
    return compute_metrics(all_sessions, all_labels)


def main():
    rng = np.random.default_rng(42)

    with open(CKPT_DIR / "norm_bounds.pkl", "rb") as f:
        nb = pickle.load(f)

    bank = TrajectoryBank.from_file(CKPT_DIR.parent / "bank" / "trajectory_bank.pkl")
    print(f"Bank: {len(bank)} entries")

    wins_by_subj = {}
    for sid in TEST_SUBJECTS:
        wins_by_subj[sid] = sorted(load_subject(sid, nb), key=lambda x: x["window_idx"])

    # Load existing robustness results
    rob_path = RESULTS_DIR / "robustness.json"
    with open(rob_path) as f:
        results = json.load(f)

    system_name = "kNN-Trajectory"
    print(f"\n{'Condition':<20} {'Acc':>7} {'Cons':>7} {'Div':>7} {'Jump':>7}")
    print("-" * 50)

    for cname, cond in CONDITIONS.items():
        m = run_knn_condition(wins_by_subj, bank, cond, rng)
        results[cname][system_name] = m
        print(f"  {cname:<18} {m.get('accuracy',0):>7.4f} "
              f"{m.get('consistency',0):>7.4f} "
              f"{m.get('diversity',0):>7.4f} "
              f"{m.get('jump_size',0):>7.4f}")

    with open(rob_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nMerged → {rob_path}")

    # Degradation table
    print(f"\n── kNN vs PADRE degradation vs clean ──")
    print(f"{'Condition':<20} {'kNN Δacc':>10} {'PADRE Δacc':>11} {'kNN Δcons':>10} {'PADRE Δcons':>12}")
    print("-" * 65)
    for cname in CONDITIONS:
        if cname == "clean":
            continue
        knn_da   = results[cname][system_name].get("accuracy",0)    - results["clean"][system_name].get("accuracy",0)
        padre_da = results[cname]["PADRE"].get("accuracy",0)         - results["clean"]["PADRE"].get("accuracy",0)
        knn_dc   = results[cname][system_name].get("consistency",0)  - results["clean"][system_name].get("consistency",0)
        padre_dc = results[cname]["PADRE"].get("consistency",0)      - results["clean"]["PADRE"].get("consistency",0)
        print(f"  {cname:<18} {knn_da:>+10.4f} {padre_da:>+11.4f} {knn_dc:>+10.4f} {padre_dc:>+12.4f}")


if __name__ == "__main__":
    main()
