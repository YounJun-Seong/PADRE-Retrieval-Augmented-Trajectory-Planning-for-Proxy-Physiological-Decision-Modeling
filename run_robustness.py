"""
Robustness experiment: noise injection + missing data.

Tests PADRE and baselines under:
  - Gaussian noise: features_norm += N(0, sigma)
  - Missing data:   randomly zero out p% of feature values

Conditions:
  Clean       (baseline)
  Noise σ=0.1 (light)
  Noise σ=0.3 (standard, matches CIKM_KDD)
  Missing 15% (light)
  Missing 30% (standard)
  Noise+Missing: σ=0.3 + 30%

Output: results/robustness.json

Usage: python run_robustness.py [--gpu 1]
"""
import argparse, json, pickle, time
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from config import (
    TEST_SUBJECTS, LSTM_SEQ_LEN, GPU_ID, TRAJ_LEN,
    N_FEATURES, CKPT_DIR, RESULTS_DIR,
)
from data.preprocessor import load_subject
from models.lstm_estimator import LSTMEstimator, MLPEstimator
from models.temperature_scaling import TemperatureScaler
from mcts.mcts_planner import MCTSPlanner
from rag.trajectory_bank import TrajectoryBank
from decision.late_decision import LateDecisionMechanism
from evaluate import compute_metrics


# ── Corruption functions ──────────────────────────────────────────────────────

def add_noise(features: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    noisy = features + rng.normal(0, sigma, size=features.shape).astype(np.float32)
    return np.clip(noisy, 0.0, 1.0)


def add_missing(features: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    corrupted = features.copy()
    mask = rng.random(size=features.shape) < rate
    corrupted[mask] = 0.0
    return corrupted


def corrupt_window(w: dict, condition: dict, rng: np.random.Generator) -> dict:
    """Return a copy of window with corrupted features_norm."""
    fn = w["features_norm"].copy()
    if condition.get("sigma", 0) > 0:
        fn = add_noise(fn, condition["sigma"], rng)
    if condition.get("missing", 0) > 0:
        fn = add_missing(fn, condition["missing"], rng)
    out = dict(w)
    out["features_norm"] = fn
    return out


# ── Run one condition ─────────────────────────────────────────────────────────

CONDITIONS = {
    "clean":          {"sigma": 0.0, "missing": 0.0},
    "noise_01":       {"sigma": 0.1, "missing": 0.0},
    "noise_03":       {"sigma": 0.3, "missing": 0.0},
    "missing_15":     {"sigma": 0.0, "missing": 0.15},
    "missing_30":     {"sigma": 0.0, "missing": 0.30},
    "noise03_miss30": {"sigma": 0.3, "missing": 0.30},
}

SYSTEMS_ROB = ["PADRE", "MLP-Only", "Rule-Based", "w/o RAG"]


def rule_based(fn):
    s = 0.4*fn[0] + 0.35*fn[2] + 0.25*(1-fn[1])
    return min(4, int(s * 5))


def run_condition(wins_by_subj, model, scaler, mlp, bank, device,
                  condition: dict, system: str, rng):
    all_sessions, all_labels = [], []

    for sid, wins in wins_by_subj.items():
        actions, latencies, truths = [], [], []
        risk_history = []
        ldm = LateDecisionMechanism()

        for i, w in enumerate(wins):
            wc = corrupt_window(w, condition, rng)
            risk_history.append(w["risk_level"])
            trajectory = risk_history[-TRAJ_LEN:]
            truths.append(w["risk_level"])
            t0 = time.perf_counter()

            if system == "MLP-Only":
                x = torch.from_numpy(wc["features_norm"]).float().unsqueeze(0).to(device)
                with torch.no_grad():
                    _, conf = mlp(x)
                actions.append(int(conf.squeeze(0).argmax().item()))
                latencies.append((time.perf_counter()-t0)*1000)
                continue

            if system == "Rule-Based":
                actions.append(rule_based(wc["features_norm"]))
                latencies.append((time.perf_counter()-t0)*1000)
                continue

            seq_wins = wins[max(0, i-LSTM_SEQ_LEN+1):i+1]
            while len(seq_wins) < LSTM_SEQ_LEN:
                seq_wins = [seq_wins[0]] + seq_wins
            # Corrupt the whole sequence
            feat_seq = np.stack([
                corrupt_window(sw, condition, rng)["features_norm"]
                for sw in seq_wins
            ]).astype(np.float32)
            x = torch.from_numpy(feat_seq).float().unsqueeze(0).to(device)
            with torch.no_grad():
                logits, _ = model(x)
                conf = F.softmax(scaler(logits), dim=-1).squeeze(0).cpu().numpy()

            use_rag = system == "PADRE"
            retrieved_dist = None
            if use_rag and bank:
                retrieved_dist = bank.retrieved_action_dist(
                    trajectory, wc["features_norm"], exclude_subject=sid,
                )

            planner_cfg = dict(use_rag=use_rag, use_uncertainty=True, flat=False)
            planner = MCTSPlanner(**planner_cfg)
            candidates, lat_ms, _ = planner.search(
                features_norm=wc["features_norm"], lstm_conf=conf,
                trajectory=trajectory, retrieved_action_dist=retrieved_dist,
                bank=bank if use_rag else None,
                query_trajectory=trajectory, query_features=wc["features_norm"],
                exclude_subject=sid, return_topk=True,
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

        all_sessions.append({"actions": actions, "latencies": latencies})
        all_labels.append(truths)

    return compute_metrics(all_sessions, all_labels)


def main(args):
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(42)

    with open(CKPT_DIR / "norm_bounds.pkl", "rb") as f:
        nb = pickle.load(f)

    model = LSTMEstimator().to(device)
    model.load_state_dict(torch.load(CKPT_DIR / "lstm_best.pt", map_location=device))
    model.eval()

    scaler = TemperatureScaler()
    scaler.load_state_dict(torch.load(CKPT_DIR / "temperature.pt", map_location=device))
    scaler.to(device).eval()

    mlp = MLPEstimator().to(device)
    mlp_ckpt = CKPT_DIR / "mlp_best.pt"
    if mlp_ckpt.exists():
        mlp.load_state_dict(torch.load(mlp_ckpt, map_location=device))
    mlp.eval()

    bank = TrajectoryBank.from_file(CKPT_DIR.parent / "bank" / "trajectory_bank.pkl")

    from collections import defaultdict
    wins_by_subj = defaultdict(list)
    for sid in TEST_SUBJECTS:
        wins = sorted(load_subject(sid, nb), key=lambda x: x["window_idx"])
        wins_by_subj[sid] = wins

    results = {}
    for cname, cond in CONDITIONS.items():
        results[cname] = {}
        print(f"\nCondition: {cname}  (σ={cond['sigma']}, missing={cond['missing']})")
        for sname in SYSTEMS_ROB:
            m = run_condition(wins_by_subj, model, scaler, mlp, bank,
                              device, cond, sname, rng)
            results[cname][sname] = m
            print(f"  {sname:<22} acc={m.get('accuracy',0):.3f} "
                  f"cons={m.get('consistency',0):.3f} "
                  f"div={m.get('diversity',0):.3f}")

    out = RESULTS_DIR / "robustness.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out}")

    # Delta table: relative to clean
    print("\n── Degradation vs clean ──")
    metrics_show = ["accuracy", "consistency"]
    header = f"{'Condition':<20}" + "".join(
        f"  {s[:10]:>14}" for s in SYSTEMS_ROB for _ in metrics_show
    )
    sub = f"{'':20}" + "".join(
        f"  {'acc':>6} {'cons':>6}" for _ in SYSTEMS_ROB
    )
    print(sub)
    for cname in CONDITIONS:
        if cname == "clean": continue
        row = f"{cname:<20}"
        for sname in SYSTEMS_ROB:
            da = results[cname][sname].get("accuracy",0) - results["clean"][sname].get("accuracy",0)
            dc = results[cname][sname].get("consistency",0) - results["clean"][sname].get("consistency",0)
            row += f"  {da:+.3f} {dc:+.3f}"
        print(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=GPU_ID)
    main(p.parse_args())
