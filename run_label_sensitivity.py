"""
Label Sensitivity experiment (순위 5).

Runs the full PADRE experiment under 3 label schemes:
  A_conservative: amusement→0, meditation→0, baseline→1
  B_default:      amusement→0, meditation→1, baseline→1  ← current default
  C_aggressive:   amusement→1, meditation→2, baseline→1

For each scheme:
  - Reloads test windows with the new label mapping
  - Runs PADRE + MLP-Only + Rule-Based
  - Reports accuracy + consistency + PADRE vs Rule-Based gap

Goal: show PADRE's relative advantage is stable across label interpretations.
This directly rebuts circular-evaluation concern: results don't depend on
one specific mapping of WESAD conditions to risk levels.

Output: results/label_sensitivity.json

Usage: python run_label_sensitivity.py [--gpu 1]
"""
import argparse, json, pickle, time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from config import (
    TEST_SUBJECTS, LSTM_SEQ_LEN, GPU_ID, TRAJ_LEN,
    LABEL_SENSITIVITY_SCHEMES, CKPT_DIR, RESULTS_DIR,
)
from data.preprocessor import load_subject
from models.lstm_estimator import LSTMEstimator, MLPEstimator
from models.temperature_scaling import TemperatureScaler
from mcts.mcts_planner import MCTSPlanner
from rag.trajectory_bank import TrajectoryBank
from decision.late_decision import LateDecisionMechanism
from evaluate import compute_metrics

SYSTEMS_SENS = ["PADRE", "MLP-Only", "Rule-Based"]


def rule_based(fn):
    s = 0.4*fn[0] + 0.35*fn[2] + 0.25*(1-fn[1])
    return min(4, int(s * 5))


def run_scheme(scheme_name, scheme_map, model, scaler, mlp, bank, device, norm_bounds):
    wins_by_subj = {}
    for sid in TEST_SUBJECTS:
        ws = sorted(
            load_subject(sid, norm_bounds, label_scheme=scheme_map),
            key=lambda x: x["window_idx"]
        )
        wins_by_subj[sid] = ws

    results = {}
    for sname in SYSTEMS_SENS:
        planner = MCTSPlanner(use_rag=True, use_uncertainty=True) if sname == "PADRE" else None
        all_sessions, all_labels = [], []
        model.eval()
        if mlp: mlp.eval()

        for sid, wins in wins_by_subj.items():
            actions, latencies, truths = [], [], []
            risk_history = []
            ldm = LateDecisionMechanism()

            for i, w in enumerate(wins):
                risk_history.append(w["risk_level"])
                traj = risk_history[-TRAJ_LEN:]
                truths.append(w["risk_level"])
                t0 = time.perf_counter()

                if sname == "MLP-Only":
                    x = torch.from_numpy(w["features_norm"]).float().unsqueeze(0).to(device)
                    with torch.no_grad():
                        _, conf = mlp(x)
                    actions.append(int(conf.squeeze(0).argmax().item()))
                    latencies.append((time.perf_counter()-t0)*1000)
                    continue

                if sname == "Rule-Based":
                    actions.append(rule_based(w["features_norm"]))
                    latencies.append((time.perf_counter()-t0)*1000)
                    continue

                seq_wins = wins[max(0, i-LSTM_SEQ_LEN+1): i+1]
                while len(seq_wins) < LSTM_SEQ_LEN:
                    seq_wins = [seq_wins[0]] + seq_wins
                feat_seq = np.stack([sw["features_norm"] for sw in seq_wins]).astype(np.float32)
                x = torch.from_numpy(feat_seq).float().unsqueeze(0).to(device)
                with torch.no_grad():
                    logits, _ = model(x)
                    conf = F.softmax(scaler(logits), dim=-1).squeeze(0).cpu().numpy()

                retrieved_dist = bank.retrieved_action_dist(
                    traj, w["features_norm"], exclude_subject=sid,
                )
                candidates, _, _ = planner.search(
                    features_norm=w["features_norm"], lstm_conf=conf,
                    trajectory=traj, retrieved_action_dist=retrieved_dist,
                    bank=bank, query_trajectory=traj,
                    query_features=w["features_norm"],
                    exclude_subject=sid, return_topk=True,
                )
                mcts_action = candidates[0][0] if candidates else 0
                tentative, deferred = ldm.decide(
                    mcts_action, float(np.max(conf)), actions[-1] if actions else None
                )
                final = (LateDecisionMechanism.select_from_candidates(
                            candidates, action_history=actions)
                         if not deferred else tentative)
                actions.append(final)
                latencies.append((time.perf_counter()-t0)*1000)

            all_sessions.append({"actions": actions, "latencies": latencies})
            all_labels.append(truths)

        results[sname] = compute_metrics(all_sessions, all_labels)

    # Compute gaps
    padre_acc  = results["PADRE"].get("accuracy", 0)
    mlp_acc    = results["MLP-Only"].get("accuracy", 0)
    rule_acc   = results["Rule-Based"].get("accuracy", 0)
    results["_gaps"] = {
        "PADRE_vs_MLP":  round(padre_acc - mlp_acc, 4),
        "PADRE_vs_Rule": round(padre_acc - rule_acc, 4),
    }
    return results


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

    mlp = MLPEstimator().to(device)
    mlp_ckpt = CKPT_DIR / "mlp_best.pt"
    if mlp_ckpt.exists():
        mlp.load_state_dict(torch.load(mlp_ckpt, map_location=device))
    mlp.eval()

    bank = TrajectoryBank.from_file(CKPT_DIR.parent / "bank" / "trajectory_bank.pkl")

    all_results = {}

    print(f"{'Scheme':<20} {'System':<22} {'Acc':>6} {'Cons':>6} {'F1':>6}")
    print("=" * 65)

    for scheme_name, scheme_map in LABEL_SENSITIVITY_SCHEMES.items():
        marker = " ← default" if scheme_name == "B_default" else ""
        print(f"\n[{scheme_name}{marker}]  "
              f"amusement→{scheme_map['amusement']} "
              f"meditation→{scheme_map['meditation']} "
              f"baseline→{scheme_map['baseline']}")

        res = run_scheme(scheme_name, scheme_map, model, scaler, mlp, bank, device, nb)
        all_results[scheme_name] = res

        for sname in SYSTEMS_SENS:
            m = res[sname]
            print(f"  {sname:<22} "
                  f"acc={m.get('accuracy',0):.4f}  "
                  f"cons={m.get('consistency',0):.4f}  "
                  f"f1={m.get('macro_f1',0):.4f}")

        g = res["_gaps"]
        print(f"  → PADRE vs MLP: {g['PADRE_vs_MLP']:+.4f}  "
              f"PADRE vs Rule: {g['PADRE_vs_Rule']:+.4f}")

    # Summary: is PADRE's advantage stable across schemes?
    print("\n── Stability summary ──")
    print(f"{'Scheme':<20} {'PADRE acc':>10} {'vs MLP':>8} {'vs Rule':>9}")
    for scheme_name, res in all_results.items():
        pa  = res["PADRE"].get("accuracy", 0)
        g   = res["_gaps"]
        print(f"{scheme_name:<20} {pa:>10.4f} {g['PADRE_vs_MLP']:>+8.4f} {g['PADRE_vs_Rule']:>+9.4f}")

    out = RESULTS_DIR / "label_sensitivity.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=GPU_ID)
    main(p.parse_args())
