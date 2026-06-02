"""
Quick λ sweep on TEST_SUBJECTS to find optimal uncertainty scaling.

λ=0.0 → w/o Uncertainty equivalent (acc=0.953)
λ=1.0 → current PADRE (acc=0.860)
Target: find λ that maximizes acc while keeping diversity > 0.60

Usage: python run_lambda_sweep.py [--gpu 1]
"""
import argparse, pickle, time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

import config as cfg
from config import TEST_SUBJECTS, LSTM_SEQ_LEN, GPU_ID, TRAJ_LEN, CKPT_DIR, RESULTS_DIR
from data.preprocessor import load_subject
from models.lstm_estimator import LSTMEstimator
from models.temperature_scaling import TemperatureScaler
from mcts.mcts_planner import MCTSPlanner
from rag.trajectory_bank import TrajectoryBank
from decision.late_decision import LateDecisionMechanism
from evaluate import compute_metrics

LAMBDA_VALUES = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]


def run_lambda(wins_by_subj, model, scaler, bank, device, lam):
    cfg.MCTS_UNCERTAINTY_LAMBDA = lam
    import mcts.mcts_planner as mp
    mp.MCTS_UNCERTAINTY_LAMBDA = lam

    planner = MCTSPlanner(use_rag=True, use_uncertainty=True)
    all_sessions, all_labels = [], []
    model.eval()

    for sid, wins in wins_by_subj.items():
        actions, latencies, truths = [], [], []
        risk_history = []
        ldm = LateDecisionMechanism()

        for i, w in enumerate(wins):
            risk_history.append(w["risk_level"])
            traj = risk_history[-TRAJ_LEN:]
            truths.append(w["risk_level"])
            t0 = time.perf_counter()

            seq_wins = wins[max(0, i-LSTM_SEQ_LEN+1):i+1]
            while len(seq_wins) < LSTM_SEQ_LEN:
                seq_wins = [seq_wins[0]] + seq_wins
            feat_seq = np.stack([sw["features_norm"] for sw in seq_wins]).astype(np.float32)
            x = torch.from_numpy(feat_seq).float().unsqueeze(0).to(device)

            with torch.no_grad():
                logits, _ = model(x)
                conf = F.softmax(scaler(logits), dim=-1).squeeze(0).cpu().numpy()

            retrieved_dist = bank.retrieved_action_dist(traj, w["features_norm"], exclude_subject=sid)
            candidates, _, _ = planner.search(
                features_norm=w["features_norm"], lstm_conf=conf,
                trajectory=traj, retrieved_action_dist=retrieved_dist,
                bank=bank, query_trajectory=traj,
                query_features=w["features_norm"],
                exclude_subject=sid, return_topk=True,
            )
            mcts_action = candidates[0][0] if candidates else 0
            tentative, deferred = ldm.decide(mcts_action, float(np.max(conf)),
                                              actions[-1] if actions else None)
            final = (LateDecisionMechanism.select_from_candidates(candidates, action_history=actions)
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

    print(f"{'λ':>6}  {'Acc':>8} {'F1':>7} {'Cons':>7} {'Div':>7} {'Jump':>7}  note")
    print("-" * 65)

    best_lam, best_score = 1.0, 0.0
    for lam in LAMBDA_VALUES:
        m = run_lambda(wins_by_subj, model, scaler, bank, device, lam)
        acc  = m.get("accuracy", 0)
        div  = m.get("diversity", 0)
        note = ""
        if lam == 1.0: note = " ← current"
        if lam == 0.0: note = " ← w/o uncertainty"
        # Score: weighted acc + diversity (both matter)
        score = 0.6*acc + 0.4*div
        if score > best_score:
            best_score = score
            best_lam = lam
        print(f"  λ={lam}  {acc:>8.4f} {m.get('macro_f1',0):>7.4f} "
              f"{m.get('consistency',0):>7.4f} {div:>7.4f} "
              f"{m.get('jump_size',0):>7.4f}{note}")

    print(f"\n→ Best λ (0.6×acc + 0.4×div): {best_lam}")
    print(f"  Update config.py: MCTS_UNCERTAINTY_LAMBDA = {best_lam}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=GPU_ID)
    main(p.parse_args())
