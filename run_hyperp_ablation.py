"""
Hyperparameter sensitivity ablation (reviewer-requested).

Sweeps:
  1. Prior mixture alpha: prior = α·lstm_conf + (1-α)·retrieved_dist
     α ∈ {0.3, 0.5*, 0.7}   (* = current default)

  2. Retrieval similarity weight β: sim = β·traj_sim + (1-β)·feat_cosine
     β ∈ {0.4, 0.6*, 0.8}   (* = current default)

Both sweeps run on TEST_SUBJECTS with the existing bank + models.
Goal: confirm defaults are at or near optimum; show low sensitivity.

Output: results/hyperp_ablation.json

Usage: python run_hyperp_ablation.py [--gpu 1]
"""
import argparse, json, pickle, time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from config import (
    TEST_SUBJECTS, LSTM_SEQ_LEN, GPU_ID, TRAJ_LEN,
    CKPT_DIR, RESULTS_DIR, TOPK,
)
from data.preprocessor import load_subject
from models.lstm_estimator import LSTMEstimator
from models.temperature_scaling import TemperatureScaler
from mcts.mcts_planner import MCTSPlanner
from rag.trajectory_bank import TrajectoryBank, _trajectory_similarity, _feature_cosine
from decision.late_decision import LateDecisionMechanism
from evaluate import compute_metrics

import rag.trajectory_bank as tb_module
import mcts.mcts_planner as mp_module
from config import N_CLASSES


# ── Patched prior builder ─────────────────────────────────────────────────────

def _make_build_prior(alpha: float):
    def _build_prior(self, lstm_conf, retrieved_dist):
        if retrieved_dist is not None and self.use_rag:
            prior = alpha * lstm_conf + (1 - alpha) * retrieved_dist
        else:
            prior = lstm_conf.copy()
        s = prior.sum()
        return prior / s if s > 1e-8 else np.ones(N_CLASSES) / N_CLASSES
    return _build_prior


# ── Patched similarity function ───────────────────────────────────────────────

def _make_similarity(beta: float):
    def _similarity(q_traj, q_feat, e_traj, e_feat):
        traj_sim = _trajectory_similarity(q_traj, e_traj)
        feat_sim = _feature_cosine(q_feat, e_feat)
        return beta * traj_sim + (1 - beta) * feat_sim
    return _similarity


# ── Run one parameter setting ─────────────────────────────────────────────────

def run_setting(wins_by_subj, model, scaler, bank, device):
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

            seq_wins = wins[max(0, i - LSTM_SEQ_LEN + 1): i + 1]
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
            tentative, deferred = ldm.decide(mcts_action, float(np.max(conf)),
                                              actions[-1] if actions else None)
            final = (LateDecisionMechanism.select_from_candidates(
                         candidates, action_history=actions)
                     if not deferred else tentative)
            actions.append(final)
            latencies.append((time.perf_counter() - t0) * 1000)

        all_sessions.append({"actions": actions, "latencies": latencies})
        all_labels.append(truths)

    return compute_metrics(all_sessions, all_labels)


# ── Main ──────────────────────────────────────────────────────────────────────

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

    # ── 1. Prior mixture sweep ────────────────────────────────────────────────
    ALPHA_VALUES = [0.3, 0.5, 0.7]
    DEFAULT_ALPHA = 0.5

    print("\n── Prior mixture α sweep (prior = α·LSTM + (1-α)·RAG) ──")
    print(f"{'α':>6}  {'Acc':>8} {'F1':>7} {'Cons':>7} {'Div':>7}  note")
    print("-" * 55)

    # Reset similarity to default first
    tb_module._similarity = _make_similarity(0.6)

    prior_results = {}
    for alpha in ALPHA_VALUES:
        # Patch prior builder
        MCTSPlanner._build_prior = _make_build_prior(alpha)
        m = run_setting(wins_by_subj, model, scaler, bank, device)
        prior_results[str(alpha)] = m
        marker = " ← default" if alpha == DEFAULT_ALPHA else ""
        print(f"  α={alpha}  {m.get('accuracy',0):>8.4f} {m.get('macro_f1',0):>7.4f} "
              f"{m.get('consistency',0):>7.4f} {m.get('diversity',0):>7.4f}{marker}")

    results["prior_mixture"] = prior_results

    # ── 2. Similarity weight sweep ────────────────────────────────────────────
    BETA_VALUES = [0.4, 0.6, 0.8]
    DEFAULT_BETA = 0.6

    print("\n── Retrieval similarity β sweep (sim = β·traj + (1-β)·feature) ──")
    print(f"{'β':>6}  {'Acc':>8} {'F1':>7} {'Cons':>7} {'Div':>7}  note")
    print("-" * 55)

    # Reset prior to default
    MCTSPlanner._build_prior = _make_build_prior(DEFAULT_ALPHA)

    sim_results = {}
    for beta in BETA_VALUES:
        # Patch similarity function used inside bank.retrieve()
        tb_module._similarity = _make_similarity(beta)
        m = run_setting(wins_by_subj, model, scaler, bank, device)
        sim_results[str(beta)] = m
        marker = " ← default" if beta == DEFAULT_BETA else ""
        print(f"  β={beta}  {m.get('accuracy',0):>8.4f} {m.get('macro_f1',0):>7.4f} "
              f"{m.get('consistency',0):>7.4f} {m.get('diversity',0):>7.4f}{marker}")

    results["similarity_weight"] = sim_results

    # Restore defaults
    MCTSPlanner._build_prior = _make_build_prior(DEFAULT_ALPHA)
    tb_module._similarity = _make_similarity(DEFAULT_BETA)

    out = RESULTS_DIR / "hyperp_ablation.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=GPU_ID)
    main(p.parse_args())
