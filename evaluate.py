"""
Evaluation metrics for Phase 7.

Primary:
  Consistency   — fraction of temporally adjacent action pairs that don't jump ≥2
  JumpSize      — mean |a_t - a_{t-1}| across session
  Diversity     — entropy of action distribution over session

Secondary:
  Accuracy      — action == risk_level (5-class match)
  Macro F1      — sklearn macro F1
  Latency       — mean MCTS search time (ms)

LOSO: leave-one-subject-out (iterate over subjects as test set).
LabelSensitivity: evaluate at different risk thresholds.
"""
from typing import List, Dict, Optional
import numpy as np
from sklearn.metrics import f1_score, accuracy_score


# ── Per-session metrics ───────────────────────────────────────────────────────

def consistency(actions: List[int]) -> float:
    """Fraction of consecutive pairs with |Δa| ≤ 1 (smooth transitions)."""
    if len(actions) < 2:
        return 1.0
    return sum(1 for a, b in zip(actions, actions[1:]) if abs(a - b) <= 1) / (len(actions) - 1)


def jump_size(actions: List[int]) -> float:
    """Mean absolute action jump."""
    if len(actions) < 2:
        return 0.0
    return float(np.mean([abs(b - a) for a, b in zip(actions, actions[1:])]))


def diversity(actions: List[int], n_actions: int = 5) -> float:
    """Normalized entropy of action distribution [0, 1]."""
    if len(actions) == 0:
        return 0.0
    counts = np.bincount(actions, minlength=n_actions).astype(float)
    p = counts / counts.sum()
    p = p[p > 0]
    ent = -np.sum(p * np.log(p))
    return float(ent / np.log(n_actions)) if n_actions > 1 else 0.0


# ── Aggregate over sessions ───────────────────────────────────────────────────

def compute_metrics(
    sessions: List[Dict],
    labels:   Optional[List[List[int]]] = None,
) -> Dict:
    """
    sessions: list of {'actions': List[int], 'latencies': List[float]}
    labels:   optional, list of ground-truth risk levels per session
    """
    all_cons, all_jump, all_div, all_lat = [], [], [], []
    all_pred, all_true = [], []

    for i, sess in enumerate(sessions):
        acts = sess["actions"]
        lats = sess.get("latencies", [])
        all_cons.append(consistency(acts))
        all_jump.append(jump_size(acts))
        all_div.append(diversity(acts))
        if lats:
            all_lat.extend(lats)
        if labels and i < len(labels):
            lbl = labels[i]
            n = min(len(acts), len(lbl))
            all_pred.extend(acts[:n])
            all_true.extend(lbl[:n])

    result = {
        "consistency": float(np.mean(all_cons)),
        "jump_size":   float(np.mean(all_jump)),
        "diversity":   float(np.mean(all_div)),
    }
    if all_lat:
        result["latency_ms"] = float(np.mean(all_lat))
    if all_true:
        result["accuracy"]  = float(accuracy_score(all_true, all_pred))
        result["macro_f1"]  = float(f1_score(all_true, all_pred, average="macro", zero_division=0))
    return result


# ── LOSO evaluation ───────────────────────────────────────────────────────────

def loso_summary(per_subject_results: Dict[str, Dict]) -> Dict:
    """Average LOSO metrics across subjects, with std."""
    keys = list(next(iter(per_subject_results.values())).keys())
    summary = {}
    for k in keys:
        vals = [per_subject_results[s][k] for s in per_subject_results if k in per_subject_results[s]]
        if vals:
            summary[k + "_mean"] = float(np.mean(vals))
            summary[k + "_std"]  = float(np.std(vals))
    return summary


# ── Label sensitivity ─────────────────────────────────────────────────────────

def label_sensitivity_sweep(
    run_fn,
    risk_thresholds_list: List[List],
) -> List[Dict]:
    """
    run_fn(thresholds) -> metrics dict
    Sweep over different risk threshold configs and collect metrics.
    """
    results = []
    for thresholds in risk_thresholds_list:
        metrics = run_fn(thresholds)
        metrics["thresholds"] = thresholds
        results.append(metrics)
    return results


# ── Pretty print ──────────────────────────────────────────────────────────────

def print_metrics(name: str, metrics: Dict) -> None:
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    for k, v in sorted(metrics.items()):
        if isinstance(v, float):
            print(f"  {k:<20}: {v:.4f}")
        else:
            print(f"  {k:<20}: {v}")
