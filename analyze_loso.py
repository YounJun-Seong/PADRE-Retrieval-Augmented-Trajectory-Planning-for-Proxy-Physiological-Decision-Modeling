"""
Statistical significance analysis from LOSO results.

Inputs:  results/loso_per_subject.json
Outputs: results/stats_significance.json

Tests:
  - Wilcoxon signed-rank test (paired, non-parametric, N=15 subjects)
  - Cohen's d effect size
  - Win/tie/loss counts

Pairs tested:
  PADRE vs MLP-Only      (primary claim)
  PADRE vs Rule-Based    (primary claim)
  PADRE vs w/o RAG       (RAG ablation)
  PADRE vs w/o Uncertainty (uncertainty ablation)
  PADRE vs w/o Both      (full ablation)

Metrics: accuracy, macro_f1, consistency, diversity, jump_size
"""
import json
import numpy as np
from pathlib import Path
from scipy import stats

RESULTS_DIR = Path("results")

PAIRS = [
    ("PADRE", "MLP-Only"),
    ("PADRE", "Rule-Based"),
    ("PADRE", "w/o RAG"),
    ("PADRE", "w/o Uncertainty"),
    ("PADRE", "w/o Both"),
    ("PADRE", "LLM-Override"),
    ("PADRE", "Flat-MCTS"),
    ("PADRE", "kNN-Trajectory(K=7)"),
    ("PADRE", "Shuffled-Bank"),
    ("PADRE", "Random-Retrieval"),
    ("PADRE", "Majority"),
]

METRICS = ["accuracy", "macro_f1", "consistency", "diversity", "jump_size"]


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    return float(np.mean(diff) / (np.std(diff, ddof=1) + 1e-8))


def effect_magnitude(d: float) -> str:
    d = abs(d)
    if d >= 0.8: return "large"
    if d >= 0.5: return "medium"
    if d >= 0.2: return "small"
    return "negligible"


def analyze(loso_path: Path = RESULTS_DIR / "loso_per_subject.json"):
    with open(loso_path) as f:
        per_subject = json.load(f)

    subjects = list(per_subject.keys())
    print(f"Subjects: {subjects} (N={len(subjects)})\n")

    results = {}

    for sys_a, sys_b in PAIRS:
        pair_key = f"{sys_a} vs {sys_b}"
        results[pair_key] = {}
        print(f"{'='*60}")
        print(f"{pair_key}")
        print(f"{'='*60}")

        for metric in METRICS:
            vals_a, vals_b = [], []
            for sid in subjects:
                ma = per_subject[sid].get(sys_a, {}).get(metric)
                mb = per_subject[sid].get(sys_b, {}).get(metric)
                if ma is not None and mb is not None:
                    vals_a.append(ma)
                    vals_b.append(mb)

            if len(vals_a) < 3:
                continue

            a = np.array(vals_a)
            b = np.array(vals_b)

            # Wilcoxon signed-rank test
            try:
                stat, p = stats.wilcoxon(a, b, alternative="two-sided",
                                          zero_method="wilcox")
            except ValueError:
                p = 1.0; stat = 0.0

            d = cohens_d(a, b)
            wins   = int(np.sum(a > b))
            ties   = int(np.sum(a == b))
            losses = int(np.sum(a < b))

            sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))

            mean_diff = float(np.mean(a - b))
            print(f"  {metric:<15} Δmean={mean_diff:+.4f}  "
                  f"p={p:.4f}{sig}  d={d:+.3f}({effect_magnitude(d)})  "
                  f"W/T/L={wins}/{ties}/{losses}")

            results[pair_key][metric] = {
                "mean_a":    float(np.mean(a)),
                "mean_b":    float(np.mean(b)),
                "mean_diff": mean_diff,
                "p_value":   float(p),
                "cohens_d":  float(d),
                "effect":    effect_magnitude(d),
                "sig":       sig,
                "W_T_L":     [wins, ties, losses],
                "n":         len(vals_a),
            }
        print()

    out = RESULTS_DIR / "stats_significance.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved → {out}")
    return results


if __name__ == "__main__":
    analyze()
