"""
Phase 3: Trajectory Bank — RAG core.

Stores training episodes as retrievable entries.
Retrieval uses: 0.6 * trajectory_match + 0.4 * feature_cosine similarity.

Each entry:
  trajectory : List[int]   — 3 most-recent risk levels
  trend      : str         — 'rising' | 'stable' | 'falling'
  features   : np.ndarray  — normalized (7,)
  action     : int         — taken action
  reward     : float       — received reward
  subject    : str
"""
import json
import pickle
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np

from config import TRAJ_LEN, TOPK, SIM_TRAJ_W, SIM_FEAT_W, N_FEATURES


# ── Trend helper ──────────────────────────────────────────────────────────────

def _classify_trend(trajectory: List[int]) -> str:
    if len(trajectory) < 2:
        return "stable"
    diffs = [trajectory[i] - trajectory[i - 1] for i in range(1, len(trajectory))]
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    if pos > neg:
        return "rising"
    elif neg > pos:
        return "falling"
    return "stable"


# ── Similarity functions ──────────────────────────────────────────────────────

def _trajectory_similarity(t1: List[int], t2: List[int]) -> float:
    """
    Soft trajectory match: combines exact-match prefix and magnitude alignment.
    Returns [0, 1].
    """
    n = min(len(t1), len(t2))
    if n == 0:
        return 0.0
    exact  = sum(1 for a, b in zip(t1, t2) if a == b) / n
    # Direction agreement
    def direction(t):
        if len(t) < 2:
            return 0
        d = t[-1] - t[0]
        return 1 if d > 0 else (-1 if d < 0 else 0)
    dir_match = 1.0 if direction(t1) == direction(t2) else 0.0
    return 0.6 * exact + 0.4 * dir_match


def _feature_cosine(f1: np.ndarray, f2: np.ndarray) -> float:
    n1, n2 = np.linalg.norm(f1), np.linalg.norm(f2)
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    return float(np.dot(f1, f2) / (n1 * n2))


def _similarity(
    q_traj: List[int], q_feat: np.ndarray,
    e_traj: List[int], e_feat: np.ndarray,
) -> float:
    traj_sim = _trajectory_similarity(q_traj, e_traj)
    feat_sim = _feature_cosine(q_feat, e_feat)
    return SIM_TRAJ_W * traj_sim + SIM_FEAT_W * feat_sim


# ── Bank ─────────────────────────────────────────────────────────────────────

class TrajectoryBank:
    """
    In-memory trajectory bank with optional disk persistence.
    """

    def __init__(self):
        self._entries: List[Dict] = []

    # ── Build ─────────────────────────────────────────────────────────────────

    def add(
        self,
        trajectory:  List[int],
        features:    np.ndarray,
        action:      int,
        reward:      float,
        subject:     str,
    ) -> None:
        entry = {
            "trajectory": list(trajectory[-TRAJ_LEN:]),
            "trend":      _classify_trend(trajectory),
            "features":   np.array(features, dtype=np.float32),
            "action":     int(action),
            "reward":     float(reward),
            "subject":    str(subject),
        }
        self._entries.append(entry)

    def build_from_episodes(self, episodes: List[Dict]) -> None:
        """
        episodes: list of dicts with keys
          trajectory, features, action, reward, subject
        """
        for ep in episodes:
            self.add(
                trajectory=ep["trajectory"],
                features=ep["features"],
                action=ep["action"],
                reward=ep["reward"],
                subject=ep.get("subject", "unknown"),
            )

    # ── Retrieve ──────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query_trajectory: List[int],
        query_features:   np.ndarray,
        top_k: int = TOPK,
        exclude_subject: Optional[str] = None,
    ) -> List[Dict]:
        """
        Return top-k most similar entries (with similarity score appended).
        exclude_subject: skip entries from the query subject (for LOSO fairness).
        """
        if not self._entries:
            return []

        scored = []
        q_feat = np.array(query_features, dtype=np.float32)
        for e in self._entries:
            if exclude_subject and e["subject"] == exclude_subject:
                continue
            sim = _similarity(query_trajectory, q_feat, e["trajectory"], e["features"])
            scored.append((sim, e))

        scored.sort(key=lambda x: x[0], reverse=True)
        result = []
        for sim, e in scored[:top_k]:
            entry = dict(e)
            entry["similarity"] = sim
            result.append(entry)
        return result

    # ── Convert to action prior ───────────────────────────────────────────────

    def retrieved_action_dist(
        self,
        query_trajectory: List[int],
        query_features:   np.ndarray,
        n_actions: int    = 5,
        top_k: int        = TOPK,
        exclude_subject: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """
        Aggregate retrieved cases into a soft action distribution (prior).
        Returns None when bank is empty (cold start → fallback to LSTM).
        Similarity-weighted vote over retrieved actions.
        """
        cases = self.retrieve(query_trajectory, query_features, top_k, exclude_subject)
        if not cases:
            return None

        dist = np.zeros(n_actions, dtype=np.float64)
        total_sim = 0.0
        for c in cases:
            sim = c["similarity"]
            dist[c["action"]] += sim
            total_sim += sim

        if total_sim < 1e-8:
            return np.ones(n_actions) / n_actions
        return (dist / total_sim).astype(np.float32)

    def similarity_weighted_reward(
        self,
        query_trajectory: List[int],
        query_features:   np.ndarray,
        chosen_action:    int,
        top_k: int        = TOPK,
        exclude_subject: Optional[str] = None,
    ) -> float:
        """
        R_retrieved: weighted average reward of retrieved cases matching chosen_action.
        Returns 0.0 when no cases or no matching cases.
        """
        cases = self.retrieve(query_trajectory, query_features, top_k, exclude_subject)
        if not cases:
            return 0.0

        weighted_reward = 0.0
        total_sim = 0.0
        for c in cases:
            if c["action"] == chosen_action:
                weighted_reward += c["similarity"] * c["reward"]
                total_sim       += c["similarity"]

        if total_sim < 1e-8:
            return 0.0
        return float(weighted_reward / total_sim)

    # ── Stats ─────────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._entries)

    def stats(self) -> Dict:
        if not self._entries:
            return {"size": 0}
        actions  = [e["action"]  for e in self._entries]
        rewards  = [e["reward"]  for e in self._entries]
        subjects = list({e["subject"] for e in self._entries})
        trends   = [e["trend"]   for e in self._entries]
        from collections import Counter
        return {
            "size":          len(self._entries),
            "subjects":      subjects,
            "action_dist":   dict(Counter(actions)),
            "trend_dist":    dict(Counter(trends)),
            "mean_reward":   float(np.mean(rewards)),
            "std_reward":    float(np.std(rewards)),
        }

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        path = Path(path)
        with open(path, "wb") as f:
            pickle.dump(self._entries, f, protocol=4)
        print(f"[Bank] saved {len(self._entries)} entries → {path}")

    def load(self, path: Path) -> None:
        path = Path(path)
        with open(path, "rb") as f:
            self._entries = pickle.load(f)
        print(f"[Bank] loaded {len(self._entries)} entries ← {path}")

    @classmethod
    def from_file(cls, path: Path) -> "TrajectoryBank":
        bank = cls()
        bank.load(path)
        return bank
