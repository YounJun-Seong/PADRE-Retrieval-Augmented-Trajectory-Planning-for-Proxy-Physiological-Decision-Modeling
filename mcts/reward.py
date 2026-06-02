"""
Phase 5: Reward Function.

R = 0.30 * R_align      # action intensity vs physiological stress
  + 0.25 * R_trend      # trend coherence (action direction matches trajectory)
  + 0.20 * R_retrieved  # RAG case alignment
  + 0.15 * R_coherence  # meta-strategy consistency
  + 0.10 * R_physio     # physiological feasibility

R_retrieved is 0.0 when no cases available (cold start).
All components ∈ [0, 1]; weighted sum ∈ [0, 1].
"""
from typing import List, Optional

import numpy as np

from config import REWARD_W, ACTION_INTENSITY, path_to_action


def _stress_signal(features_norm: np.ndarray) -> float:
    """Composite stress signal from normalized features."""
    hr   = float(np.clip(features_norm[0], 0, 1))
    hrv  = float(np.clip(features_norm[1], 0, 1))
    eda  = float(np.clip(features_norm[2], 0, 1))
    # EDA slope (index 4): positive slope = rising stress
    slope = float(np.clip(features_norm[4], 0, 1))
    temp = float(np.clip(features_norm[5], 0, 1))
    return (
        0.35 * hr
        + 0.25 * eda
        + 0.20 * (1.0 - hrv)   # high HRV = low stress
        + 0.10 * slope
        + 0.10 * temp
    )


def _trajectory_shift(trajectory: List[int]) -> float:
    """
    Returns a continuous shift value reflecting trajectory direction and magnitude.
    Positive = rising risk (recommend higher-intensity action).
    """
    if len(trajectory) < 2:
        return 0.0
    diffs = [trajectory[i] - trajectory[i - 1] for i in range(1, len(trajectory))]
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    if pos == neg:
        return 0.0
    direction = 1 if pos > neg else -1
    magnitude = abs(trajectory[-1] - trajectory[0]) / 4.0
    return direction * magnitude * 2.5


def compute_reward(
    features_norm:   np.ndarray,
    path:            List[str],
    trajectory:      List[int],
    retrieved_reward: float = 0.0,
    prev_action:     Optional[int] = None,
) -> float:
    """
    Compute composite reward for an MCTS terminal path.

    R_align uses trajectory[-1] (current risk level) as the action target,
    NOT the raw physiological composite. This is the key design choice:
    the raw stress_signal from E4 wrist peaks at ~0.44 even during TSST,
    so using it directly would systematically suppress action 4.
    Using risk_level/4 ensures action 4 is rewarded when risk=4.

    R_physio retains the raw physio signal as a soft feasibility check.
    """
    if len(path) < 4:
        return 0.0

    meta, cog, interv, exec_ = path[0], path[1], path[2], path[3]
    action     = path_to_action(meta, cog, interv, exec_)
    action_int = ACTION_INTENSITY[action]  # 0.0 … 1.0

    # Current risk level → action target (0→0.0, 1→0.25, 2→0.5, 3→0.75, 4→1.0)
    current_risk   = trajectory[-1] if trajectory else 2
    risk_target    = current_risk / 4.0
    shift          = _trajectory_shift(trajectory)
    physio_stress  = _stress_signal(features_norm)  # kept for R_physio only

    # ── R_align: action intensity matches RISK LEVEL (not raw physio) ─────────
    # This is the primary alignment signal. risk_target=1.0 when risk=4,
    # so action 4 (intensity=1.0) receives R_align=1.0 during TSST.
    r_align = max(0.0, 1.0 - 2.0 * abs(risk_target - action_int))

    # ── R_trend: action direction matches trajectory trend ────────────────────
    # Desired intensity shifts up/down relative to risk_target.
    desired_int = float(np.clip(risk_target + shift * 0.25, 0.0, 1.0))
    r_trend = max(0.0, 1.0 - 2.0 * abs(desired_int - action_int))

    # ── R_retrieved: empirical evidence from similar past cases ───────────────
    r_retrieved = float(np.clip(retrieved_reward, 0.0, 1.0))

    # ── R_coherence: meta-strategy matches stress regime ──────────────────────
    if current_risk >= 3 and meta == "reactive":
        r_coherence = 1.0
    elif current_risk <= 1 and meta == "proactive":
        r_coherence = 1.0
    elif current_risk >= 2 and meta == "reactive":
        r_coherence = 0.6
    else:
        r_coherence = 0.4

    # ── R_physio: soft feasibility check via raw physiological signal ─────────
    # Penalises over-intervention only when physio signals are genuinely low.
    r_physio = 1.0 - max(0.0, action_int - physio_stress - 0.3)

    reward = (
        REWARD_W["align"]     * r_align
        + REWARD_W["trend"]     * r_trend
        + REWARD_W["retrieved"] * r_retrieved
        + REWARD_W["coherence"] * r_coherence
        + REWARD_W["physio"]    * r_physio
    )
    return float(np.clip(reward, 0.0, 1.0))
