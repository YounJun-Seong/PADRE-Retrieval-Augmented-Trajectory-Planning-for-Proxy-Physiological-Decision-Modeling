"""
Phase 6: Late Decision Mechanism.

If the LSTM confidence is below threshold, defer the action for up to
LDM_MAX_WAIT windows, accumulating evidence.  After max_wait windows
(or once confidence crosses threshold), commit to the most-voted action.

Two-stage design (matches CIKM_KDD original):
  Stage 1: MCTS returns top-K candidate actions with visit counts.
  Stage 2: LDM selects among candidates using confidence + coherence filter.
"""
from collections import Counter
from typing import List, Optional, Tuple, Dict

import numpy as np

from config import LDM_CONFIDENCE_THRESH, LDM_MAX_WAIT, LDM_REPEAT_BLOCK, ACTION_INTENSITY


class LateDecisionMechanism:
    """
    Stateful per-session LDM.  Call decide() at each window step.
    """

    def __init__(
        self,
        confidence_thresh: float = LDM_CONFIDENCE_THRESH,
        max_wait: int            = LDM_MAX_WAIT,
    ):
        self.confidence_thresh = confidence_thresh
        self.max_wait          = max_wait
        self._pending_votes: List[int] = []   # deferred action votes
        self._wait_count: int = 0

    def reset(self) -> None:
        self._pending_votes = []
        self._wait_count    = 0

    def decide(
        self,
        mcts_action:  int,
        confidence:   float,           # max(softmax) from calibrated LSTM
        prev_action:  Optional[int] = None,
    ) -> Tuple[int, bool]:
        """
        Returns (final_action, deferred).
        deferred=True means LDM held the decision this round
        (caller may log this; the returned action is still valid as a tentative).
        """
        self._pending_votes.append(mcts_action)
        self._wait_count += 1

        # Commit conditions
        committed = (
            confidence >= self.confidence_thresh
            or self._wait_count >= self.max_wait
        )

        if committed:
            action = self._resolve(prev_action)
            self.reset()
            return action, False
        else:
            # Tentative: return current MCTS action but mark deferred
            return mcts_action, True

    def _resolve(self, prev_action: Optional[int]) -> int:
        """Majority vote among deferred actions; tie-break by action coherence."""
        if not self._pending_votes:
            return 0
        vote_counts = Counter(self._pending_votes)
        top_count   = max(vote_counts.values())
        candidates  = [a for a, c in vote_counts.items() if c == top_count]

        if len(candidates) == 1:
            return candidates[0]

        # Tie-break: prefer smallest deviation from prev_action (temporal coherence)
        if prev_action is not None:
            candidates.sort(key=lambda a: abs(a - prev_action))
        else:
            candidates.sort()
        return candidates[0]

    # ── Stage 2: candidate selection ─────────────────────────────────────────

    @staticmethod
    def select_from_candidates(
        candidates:     List[Tuple[int, int, float, List[str]]],  # (action, visits, value, path)
        current_risk:   int = 0,   # kept for API compatibility, no longer used as hard cap
        action_history: Optional[List[int]] = None,
        repeat_block:   int = LDM_REPEAT_BLOCK,
    ) -> int:
        """
        Stage 2: repetition blocking only (single hard constraint).

        Intensity feasibility is handled softly via R_physio in the MCTS
        reward — no hard escalation cap here, so high-risk windows can
        receive action 4 when MCTS evidence supports it.

        Repetition blocking:
          If an action has been repeated >= repeat_block consecutive times,
          remove it from candidates to prevent habituation.

        Falls back to full candidate pool if all candidates are blocked.
        """
        if not candidates:
            return 0

        # Count trailing repetitions from history
        blocked: set = set()
        if action_history and repeat_block > 0:
            if len(action_history) >= repeat_block:
                tail = action_history[-repeat_block:]
                if len(set(tail)) == 1:
                    blocked.add(tail[0])

        feasible = [(a, v, q, p) for (a, v, q, p) in candidates if a not in blocked]
        pool = feasible if feasible else candidates  # fallback: ignore block

        # Rank by visit count (primary), then mean value (secondary)
        pool.sort(key=lambda x: (x[1], x[2]), reverse=True)
        return pool[0][0]
