"""
Phase 4: Uncertainty-Aware Hierarchical MCTS.

UCT formula:
  uncertainty       = 1 - max(confidence_vector)          [0, 1]
  exploration_bonus = C * (1 + uncertainty) * sqrt(ln(N_parent) / N(v))
  UCT(v)            = Q(v) + exploration_bonus

Prior:
  final_prior = 0.5 * lstm_softmax + 0.5 * retrieved_action_dist
  (cold start: final_prior = lstm_softmax)

Hierarchy: 4 levels, 2×3×4×3 = 72 paths → terminal action (0-4).
Iterations: 130 (same budget as CIKM_KDD baseline).
"""
import math
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import (
    MCTS_ITERATIONS, MCTS_C, MCTS_FLAT_ITERS, MCTS_UNCERTAINTY_LAMBDA,
    HIERARCHY, LEVELS, path_to_action, N_CLASSES, LDM_TOPK,
)
from mcts.reward import compute_reward


# ── Node ─────────────────────────────────────────────────────────────────────

@dataclass
class MCTSNode:
    level:  int
    choice: str
    parent: Optional["MCTSNode"] = None
    children: Dict[str, "MCTSNode"] = field(default_factory=dict)
    visit_count: int   = 0
    value_sum:   float = 0.0
    prior:       float = 1.0   # action prior from LSTM / RAG

    @property
    def value(self) -> float:
        return self.value_sum / self.visit_count if self.visit_count > 0 else 0.0

    def is_terminal(self) -> bool:
        return self.level >= len(LEVELS)

    def is_expanded(self) -> bool:
        return bool(self.children)

    def get_path(self) -> List[str]:
        path, node = [], self
        while node.parent is not None:
            path.append(node.choice)
            node = node.parent
        return list(reversed(path))


# ── MCTS Planner ─────────────────────────────────────────────────────────────

class MCTSPlanner:
    """
    Uncertainty-aware hierarchical MCTS planner.

    Args:
        use_rag:         enable RAG-based prior blending
        use_uncertainty: enable uncertainty-scaled exploration
        flat:            flat MCTS (ignore hierarchy, single level)
        n_iterations:    MCTS rollout budget
    """

    def __init__(
        self,
        use_rag:         bool = True,
        use_uncertainty: bool = True,
        flat:            bool = False,
        n_iterations:    int  = MCTS_ITERATIONS,
        c:               float = MCTS_C,
    ):
        self.use_rag         = use_rag
        self.use_uncertainty = use_uncertainty
        self.flat            = flat
        self.n_iterations    = n_iterations
        self.c               = c

    # ── Public API ────────────────────────────────────────────────────────────

    def search(
        self,
        features_norm:      np.ndarray,
        lstm_conf:          np.ndarray,       # (5,) calibrated confidence
        trajectory:         List[int],        # recent risk levels
        retrieved_action_dist: Optional[np.ndarray] = None,   # (5,) or None
        bank=None,                            # TrajectoryBank or None
        query_trajectory:   Optional[List[int]] = None,
        query_features:     Optional[np.ndarray] = None,
        exclude_subject:    Optional[str] = None,
        return_topk:        bool = False,
        topk:               int  = LDM_TOPK,
    ) -> Tuple:
        """
        Run MCTS.
        return_topk=False → (action, latency_ms, stats)
        return_topk=True  → (candidates, latency_ms, stats)
          candidates: List[Tuple[int, int, float, List[str]]]
                      = [(action, visit_count, mean_value, path), ...]
        """
        t0 = time.perf_counter()

        prior       = self._build_prior(lstm_conf, retrieved_action_dist)
        uncertainty = 1.0 - float(np.max(lstm_conf)) if self.use_uncertainty else 0.0
        root        = MCTSNode(level=0, choice="")

        for _ in range(self.n_iterations):
            node = self._select(root, uncertainty)
            if not node.is_terminal():
                node = self._expand(node, prior)
            reward = self._rollout(
                node, features_norm, trajectory, bank,
                query_trajectory, query_features, exclude_subject,
            )
            self._backpropagate(node, reward)

        latency_ms = (time.perf_counter() - t0) * 1000

        if return_topk:
            candidates = self._extract_top_k_actions(root, k=topk)
            best_action = candidates[0][0] if candidates else 0
            best_path   = candidates[0][3] if candidates else []
        else:
            best_action, best_path = self._best_action(root)
            candidates = []

        stats = {
            "action":      best_action,
            "path":        best_path,
            "uncertainty": uncertainty,
            "prior":       prior.tolist(),
            "latency_ms":  latency_ms,
            "root_visits": root.visit_count,
        }

        if return_topk:
            return candidates, latency_ms, stats
        return best_action, latency_ms, stats

    # ── Prior construction ────────────────────────────────────────────────────

    def _build_prior(
        self,
        lstm_conf: np.ndarray,
        retrieved_dist: Optional[np.ndarray],
    ) -> np.ndarray:
        if self.use_rag and retrieved_dist is not None:
            prior = 0.5 * lstm_conf + 0.5 * retrieved_dist
        else:
            prior = lstm_conf.copy()
        # Normalize
        s = prior.sum()
        return prior / s if s > 1e-8 else np.ones(N_CLASSES) / N_CLASSES

    # ── UCT selection ─────────────────────────────────────────────────────────

    def _uct_score(self, node: MCTSNode, parent_visits: int, uncertainty: float) -> float:
        if node.visit_count == 0:
            return float("inf")
        exploitation = node.value
        if self.use_uncertainty:
            exploration = (
                self.c * (1.0 + MCTS_UNCERTAINTY_LAMBDA * uncertainty)
                * math.sqrt(math.log(parent_visits + 1) / node.visit_count)
            )
        else:
            exploration = (
                self.c * math.sqrt(math.log(parent_visits + 1) / node.visit_count)
            )
        # Prior bonus (PUCT-style)
        prior_bonus = node.prior * math.sqrt(parent_visits + 1) / (1 + node.visit_count)
        return exploitation + exploration + 0.3 * prior_bonus

    def _select(self, root: MCTSNode, uncertainty: float) -> MCTSNode:
        node = root
        while node.is_expanded() and not node.is_terminal():
            if self.flat and node.level >= 1:
                break
            scores = {
                c: self._uct_score(child, node.visit_count, uncertainty)
                for c, child in node.children.items()
            }
            best_choice = max(scores, key=scores.__getitem__)
            node = node.children[best_choice]
        return node

    # ── Expansion ─────────────────────────────────────────────────────────────

    def _expand(self, node: MCTSNode, prior: np.ndarray) -> MCTSNode:
        if node.is_terminal():
            return node

        if self.flat:
            # Flat MCTS: expand all 72 paths from root directly
            if node.level == 0 and not node.is_expanded():
                for action_id in range(N_CLASSES):
                    choice = f"action_{action_id}"
                    node.children[choice] = MCTSNode(
                        level=4, choice=choice, parent=node,
                        prior=float(prior[action_id]),
                    )
            if node.children:
                choices = list(node.children.keys())
                unvisited = [c for c in choices if node.children[c].visit_count == 0]
                pick = random.choice(unvisited) if unvisited else random.choice(choices)
                return node.children[pick]
            return node

        level_key = LEVELS[node.level]
        options    = HIERARCHY[level_key]

        for opt in options:
            if opt not in node.children:
                # Action prior: map option to action via partial path
                path_so_far = node.get_path() + [opt]
                action_id = self._option_to_action_approx(path_so_far, node.level)
                p = float(prior[action_id]) if action_id < len(prior) else 1.0 / len(options)
                node.children[opt] = MCTSNode(
                    level=node.level + 1,
                    choice=opt,
                    parent=node,
                    prior=p,
                )

        unvisited = [c for c in node.children if node.children[c].visit_count == 0]
        pick = random.choice(unvisited) if unvisited else max(
            node.children, key=lambda c: node.children[c].prior
        )
        return node.children[pick]

    @staticmethod
    def _option_to_action_approx(partial_path: List[str], depth: int) -> int:
        """Approximate action from partial path for prior assignment."""
        intensity = 0
        if len(partial_path) > 0 and partial_path[0] == "proactive":
            intensity += 1
        if len(partial_path) > 1 and partial_path[1] == "long_focus":
            intensity += 1
        if len(partial_path) > 2:
            if partial_path[2] == "combined":   intensity += 2
            elif partial_path[2] in ("breathing", "music"): intensity += 1
        if len(partial_path) > 3 and partial_path[3] == "immediate":
            intensity += 1
        return min(4, intensity)

    # ── Rollout ───────────────────────────────────────────────────────────────

    def _rollout(
        self,
        node:             MCTSNode,
        features_norm:    np.ndarray,
        trajectory:       List[int],
        bank,
        query_trajectory: Optional[List[int]],
        query_features:   Optional[np.ndarray],
        exclude_subject:  Optional[str],
    ) -> float:
        path = node.get_path()

        # Complete path with random rollout if not terminal
        level = node.level
        while level < len(LEVELS):
            if self.flat:
                break
            level_key = LEVELS[level]
            choice = random.choice(HIERARCHY[level_key])
            path.append(choice)
            level += 1

        if self.flat and node.choice.startswith("action_"):
            action_id = int(node.choice.split("_")[1])
            # Build a dummy path that maps to this action
            path = self._action_to_path(action_id)

        if len(path) < 4:
            return 0.0

        # Compute R_retrieved if RAG enabled
        retrieved_reward = 0.0
        if self.use_rag and bank is not None and query_trajectory and query_features is not None:
            meta, cog, interv, exec_ = path[0], path[1], path[2], path[3]
            action = path_to_action(meta, cog, interv, exec_)
            retrieved_reward = bank.similarity_weighted_reward(
                query_trajectory, query_features, action,
                exclude_subject=exclude_subject,
            )

        return compute_reward(
            features_norm=features_norm,
            path=path,
            trajectory=trajectory,
            retrieved_reward=retrieved_reward,
        )

    @staticmethod
    def _action_to_path(action_id: int) -> List[str]:
        """Map a flat action to a representative hierarchical path."""
        paths = {
            0: ["reactive",   "short_focus", "rest",      "scheduled"],
            1: ["proactive",  "short_focus", "rest",      "gradual"],
            2: ["proactive",  "short_focus", "breathing", "gradual"],
            3: ["proactive",  "long_focus",  "music",     "immediate"],
            4: ["proactive",  "long_focus",  "combined",  "immediate"],
        }
        return paths.get(action_id, paths[0])

    # ── Backprop ──────────────────────────────────────────────────────────────

    def _backpropagate(self, node: MCTSNode, reward: float) -> None:
        while node is not None:
            node.visit_count += 1
            node.value_sum   += reward
            node = node.parent

    # ── Extract top-K ────────────────────────────────────────────────────────

    def _extract_top_k_actions(
        self,
        root: MCTSNode,
        k: int = LDM_TOPK,
    ) -> List[Tuple[int, int, float, List[str]]]:
        """
        Return top-k candidates as (action, visit_count, mean_value, path).
        Primary = greedy (most-visited) path; alternatives from L1 siblings.
        """
        if not root.children:
            return [(0, 0, 0.0, [])]

        # Greedy primary path
        greedy_path = self._extract_best_path_raw(root)
        if len(greedy_path) >= 4:
            greedy_action = path_to_action(*greedy_path[:4])
        elif self.flat and greedy_path and greedy_path[0].startswith("action_"):
            greedy_action = int(greedy_path[0].split("_")[1])
        else:
            greedy_action = 0
        greedy_node = max(root.children.values(), key=lambda c: c.visit_count)

        candidates: List[Tuple[int, int, float, List[str]]] = [
            (greedy_action, greedy_node.visit_count, greedy_node.value, greedy_path)
        ]
        seen_actions = {greedy_action}

        # Alternatives: other L1 children ranked by visit count
        for child in sorted(root.children.values(), key=lambda c: c.visit_count, reverse=True):
            if len(candidates) >= k:
                break
            sub_path = self._extract_best_path_raw(child)
            full_path = [child.choice] + sub_path
            if len(full_path) >= 4:
                alt_action = path_to_action(*full_path[:4])
            elif self.flat and child.choice.startswith("action_"):
                alt_action = int(child.choice.split("_")[1])
            else:
                continue
            if alt_action in seen_actions:
                continue
            seen_actions.add(alt_action)
            candidates.append((alt_action, child.visit_count, child.value, full_path))

        return candidates

    def _extract_best_path_raw(self, root: MCTSNode) -> List[str]:
        """Follow most-visited children from a given node, return choices list."""
        path, node = [], root
        while not node.is_terminal() and node.children:
            best = max(node.children.values(), key=lambda c: c.visit_count)
            path.append(best.choice)
            node = best
        return path

    # ── Extract best ──────────────────────────────────────────────────────────

    def _best_action(self, root: MCTSNode) -> Tuple[int, List[str]]:
        if not root.children:
            return 0, []

        path = []
        node = root
        while not node.is_terminal() and node.children:
            best = max(node.children.values(), key=lambda c: c.visit_count)
            path.append(best.choice)
            node = best

        if self.flat:
            if path and path[0].startswith("action_"):
                return int(path[0].split("_")[1]), path
            return 0, path

        if len(path) < 4:
            return 0, path
        action = path_to_action(path[0], path[1], path[2], path[3])
        return action, path
