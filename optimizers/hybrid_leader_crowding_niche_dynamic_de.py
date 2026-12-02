"""
Hybrid Leader-Crowding Niche-Dynamic Differential Evolution (True Intended Dynamic Design).

Extends HybridLeaderCrowdingDynamicDE so that EMA follower-success credit belongs to
spatial leader niches / clusters rather than rank slots:

- In slot-based Dynamic DE, if a leader from a weaker niche climbs into rank slot k,
  it inherits the previous occupant's EMA credit at slot k.
- Here, when a new set of leaders is selected at generation t, each new leader k
  inherits the EMA credit of a previous leader j if and only if:
    1. It lies within normalized spatial radius delta_match (default = min_leader_distance)
       of previous leader j (1-to-1 closest spatial niche match), OR
    2. It is the same leader individual (population index continuity) for an unclaimed
       previous leader j.
  Otherwise, the newly emerged leader starts fresh with EMA = 0.0.
- Anchored quality remains q_k^(t) = q_static_k^(t) * (1 + EMA_k^(t)), preserving the
  65%-100% cosine annealing of alpha -> 0 and K -> 1.
"""

from typing import Callable, Dict, List, Optional, Tuple, Any
import numpy as np

from optimizers.base_optimizer import BaseCallback
from optimizers.hybrid_leader_crowding_dynamic_de import HybridLeaderCrowdingDynamicDE


class HybridLeaderCrowdingNicheDynamicDE(HybridLeaderCrowdingDynamicDE):
    """
    Spatial-niche-inherited Dynamic Congestion-Game DE.

    Additional Parameters:
        niche_match_radius: Normalized distance threshold for matching a new leader
            to a previous generation's leader niche. If None, defaults to
            min_leader_distance (delta_min).
    """

    def __init__(
        self,
        objective_func: Callable[[np.ndarray], float],
        bounds: Tuple[np.ndarray, np.ndarray],
        pop_size: int = 50,
        num_leaders: int = 5,
        alpha: float = 0.6,
        max_br_passes: int = 10,
        f_lead: float = 0.5,
        mutation_factor: float = 0.7,
        crossover_rate: float = 0.8,
        leader_selection_mode: str = "distance_filtered",
        min_leader_distance: float = 0.05,
        leader_mutation_mode: str = "current_to_best",
        anneal_congestion: bool = True,
        anneal_start_frac: float = 0.65,
        anneal_schedule: str = "exponential",
        anneal_leaders: bool = True,
        anneal_f_lead: bool = True,
        ema_beta: float = 0.2,
        quality_floor: float = 1e-6,
        niche_match_radius: Optional[float] = None,
        max_evals: Optional[int] = None,
        max_iters: Optional[int] = 1000,
        seed: Optional[int] = None,
        callbacks: Optional[List[BaseCallback]] = None,
    ):
        super().__init__(
            objective_func=objective_func,
            bounds=bounds,
            pop_size=pop_size,
            num_leaders=num_leaders,
            alpha=alpha,
            max_br_passes=max_br_passes,
            f_lead=f_lead,
            mutation_factor=mutation_factor,
            crossover_rate=crossover_rate,
            leader_selection_mode=leader_selection_mode,
            min_leader_distance=min_leader_distance,
            leader_mutation_mode=leader_mutation_mode,
            anneal_congestion=anneal_congestion,
            anneal_start_frac=anneal_start_frac,
            anneal_schedule=anneal_schedule,
            anneal_leaders=anneal_leaders,
            anneal_f_lead=anneal_f_lead,
            ema_beta=ema_beta,
            quality_floor=quality_floor,
            max_evals=max_evals,
            max_iters=max_iters,
            seed=seed,
            callbacks=callbacks,
        )
        self.niche_match_radius = (
            float(min_leader_distance) if niche_match_radius is None else float(niche_match_radius)
        )
        if self.niche_match_radius < 0.0:
            raise ValueError(f"niche_match_radius must be >= 0, got {self.niche_match_radius}")

        self._prev_leader_positions: Optional[np.ndarray] = None
        self._prev_leader_indices: Optional[np.ndarray] = None
        self._prev_leader_emas: Optional[np.ndarray] = None
        self._old_to_new_slot: Dict[int, int] = {}
        self._last_match_stats: Dict[str, int] = {
            "niche_spatial_matches": 0,
            "niche_identity_matches": 0,
            "niche_fresh_starts": 0,
        }
        self._history_niche_spatial_matches: List[int] = []
        self._history_niche_identity_matches: List[int] = []
        self._history_niche_fresh_starts: List[int] = []

    def _compute_leader_distance_matrix(
        self, curr_indices: np.ndarray, prev_positions: np.ndarray
    ) -> np.ndarray:
        """
        Computes normalized Euclidean distances (k_eff, k_prev) between newly selected
        leaders and previous generation leaders. Subclasses (e.g., discrete) may override.
        """
        curr_pos = self.population[curr_indices]
        diff = curr_pos[:, np.newaxis, :] - prev_positions[np.newaxis, :, :]
        return np.linalg.norm(diff, axis=-1) / self.space_diagonal

    def _prepare_dynamic_qualities(self, iteration: int) -> np.ndarray:
        """
        Matches newly selected leaders against previous spatial niches (or same leader index)
        so EMA reputation travels with the cluster/niche rather than rank slot.
        """
        k_eff = len(self.leader_indices)
        new_emas = np.zeros(k_eff, dtype=float)
        self._old_to_new_slot = {}

        if iteration == 1 or self._prev_leader_positions is None or self._prev_leader_emas is None:
            self._prev_leader_positions = None
            self._prev_leader_indices = None
            self._prev_leader_emas = None
            self._history_niche_spatial_matches.clear()
            self._history_niche_identity_matches.clear()
            self._history_niche_fresh_starts.clear()
            self._last_match_stats = {
                "niche_spatial_matches": 0,
                "niche_identity_matches": 0,
                "niche_fresh_starts": k_eff,
            }
        else:
            k_prev = len(self._prev_leader_emas)
            dist_mat = self._compute_leader_distance_matrix(
                self.leader_indices, self._prev_leader_positions
            )

            # Collect candidate spatial pairs within niche_match_radius and match closest 1-to-1
            candidates: List[Tuple[float, int, int]] = []
            for k in range(k_eff):
                for j in range(k_prev):
                    d = float(dist_mat[k, j])
                    if d <= self.niche_match_radius:
                        candidates.append((d, k, j))
            candidates.sort(key=lambda item: item[0])

            matched_curr: Dict[int, int] = {}
            matched_prev: set[int] = set()
            spatial_matches = 0

            for _, k, j in candidates:
                if k not in matched_curr and j not in matched_prev:
                    matched_curr[k] = j
                    matched_prev.add(j)
                    new_emas[k] = self._prev_leader_emas[j]
                    spatial_matches += 1

            # Identity fallback: if the same individual remained a leader (e.g., moved > delta_min)
            identity_matches = 0
            if self._prev_leader_indices is not None:
                prev_idx_to_slot = {int(idx): j for j, idx in enumerate(self._prev_leader_indices)}
                for k in range(k_eff):
                    if k in matched_curr:
                        continue
                    curr_pop_idx = int(self.leader_indices[k])
                    j = prev_idx_to_slot.get(curr_pop_idx)
                    if j is not None and j not in matched_prev:
                        matched_curr[k] = j
                        matched_prev.add(j)
                        new_emas[k] = self._prev_leader_emas[j]
                        identity_matches += 1

            fresh_starts = k_eff - len(matched_curr)
            self._old_to_new_slot = {j: k for k, j in matched_curr.items()}
            self._last_match_stats = {
                "niche_spatial_matches": spatial_matches,
                "niche_identity_matches": identity_matches,
                "niche_fresh_starts": fresh_starts,
            }

        self.ema_scores[:k_eff] = new_emas
        if k_eff < self.num_leaders:
            self.ema_scores[k_eff:] = 0.0

        self._history_niche_spatial_matches.append(self._last_match_stats["niche_spatial_matches"])
        self._history_niche_identity_matches.append(self._last_match_stats["niche_identity_matches"])
        self._history_niche_fresh_starts.append(self._last_match_stats["niche_fresh_starts"])

        static_qualities = self._compute_leader_qualities()
        return static_qualities * (1.0 + self.ema_scores[:k_eff])

    def _remap_prev_strategies(self, last_strategy_by_pop: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Remaps previous follower leader-slot choices to follow matched spatial niches."""
        if last_strategy_by_pop is None:
            return None
        prev = last_strategy_by_pop[self.follower_indices]
        if not self._old_to_new_slot:
            return prev
        remapped = np.zeros_like(prev)
        for i, old_slot in enumerate(prev):
            remapped[i] = self._old_to_new_slot.get(int(old_slot), 0)
        return remapped

    def _update_dynamic_qualities(self, follower_improved: np.ndarray) -> None:
        """Updates EMA scores and snapshots post-selection leader positions/indices/EMAs."""
        super()._update_dynamic_qualities(follower_improved)
        k_eff = len(self.leader_indices)
        self._prev_leader_indices = self.leader_indices.copy()
        self._prev_leader_positions = self.population[self.leader_indices].copy()
        self._prev_leader_emas = self.ema_scores[:k_eff].copy()

    def _extra_dynamic_metrics(self) -> Dict[str, Any]:
        return dict(self._last_match_stats)

    def _finalize_extra_metrics(self, extra_metrics: Dict[str, Any]) -> Dict[str, Any]:
        extra_metrics["niche_match_radius"] = self.niche_match_radius
        extra_metrics["history_niche_spatial_matches"] = list(self._history_niche_spatial_matches)
        extra_metrics["history_niche_identity_matches"] = list(self._history_niche_identity_matches)
        extra_metrics["history_niche_fresh_starts"] = list(self._history_niche_fresh_starts)
        return extra_metrics
