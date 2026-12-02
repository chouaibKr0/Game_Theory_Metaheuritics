"""
Hybrid Leader Discrete Random-Assignment Control ("No-Game" TSP Ablation).

Extends HybridLeaderCrowdingDiscreteDE as an ablation control to isolate the
contribution of the Congestion Game from edge-dissimilarity niching + ERX
crossover + topological mutation + K->1 tail annealing on TSP:
- Keeps the exact same edge-dissimilarity leader filtering, ERX crossover,
  inversion/relocation mutation, 65%-100% K->1 annealing, and 1-to-1 greedy selection.
- Replaces the Best-Response congestion game solver with uniform random leader
  assignment s_i ~ Uniform{0, ..., K_eff - 1} for each follower at each generation.
"""

from typing import Dict, Optional, Tuple, Any
import numpy as np

from optimizers.hybrid_leader_crowding_discrete_de import HybridLeaderCrowdingDiscreteDE


class HybridLeaderDiscreteRandomAssignmentDE(HybridLeaderCrowdingDiscreteDE):
    """
    No-game discrete control baseline: assigns each follower to a uniformly random
    edge-filtered leader every generation instead of solving the congestion game.
    """

    def _solve_congestion_game(
        self,
        prev_strategies: Optional[np.ndarray] = None,
        effective_alpha: Optional[float] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Replaces Best-Response game dynamics with uniform random leader choice.
        Still records follower load entropy and strategy switches for comparability.
        """
        N = len(self.follower_indices)
        K = len(self.leader_indices)
        alpha_eff = self.alpha if effective_alpha is None else float(effective_alpha)

        strategies = self.rng.integers(0, K, size=N, dtype=int)
        loads = np.bincount(strategies, minlength=K)

        if prev_strategies is not None and len(prev_strategies) == N:
            clipped_prev = np.where(prev_strategies < K, prev_strategies, 0)
            strategy_switches = int(np.sum(strategies != clipped_prev))
        else:
            strategy_switches = N

        load_probs = loads / max(1, N)
        entropy = -float(np.sum([p * np.log(p) for p in load_probs if p > 0]))

        game_stats = {
            "br_passes_to_nash": 0,
            "nash_equilibrium_reached": False,
            "strategy_switches": strategy_switches,
            "follower_distribution_entropy": entropy,
            "max_leader_load": int(np.max(loads)),
            "min_leader_load": int(np.min(loads)),
            "leader_loads": loads.tolist(),
            "effective_alpha": alpha_eff,
            "effective_num_leaders": K,
        }

        return strategies, game_stats
