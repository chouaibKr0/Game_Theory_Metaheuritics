"""
Hybrid Leader-Crowding Dynamic Differential Evolution (Dynamic Congestion Game).

Extends HybridLeaderCrowdingDE by anchoring a realized-success Exponential Moving
Average (EMA) bonus on top of the static rank-based leader quality:

    EMA_k^(t+1) = (1 - beta) * EMA_k^(t) + beta * success_rate_k^(t)
    q_k^(t)     = q_static_k^(t) * (1 + EMA_k^(t))

where:
    - q_static_k^(t) = (K_eff - r_k + 1) / K_eff in [1/K_eff, 1] is the rank-based quality,
    - success_rate_k^(t) in [0, 1] is the fraction of leader k's followers whose trial
      vectors replaced their parents in greedy selection at generation t.

Anchoring the EMA bonus multiplicatively above static rank guarantees q_k >= 1/K_eff
so late-stage stagnation (success_rate -> 0) smoothly relaxes q_k -> q_static_k instead
of crashing toward zero and triggering stochastic stampedes.

Note: In this base dynamic variant, EMA_k is indexed by rank slot k (see
HybridLeaderCrowdingNicheDynamicDE for spatial-niche EMA inheritance).
"""

from typing import Callable, Dict, List, Optional, Tuple, Any
import time
import numpy as np

from optimizers.base_optimizer import BaseCallback, OptimizationResult
from optimizers.hybrid_leader_crowding_de import HybridLeaderCrowdingDE


class HybridLeaderCrowdingDynamicDE(HybridLeaderCrowdingDE):
    """
    Congestion-Game DE with anchored dynamic realized-success leader qualities q_k^(t).

    Additional Parameters:
        ema_beta: EMA smoothing factor in (0, 1] for updating the success-rate bonus
            from realized follower improvement rates (default: 0.2).
        quality_floor: Retained for backward signature compatibility (default: 1e-6);
            anchored quality q_k = q_static_k * (1 + EMA_k) is inherently bounded >= 1/K.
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
            max_evals=max_evals,
            max_iters=max_iters,
            seed=seed,
            callbacks=callbacks,
        )
        if not (0.0 < ema_beta <= 1.0):
            raise ValueError(f"ema_beta must be in (0, 1], got {ema_beta}")
        if quality_floor <= 0.0:
            raise ValueError(f"quality_floor must be > 0, got {quality_floor}")

        self.ema_beta = float(ema_beta)
        self.quality_floor = float(quality_floor)
        self.ema_scores: np.ndarray = np.zeros(self.num_leaders, dtype=float)

    def _prepare_dynamic_qualities(self, iteration: int) -> np.ndarray:
        """
        Computes anchored leader qualities q_k = q_static_k * (1 + EMA_k)
        for the currently active leaders. Subclasses may override EMA carry-over here.
        """
        static_qualities = self._compute_leader_qualities()
        k_eff = len(self.leader_indices)
        return static_qualities * (1.0 + self.ema_scores[:k_eff])

    def _update_dynamic_qualities(self, follower_improved: np.ndarray) -> None:
        """
        Updates EMA_k via realized follower improvement rates.
        Leaders with 0 followers in this generation retain their current EMA_k.
        """
        k_eff = len(self.leader_indices)
        counts = np.bincount(self.strategies, minlength=k_eff)
        successes = np.bincount(
            self.strategies,
            weights=follower_improved.astype(float),
            minlength=k_eff,
        )

        for k in range(k_eff):
            if counts[k] > 0:
                rate = successes[k] / counts[k]
                updated = (1.0 - self.ema_beta) * self.ema_scores[k] + self.ema_beta * rate
                self.ema_scores[k] = float(np.clip(updated, 0.0, 1.0))

    def _remap_prev_strategies(self, last_strategy_by_pop: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Hook for subclasses to remap warm-start follower strategies across leader slot swaps."""
        if last_strategy_by_pop is None:
            return None
        return last_strategy_by_pop[self.follower_indices]

    def _extra_dynamic_metrics(self) -> Dict[str, Any]:
        """Hook for subclasses to append white-box dynamic step metrics."""
        return {}

    def _finalize_extra_metrics(self, extra_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Hook for subclasses to append white-box run-level metrics."""
        return extra_metrics

    def optimize(self) -> OptimizationResult:
        """Executes Anchored Dynamic Congestion-Game Differential Evolution."""
        start_time = time.perf_counter()

        for cb in self.callbacks:
            cb.on_run_start(self)

        self.initialize_population()

        history_best: List[float] = [self.best_fitness]
        history_mean: List[float] = [float(np.mean(self.fitness))]
        history_div: List[float] = [self.calculate_population_diversity()]
        history_entropy: List[float] = []
        history_leader_proportions: List[List[float]] = []
        history_leader_qualities: List[List[float]] = []
        history_ema_scores: List[List[float]] = []
        history_br_passes: List[int] = []
        history_strategy_switches: List[int] = []
        history_effective_alpha: List[float] = []
        history_effective_num_leaders: List[int] = []

        init_metrics = {
            "iteration": 0,
            "evaluations": self.evaluations_count,
            "best_fitness": self.best_fitness,
            "mean_fitness": history_mean[-1],
            "diversity": history_div[-1],
        }
        self._trigger_callbacks_step(0, init_metrics)

        iteration = 0
        last_strategy_by_pop: Optional[np.ndarray] = None
        self.ema_scores = np.zeros(self.num_leaders, dtype=float)

        while not self.should_terminate(iteration):
            iteration += 1

            # 0. Compute annealed alpha(t) and K(t) over final 35% of budget
            _, self.effective_alpha, self.effective_num_leaders = self._compute_annealing_state(iteration)

            # 1. Select K_eff niche leaders and compute anchored qualities q_k = static_rank * (1 + EMA_k)
            self.leader_indices, self.follower_indices = self._select_leaders(self.effective_num_leaders)
            self.leader_qualities = self._prepare_dynamic_qualities(iteration)

            # 2. Solve Congestion Game using anchored dynamic qualities q_k^(t)
            prev_follower_strats = self._remap_prev_strategies(last_strategy_by_pop)
            self.strategies, game_stats = self._solve_congestion_game(
                prev_strategies=prev_follower_strats,
                effective_alpha=self.effective_alpha,
            )
            if last_strategy_by_pop is None:
                last_strategy_by_pop = np.zeros(self.pop_size, dtype=int)
            else:
                last_strategy_by_pop.fill(0)
            last_strategy_by_pop[self.follower_indices] = self.strategies

            # 3. Generate trial vectors for followers
            trial_population = self.population.copy()
            trial_fitness = np.full(self.pop_size, float("inf"))

            for f_idx, pop_idx in enumerate(self.follower_indices):
                if self.evaluations_count >= self.max_evals:
                    break

                x_i = self.population[pop_idx]
                leader_idx = self.leader_indices[self.strategies[f_idx]]
                leader_x = self.population[leader_idx]

                r1, r2 = self._sample_distinct_population_indices([pop_idx, leader_idx], 2)
                mutant = (
                    x_i
                    + self.effective_f_lead * (leader_x - x_i)
                    + self.mutation_factor * (self.population[r1] - self.population[r2])
                )
                mutant = self.clip_to_bounds(mutant)

                trial_population[pop_idx] = self._crossover(x_i, mutant)
                trial_fitness[pop_idx] = self.evaluate(trial_population[pop_idx])

            # 4. Generate trial vectors for leaders
            for l_idx in self.leader_indices:
                if self.evaluations_count >= self.max_evals:
                    break

                leader_x = self.population[l_idx]
                if self.leader_mutation_mode == "current_to_best":
                    r1, r2 = self._sample_distinct_population_indices([l_idx, self.best_idx], 2)
                    best_x = self.population[self.best_idx]
                    mutant = (
                        leader_x
                        + self.mutation_factor * (best_x - leader_x)
                        + self.mutation_factor * (self.population[r1] - self.population[r2])
                    )
                elif self.leader_mutation_mode == "de_rand_1":
                    r1, r2, r3 = self._sample_distinct_population_indices([l_idx], 3)
                    mutant = self.population[r1] + self.mutation_factor * (
                        self.population[r2] - self.population[r3]
                    )
                else:
                    mutant = leader_x.copy()

                mutant = self.clip_to_bounds(mutant)
                trial_population[l_idx] = self._crossover(leader_x, mutant)
                trial_fitness[l_idx] = self.evaluate(trial_population[l_idx])

            # 5. Track follower success during greedy selection
            n_active_followers = len(self.follower_indices)
            follower_improved = np.zeros(n_active_followers, dtype=bool)
            follower_lookup = {int(pop_idx): f_idx for f_idx, pop_idx in enumerate(self.follower_indices)}

            for i in range(self.pop_size):
                if trial_fitness[i] <= self.fitness[i]:
                    if i in follower_lookup:
                        follower_improved[follower_lookup[i]] = True

                    self.population[i] = trial_population[i]
                    self.fitness[i] = trial_fitness[i]

                    if trial_fitness[i] < self.best_fitness:
                        self.best_fitness = trial_fitness[i]
                        self.best_solution = trial_population[i].copy()
                        self.best_idx = i

            # 6. Update EMA_k^(t+1) via realized follower success rates
            self._update_dynamic_qualities(follower_improved)

            current_mean = float(np.mean(self.fitness))
            current_div = self.calculate_population_diversity()
            loads = np.asarray(game_stats["leader_loads"], dtype=float)
            padded_proportions = np.zeros(self.num_leaders, dtype=float)
            padded_proportions[: len(loads)] = loads / max(1, n_active_followers)
            proportions = padded_proportions.tolist()

            padded_qualities = np.zeros(self.num_leaders, dtype=float)
            padded_qualities[: len(self.leader_qualities)] = self.leader_qualities
            qualities_snapshot = padded_qualities.tolist()

            padded_emas = np.zeros(self.num_leaders, dtype=float)
            k_eff = len(self.leader_indices)
            padded_emas[:k_eff] = self.ema_scores[:k_eff]

            history_best.append(self.best_fitness)
            history_mean.append(current_mean)
            history_div.append(current_div)
            history_entropy.append(float(game_stats["follower_distribution_entropy"]))
            history_leader_proportions.append(proportions)
            history_leader_qualities.append(qualities_snapshot)
            history_ema_scores.append(padded_emas.tolist())
            history_br_passes.append(int(game_stats["br_passes_to_nash"]))
            history_strategy_switches.append(int(game_stats["strategy_switches"]))
            history_effective_alpha.append(float(self.effective_alpha))
            history_effective_num_leaders.append(int(self.effective_num_leaders))

            extra_step = self._extra_dynamic_metrics()
            step_metrics = {
                "iteration": iteration,
                "evaluations": self.evaluations_count,
                "best_fitness": self.best_fitness,
                "mean_fitness": current_mean,
                "diversity": current_div,
                "leader_prop": {f"k{k}": proportions[k] for k in range(self.num_leaders)},
                "leader_quality": {f"k{k}": qualities_snapshot[k] for k in range(self.num_leaders)},
                **game_stats,
                **extra_step,
            }
            self._trigger_callbacks_step(iteration, step_metrics)

        runtime = time.perf_counter() - start_time

        extra_metrics: Dict[str, Any] = {
            "num_leaders": self.num_leaders,
            "alpha": self.alpha,
            "f_lead": self.f_lead,
            "ema_beta": self.ema_beta,
            "leader_selection_mode": self.leader_selection_mode,
            "anneal_congestion": self.anneal_congestion,
            "anneal_start_frac": self.anneal_start_frac,
            "anneal_schedule": self.anneal_schedule,
            "anneal_leaders": self.anneal_leaders,
            "anneal_f_lead": self.anneal_f_lead,
            "history_entropy": history_entropy,
            "history_leader_proportions": history_leader_proportions,
            "history_leader_qualities": history_leader_qualities,
            "history_ema_scores": history_ema_scores,
            "history_br_passes": history_br_passes,
            "history_strategy_switches": history_strategy_switches,
            "history_effective_alpha": history_effective_alpha,
            "history_effective_num_leaders": history_effective_num_leaders,
        }
        extra_metrics = self._finalize_extra_metrics(extra_metrics)

        result = OptimizationResult(
            best_solution=self.best_solution,
            best_fitness=self.best_fitness,
            history_best_fitness=history_best,
            history_mean_fitness=history_mean,
            history_diversity=history_div,
            evaluations=self.evaluations_count,
            iterations=iteration,
            runtime_seconds=runtime,
            extra_metrics=extra_metrics,
        )

        for cb in self.callbacks:
            cb.on_run_end(result, self)

        return result
