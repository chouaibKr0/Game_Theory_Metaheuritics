"""
Hybrid Leader-Crowding Dynamic Differential Evolution (Dynamic Congestion Game).

Extends HybridLeaderCrowdingDE by replacing the static rank-based leader quality
q_k with a dynamic, realized-success Exponential Moving Average (EMA):

    q_k^(t+1) = max(eps, (1 - beta) * q_k^(t) + beta * success_rate_k^(t))

where success_rate_k^(t) is the fraction of leader k's followers whose trial
vectors replaced their parents in greedy selection at generation t.
"""

from typing import Callable, Dict, List, Optional, Tuple, Any
import time
import numpy as np

from optimizers.base_optimizer import BaseCallback, OptimizationResult
from optimizers.hybrid_leader_crowding_de import HybridLeaderCrowdingDE


class HybridLeaderCrowdingDynamicDE(HybridLeaderCrowdingDE):
    """
    Congestion-Game DE with dynamic realized-success leader qualities q_k^(t).

    Additional Parameters:
        ema_beta: EMA smoothing factor in (0, 1] for updating q_k from realized
            follower success rates (default: 0.2).
        quality_floor: Small positive lower bound (default: 1e-6) so congestion
            still breaks ties when all leaders stall near convergence.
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
        self.dynamic_qualities: Optional[np.ndarray] = None

    def _update_dynamic_qualities(self, follower_improved: np.ndarray) -> None:
        """
        Updates q_k via EMA of realized follower improvement rates.
        Leaders with 0 followers in this generation keep their current q_k.
        """
        if self.dynamic_qualities is None:
            return

        counts = np.bincount(self.strategies, minlength=self.num_leaders)
        successes = np.bincount(
            self.strategies,
            weights=follower_improved.astype(float),
            minlength=self.num_leaders,
        )

        for k in range(self.num_leaders):
            if counts[k] > 0:
                rate = successes[k] / counts[k]
                updated = (1.0 - self.ema_beta) * self.dynamic_qualities[k] + self.ema_beta * rate
                self.dynamic_qualities[k] = max(self.quality_floor, float(updated))

    def optimize(self) -> OptimizationResult:
        """Executes Dynamic Congestion-Game Differential Evolution."""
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
        history_br_passes: List[int] = []
        history_strategy_switches: List[int] = []

        init_metrics = {
            "iteration": 0,
            "evaluations": self.evaluations_count,
            "best_fitness": self.best_fitness,
            "mean_fitness": history_mean[-1],
            "diversity": history_div[-1],
        }
        self._trigger_callbacks_step(0, init_metrics)

        iteration = 0
        last_strategies: Optional[np.ndarray] = None
        self.dynamic_qualities = None

        while not self.should_terminate(iteration):
            iteration += 1

            # 1. Select K niche leaders
            self.leader_indices, self.follower_indices = self._select_leaders()

            # Warm-start q_k from static rank qualities on generation 1
            if self.dynamic_qualities is None:
                self.dynamic_qualities = self._compute_leader_qualities()
            self.leader_qualities = self.dynamic_qualities.copy()

            # 2. Solve Congestion Game using dynamic qualities q_k^(t)
            self.strategies, game_stats = self._solve_congestion_game(prev_strategies=last_strategies)
            last_strategies = self.strategies.copy()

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
                    + self.f_lead * (leader_x - x_i)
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
            follower_improved = np.zeros(self.num_followers, dtype=bool)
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

            # 6. Update dynamic leader qualities q_k^(t+1) via realized-success EMA
            self._update_dynamic_qualities(follower_improved)

            current_mean = float(np.mean(self.fitness))
            current_div = self.calculate_population_diversity()
            loads = np.asarray(game_stats["leader_loads"], dtype=float)
            proportions = (loads / max(1, self.num_followers)).tolist()
            qualities_snapshot = self.leader_qualities.tolist()

            history_best.append(self.best_fitness)
            history_mean.append(current_mean)
            history_div.append(current_div)
            history_entropy.append(float(game_stats["follower_distribution_entropy"]))
            history_leader_proportions.append(proportions)
            history_leader_qualities.append(qualities_snapshot)
            history_br_passes.append(int(game_stats["br_passes_to_nash"]))
            history_strategy_switches.append(int(game_stats["strategy_switches"]))

            step_metrics = {
                "iteration": iteration,
                "evaluations": self.evaluations_count,
                "best_fitness": self.best_fitness,
                "mean_fitness": current_mean,
                "diversity": current_div,
                "leader_prop": {f"k{k}": proportions[k] for k in range(self.num_leaders)},
                "leader_quality": {f"k{k}": qualities_snapshot[k] for k in range(self.num_leaders)},
                **game_stats,
            }
            self._trigger_callbacks_step(iteration, step_metrics)

        runtime = time.perf_counter() - start_time

        result = OptimizationResult(
            best_solution=self.best_solution,
            best_fitness=self.best_fitness,
            history_best_fitness=history_best,
            history_mean_fitness=history_mean,
            history_diversity=history_div,
            evaluations=self.evaluations_count,
            iterations=iteration,
            runtime_seconds=runtime,
            extra_metrics={
                "num_leaders": self.num_leaders,
                "alpha": self.alpha,
                "f_lead": self.f_lead,
                "ema_beta": self.ema_beta,
                "leader_selection_mode": self.leader_selection_mode,
                "history_entropy": history_entropy,
                "history_leader_proportions": history_leader_proportions,
                "history_leader_qualities": history_leader_qualities,
                "history_br_passes": history_br_passes,
                "history_strategy_switches": history_strategy_switches,
            },
        )

        for cb in self.callbacks:
            cb.on_run_end(result, self)

        return result
