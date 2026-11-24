"""
Standard Differential Evolution (DE) optimizer implementation.

Supports classical mutation strategies such as:
- 'rand/1/bin' (default classic DE)
- 'best/1/bin'
- 'current-to-best/1/bin'
- 'rand/2/bin'

Serves as the primary baseline for comparison against game-theoretic DE variants.
"""

from typing import Callable, Dict, List, Optional, Tuple, Any
import time
import numpy as np

from optimizers.base_optimizer import BaseOptimizer, BaseCallback, OptimizationResult


class DifferentialEvolution(BaseOptimizer):
    """
    Standard Differential Evolution (Storn & Price, 1997).
    
    Parameters:
        objective_func: Callable to minimize f(x).
        bounds: Tuple of (lower_bounds, upper_bounds).
        pop_size: Number of individuals in the population (NP >= 4).
        mutation_factor (F): Differential weight in [0, 2], typically in [0.4, 0.9].
        crossover_rate (CR): Crossover probability in [0, 1].
        strategy: DE mutation variant ('rand/1/bin', 'best/1/bin', 'current-to-best/1/bin', 'rand/2/bin').
        max_evals: Maximum function evaluations.
        max_iters: Maximum generations.
        seed: Random seed.
        callbacks: Optional tracking callbacks.
    """

    SUPPORTED_STRATEGIES = (
        "rand/1/bin",
        "best/1/bin",
        "current-to-best/1/bin",
        "rand/2/bin",
    )

    def __init__(
        self,
        objective_func: Callable[[np.ndarray], float],
        bounds: Tuple[np.ndarray, np.ndarray],
        pop_size: int = 50,
        mutation_factor: float = 0.8,
        crossover_rate: float = 0.9,
        strategy: str = "rand/1/bin",
        max_evals: Optional[int] = None,
        max_iters: Optional[int] = 1000,
        seed: Optional[int] = None,
        callbacks: Optional[List[BaseCallback]] = None,
    ):
        super().__init__(
            objective_func=objective_func,
            bounds=bounds,
            pop_size=pop_size,
            max_evals=max_evals,
            max_iters=max_iters,
            seed=seed,
            callbacks=callbacks,
        )

        if pop_size < 4:
            raise ValueError(f"pop_size must be >= 4 for DE, got {pop_size}")
        if not (0.0 <= mutation_factor <= 2.0):
            raise ValueError(f"mutation_factor (F) must be in [0, 2], got {mutation_factor}")
        if not (0.0 <= crossover_rate <= 1.0):
            raise ValueError(f"crossover_rate (CR) must be in [0, 1], got {crossover_rate}")
        if strategy not in self.SUPPORTED_STRATEGIES:
            raise ValueError(
                f"Unknown strategy '{strategy}'. Supported strategies: {self.SUPPORTED_STRATEGIES}"
            )

        self.mutation_factor = mutation_factor
        self.crossover_rate = crossover_rate
        self.strategy = strategy

    def _sample_distinct_indices(self, target_idx: int, count: int) -> List[int]:
        """
        Samples `count` distinct indices from population excluding `target_idx`.
        """
        indices = [i for i in range(self.pop_size) if i != target_idx]
        return list(self.rng.choice(indices, size=count, replace=False))

    def _mutate(self, i: int) -> np.ndarray:
        """
        Generates mutant vector v_i for target vector x_i based on self.strategy.
        """
        x_i = self.population[i]

        if self.strategy == "rand/1/bin":
            r1, r2, r3 = self._sample_distinct_indices(i, 3)
            v = self.population[r1] + self.mutation_factor * (
                self.population[r2] - self.population[r3]
            )

        elif self.strategy == "best/1/bin":
            r1, r2 = self._sample_distinct_indices(i, 2)
            best_x = self.population[self.best_idx]
            v = best_x + self.mutation_factor * (
                self.population[r1] - self.population[r2]
            )

        elif self.strategy == "current-to-best/1/bin":
            r1, r2 = self._sample_distinct_indices(i, 2)
            best_x = self.population[self.best_idx]
            v = (
                x_i
                + self.mutation_factor * (best_x - x_i)
                + self.mutation_factor * (self.population[r1] - self.population[r2])
            )

        elif self.strategy == "rand/2/bin":
            r1, r2, r3, r4, r5 = self._sample_distinct_indices(i, 5)
            v = self.population[r1] + self.mutation_factor * (
                self.population[r2] - self.population[r3]
                + self.population[r4] - self.population[r5]
            )
        else:
            raise ValueError(f"Unhandled strategy: {self.strategy}")

        # Boundary constraint handling: reflection / clipping
        return self.clip_to_bounds(v)

    def _crossover(self, target: np.ndarray, mutant: np.ndarray) -> np.ndarray:
        """
        Binomial crossover between target vector and mutant vector.
        Ensures at least one dimension is inherited from the mutant vector (j_rand).
        """
        trial = target.copy()
        cross_mask = self.rng.random(self.dimension) < self.crossover_rate
        j_rand = self.rng.integers(0, self.dimension)
        cross_mask[j_rand] = True

        trial[cross_mask] = mutant[cross_mask]
        return trial

    def optimize(self) -> OptimizationResult:
        """
        Executes standard Differential Evolution optimization.
        """
        start_time = time.perf_counter()

        # Initialize callbacks
        for cb in self.callbacks:
            cb.on_run_start(self)

        # Initialize population and evaluate
        self.initialize_population()

        history_best: List[float] = [self.best_fitness]
        history_mean: List[float] = [float(np.mean(self.fitness))]
        history_div: List[float] = [self.calculate_population_diversity()]

        # Notify initial state (iteration 0)
        init_metrics = {
            "iteration": 0,
            "evaluations": self.evaluations_count,
            "best_fitness": self.best_fitness,
            "mean_fitness": history_mean[-1],
            "diversity": history_div[-1],
        }
        self._trigger_callbacks_step(0, init_metrics)

        iteration = 0
        while not self.should_terminate(iteration):
            iteration += 1

            trial_population = np.empty_like(self.population)

            # Mutation & Crossover for all individuals
            for i in range(self.pop_size):
                mutant = self._mutate(i)
                trial_population[i] = self._crossover(self.population[i], mutant)

            # Evaluate trials & perform greedy selection
            trial_fitness = np.empty(self.pop_size)
            for i in range(self.pop_size):
                # Check eval budget during the generation
                if self.evaluations_count >= self.max_evals:
                    # Budget exhausted mid-generation
                    trial_population = trial_population[:i]
                    trial_fitness = trial_fitness[:i]
                    break

                trial_fitness[i] = self.evaluate(trial_population[i])

                # Greedy selection
                if trial_fitness[i] <= self.fitness[i]:
                    self.population[i] = trial_population[i]
                    self.fitness[i] = trial_fitness[i]

                    # Track global best
                    if trial_fitness[i] < self.best_fitness:
                        self.best_fitness = trial_fitness[i]
                        self.best_solution = trial_population[i].copy()
                        self.best_idx = i

            current_mean = float(np.mean(self.fitness))
            current_div = self.calculate_population_diversity()

            history_best.append(self.best_fitness)
            history_mean.append(current_mean)
            history_div.append(current_div)

            step_metrics = {
                "iteration": iteration,
                "evaluations": self.evaluations_count,
                "best_fitness": self.best_fitness,
                "mean_fitness": current_mean,
                "diversity": current_div,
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
            extra_metrics={"strategy": self.strategy},
        )

        for cb in self.callbacks:
            cb.on_run_end(result, self)

        return result
