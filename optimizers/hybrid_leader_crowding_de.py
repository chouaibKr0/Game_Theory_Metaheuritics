"""
Hybrid Leader-Crowding Differential Evolution (Game-Theoretic Metaheuristic).

Implements the Follower Leader-Choice Congestion Game within Differential Evolution.
Based on the formal specification in Docs/modeling_draft.md:
- Selects K diverse/niche leaders from the population.
- Followers play a singleton congestion game to choose which leader to follow.
- Leaders have normalized rank-based qualities q_k in [1/K, 1].
- Follower payoff u_i(k, s_-i) = q_k / (1 + alpha * n_k) balances leader quality and overcrowding.
- Solved via asynchronous Best-Response dynamics converging toward a Pure Strategy Nash Equilibrium (PNE).
- Followers mutate via: v_i = x_i + F_lead * (L_s_i - x_i) + F * (x_r1 - x_r2).
- Leaders can evolve via local exploration (e.g., DE/current-to-best/1 or DE/rand/1).
"""

from typing import Callable, Dict, List, Optional, Tuple, Any
import time
import numpy as np

from optimizers.base_optimizer import BaseOptimizer, BaseCallback, OptimizationResult


class HybridLeaderCrowdingDE(BaseOptimizer):
    """
    Differential Evolution guided by a Follower Leader-Choice Congestion Game.

    Parameters:
        objective_func: Callable f(x) -> float to minimize.
        bounds: Tuple of (lower_bounds, upper_bounds).
        pop_size: Total population size NP (NP > num_leaders >= 2).
        num_leaders (K): Number of leader niches / exemplars.
        alpha: Congestion sensitivity parameter (alpha > 0). Higher alpha penalizes crowding more heavily.
        max_br_passes (M): Maximum asynchronous best-response passes per generation.
        f_lead: Leader attraction scaling factor (step towards the assigned leader).
        mutation_factor (F): Differential weight for random difference vector.
        crossover_rate (CR): Binomial crossover probability.
        leader_selection_mode: Method to select K leaders:
            - 'distance_filtered': Rank-sorted with minimum distance filtering (niche preservation).
            - 'top_k': Strictly the best K individuals by fitness.
        min_leader_distance: Minimum normalized Euclidean distance between leaders (used if 'distance_filtered').
        leader_mutation_mode: Mutation strategy for the leaders themselves:
            - 'de_rand_1': Standard rand/1 exploration around the population.
            - 'current_to_best': Leaders perform focused local search towards the absolute best.
            - 'none': Leaders remain unchanged until replaced or re-evaluated.
        max_evals: Maximum objective function evaluations.
        max_iters: Maximum generations.
        seed: Random seed.
        callbacks: Optional callbacks (e.g., AimTrackerCallback).
    """

    def __init__(
        self,
        objective_func: Callable[[np.ndarray], float],
        bounds: Tuple[np.ndarray, np.ndarray],
        pop_size: int = 50,
        num_leaders: int = 5,
        alpha: float = 0.5,
        max_br_passes: int = 10,
        f_lead: float = 0.5,
        mutation_factor: float = 0.8,
        crossover_rate: float = 0.9,
        leader_selection_mode: str = "distance_filtered",
        min_leader_distance: float = 0.05,
        leader_mutation_mode: str = "current_to_best",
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

        if num_leaders < 2:
            raise ValueError(f"num_leaders (K) must be >= 2, got {num_leaders}")
        if num_leaders >= pop_size:
            raise ValueError(f"pop_size ({pop_size}) must be strictly greater than num_leaders ({num_leaders})")
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if max_br_passes < 1:
            raise ValueError(f"max_br_passes must be >= 1, got {max_br_passes}")

        self.num_leaders = num_leaders
        self.num_followers = pop_size - num_leaders
        self.alpha = float(alpha)
        self.max_br_passes = max_br_passes
        self.f_lead = float(f_lead)
        self.mutation_factor = float(mutation_factor)
        self.crossover_rate = float(crossover_rate)
        self.leader_selection_mode = leader_selection_mode
        self.min_leader_distance = float(min_leader_distance)
        self.leader_mutation_mode = leader_mutation_mode

        # Space diagonal for distance normalization
        self.space_diagonal = float(np.linalg.norm(self.upper_bounds - self.lower_bounds))
        if self.space_diagonal == 0.0:
            self.space_diagonal = 1.0

        # State tracking for the game
        self.leader_indices: np.ndarray = np.array([], dtype=int)
        self.follower_indices: np.ndarray = np.array([], dtype=int)
        self.strategies: np.ndarray = np.array([], dtype=int)  # s_i in {0, ..., K-1} for each follower
        self.leader_qualities: np.ndarray = np.array([], dtype=float)  # q_k in [1/K, 1]

    def _select_leaders(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Selects K leaders from the current population based on rank and spatial diversity.
        Returns (leader_indices, follower_indices).
        """
        # Sort population indices by ascending fitness (minimization)
        sorted_indices = np.argsort(self.fitness)

        if self.leader_selection_mode == "top_k":
            leaders = sorted_indices[: self.num_leaders]
            followers = sorted_indices[self.num_leaders :]
            return leaders, followers

        # Distance-filtered niche selection
        selected_leaders = [sorted_indices[0]]
        remaining_candidates = []

        abs_min_dist = self.min_leader_distance * self.space_diagonal

        for idx in sorted_indices[1:]:
            if len(selected_leaders) < self.num_leaders:
                candidate_pos = self.population[idx]
                # Check Euclidean distance against all currently selected leaders
                dists = [np.linalg.norm(candidate_pos - self.population[l_idx]) for l_idx in selected_leaders]
                if min(dists) >= abs_min_dist:
                    selected_leaders.append(idx)
                else:
                    remaining_candidates.append(idx)
            else:
                remaining_candidates.append(idx)

        # If strict distance filtering couldn't fill K leaders, take next best candidates
        if len(selected_leaders) < self.num_leaders:
            needed = self.num_leaders - len(selected_leaders)
            selected_leaders.extend(remaining_candidates[:needed])
            remaining_candidates = remaining_candidates[needed:]

        leader_indices = np.array(selected_leaders, dtype=int)
        follower_indices = np.array(remaining_candidates, dtype=int)
        return leader_indices, follower_indices

    def _compute_leader_qualities(self) -> np.ndarray:
        """
        Computes scale-free rank-normalized quality for each leader k in {0, ..., K-1}.
        Equation (Docs/modeling_draft.md):
            q_k = (K - r_k + 1) / K, where r_k in {1, ..., K} is the rank (1 = best).
        """
        # Rank the K leaders amongst themselves by fitness
        leader_fitness = self.fitness[self.leader_indices]
        intra_ranks = np.argsort(np.argsort(leader_fitness)) + 1  # 1 to K
        K = self.num_leaders
        qualities = (K - intra_ranks + 1.0) / K
        return qualities

    def _solve_congestion_game(
        self, prev_strategies: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Solves the Follower Leader-Choice Congestion Game via asynchronous Best-Response dynamics.
        
        Game specifications:
        - Players: N followers i in {0, ..., N-1}
        - Strategies: s_i in {0, ..., K-1} (index into self.leader_indices)
        - Payoff: u_i(k, s_-i) = q_k / (1 + alpha * n_k)
          where n_k is load of leader k if player i chooses k.
        """
        N = self.num_followers
        K = self.num_leaders

        # Initial strategy allocation
        if prev_strategies is not None and len(prev_strategies) == N:
            strategies = prev_strategies.copy()
        else:
            # Cold start: distribute followers proportionally or round-robin
            strategies = np.array([i % K for i in range(N)], dtype=int)

        # Compute initial leader loads n_k
        loads = np.bincount(strategies, minlength=K)

        initial_strategies = strategies.copy()
        passes = 0
        converged = False

        while passes < self.max_br_passes and not converged:
            passes += 1
            converged = True
            # Asynchronous update in randomized player order
            player_order = self.rng.permutation(N)

            for i in player_order:
                current_choice = strategies[i]

                # If follower leaves current choice, load of current_choice decreases by 1
                # If follower picks k, hypothetical load is loads[k] (if k == current) or loads[k] + 1 (if k != current)
                hypothetical_loads = loads.copy()
                hypothetical_loads[current_choice] -= 1
                hypothetical_loads += 1  # Load for any candidate leader k if i joins it

                # Payoff for each leader choice k
                payoffs = self.leader_qualities / (1.0 + self.alpha * hypothetical_loads)

                best_choice = int(np.argmax(payoffs))

                if best_choice != current_choice:
                    # Best response deviation
                    loads[current_choice] -= 1
                    loads[best_choice] += 1
                    strategies[i] = best_choice
                    converged = False

        # Compute game metrics
        strategy_switches = int(np.sum(strategies != initial_strategies))
        # Shannon entropy of follower distribution over leaders
        load_probs = loads / max(1, N)
        entropy = -float(np.sum([p * np.log(p) for p in load_probs if p > 0]))

        game_stats = {
            "br_passes_to_nash": passes,
            "nash_equilibrium_reached": converged,
            "strategy_switches": strategy_switches,
            "follower_distribution_entropy": entropy,
            "max_leader_load": int(np.max(loads)),
            "min_leader_load": int(np.min(loads)),
            "leader_loads": loads.tolist(),
        }

        return strategies, game_stats

    def _sample_distinct_population_indices(self, exclude: List[int], count: int) -> List[int]:
        """Samples count distinct indices from the entire population excluding given indices."""
        available = [i for i in range(self.pop_size) if i not in exclude]
        return list(self.rng.choice(available, size=count, replace=False))

    def _crossover(self, target: np.ndarray, mutant: np.ndarray) -> np.ndarray:
        """Standard binomial crossover."""
        trial = target.copy()
        cross_mask = self.rng.random(self.dimension) < self.crossover_rate
        j_rand = self.rng.integers(0, self.dimension)
        cross_mask[j_rand] = True
        trial[cross_mask] = mutant[cross_mask]
        return trial

    def optimize(self) -> OptimizationResult:
        """
        Executes the Hybrid Leader-Crowding Differential Evolution algorithm.
        """
        start_time = time.perf_counter()

        for cb in self.callbacks:
            cb.on_run_start(self)

        self.initialize_population()

        history_best: List[float] = [self.best_fitness]
        history_mean: List[float] = [float(np.mean(self.fitness))]
        history_div: List[float] = [self.calculate_population_diversity()]
        history_entropy: List[float] = []
        history_leader_proportions: List[List[float]] = []
        history_br_passes: List[int] = []
        history_strategy_switches: List[int] = []

        # Notify initial state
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

        while not self.should_terminate(iteration):
            iteration += 1

            # 1. Construction and selection of K leaders
            self.leader_indices, self.follower_indices = self._select_leaders()
            self.leader_qualities = self._compute_leader_qualities()

            # 2. Solve Congestion Game for followers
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

                # Sample 2 distinct random vectors from the population (different from x_i and leader_x)
                r1, r2 = self._sample_distinct_population_indices([pop_idx, leader_idx], 2)

                # Guided mutation formula: v_i = x_i + F_lead * (L_s_i - x_i) + F * (x_r1 - x_r2)
                mutant = (
                    x_i
                    + self.f_lead * (leader_x - x_i)
                    + self.mutation_factor * (self.population[r1] - self.population[r2])
                )
                mutant = self.clip_to_bounds(mutant)

                trial_population[pop_idx] = self._crossover(x_i, mutant)
                trial_fitness[pop_idx] = self.evaluate(trial_population[pop_idx])

            # 4. Generate trial vectors for leaders (explore / exploit)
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
                else:  # 'none'
                    mutant = leader_x.copy()

                mutant = self.clip_to_bounds(mutant)
                trial_population[l_idx] = self._crossover(leader_x, mutant)
                trial_fitness[l_idx] = self.evaluate(trial_population[l_idx])

            # 5. Greedy Selection across all evaluated individuals
            for i in range(self.pop_size):
                if trial_fitness[i] <= self.fitness[i]:
                    self.population[i] = trial_population[i]
                    self.fitness[i] = trial_fitness[i]

                    if trial_fitness[i] < self.best_fitness:
                        self.best_fitness = trial_fitness[i]
                        self.best_solution = trial_population[i].copy()
                        self.best_idx = i

            current_mean = float(np.mean(self.fitness))
            current_div = self.calculate_population_diversity()

            history_best.append(self.best_fitness)
            history_mean.append(current_mean)
            history_div.append(current_div)

            loads = np.asarray(game_stats["leader_loads"], dtype=float)
            proportions = (loads / max(1, self.num_followers)).tolist()
            history_entropy.append(float(game_stats["follower_distribution_entropy"]))
            history_leader_proportions.append(proportions)
            history_br_passes.append(int(game_stats["br_passes_to_nash"]))
            history_strategy_switches.append(int(game_stats["strategy_switches"]))

            step_metrics = {
                "iteration": iteration,
                "evaluations": self.evaluations_count,
                "best_fitness": self.best_fitness,
                "mean_fitness": current_mean,
                "diversity": current_div,
                "leader_prop": {f"k{k}": proportions[k] for k in range(self.num_leaders)},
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
                "leader_selection_mode": self.leader_selection_mode,
                "history_entropy": history_entropy,
                "history_leader_proportions": history_leader_proportions,
                "history_br_passes": history_br_passes,
                "history_strategy_switches": history_strategy_switches,
            },
        )

        for cb in self.callbacks:
            cb.on_run_end(result, self)

        return result
