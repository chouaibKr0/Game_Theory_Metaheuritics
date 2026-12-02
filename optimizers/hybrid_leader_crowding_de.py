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
        pop_size: Total population size NP (NP > num_leaders >= 1).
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
        anneal_congestion: Whether to smoothly decay alpha -> 0 (and optionally K -> 1)
            in the final portion of the budget (default: True).
        anneal_start_frac: Budget fraction at which annealing starts (default: 0.65,
            meaning annealing occurs over the last 35% of the budget).
        anneal_schedule: Decay curve in ('cosine', 'exponential', 'none') (default: 'cosine').
        anneal_leaders: Whether to also slide effective num_leaders K -> 1 during the
            annealing window so all followers converge onto Leader 1 to polish (default: True).
        max_evals: Maximum objective function evaluations.
        max_iters: Maximum generations.
        seed: Random seed.
        callbacks: Optional callbacks (e.g., AimTrackerCallback).
    """

    SUPPORTED_ANNEAL_SCHEDULES = ("cosine", "exponential", "none")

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
        anneal_congestion: bool = True,
        anneal_start_frac: float = 0.65,
        anneal_schedule: str = "exponential",
        anneal_leaders: bool = True,
        anneal_f_lead: bool = True,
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

        if num_leaders < 1:
            raise ValueError(f"num_leaders (K) must be >= 1, got {num_leaders}")
        if num_leaders >= pop_size:
            raise ValueError(f"pop_size ({pop_size}) must be strictly greater than num_leaders ({num_leaders})")
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if max_br_passes < 1:
            raise ValueError(f"max_br_passes must be >= 1, got {max_br_passes}")
        if not (0.0 <= anneal_start_frac < 1.0):
            raise ValueError(f"anneal_start_frac must be in [0, 1), got {anneal_start_frac}")
        if anneal_schedule not in self.SUPPORTED_ANNEAL_SCHEDULES:
            raise ValueError(
                f"Unknown anneal_schedule '{anneal_schedule}'. Supported: {self.SUPPORTED_ANNEAL_SCHEDULES}"
            )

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
        self.anneal_congestion = bool(anneal_congestion)
        self.anneal_start_frac = float(anneal_start_frac)
        self.anneal_schedule = anneal_schedule
        self.anneal_leaders = bool(anneal_leaders)
        self.anneal_f_lead = bool(anneal_f_lead)

        # Space diagonal for distance normalization
        self.space_diagonal = float(np.linalg.norm(self.upper_bounds - self.lower_bounds))
        if self.space_diagonal == 0.0:
            self.space_diagonal = 1.0

        # State tracking for the game
        self.leader_indices: np.ndarray = np.array([], dtype=int)
        self.follower_indices: np.ndarray = np.array([], dtype=int)
        self.strategies: np.ndarray = np.array([], dtype=int)  # s_i in {0, ..., K_eff-1} for each follower
        self.leader_qualities: np.ndarray = np.array([], dtype=float)  # q_k in [1/K_eff, 1]
        self.effective_alpha: float = self.alpha
        self.effective_num_leaders: int = self.num_leaders
        self.effective_f_lead: float = self.f_lead

    def _compute_budget_progress(self, iteration: int) -> float:
        """Returns normalized budget consumption in [0.0, 1.0]."""
        eval_frac = 0.0
        iter_frac = 0.0
        if self.max_evals != float("inf") and self.max_evals > 0:
            eval_frac = self.evaluations_count / float(self.max_evals)
        if self.max_iters != float("inf") and self.max_iters > 0:
            iter_frac = max(0, iteration - 1) / float(self.max_iters)
        return float(min(1.0, max(eval_frac, iter_frac)))

    def _compute_annealing_state(self, iteration: int) -> Tuple[float, float, int]:
        """
        Computes (progress, effective_alpha, effective_num_leaders) and updates effective_f_lead.
        Before anneal_start_frac (default 65% of budget), multiplier gamma = 1.0.
        Over the final 35% of budget, gamma smoothly decays from 1.0 -> 0.0,
        sliding alpha -> 0, K -> 1, and (if anneal_f_lead) f_lead -> max(f_lead, F)
        so the population converges onto Leader 1 to polish the final solution.
        """
        progress = self._compute_budget_progress(iteration)
        if not self.anneal_congestion or self.anneal_schedule == "none":
            self.effective_f_lead = self.f_lead
            return progress, self.alpha, self.num_leaders

        if progress <= self.anneal_start_frac:
            gamma = 1.0
        else:
            tau = min(1.0, (progress - self.anneal_start_frac) / (1.0 - self.anneal_start_frac))
            if self.anneal_schedule == "cosine":
                gamma = 0.5 * (1.0 + float(np.cos(np.pi * tau)))
            else:  # 'exponential'
                # Normalized exponential decay hitting exact 0.0 at tau = 1.0
                decay_k = 6.0
                gamma = (float(np.exp(-decay_k * tau)) - float(np.exp(-decay_k))) / (1.0 - float(np.exp(-decay_k)))
            gamma = max(0.0, min(1.0, gamma))

        eff_alpha = self.alpha * gamma
        if self.anneal_leaders and self.num_leaders > 1:
            eff_k = 1 + int(round((self.num_leaders - 1) * gamma))
            eff_k = max(1, min(self.num_leaders, eff_k))
        else:
            eff_k = self.num_leaders

        if self.anneal_f_lead:
            self.effective_f_lead = self.f_lead + (1.0 - gamma) * max(0.0, self.mutation_factor - self.f_lead)
        else:
            self.effective_f_lead = self.f_lead

        return progress, float(eff_alpha), int(eff_k)

    def _select_leaders(self, effective_num_leaders: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Selects K_eff leaders from the current population based on rank and spatial diversity.
        Returns (leader_indices, follower_indices).
        """
        k_target = self.num_leaders if effective_num_leaders is None else max(1, int(effective_num_leaders))
        # Sort population indices by ascending fitness (minimization)
        sorted_indices = np.argsort(self.fitness)

        if self.leader_selection_mode == "top_k" or k_target == 1:
            leaders = sorted_indices[:k_target]
            followers = sorted_indices[k_target:]
            return leaders, followers

        # Distance-filtered niche selection
        selected_leaders = [sorted_indices[0]]
        remaining_candidates = []

        abs_min_dist = self.min_leader_distance * self.space_diagonal

        for idx in sorted_indices[1:]:
            if len(selected_leaders) < k_target:
                candidate_pos = self.population[idx]
                # Vectorized Euclidean distance against all currently selected leaders
                leader_pos_mat = self.population[selected_leaders]
                min_dist = float(np.min(np.linalg.norm(leader_pos_mat - candidate_pos, axis=1)))
                if min_dist >= abs_min_dist:
                    selected_leaders.append(idx)
                else:
                    remaining_candidates.append(idx)
            else:
                remaining_candidates.append(idx)

        # If strict distance filtering couldn't fill k_target leaders, take next best candidates
        if len(selected_leaders) < k_target:
            needed = k_target - len(selected_leaders)
            selected_leaders.extend(remaining_candidates[:needed])
            remaining_candidates = remaining_candidates[needed:]

        leader_indices = np.array(selected_leaders, dtype=int)
        follower_indices = np.array(remaining_candidates, dtype=int)
        return leader_indices, follower_indices

    def _compute_leader_qualities(self) -> np.ndarray:
        """
        Computes scale-free rank-normalized quality for each active leader k in {0, ..., K_eff-1}.
        Equation (Docs/modeling_draft.md):
            q_k = (K_eff - r_k + 1) / K_eff, where r_k in {1, ..., K_eff} is the rank (1 = best).
        """
        # Rank the active leaders amongst themselves by fitness
        leader_fitness = self.fitness[self.leader_indices]
        intra_ranks = np.argsort(np.argsort(leader_fitness)) + 1  # 1 to K_eff
        K = len(self.leader_indices)
        qualities = (K - intra_ranks + 1.0) / K
        return qualities

    def _solve_congestion_game(
        self,
        prev_strategies: Optional[np.ndarray] = None,
        effective_alpha: Optional[float] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Solves the Follower Leader-Choice Congestion Game via asynchronous Best-Response dynamics.
        
        Game specifications:
        - Players: N = len(follower_indices) followers i in {0, ..., N-1}
        - Strategies: s_i in {0, ..., K-1} (index into self.leader_indices)
        - Payoff: u_i(k, s_-i) = q_k / (1 + alpha_eff * n_k)
          where n_k is load of leader k if player i chooses k.
        """
        N = len(self.follower_indices)
        K = len(self.leader_indices)
        alpha_eff = self.alpha if effective_alpha is None else float(effective_alpha)

        # Initial strategy allocation
        if prev_strategies is not None and len(prev_strategies) == N:
            strategies = np.where(prev_strategies < K, prev_strategies, 0).astype(int)
        else:
            # Cold start: distribute followers proportionally or round-robin
            strategies = np.array([i % K for i in range(N)], dtype=int)

        # Compute initial leader loads n_k
        loads = np.bincount(strategies, minlength=K)

        initial_strategies = strategies.copy()
        passes = 0
        converged = False

        if K == 1:
            strategies.fill(0)
            loads = np.array([N], dtype=int)
            passes = 1
            converged = True
        else:
            while passes < self.max_br_passes and not converged:
                passes += 1
                converged = True
                # Asynchronous update in randomized player order
                player_order = self.rng.permutation(N)

                for i in player_order:
                    current_choice = strategies[i]

                    hypothetical_loads = loads.copy()
                    hypothetical_loads[current_choice] -= 1
                    hypothetical_loads += 1  # Load for any candidate leader k if i joins it

                    # Payoff for each leader choice k
                    payoffs = self.leader_qualities / (1.0 + alpha_eff * hypothetical_loads)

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
            "effective_alpha": alpha_eff,
            "effective_num_leaders": K,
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
        history_effective_alpha: List[float] = []
        history_effective_num_leaders: List[int] = []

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
        last_strategy_by_pop: Optional[np.ndarray] = None

        while not self.should_terminate(iteration):
            iteration += 1

            # 0. Compute annealed alpha(t) and K(t) over final 35% of budget
            _, self.effective_alpha, self.effective_num_leaders = self._compute_annealing_state(iteration)

            # 1. Construction and selection of K_eff leaders
            self.leader_indices, self.follower_indices = self._select_leaders(self.effective_num_leaders)
            self.leader_qualities = self._compute_leader_qualities()

            # 2. Solve Congestion Game for followers
            prev_follower_strats = (
                last_strategy_by_pop[self.follower_indices] if last_strategy_by_pop is not None else None
            )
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

                # Sample 2 distinct random vectors from the population (different from x_i and leader_x)
                r1, r2 = self._sample_distinct_population_indices([pop_idx, leader_idx], 2)

                # Guided mutation formula: v_i = x_i + F_lead_eff * (L_s_i - x_i) + F * (x_r1 - x_r2)
                mutant = (
                    x_i
                    + self.effective_f_lead * (leader_x - x_i)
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
            n_active_followers = max(1, len(self.follower_indices))
            padded_proportions = np.zeros(self.num_leaders, dtype=float)
            padded_proportions[: len(loads)] = loads / n_active_followers
            proportions = padded_proportions.tolist()

            history_entropy.append(float(game_stats["follower_distribution_entropy"]))
            history_leader_proportions.append(proportions)
            history_br_passes.append(int(game_stats["br_passes_to_nash"]))
            history_strategy_switches.append(int(game_stats["strategy_switches"]))
            history_effective_alpha.append(float(self.effective_alpha))
            history_effective_num_leaders.append(int(self.effective_num_leaders))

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
                "anneal_congestion": self.anneal_congestion,
                "anneal_start_frac": self.anneal_start_frac,
                "anneal_schedule": self.anneal_schedule,
                "anneal_leaders": self.anneal_leaders,
                "anneal_f_lead": self.anneal_f_lead,
                "history_entropy": history_entropy,
                "history_leader_proportions": history_leader_proportions,
                "history_br_passes": history_br_passes,
                "history_strategy_switches": history_strategy_switches,
                "history_effective_alpha": history_effective_alpha,
                "history_effective_num_leaders": history_effective_num_leaders,
            },
        )

        for cb in self.callbacks:
            cb.on_run_end(result, self)

        return result
