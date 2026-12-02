"""
Hybrid Leader-Crowding Discrete Differential Evolution / Memetic Congestion Game.

Designed for permutation-based combinatorial optimization (e.g., TSP) where
continuous Random-Key vector arithmetic destroys contiguous subtours and
Euclidean distance filtering ignores cyclic/reversal tour symmetries.

White-box architectural alignment with HybridLeaderCrowdingDE:
1. Niche Leader Selection: Replaces Euclidean distance filtering in [0, 1]^n with
   permutation-invariant normalized undirected edge dissimilarity:
       d_edge(pi_a, pi_b) = 1 - |E(pi_a) cap E(pi_b)| / n in [0, 1]
2. Congestion Game: Followers play the exact same singleton congestion game
   (with 65%-100% cosine annealing alpha -> 0, K -> 1) to choose WHICH elite
   leader pi_{L_s_i} to recombine with. Supports 'static', 'dynamic' (anchored EMA),
   and 'niche_dynamic' (edge-niche inherited EMA) quality modes.
3. Game-Driven Discrete Crossover (Primary Operator): Replaces continuous vector
   mutation with Enhanced Edge Recombination Crossover (ERX) between follower pi_i
   and congestion-game-chosen leader pi_{L_s_i}, preserving shared subtours.
4. Discrete Perturbation (Mutation): Applies topological inversion (random 2-opt
   segment reversal) or short-segment relocation (Or-opt move), forcing perturbation
   if ERX produces an edge-identical clone so no budget is wasted on duplicates.
5. Greedy 1-to-1 Selection: Identical elitist replacement per population slot.
"""

from collections import Counter
from typing import Callable, Dict, List, Optional, Tuple, Any
import time
import numpy as np

from optimizers.base_optimizer import BaseCallback, OptimizationResult
from optimizers.hybrid_leader_crowding_niche_dynamic_de import HybridLeaderCrowdingNicheDynamicDE


class HybridLeaderCrowdingDiscreteDE(HybridLeaderCrowdingNicheDynamicDE):
    """
    Discrete Congestion-Game Hybrid Optimizer for permutation problems (TSP).

    Maintains compatibility with Random-Key objective wrappers (such as TSPInstance)
    by storing canonical random-key encodings x[tour] = (pos + 0.5) / n in
    self.population while executing all selection, distance filtering, crossover,
    and mutation directly in permutation space.

    Parameters:
        min_leader_distance: Minimum normalized edge dissimilarity in [0, 1] between
            selected leaders (default: 0.15).
        crossover_rate: Probability of applying ERX with assigned leader (default: 0.9).
        mutation_rate: Probability of applying discrete inversion/relocation mutation
            after crossover (default: 0.35; always applied if trial is an edge-clone).
        f_lead: Tie-breaking preference probability toward edges from the assigned
            leader during ERX when neighbor degrees are equal (default: 0.5).
        quality_mode: Leader quality mechanism in ('static', 'dynamic', 'niche_dynamic')
            (default: 'static').
    """

    SUPPORTED_QUALITY_MODES = ("static", "dynamic", "niche_dynamic")

    def __init__(
        self,
        objective_func: Callable[[np.ndarray], float],
        bounds: Tuple[np.ndarray, np.ndarray],
        pop_size: int = 50,
        num_leaders: int = 5,
        alpha: float = 0.6,
        max_br_passes: int = 10,
        f_lead: float = 0.5,
        mutation_factor: float = 0.35,
        crossover_rate: float = 0.9,
        mutation_rate: Optional[float] = None,
        leader_selection_mode: str = "distance_filtered",
        min_leader_distance: float = 0.15,
        leader_mutation_mode: str = "current_to_best",
        anneal_congestion: bool = True,
        anneal_start_frac: float = 0.65,
        anneal_schedule: str = "exponential",
        anneal_leaders: bool = True,
        anneal_f_lead: bool = False,
        quality_mode: str = "static",
        ema_beta: float = 0.2,
        quality_floor: float = 1e-6,
        niche_match_radius: Optional[float] = None,
        max_evals: Optional[int] = None,
        max_iters: Optional[int] = 1000,
        seed: Optional[int] = None,
        callbacks: Optional[List[BaseCallback]] = None,
    ):
        if quality_mode not in self.SUPPORTED_QUALITY_MODES:
            raise ValueError(
                f"Unknown quality_mode '{quality_mode}'. Supported: {self.SUPPORTED_QUALITY_MODES}"
            )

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
            niche_match_radius=niche_match_radius,
            max_evals=max_evals,
            max_iters=max_iters,
            seed=seed,
            callbacks=callbacks,
        )

        self.quality_mode = quality_mode
        self.mutation_rate = float(mutation_factor if mutation_rate is None else mutation_rate)
        self.tours: np.ndarray = np.empty((self.pop_size, self.dimension), dtype=int)
        self._tour_edge_sets: List[frozenset[int]] = []
        self._canonical_ranks = (np.arange(self.dimension, dtype=float) + 0.5) / max(1, self.dimension)

    def _encode_tour(self, tour: np.ndarray) -> np.ndarray:
        """Encodes a city permutation into canonical random-key vector x such that argsort(x) == tour."""
        keys = np.empty(self.dimension, dtype=float)
        keys[tour] = self._canonical_ranks
        return keys

    def _tour_edges(self, tour: np.ndarray) -> frozenset[int]:
        """Returns undirected edges of a closed tour as canonical integer IDs min(u,v)*n + max(u,v)."""
        n = self.dimension
        nxt = np.roll(tour, -1)
        u = np.minimum(tour, nxt)
        v = np.maximum(tour, nxt)
        return frozenset((u * n + v).tolist())

    def _edge_distance_sets(self, edges_a: frozenset[int], edges_b: frozenset[int]) -> float:
        """Normalized undirected edge dissimilarity in [0, 1]."""
        return 1.0 - len(edges_a & edges_b) / max(1, self.dimension)

    def initialize_population(self) -> None:
        """Initializes random tours and canonical random-key vectors."""
        super().initialize_population()
        self.tours = np.argsort(self.population, axis=-1, kind="mergesort")
        self._tour_edge_sets = [self._tour_edges(self.tours[i]) for i in range(self.pop_size)]
        for i in range(self.pop_size):
            self.population[i] = self._encode_tour(self.tours[i])
        self.best_solution = self._encode_tour(self.tours[self.best_idx])

    def calculate_population_diversity(self) -> float:
        """
        Exact mean pairwise undirected edge dissimilarity across the population in [0, 1].
        Computed in O(NP * n) time using edge occurrence counts.
        """
        if not self._tour_edge_sets or self.pop_size < 2:
            return 0.0
        edge_counts: Counter[int] = Counter()
        for es in self._tour_edge_sets:
            edge_counts.update(es)
        overlap_sum = sum(c * (c - 1) for c in edge_counts.values())
        denom = self.dimension * self.pop_size * (self.pop_size - 1)
        return float(max(0.0, 1.0 - overlap_sum / max(1, denom)))

    def _select_leaders(self, effective_num_leaders: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Selects K_eff leaders via fitness rank + undirected edge dissimilarity filtering."""
        k_target = self.num_leaders if effective_num_leaders is None else max(1, int(effective_num_leaders))
        sorted_indices = np.argsort(self.fitness)

        if self.leader_selection_mode == "top_k" or k_target == 1:
            return sorted_indices[:k_target], sorted_indices[k_target:]

        selected_leaders = [int(sorted_indices[0])]
        remaining_candidates: List[int] = []

        for idx_raw in sorted_indices[1:]:
            idx = int(idx_raw)
            if len(selected_leaders) < k_target:
                cand_edges = self._tour_edge_sets[idx]
                min_edge_dist = min(
                    self._edge_distance_sets(cand_edges, self._tour_edge_sets[l_idx])
                    for l_idx in selected_leaders
                )
                if min_edge_dist >= self.min_leader_distance:
                    selected_leaders.append(idx)
                else:
                    remaining_candidates.append(idx)
            else:
                remaining_candidates.append(idx)

        if len(selected_leaders) < k_target:
            needed = k_target - len(selected_leaders)
            selected_leaders.extend(remaining_candidates[:needed])
            remaining_candidates = remaining_candidates[needed:]

        return np.array(selected_leaders, dtype=int), np.array(remaining_candidates, dtype=int)

    def _compute_leader_distance_matrix(
        self, curr_indices: np.ndarray, prev_edge_sets: List[frozenset[int]]
    ) -> np.ndarray:
        """Computes pairwise normalized edge dissimilarity (k_eff, k_prev) for niche matching."""
        k_eff = len(curr_indices)
        k_prev = len(prev_edge_sets)
        dist_mat = np.zeros((k_eff, k_prev), dtype=float)
        for k, pop_idx in enumerate(curr_indices):
            es_curr = self._tour_edge_sets[int(pop_idx)]
            for j, es_prev in enumerate(prev_edge_sets):
                dist_mat[k, j] = self._edge_distance_sets(es_curr, es_prev)
        return dist_mat

    def _edge_recombination_crossover(
        self, follower_tour: np.ndarray, leader_tour: np.ndarray
    ) -> Tuple[np.ndarray, int]:
        """
        Enhanced Edge Recombination Crossover (ERX) combining follower and elite leader.
        Prioritizes edges shared by both parents, then minimum remaining neighbor degree,
        with tie-breaking biased toward leader edges (controlled by f_lead).
        Returns (child_tour, common_edges_inherited_count).
        """
        n = self.dimension
        adj: List[set[int]] = [set() for _ in range(n)]
        leader_adj: List[set[int]] = [set() for _ in range(n)]
        common_adj: List[set[int]] = [set() for _ in range(n)]

        f_list = follower_tour.tolist()
        l_list = leader_tour.tolist()

        for i in range(n):
            c_f = f_list[i]
            n1_f = f_list[i - 1]
            n2_f = f_list[(i + 1) % n]
            adj[c_f].add(n1_f)
            adj[c_f].add(n2_f)

            c_l = l_list[i]
            n1_l = l_list[i - 1]
            n2_l = l_list[(i + 1) % n]
            leader_adj[c_l].add(n1_l)
            leader_adj[c_l].add(n2_l)

        for c in range(n):
            common = adj[c] & leader_adj[c]
            if common:
                common_adj[c] = common
            adj[c].update(leader_adj[c])

        unvisited = set(range(n))
        # Choose starting city (prefer leader's start with prob f_lead to reduce bias)
        curr = int(l_list[0]) if self.rng.random() < self.f_lead else int(f_list[0])

        child = np.empty(n, dtype=int)
        child[0] = curr
        unvisited.remove(curr)
        common_used = 0

        for pos in range(1, n):
            # Remove curr from all remaining adjacency sets
            for nb in adj[curr]:
                adj[nb].discard(curr)
                common_adj[nb].discard(curr)

            c_common = common_adj[curr]
            if c_common:
                if len(c_common) == 1:
                    nxt = next(iter(c_common))
                else:
                    # Pick common neighbor with fewer remaining edges
                    c_list = list(c_common)
                    d0, d1 = len(adj[c_list[0]]), len(adj[c_list[1]])
                    if d0 < d1:
                        nxt = c_list[0]
                    elif d1 < d0:
                        nxt = c_list[1]
                    else:
                        nxt = c_list[int(self.rng.integers(0, 2))]
                common_used += 1
            elif adj[curr]:
                candidates = list(adj[curr])
                min_deg = min(len(adj[nb]) for nb in candidates)
                tied = [nb for nb in candidates if len(adj[nb]) == min_deg]
                if len(tied) == 1:
                    nxt = tied[0]
                else:
                    leader_tied = [nb for nb in tied if nb in leader_adj[curr]]
                    if leader_tied and len(leader_tied) < len(tied) and self.rng.random() < self.f_lead:
                        nxt = leader_tied[int(self.rng.integers(0, len(leader_tied)))]
                    else:
                        nxt = tied[int(self.rng.integers(0, len(tied)))]
            else:
                # Dead end: jump to a random unvisited city
                rem = list(unvisited)
                nxt = rem[int(self.rng.integers(0, len(rem)))]

            curr = nxt
            child[pos] = curr
            unvisited.remove(curr)

        return child, common_used

    def _mutate_tour(self, tour: np.ndarray) -> np.ndarray:
        """
        Topological discrete mutation without peeking at distance matrices:
          - 75%: Random segment inversion (2-opt perturbation), avoiding full-tour reversal.
          - 25%: Short segment relocation (Or-opt shift of 1..3 consecutive cities).
        """
        n = self.dimension
        mutated = tour.copy()
        if n < 4:
            i, j = self.rng.choice(n, size=2, replace=False)
            mutated[i], mutated[j] = mutated[j], mutated[i]
            return mutated

        if self.rng.random() < 0.75:
            # Segment inversion: ensure 1 <= j - i <= n - 2 so edges actually change
            i = int(self.rng.integers(0, n - 1))
            j = int(self.rng.integers(i + 1, n))
            if i == 0 and j == n - 1:
                j -= 1
            mutated[i : j + 1] = mutated[i : j + 1][::-1]
        else:
            # Short segment relocation (length 1..3)
            seg_len = int(self.rng.integers(1, min(4, n - 1)))
            start = int(self.rng.integers(0, n - seg_len + 1))
            segment = mutated[start : start + seg_len]
            remainder = np.concatenate((mutated[:start], mutated[start + seg_len :]))
            insert_pos = int(self.rng.integers(0, len(remainder) + 1))
            if insert_pos == start:
                insert_pos = (insert_pos + 1) % (len(remainder) + 1)
            mutated = np.concatenate((remainder[:insert_pos], segment, remainder[insert_pos:]))

        return mutated

    def _prepare_discrete_qualities(
        self,
        iteration: int,
        prev_leader_edge_sets: Optional[List[frozenset[int]]],
        prev_leader_indices: Optional[np.ndarray],
        prev_leader_emas: Optional[np.ndarray],
    ) -> np.ndarray:
        """Computes leader qualities according to self.quality_mode."""
        static_qualities = self._compute_leader_qualities()
        k_eff = len(self.leader_indices)
        self._old_to_new_slot = {}

        if self.quality_mode == "static":
            self._last_match_stats = {
                "niche_spatial_matches": 0,
                "niche_identity_matches": 0,
                "niche_fresh_starts": k_eff,
            }
            return static_qualities

        if self.quality_mode == "dynamic":
            self._last_match_stats = {
                "niche_spatial_matches": 0,
                "niche_identity_matches": 0,
                "niche_fresh_starts": 0,
            }
            return static_qualities * (1.0 + self.ema_scores[:k_eff])

        # 'niche_dynamic': match by edge dissimilarity <= niche_match_radius OR same leader index
        new_emas = np.zeros(k_eff, dtype=float)
        if iteration == 1 or prev_leader_edge_sets is None or prev_leader_emas is None:
            self._last_match_stats = {
                "niche_spatial_matches": 0,
                "niche_identity_matches": 0,
                "niche_fresh_starts": k_eff,
            }
        else:
            dist_mat = self._compute_leader_distance_matrix(self.leader_indices, prev_leader_edge_sets)
            k_prev = len(prev_leader_emas)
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
                    new_emas[k] = prev_leader_emas[j]
                    spatial_matches += 1

            identity_matches = 0
            if prev_leader_indices is not None:
                prev_idx_to_slot = {int(idx): j for j, idx in enumerate(prev_leader_indices)}
                for k in range(k_eff):
                    if k in matched_curr:
                        continue
                    j = prev_idx_to_slot.get(int(self.leader_indices[k]))
                    if j is not None and j not in matched_prev:
                        matched_curr[k] = j
                        matched_prev.add(j)
                        new_emas[k] = prev_leader_emas[j]
                        identity_matches += 1

            self._old_to_new_slot = {j: k for k, j in matched_curr.items()}
            self._last_match_stats = {
                "niche_spatial_matches": spatial_matches,
                "niche_identity_matches": identity_matches,
                "niche_fresh_starts": k_eff - len(matched_curr),
            }

        self.ema_scores[:k_eff] = new_emas
        if k_eff < self.num_leaders:
            self.ema_scores[k_eff:] = 0.0

        return static_qualities * (1.0 + self.ema_scores[:k_eff])

    def optimize(self) -> OptimizationResult:
        """Executes Discrete Congestion-Game Hybrid optimization."""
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
        history_effective_alpha: List[float] = []
        history_effective_num_leaders: List[int] = []
        history_erx_common_edges: List[float] = []
        history_duplicate_avoided: List[int] = []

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
        prev_leader_edge_sets: Optional[List[frozenset[int]]] = None
        prev_leader_indices: Optional[np.ndarray] = None
        prev_leader_emas: Optional[np.ndarray] = None

        while not self.should_terminate(iteration):
            iteration += 1

            # 0. Anneal alpha -> 0 and K -> 1 over last 35% of budget
            _, self.effective_alpha, self.effective_num_leaders = self._compute_annealing_state(iteration)

            # 1. Edge-dissimilarity filtered leaders and quality computation
            self.leader_indices, self.follower_indices = self._select_leaders(self.effective_num_leaders)
            self.leader_qualities = self._prepare_discrete_qualities(
                iteration, prev_leader_edge_sets, prev_leader_indices, prev_leader_emas
            )

            # 2. Solve Congestion Game to assign each follower an elite parent leader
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

            trial_tours = self.tours.copy()
            trial_edge_sets = list(self._tour_edge_sets)
            trial_keys = self.population.copy()
            trial_fitness = np.full(self.pop_size, float("inf"))

            erx_common_counts: List[int] = []
            duplicate_avoided = 0

            # 3. Follower discrete recombination (ERX with congestion-game leader) + mutation
            for f_idx, pop_idx in enumerate(self.follower_indices):
                if self.evaluations_count >= self.max_evals:
                    break

                follower_tour = self.tours[pop_idx]
                leader_idx = int(self.leader_indices[self.strategies[f_idx]])
                leader_tour = self.tours[leader_idx]

                if self.rng.random() < self.crossover_rate:
                    child_tour, common_used = self._edge_recombination_crossover(follower_tour, leader_tour)
                    erx_common_counts.append(common_used)
                else:
                    child_tour = follower_tour.copy()

                child_edges = self._tour_edges(child_tour)
                is_clone = (
                    child_edges == self._tour_edge_sets[pop_idx]
                    or child_edges == self._tour_edge_sets[leader_idx]
                )
                if is_clone:
                    duplicate_avoided += 1

                if is_clone or self.rng.random() < self.mutation_rate:
                    child_tour = self._mutate_tour(child_tour)
                    child_edges = self._tour_edges(child_tour)

                child_keys = self._encode_tour(child_tour)
                trial_tours[pop_idx] = child_tour
                trial_edge_sets[pop_idx] = child_edges
                trial_keys[pop_idx] = child_keys
                trial_fitness[pop_idx] = self.evaluate(child_keys)

            # 4. Leader discrete refinement (recombine with global best + perturbation)
            best_tour = self.tours[self.best_idx]
            for l_rank, l_idx_raw in enumerate(self.leader_indices):
                if self.evaluations_count >= self.max_evals:
                    break

                l_idx = int(l_idx_raw)
                leader_tour = self.tours[l_idx]

                if l_idx != self.best_idx and self.rng.random() < self.crossover_rate:
                    child_tour, common_used = self._edge_recombination_crossover(leader_tour, best_tour)
                    erx_common_counts.append(common_used)
                    child_edges = self._tour_edges(child_tour)
                    is_clone = (
                        child_edges == self._tour_edge_sets[l_idx]
                        or child_edges == self._tour_edge_sets[self.best_idx]
                    )
                    if is_clone:
                        duplicate_avoided += 1
                    if is_clone or self.rng.random() < self.mutation_rate:
                        child_tour = self._mutate_tour(child_tour)
                        child_edges = self._tour_edges(child_tour)
                else:
                    child_tour = self._mutate_tour(leader_tour)
                    child_edges = self._tour_edges(child_tour)

                child_keys = self._encode_tour(child_tour)
                trial_tours[l_idx] = child_tour
                trial_edge_sets[l_idx] = child_edges
                trial_keys[l_idx] = child_keys
                trial_fitness[l_idx] = self.evaluate(child_keys)

            # 5. Greedy 1-to-1 selection
            n_active_followers = len(self.follower_indices)
            follower_improved = np.zeros(n_active_followers, dtype=bool)
            follower_lookup = {int(pop_idx): f_idx for f_idx, pop_idx in enumerate(self.follower_indices)}

            for i in range(self.pop_size):
                if trial_fitness[i] <= self.fitness[i]:
                    if i in follower_lookup:
                        follower_improved[follower_lookup[i]] = True

                    self.tours[i] = trial_tours[i]
                    self._tour_edge_sets[i] = trial_edge_sets[i]
                    self.population[i] = trial_keys[i]
                    self.fitness[i] = trial_fitness[i]

                    if trial_fitness[i] < self.best_fitness:
                        self.best_fitness = trial_fitness[i]
                        self.best_solution = trial_keys[i].copy()
                        self.best_idx = i

            # 6. Update dynamic qualities if applicable
            if self.quality_mode in ("dynamic", "niche_dynamic"):
                super(HybridLeaderCrowdingNicheDynamicDE, self)._update_dynamic_qualities(follower_improved)
                k_eff = len(self.leader_indices)
                prev_leader_indices = self.leader_indices.copy()
                prev_leader_edge_sets = [self._tour_edge_sets[int(idx)] for idx in self.leader_indices]
                prev_leader_emas = self.ema_scores[:k_eff].copy()

            current_mean = float(np.mean(self.fitness))
            current_div = self.calculate_population_diversity()

            loads = np.asarray(game_stats["leader_loads"], dtype=float)
            padded_proportions = np.zeros(self.num_leaders, dtype=float)
            padded_proportions[: len(loads)] = loads / max(1, n_active_followers)
            proportions = padded_proportions.tolist()

            padded_qualities = np.zeros(self.num_leaders, dtype=float)
            padded_qualities[: len(self.leader_qualities)] = self.leader_qualities
            qualities_snapshot = padded_qualities.tolist()

            mean_common_edges = float(np.mean(erx_common_counts)) if erx_common_counts else 0.0

            history_best.append(self.best_fitness)
            history_mean.append(current_mean)
            history_div.append(current_div)
            history_entropy.append(float(game_stats["follower_distribution_entropy"]))
            history_leader_proportions.append(proportions)
            history_leader_qualities.append(qualities_snapshot)
            history_br_passes.append(int(game_stats["br_passes_to_nash"]))
            history_strategy_switches.append(int(game_stats["strategy_switches"]))
            history_effective_alpha.append(float(self.effective_alpha))
            history_effective_num_leaders.append(int(self.effective_num_leaders))
            history_erx_common_edges.append(mean_common_edges)
            history_duplicate_avoided.append(duplicate_avoided)

            step_metrics = {
                "iteration": iteration,
                "evaluations": self.evaluations_count,
                "best_fitness": self.best_fitness,
                "mean_fitness": current_mean,
                "diversity": current_div,
                "mean_erx_common_edges": mean_common_edges,
                "duplicate_avoided": duplicate_avoided,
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
                "crossover_rate": self.crossover_rate,
                "mutation_rate": self.mutation_rate,
                "quality_mode": self.quality_mode,
                "leader_selection_mode": self.leader_selection_mode,
                "min_leader_distance": self.min_leader_distance,
                "anneal_congestion": self.anneal_congestion,
                "anneal_start_frac": self.anneal_start_frac,
                "anneal_schedule": self.anneal_schedule,
                "anneal_leaders": self.anneal_leaders,
                "history_entropy": history_entropy,
                "history_leader_proportions": history_leader_proportions,
                "history_leader_qualities": history_leader_qualities,
                "history_br_passes": history_br_passes,
                "history_strategy_switches": history_strategy_switches,
                "history_effective_alpha": history_effective_alpha,
                "history_effective_num_leaders": history_effective_num_leaders,
                "history_erx_common_edges": history_erx_common_edges,
                "history_duplicate_avoided": history_duplicate_avoided,
            },
        )

        for cb in self.callbacks:
            cb.on_run_end(result, self)

        return result
