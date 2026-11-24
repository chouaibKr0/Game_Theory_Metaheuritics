"""
Base Optimizer module.

Defines the abstract base class and common data structures for continuous metaheuristics.
Includes extensible callback mechanisms for experiment tracking (e.g., Aim / AimStack).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple, Any
import time
import numpy as np


@dataclass
class OptimizationResult:
    """Stores the summary and history of an optimization run."""
    best_solution: np.ndarray
    best_fitness: float
    history_best_fitness: List[float] = field(default_factory=list)
    history_mean_fitness: List[float] = field(default_factory=list)
    history_diversity: List[float] = field(default_factory=list)
    evaluations: int = 0
    iterations: int = 0
    runtime_seconds: float = 0.0
    extra_metrics: Dict[str, Any] = field(default_factory=dict)


class BaseCallback:
    """
    Base class for optimization callbacks.
    Enables loose coupling with tracking systems like Aim (aimstack), Wandb, CSV loggers, etc.
    """
    def on_run_start(self, optimizer: "BaseOptimizer") -> None:
        """Called when optimization run starts."""
        pass

    def on_step_end(self, step: int, metrics: Dict[str, Any], optimizer: "BaseOptimizer") -> None:
        """Called at the end of each generation / iteration."""
        pass

    def on_run_end(self, result: OptimizationResult, optimizer: "BaseOptimizer") -> None:
        """Called when optimization completes."""
        pass


class BaseOptimizer(ABC):
    """
    Abstract Base Class for population-based metaheuristic optimizers.
    
    Attributes:
        objective_func: Callable taking a 1D or 2D numpy array and returning float/1D array.
        bounds: Tuple of (lower_bounds, upper_bounds), each as 1D np.ndarray or array-like.
        dimension: Problem dimension D.
        pop_size: Number of individuals in the population (NP).
        max_evals: Maximum number of objective function evaluations allowed.
        max_iters: Maximum number of generations / iterations.
        seed: Random seed for reproducibility.
        callbacks: List of BaseCallback instances for metric tracking / logging.
    """

    def __init__(
        self,
        objective_func: Callable[[np.ndarray], float],
        bounds: Tuple[np.ndarray, np.ndarray],
        pop_size: int = 50,
        max_evals: Optional[int] = None,
        max_iters: Optional[int] = 1000,
        seed: Optional[int] = None,
        callbacks: Optional[List[BaseCallback]] = None,
    ):
        self.objective_func = objective_func
        self.lower_bounds = np.asarray(bounds[0], dtype=float)
        self.upper_bounds = np.asarray(bounds[1], dtype=float)
        
        if self.lower_bounds.shape != self.upper_bounds.shape:
            raise ValueError(
                f"Bounds dimension mismatch: lower {self.lower_bounds.shape} vs upper {self.upper_bounds.shape}"
            )
        
        self.dimension = len(self.lower_bounds)
        self.pop_size = pop_size
        self.max_evals = max_evals if max_evals is not None else float("inf")
        self.max_iters = max_iters if max_iters is not None else float("inf")
        
        if self.max_evals == float("inf") and self.max_iters == float("inf"):
            raise ValueError("At least one termination criterion (max_evals or max_iters) must be specified.")
            
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.callbacks = callbacks or []

        # Internal state
        self.population: Optional[np.ndarray] = None
        self.fitness: Optional[np.ndarray] = None
        self.evaluations_count: int = 0
        self.best_idx: int = -1
        self.best_solution: Optional[np.ndarray] = None
        self.best_fitness: float = float("inf")

    def evaluate(self, candidate: np.ndarray) -> float:
        """
        Evaluate a single candidate solution with accounting of evaluations.
        """
        fitness = float(self.objective_func(candidate))
        self.evaluations_count += 1
        return fitness

    def evaluate_batch(self, population: np.ndarray) -> np.ndarray:
        """
        Evaluate a batch / entire population of candidate solutions.
        Supports vectorised objective functions or falls back to looping.
        """
        try:
            # Check if objective accepts full 2D matrix
            fitness = self.objective_func(population)
            fitness = np.asarray(fitness, dtype=float).ravel()
            if len(fitness) != len(population):
                raise ValueError("Objective output length does not match population size.")
            self.evaluations_count += len(population)
            return fitness
        except Exception:
            # Fallback to row-by-row evaluation
            fits = [self.evaluate(ind) for ind in population]
            return np.array(fits, dtype=float)

    def initialize_population(self) -> None:
        """
        Uniformly sample the initial population within the search space bounds.
        """
        self.population = self.rng.uniform(
            self.lower_bounds,
            self.upper_bounds,
            size=(self.pop_size, self.dimension),
        )
        self.fitness = self.evaluate_batch(self.population)
        self.best_idx = int(np.argmin(self.fitness))
        self.best_solution = self.population[self.best_idx].copy()
        self.best_fitness = float(self.fitness[self.best_idx])

    def clip_to_bounds(self, pop: np.ndarray) -> np.ndarray:
        """Clips solutions to remain strictly within boundary constraints."""
        return np.clip(pop, self.lower_bounds, self.upper_bounds)

    def calculate_population_diversity(self) -> float:
        """
        Calculates population diversity as the average Euclidean distance
        of individuals to the population centroid.
        """
        if self.population is None or len(self.population) == 0:
            return 0.0
        centroid = np.mean(self.population, axis=0)
        distances = np.linalg.norm(self.population - centroid, axis=1)
        return float(np.mean(distances))

    def should_terminate(self, iteration: int) -> bool:
        """Checks termination conditions."""
        return (self.evaluations_count >= self.max_evals) or (iteration >= self.max_iters)

    def _trigger_callbacks_step(self, step: int, metrics: Dict[str, Any]) -> None:
        """Helper to invoke step callbacks."""
        for cb in self.callbacks:
            cb.on_step_end(step, metrics, self)

    @abstractmethod
    def optimize(self) -> OptimizationResult:
        """
        Executes the optimization loop and returns the result.
        Must be implemented by concrete metaheuristic classes.
        """
        pass
