"""
Continuous optimization benchmark test suite.

Includes standard unimodal and multimodal benchmark functions widely used in the metaheuristics literature:
- Sphere (Unimodal, separable, smooth)
- Rosenbrock (Unimodal/valley, non-separable, narrow curved valley)
- Rastrigin (Multimodal, highly deceptive with huge number of local optima)
- Ackley (Multimodal, nearly flat outer region with steep central hole)
- Griewank (Multimodal, widespread local minima with product-linked interactions)
- Schwefel (Multimodal, deceptive with distant local optima)

Each benchmark provides:
- Mathematical definition f(x) (supporting 1D and vectorized 2D numpy arrays)
- Default continuous search domain bounds
- Known global minimum coordinates x* and optimum value f(x*)
- Standard success threshold tolerance (epsilon)
"""

from dataclasses import dataclass
from typing import Callable, Tuple, Optional
import numpy as np


@dataclass
class BenchmarkFunction:
    """Represents a continuous benchmark objective function."""
    name: str
    func: Callable[[np.ndarray], float]
    default_bounds: Tuple[float, float]
    global_optimum_val: float
    global_optimum_pos: Optional[Callable[[int], np.ndarray]] = None
    success_threshold: float = 1e-4

    def __call__(self, x: np.ndarray) -> float:
        return self.func(x)

    def get_bounds(self, dimension: int) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (lower_bounds, upper_bounds) as numpy arrays for given dimension."""
        low = np.full(dimension, self.default_bounds[0], dtype=float)
        high = np.full(dimension, self.default_bounds[1], dtype=float)
        return low, high

    def is_success(self, fitness: float) -> bool:
        """Checks if a fitness value reached within threshold of known global optimum."""
        return abs(fitness - self.global_optimum_val) <= self.success_threshold


# ---------------------------------------------------------
# Benchmark Definitions (Vectorized for 1D or 2D batch inputs)
# ---------------------------------------------------------

def sphere(x: np.ndarray) -> np.ndarray:
    """Sphere function: f(x) = sum(x_i^2)"""
    x = np.asarray(x)
    if x.ndim == 1:
        return float(np.sum(x**2))
    return np.sum(x**2, axis=-1)


def rosenbrock(x: np.ndarray) -> np.ndarray:
    """Rosenbrock function: f(x) = sum(100 * (x_{i+1} - x_i^2)^2 + (1 - x_i)^2)"""
    x = np.asarray(x)
    if x.ndim == 1:
        return float(np.sum(100.0 * (x[1:] - x[:-1]**2)**2 + (1.0 - x[:-1])**2))
    return np.sum(100.0 * (x[:, 1:] - x[:, :-1]**2)**2 + (1.0 - x[:, :-1])**2, axis=-1)


def rastrigin(x: np.ndarray) -> np.ndarray:
    """Rastrigin function: f(x) = 10 * D + sum(x_i^2 - 10 * cos(2 * pi * x_i))"""
    x = np.asarray(x)
    D = x.shape[-1]
    if x.ndim == 1:
        return float(10.0 * D + np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x)))
    return 10.0 * D + np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x), axis=-1)


def ackley(x: np.ndarray) -> np.ndarray:
    """Ackley function: f(x) = -20 * exp(-0.2 * sqrt(1/D * sum(x_i^2))) - exp(1/D * sum(cos(2*pi*x_i))) + 20 + e"""
    x = np.asarray(x)
    D = x.shape[-1]
    a = 20.0
    b = 0.2
    c = 2.0 * np.pi
    if x.ndim == 1:
        sum_sq = np.sum(x**2)
        sum_cos = np.sum(np.cos(c * x))
        term1 = -a * np.exp(-b * np.sqrt(sum_sq / D))
        term2 = -np.exp(sum_cos / D)
        return float(term1 + term2 + a + np.e)
    sum_sq = np.sum(x**2, axis=-1)
    sum_cos = np.sum(np.cos(c * x), axis=-1)
    term1 = -a * np.exp(-b * np.sqrt(sum_sq / D))
    term2 = -np.exp(sum_cos / D)
    return term1 + term2 + a + np.e


def griewank(x: np.ndarray) -> np.ndarray:
    """Griewank function: f(x) = sum(x_i^2 / 4000) - prod(cos(x_i / sqrt(i))) + 1"""
    x = np.asarray(x)
    if x.ndim == 1:
        D = len(x)
        indices = np.sqrt(np.arange(1, D + 1))
        sum_term = np.sum(x**2) / 4000.0
        prod_term = np.prod(np.cos(x / indices))
        return float(sum_term - prod_term + 1.0)
    D = x.shape[-1]
    indices = np.sqrt(np.arange(1, D + 1))
    sum_term = np.sum(x**2, axis=-1) / 4000.0
    prod_term = np.prod(np.cos(x / indices), axis=-1)
    return sum_term - prod_term + 1.0


def schwefel(x: np.ndarray) -> np.ndarray:
    """Schwefel function: f(x) = 418.9829 * D - sum(x_i * sin(sqrt(|x_i|)))"""
    x = np.asarray(x)
    D = x.shape[-1]
    if x.ndim == 1:
        return float(418.9829 * D - np.sum(x * np.sin(np.sqrt(np.abs(x)))))
    return 418.9829 * D - np.sum(x * np.sin(np.sqrt(np.abs(x))), axis=-1)


# Registry of benchmark instances
BENCHMARKS = {
    "Sphere": BenchmarkFunction(
        name="Sphere",
        func=sphere,
        default_bounds=(-5.12, 5.12),
        global_optimum_val=0.0,
        global_optimum_pos=lambda D: np.zeros(D),
        success_threshold=1e-5,
    ),
    "Rosenbrock": BenchmarkFunction(
        name="Rosenbrock",
        func=rosenbrock,
        default_bounds=(-5.0, 5.0),
        global_optimum_val=0.0,
        global_optimum_pos=lambda D: np.ones(D),
        success_threshold=1e-3,
    ),
    "Rastrigin": BenchmarkFunction(
        name="Rastrigin",
        func=rastrigin,
        default_bounds=(-5.12, 5.12),
        global_optimum_val=0.0,
        global_optimum_pos=lambda D: np.zeros(D),
        success_threshold=1e-4,
    ),
    "Ackley": BenchmarkFunction(
        name="Ackley",
        func=ackley,
        default_bounds=(-32.768, 32.768),
        global_optimum_val=0.0,
        global_optimum_pos=lambda D: np.zeros(D),
        success_threshold=1e-4,
    ),
    "Griewank": BenchmarkFunction(
        name="Griewank",
        func=griewank,
        default_bounds=(-600.0, 600.0),
        global_optimum_val=0.0,
        global_optimum_pos=lambda D: np.zeros(D),
        success_threshold=1e-4,
    ),
    "Schwefel": BenchmarkFunction(
        name="Schwefel",
        func=schwefel,
        default_bounds=(-500.0, 500.0),
        global_optimum_val=0.0,
        global_optimum_pos=lambda D: np.full(D, 420.9687),
        success_threshold=1e-3,
    ),
}


def get_benchmark(name: str) -> BenchmarkFunction:
    """Retrieves a benchmark function by name."""
    if name not in BENCHMARKS:
        raise KeyError(f"Unknown benchmark '{name}'. Available: {list(BENCHMARKS.keys())}")
    return BENCHMARKS[name]
