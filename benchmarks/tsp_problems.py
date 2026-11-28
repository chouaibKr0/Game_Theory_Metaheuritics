"""
Traveling Salesman Problem (TSP) benchmark suite (2nd problem family).

Embeds classic TSPLIB Euclidean-2D instances (`eil51`, `berlin52`, `st70`) with
exact coordinates and known optimal tour lengths so experiments run 100% offline.

Encoding:
    Uses **Random-Key encoding** to map continuous vectors x in [0, 1]^n to
    city permutations via `tour = np.argsort(x)`. This allows standard
    Differential Evolution and HybridLeaderCrowdingDE to optimize TSP tours
    directly in continuous space without problem-specific operators that would
    confound the game-theoretic comparison.
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple
import numpy as np


def _compute_euc2d_distance_matrix(coords: np.ndarray) -> np.ndarray:
    """
    Computes the TSPLIB EUC_2D integer-rounded distance matrix.
    TSPLIB specification: d_ij = int(sqrt((x_i - x_j)^2 + (y_i - y_j)^2) + 0.5).
    """
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    raw_dist = np.sqrt(np.sum(diff ** 2, axis=-1))
    return np.floor(raw_dist + 0.5).astype(float)


@dataclass
class TSPInstance:
    """Represents a TSPLIB Euclidean-2D instance with Random-Key evaluation."""

    name: str
    coords: np.ndarray
    optimal_tour_length: float
    success_gap_threshold: float = 0.25  # 25% relative gap threshold for pure random-key DE
    distance_matrix: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.coords = np.asarray(self.coords, dtype=float)
        if self.coords.ndim != 2 or self.coords.shape[1] != 2:
            raise ValueError(f"Expected (n, 2) coordinates, got {self.coords.shape}")
        self.distance_matrix = _compute_euc2d_distance_matrix(self.coords)

    @property
    def num_cities(self) -> int:
        return len(self.coords)

    def decode_tour(self, x: np.ndarray) -> np.ndarray:
        """Maps a 1D continuous random-key vector x to a city permutation."""
        return np.argsort(x, kind="mergesort")

    def tour_length(self, tour: np.ndarray) -> float:
        """Computes the closed-loop tour length for a city permutation."""
        nxt = np.roll(tour, -1)
        return float(np.sum(self.distance_matrix[tour, nxt]))

    def func(self, x: np.ndarray) -> np.ndarray | float:
        """
        Evaluates a 1D candidate vector or 2D population matrix via Random-Key decoding.
        """
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            return self.tour_length(self.decode_tour(x))
        tours = np.argsort(x, axis=-1, kind="mergesort")
        nxt = np.roll(tours, -1, axis=-1)
        lengths = np.sum(self.distance_matrix[tours, nxt], axis=-1)
        return lengths.astype(float)

    def __call__(self, x: np.ndarray) -> np.ndarray | float:
        return self.func(x)

    def get_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """Returns ([0, ..., 0], [1, ..., 1]) bounds for random-key vectors."""
        low = np.zeros(self.num_cities, dtype=float)
        high = np.ones(self.num_cities, dtype=float)
        return low, high

    def relative_gap(self, length: float) -> float:
        """Returns relative optimality gap: (length - opt) / opt."""
        return (length - self.optimal_tour_length) / self.optimal_tour_length

    def is_success(self, length: float) -> bool:
        """Checks whether tour length is within success_gap_threshold of optimal."""
        return self.relative_gap(length) <= self.success_gap_threshold


# ---------------------------------------------------------------------------
# Embedded TSPLIB EUC_2D Coordinates (x, y)
# ---------------------------------------------------------------------------

_EIL51_COORDS = np.array([
    [37, 52], [49, 49], [52, 64], [20, 26], [40, 30], [21, 47], [17, 63],
    [31, 62], [52, 33], [51, 21], [42, 41], [31, 32], [5, 25], [12, 42],
    [36, 16], [52, 41], [27, 23], [17, 33], [13, 13], [57, 58], [62, 42],
    [42, 57], [16, 57], [8, 52], [7, 38], [27, 68], [30, 48], [43, 67],
    [58, 48], [58, 27], [37, 69], [38, 46], [46, 10], [61, 33], [62, 63],
    [63, 69], [32, 22], [45, 35], [59, 15], [5, 6], [10, 17], [21, 10],
    [5, 64], [30, 15], [39, 10], [32, 39], [25, 32], [25, 55], [48, 28],
    [56, 37], [30, 40],
], dtype=float)

_BERLIN52_COORDS = np.array([
    [565.0, 575.0], [25.0, 185.0], [345.0, 750.0], [945.0, 685.0],
    [845.0, 655.0], [880.0, 660.0], [25.0, 230.0], [525.0, 1000.0],
    [580.0, 1175.0], [650.0, 1130.0], [1605.0, 620.0], [1220.0, 580.0],
    [1465.0, 200.0], [1530.0, 5.0], [845.0, 680.0], [725.0, 370.0],
    [145.0, 665.0], [415.0, 635.0], [510.0, 875.0], [560.0, 365.0],
    [300.0, 465.0], [520.0, 585.0], [480.0, 415.0], [835.0, 625.0],
    [975.0, 580.0], [1215.0, 245.0], [1320.0, 315.0], [1250.0, 400.0],
    [660.0, 180.0], [410.0, 250.0], [420.0, 555.0], [575.0, 665.0],
    [1150.0, 1160.0], [700.0, 580.0], [685.0, 595.0], [685.0, 610.0],
    [770.0, 610.0], [795.0, 645.0], [720.0, 635.0], [760.0, 650.0],
    [475.0, 960.0], [95.0, 260.0], [875.0, 920.0], [700.0, 500.0],
    [555.0, 815.0], [830.0, 485.0], [1170.0, 65.0], [830.0, 610.0],
    [605.0, 625.0], [595.0, 360.0], [1340.0, 725.0], [1740.0, 245.0],
], dtype=float)

_ST70_COORDS = np.array([
    [64, 96], [80, 39], [69, 23], [72, 42], [48, 67], [58, 43], [81, 34],
    [79, 17], [30, 23], [42, 67], [7, 76], [29, 51], [78, 92], [64, 8],
    [95, 57], [57, 91], [40, 35], [68, 40], [92, 34], [62, 1], [28, 43],
    [76, 73], [67, 88], [93, 54], [6, 8], [87, 18], [30, 9], [77, 13],
    [78, 94], [55, 3], [82, 88], [73, 28], [20, 55], [27, 43], [95, 86],
    [67, 99], [48, 83], [75, 81], [8, 19], [20, 18], [54, 38], [63, 36],
    [44, 33], [52, 18], [12, 13], [25, 5], [58, 85], [5, 67], [90, 9],
    [41, 76], [25, 76], [37, 64], [56, 63], [10, 55], [98, 7], [16, 74],
    [89, 60], [48, 82], [81, 76], [29, 60], [17, 22], [5, 45], [79, 70],
    [9, 100], [17, 82], [74, 67], [10, 68], [48, 19], [83, 86], [84, 94],
], dtype=float)


TSP_BENCHMARKS: Dict[str, TSPInstance] = {
    "eil51": TSPInstance(
        name="eil51",
        coords=_EIL51_COORDS,
        optimal_tour_length=426.0,
    ),
    "berlin52": TSPInstance(
        name="berlin52",
        coords=_BERLIN52_COORDS,
        optimal_tour_length=7542.0,
    ),
    "st70": TSPInstance(
        name="st70",
        coords=_ST70_COORDS,
        optimal_tour_length=675.0,
    ),
}


def get_tsp_benchmark(name: str) -> TSPInstance:
    """Retrieves a TSP benchmark instance by name."""
    if name not in TSP_BENCHMARKS:
        raise KeyError(f"Unknown TSP benchmark '{name}'. Available: {list(TSP_BENCHMARKS.keys())}")
    return TSP_BENCHMARKS[name]
