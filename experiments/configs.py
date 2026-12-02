"""
Configurations and hyperparameters for metaheuristics benchmark experiments.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List


@dataclass
class ExperimentConfig:
    """Experiment setup definition."""
    experiment_name: str = "continuous_metaheuristics_study"
    dimensions: List[int] = field(default_factory=lambda: [10, 30])
    num_runs: int = 30  # As mandated by project requirements
    base_seed: int = 1000  # Seeds will be base_seed + run_idx
    max_evals_factor: int = 10000  # max_evals = max_evals_factor * dimension
    pop_size_factor: int = 5  # pop_size = pop_size_factor * dimension (min 40)
    functions: List[str] = field(
        default_factory=lambda: ["Sphere", "Rosenbrock", "Rastrigin", "Ackley", "Griewank"]
    )
    tsp_instances: List[str] = field(
        default_factory=lambda: ["eil51", "berlin52", "st70"]
    )

    # Algorithms to evaluate
    algorithms: Dict[str, Dict[str, Any]] = field(
        default_factory=lambda: {
            "DE_rand_1_bin": {
                "class": "DifferentialEvolution",
                "kwargs": {
                    "strategy": "rand/1/bin",
                    "mutation_factor": 0.8,
                    "crossover_rate": 0.9,
                },
            },
            "DE_best_1_bin": {
                "class": "DifferentialEvolution",
                "kwargs": {
                    "strategy": "best/1/bin",
                    "mutation_factor": 0.7,
                    "crossover_rate": 0.8,
                },
            },
            "DE_current_to_best": {
                "class": "DifferentialEvolution",
                "kwargs": {
                    "strategy": "current-to-best/1/bin",
                    "mutation_factor": 0.7,
                    "crossover_rate": 0.8,
                },
            },
            "HybridDE_alpha_0_2": {
                "class": "HybridLeaderCrowdingDE",
                "kwargs": {
                    "num_leaders": 5,
                    "alpha": 0.2,
                    "f_lead": 0.5,
                    "mutation_factor": 0.7,
                    "crossover_rate": 0.8,
                    "max_br_passes": 10,
                },
            },
            "HybridDE_alpha_0_6": {
                "class": "HybridLeaderCrowdingDE",
                "kwargs": {
                    "num_leaders": 5,
                    "alpha": 0.6,
                    "f_lead": 0.5,
                    "mutation_factor": 0.7,
                    "crossover_rate": 0.8,
                    "max_br_passes": 10,
                },
            },
            "HybridDE_alpha_1_0": {
                "class": "HybridLeaderCrowdingDE",
                "kwargs": {
                    "num_leaders": 5,
                    "alpha": 1.0,
                    "f_lead": 0.5,
                    "mutation_factor": 0.7,
                    "crossover_rate": 0.8,
                    "max_br_passes": 10,
                },
            },
            "HybridDynamicDE_alpha_0_2": {
                "class": "HybridLeaderCrowdingDynamicDE",
                "kwargs": {
                    "num_leaders": 5,
                    "alpha": 0.2,
                    "f_lead": 0.5,
                    "mutation_factor": 0.7,
                    "crossover_rate": 0.8,
                    "max_br_passes": 10,
                    "ema_beta": 0.2,
                },
            },
            "HybridDynamicDE_alpha_0_6": {
                "class": "HybridLeaderCrowdingDynamicDE",
                "kwargs": {
                    "num_leaders": 5,
                    "alpha": 0.6,
                    "f_lead": 0.5,
                    "mutation_factor": 0.7,
                    "crossover_rate": 0.8,
                    "max_br_passes": 10,
                    "ema_beta": 0.2,
                },
            },
            "HybridDynamicDE_alpha_1_0": {
                "class": "HybridLeaderCrowdingDynamicDE",
                "kwargs": {
                    "num_leaders": 5,
                    "alpha": 1.0,
                    "f_lead": 0.5,
                    "mutation_factor": 0.7,
                    "crossover_rate": 0.8,
                    "max_br_passes": 10,
                    "ema_beta": 0.2,
                },
            },
            "HybridNicheDynamicDE_alpha_0_2": {
                "class": "HybridLeaderCrowdingNicheDynamicDE",
                "kwargs": {
                    "num_leaders": 5,
                    "alpha": 0.2,
                    "f_lead": 0.5,
                    "mutation_factor": 0.7,
                    "crossover_rate": 0.8,
                    "max_br_passes": 10,
                    "ema_beta": 0.2,
                },
            },
            "HybridNicheDynamicDE_alpha_0_6": {
                "class": "HybridLeaderCrowdingNicheDynamicDE",
                "kwargs": {
                    "num_leaders": 5,
                    "alpha": 0.6,
                    "f_lead": 0.5,
                    "mutation_factor": 0.7,
                    "crossover_rate": 0.8,
                    "max_br_passes": 10,
                    "ema_beta": 0.2,
                },
            },
            "HybridNicheDynamicDE_alpha_1_0": {
                "class": "HybridLeaderCrowdingNicheDynamicDE",
                "kwargs": {
                    "num_leaders": 5,
                    "alpha": 1.0,
                    "f_lead": 0.5,
                    "mutation_factor": 0.7,
                    "crossover_rate": 0.8,
                    "max_br_passes": 10,
                    "ema_beta": 0.2,
                },
            },
            "HybridDiscreteDE_alpha_0_6": {
                "class": "HybridLeaderCrowdingDiscreteDE",
                "families": ["tsp"],
                "kwargs": {
                    "num_leaders": 5,
                    "alpha": 0.6,
                    "f_lead": 0.5,
                    "crossover_rate": 0.9,
                    "mutation_rate": 0.35,
                    "min_leader_distance": 0.15,
                    "max_br_passes": 10,
                    "quality_mode": "static",
                },
            },
            "HybridDiscreteNicheDynamicDE_alpha_0_6": {
                "class": "HybridLeaderCrowdingDiscreteDE",
                "families": ["tsp"],
                "kwargs": {
                    "num_leaders": 5,
                    "alpha": 0.6,
                    "f_lead": 0.5,
                    "crossover_rate": 0.9,
                    "mutation_rate": 0.35,
                    "min_leader_distance": 0.15,
                    "max_br_passes": 10,
                    "quality_mode": "niche_dynamic",
                    "ema_beta": 0.2,
                },
            },
            "HybridDiscreteControl_Random_K5": {
                "class": "HybridLeaderDiscreteRandomAssignmentDE",
                "families": ["tsp"],
                "kwargs": {
                    "num_leaders": 5,
                    "alpha": 0.0,
                    "f_lead": 0.5,
                    "crossover_rate": 0.9,
                    "mutation_rate": 0.35,
                    "min_leader_distance": 0.15,
                    "max_br_passes": 1,
                    "quality_mode": "static",
                },
            },
            "HybridControl_Random_K5": {
                "class": "HybridLeaderRandomAssignmentDE",
                "kwargs": {
                    "num_leaders": 5,
                    "alpha": 0.0,
                    "f_lead": 0.5,
                    "mutation_factor": 0.7,
                    "crossover_rate": 0.8,
                    "max_br_passes": 1,
                },
            },
            "HybridControl_K1": {
                "class": "HybridLeaderCrowdingDE",
                "kwargs": {
                    "num_leaders": 1,
                    "alpha": 0.6,
                    "f_lead": 0.7,
                    "mutation_factor": 0.7,
                    "crossover_rate": 0.8,
                    "max_br_passes": 1,
                },
            },
        }
    )
