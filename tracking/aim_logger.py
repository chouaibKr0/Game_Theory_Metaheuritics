"""
Aim tracking integration for metaheuristics.

Provides AimTrackerCallback, an implementation of BaseCallback that streams metrics
and hyperparameters to AimStack (aim).
"""

from typing import Any, Dict, Optional
import numpy as np

from optimizers.base_optimizer import BaseCallback, BaseOptimizer, OptimizationResult

try:
    import aim
    AIM_AVAILABLE = True
except ImportError:
    AIM_AVAILABLE = False


class AimTrackerCallback(BaseCallback):
    """
    Callback that logs optimization progress and parameters to Aim.
    
    Parameters:
        repo: Path or URL to the Aim repository (default: current directory or default aim repo).
        experiment_name: Name of the Aim experiment.
        hparams: Custom hyperparameters dictionary to attach to the Run.
        log_frequency: Number of generations between metric logging (default: 1).
    """

    def __init__(
        self,
        repo: Optional[str] = None,
        experiment_name: Optional[str] = "metaheuristics",
        hparams: Optional[Dict[str, Any]] = None,
        log_frequency: int = 1,
    ):
        self.repo = repo
        self.experiment_name = experiment_name
        self.custom_hparams = hparams or {}
        self.log_frequency = max(1, log_frequency)
        self.run: Optional[Any] = None

    def on_run_start(self, optimizer: BaseOptimizer) -> None:
        if not AIM_AVAILABLE:
            print("[AimTrackerCallback] Warning: 'aim' package is not installed. Tracking skipped.")
            return

        # Initialize Run
        self.run = aim.Run(
            repo=self.repo,
            experiment=self.experiment_name,
        )

        # Build comprehensive hyperparameters
        params = {
            "algorithm": optimizer.__class__.__name__,
            "dimension": optimizer.dimension,
            "pop_size": optimizer.pop_size,
            "max_evals": optimizer.max_evals if optimizer.max_evals != float("inf") else None,
            "max_iters": optimizer.max_iters if optimizer.max_iters != float("inf") else None,
            "seed": optimizer.seed,
            "bounds_lower": optimizer.lower_bounds.tolist(),
            "bounds_upper": optimizer.upper_bounds.tolist(),
        }

        # Optimizer-specific hyperparameters
        if hasattr(optimizer, "strategy"):
            params["strategy"] = optimizer.strategy
        if hasattr(optimizer, "mutation_factor"):
            params["mutation_factor"] = optimizer.mutation_factor
        if hasattr(optimizer, "crossover_rate"):
            params["crossover_rate"] = optimizer.crossover_rate

        # Game-theoretic specific parameters if present
        for attr in ("num_leaders", "alpha", "max_br_passes", "f_lead"):
            if hasattr(optimizer, attr):
                params[attr] = getattr(optimizer, attr)

        # Merge with user custom hparams
        params.update(self.custom_hparams)
        self.run["hparams"] = params

    def on_step_end(self, step: int, metrics: Dict[str, Any], optimizer: BaseOptimizer) -> None:
        if not AIM_AVAILABLE or self.run is None:
            return

        if step % self.log_frequency != 0 and step != optimizer.max_iters:
            return

        # Track each metric in the dictionary
        for metric_name, val in metrics.items():
            if metric_name == "iteration":
                continue

            # Handle scalar values or distributions
            if isinstance(val, (int, float, np.floating, np.integer)):
                self.run.track(
                    float(val),
                    name=metric_name,
                    step=step,
                    context={"subset": "optimization"},
                )
            elif isinstance(val, dict):
                # Nested metrics (e.g. per-leader stats)
                for sub_key, sub_val in val.items():
                    if isinstance(sub_val, (int, float, np.floating, np.integer)):
                        self.run.track(
                            float(sub_val),
                            name=f"{metric_name}_{sub_key}",
                            step=step,
                            context={"subset": "game_dynamics"},
                        )

    def on_run_end(self, result: OptimizationResult, optimizer: BaseOptimizer) -> None:
        if not AIM_AVAILABLE or self.run is None:
            return

        # Record final summary results
        summary = {
            "final_best_fitness": float(result.best_fitness),
            "total_evaluations": int(result.evaluations),
            "total_iterations": int(result.iterations),
            "runtime_seconds": float(result.runtime_seconds),
        }
        if result.extra_metrics:
            summary.update({
                k: float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v
                for k, v in result.extra_metrics.items()
            })

        self.run["results"] = summary
        self.run.close()
        self.run = None
