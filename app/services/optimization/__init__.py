"""
Optimization workflows and related state.
"""

from .data import load_dataset
from .gepa import run_gepa_optimization
from .loops import self_evolving_loop, self_evolving_loop_with_model_comparison
from .state import (
    AggregateStats,
    BestCandidate,
    OptimizationState,
    create_default_optimization_state,
)

__all__ = [
    "AggregateStats",
    "BestCandidate",
    "OptimizationState",
    "create_default_optimization_state",
    "load_dataset",
    "run_gepa_optimization",
    "self_evolving_loop",
    "self_evolving_loop_with_model_comparison",
]
