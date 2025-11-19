"""
Service layer for the self-evolving summarization agent.

This package groups:
- EvalService (OpenAI Evals integration)
- OptimizationState and self_evolving_loop (prompt optimization logic)
- GEPA optimization
"""

from .evals import EvalService
from .optimization import (
    AggregateStats,
    BestCandidate,
    OptimizationState,
    create_default_optimization_state,
    load_dataset,
    run_gepa_optimization,
    self_evolving_loop,
    self_evolving_loop_with_model_comparison,
)

__all__ = [
    "EvalService",
    "BestCandidate",
    "AggregateStats",
    "OptimizationState",
    "create_default_optimization_state",
    "load_dataset",
    "self_evolving_loop",
    "self_evolving_loop_with_model_comparison",
    "run_gepa_optimization",
]
