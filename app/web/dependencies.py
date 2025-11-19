from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from ..core import get_openai_client, settings
from ..services import EvalService, OptimizationState, create_default_optimization_state


# Process-wide singletons (typical FastAPI-style wiring)
eval_service = EvalService(client=get_openai_client(), eval_id=settings.eval_id)
optimization_state = create_default_optimization_state(eval_service=eval_service)


@dataclass
class OptimizationStatus:
    running: bool = False
    last_result: Optional[Dict[str, Any]] = None


optimization_status_state = OptimizationStatus()


def get_eval_service() -> EvalService:
    """
    Return the shared EvalService instance.
    """

    return eval_service


def get_optimization_state() -> OptimizationState:
    """
    Return the shared OptimizationState instance.
    """

    return optimization_state


def get_optimization_status() -> OptimizationStatus:
    """
    Return the shared optimization status holder.
    """

    return optimization_status_state


def set_optimization_status(
    running: bool, result: Optional[Dict[str, Any]] = None
) -> None:
    """
    Update the shared optimization status.
    """

    status = get_optimization_status()
    status.running = running
    if result is not None:
        status.last_result = result
