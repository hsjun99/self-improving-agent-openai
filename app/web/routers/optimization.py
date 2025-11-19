from __future__ import annotations

from enum import Enum
from typing import Any, Dict, Optional

from fastapi import APIRouter, BackgroundTasks, Depends
from pydantic import BaseModel

from ..dependencies import (
    get_eval_service,
    get_optimization_state,
    get_optimization_status,
    set_optimization_status,
)
from ...services import (
    EvalService,
    OptimizationState,
    run_gepa_optimization,
    self_evolving_loop,
    self_evolving_loop_with_model_comparison,
)


router = APIRouter(tags=["optimization"])


class EvalInfoResponse(BaseModel):
    eval_id: str


class OptimizationStatusResponse(BaseModel):
    running: bool
    last_result: Optional[Dict[str, Any]] = None


class OptimizationMethod(str, Enum):
    STANDARD = "standard"
    MODEL_COMPARISON = "model_comparison"
    GEPA = "gepa"


class RunOptimizationRequest(BaseModel):
    """
    Payload for the optimization endpoint.
    """

    method: OptimizationMethod = OptimizationMethod.STANDARD
    dry_run: bool = False


@router.post("/evals/create", response_model=EvalInfoResponse)
async def create_eval(
    eval_service: EvalService = Depends(get_eval_service),
) -> EvalInfoResponse:
    """
    Create the eval configuration if it does not exist, and return the Eval ID.
    """
    eval_id = await eval_service.ensure_eval()
    return EvalInfoResponse(eval_id=eval_id)


@router.get("/optimization/status", response_model=OptimizationStatusResponse)
def optimization_status() -> OptimizationStatusResponse:
    """
    Get whether the self-evolving loop is currently running and the last result.
    """
    status = get_optimization_status()
    return OptimizationStatusResponse(
        running=status.running,
        last_result=status.last_result,
    )


async def _run_optimization_background(method: OptimizationMethod) -> None:
    """
    Internal helper executed in a background thread.
    """
    state = get_optimization_state()
    try:
        set_optimization_status(True, None)

        if method == OptimizationMethod.STANDARD:
            await self_evolving_loop(state)
        elif method == OptimizationMethod.MODEL_COMPARISON:
            await self_evolving_loop_with_model_comparison(state)
        elif method == OptimizationMethod.GEPA:
            # GEPA is synchronous in the library, so we run it directly
            # or wrap it if we want to make it async-compatible, but for now
            # it runs in a thread so blocking is "okay" within that thread context
            # if we were using asyncio.to_thread.
            # However, FastAPI BackgroundTasks runs in a threadpool for sync functions
            # and just awaits async functions.
            # Since we are in an async def, we should await async functions.
            # GEPA is sync, so we can run it directly here, but it will block the event loop
            # if this function is awaited by FastAPI.
            # Actually, BackgroundTasks.add_task handles both sync and async.
            # If we make this function async, FastAPI will await it.
            # If we run sync code here, it blocks the loop.
            # So for GEPA, we should probably wrap it in to_thread if we want to be async-pure.
            # But let's keep it simple: run_gepa_optimization is sync.
            import asyncio

            await asyncio.to_thread(run_gepa_optimization, state)

        # Capture a concise snapshot of the resulting state.
        prompt_entry = state.summarization_prompt.current()
        result: Dict[str, Any] = {
            "prompt": prompt_entry.prompt,
            "version": prompt_entry.version,
            "model": prompt_entry.model,
            "method": method.value,
        }
        set_optimization_status(False, result)
    except Exception as exc:  # pragma: no cover - safety net
        set_optimization_status(
            False,
            {
                "error": str(exc),
            },
        )


@router.post("/optimization/run", response_model=OptimizationStatusResponse)
def run_optimization(
    req: RunOptimizationRequest,
    background_tasks: BackgroundTasks,
) -> OptimizationStatusResponse:
    """
    Trigger the self-evolving optimization loop in the background.

    The endpoint returns immediately; progress can be monitored via `/optimization/status`.
    """
    status = get_optimization_status()
    if status.running:
        return OptimizationStatusResponse(
            running=True,
            last_result=status.last_result,
        )

    background_tasks.add_task(_run_optimization_background, req.method)
    return OptimizationStatusResponse(running=True, last_result=None)
