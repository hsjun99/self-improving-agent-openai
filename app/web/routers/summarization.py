from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ..dependencies import get_optimization_state
from ...services import OptimizationState


router = APIRouter(tags=["summarization"])


class SummarizeRequest(BaseModel):
    section: str = Field(..., min_length=1, description="The text section to summarize")


class SummarizeResponse(BaseModel):
    summary: str
    model: str
    prompt_version: int
    prompt_snippet: str


class PromptInfoResponse(BaseModel):
    version: int
    model: str
    prompt: str


@router.post("/summarize", response_model=SummarizeResponse)
async def summarize(
    req: SummarizeRequest,
    state: OptimizationState = Depends(get_optimization_state),
) -> SummarizeResponse:
    """
    Summarize a section using the current best prompt.

    Request body should be JSON with a "section" field:
    ```json
    {
      "section": "Your text to summarize here"
    }
    ```
    """
    if not req.section or not req.section.strip():
        raise HTTPException(
            status_code=400, detail="The 'section' field cannot be empty"
        )

    prompt_entry = state.summarization_prompt.current()
    agent = state.make_summarization_agent(prompt_entry)
    summary = await agent.run(req.section)

    return SummarizeResponse(
        summary=summary,
        model=prompt_entry.model,
        prompt_version=prompt_entry.version,
        prompt_snippet=prompt_entry.prompt[:240],
    )


@router.get("/prompt", response_model=PromptInfoResponse)
def get_prompt(
    state: OptimizationState = Depends(get_optimization_state),
) -> PromptInfoResponse:
    """
    Inspect the current summarization prompt and model.
    """
    current = state.summarization_prompt.current()
    return PromptInfoResponse(
        version=current.version,
        model=current.model,
        prompt=current.prompt,
    )
