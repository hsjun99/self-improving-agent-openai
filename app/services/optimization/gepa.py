from __future__ import annotations

import asyncio
from typing import Any, Dict, List

import pandas as pd
import gepa
from gepa import EvaluationBatch

from ...core.config import settings
from ..evals import EvalService
from .data import load_dataset
from .state import OptimizationState


class EvalsBackedSummarizationAdapter:
    """
    Minimal adapter for GEPA:
    - evaluate(...) -> EvaluationBatch (scores + outputs + feedback-rich trajectories)
    - get_components_to_update(...) returns the prompt to update
    - make_reflective_dataset(...) packages examples for reflection
    """

    propose_new_texts = None  # use GEPA's default reflection flow

    def __init__(
        self,
        eval_service: EvalService,
        gen_model: str = "gpt-5.1",
        user_prefix: str | None = None,
    ):
        self.eval_service = eval_service
        self.client = eval_service.client
        self.gen_model = gen_model
        self.user_prefix = user_prefix or "Summarize:\n\n"

    async def _summarize(self, system_prompt: str, section: str) -> str:
        resp = await self.client.chat.completions.create(
            model=self.gen_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"{self.user_prefix}{section}"},
            ],
        )
        return (resp.choices[0].message.content or "").strip()

    def evaluate(
        self,
        inputs: List[Dict[str, Any]],
        candidate: Dict[str, Any],
        capture_traces: bool = True,
    ) -> EvaluationBatch:
        async def _evaluate_async():
            system_prompt = candidate["system_prompt"]

            scores: List[float] = []
            outputs: List[str] = []
            trajectories: List[Dict[str, Any]] = []

            for item in inputs:
                section = item["content"]

                # 1) Generate with the candidate prompt
                summary = await self._summarize(system_prompt, section)
                outputs.append(summary)

                # 2) Grade using previous evals pipeline
                grader_scores = await self.eval_service.get_eval_grader_scores(
                    section=section, summary=summary
                )

                # 3) Score + actionable feedback
                scalar = self.eval_service.calculate_grader_score(grader_scores)
                feedback = (
                    self.eval_service.collect_grader_feedback(grader_scores)
                    or "All graders passed; keep precision and coverage."
                )

                scores.append(float(scalar))
                trajectories.append(
                    {
                        "inputs": {"section": section},
                        "generated_output": summary,
                        "metrics": {
                            "combined": float(scalar),
                            "by_grader": grader_scores,
                        },
                        "feedback": feedback,
                    }
                )

            return EvaluationBatch(
                scores=scores, outputs=outputs, trajectories=trajectories
            )

        # Run the async evaluation in a new event loop since this is running in a thread
        return asyncio.run(_evaluate_async())

    def get_components_to_update(self, candidate: Dict[str, Any]) -> List[str]:
        return ["system_prompt"]

    def make_reflective_dataset(
        self,
        candidate: Dict[str, Any],
        eval_batch: EvaluationBatch,
        components_to_update: List[str],
    ) -> Dict[str, Any]:
        examples = []
        for traj in eval_batch.trajectories or []:
            examples.append(
                {
                    "Inputs": {"section": traj["inputs"]["section"]},
                    "Generated Outputs": traj["generated_output"],
                    "Feedback": traj["feedback"],
                }
            )
        return {"system_prompt": examples}


def run_gepa_optimization(state: OptimizationState) -> Dict[str, Any]:
    """
    Run GEPA optimization using the current state.
    """
    df = load_dataset()
    # Convert to list of dicts as expected by GEPA adapter
    dataset = [
        {"content": row["content"]}
        for _, row in df.iterrows()
        if pd.notna(row["content"])
    ]

    # Split dataset into training and validation sets
    val_cut = max(1, int(0.1 * len(dataset)))
    # Ensure we have enough data
    if len(dataset) <= 1:
        trainset = dataset
        valset = dataset
    else:
        trainset = dataset[val_cut:]
        valset = dataset[:val_cut]

    seed_candidate = {"system_prompt": state.summarization_prompt.current().prompt}

    adapter = EvalsBackedSummarizationAdapter(
        eval_service=state.eval_service,
        gen_model=state.summarization_prompt.current().model,
    )

    print("Starting GEPA optimization...")
    # Note: max_metric_calls is hardcoded here but could be configurable
    result = gepa.optimize(
        seed_candidate=seed_candidate,
        trainset=trainset,
        valset=valset,
        adapter=adapter,
        reflection_lm=settings.openai_model,
        max_metric_calls=10,
        track_best_outputs=True,
        display_progress_bar=True,
    )

    best_prompt = result.best_candidate["system_prompt"]
    print("\n=== Best evolved instruction ===\n")
    print(best_prompt)

    # Update state with best prompt
    state.summarization_prompt.update(
        new_prompt=best_prompt,
        metadata={"method": "gepa", "score": getattr(result, "best_score", None)},
    )

    return {
        "best_prompt": best_prompt,
        "best_score": getattr(result, "best_score", None),
        "history": getattr(result, "history", []),
    }
