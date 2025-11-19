from __future__ import annotations

from dataclasses import dataclass
from typing import Awaitable, Callable, List

import pandas as pd

from ...core.agents import Agent, Runner, trace
from ...core.config import settings
from ...core.prompts import METAPROMPT_TEMPLATE
from ..evals import GraderResult
from .data import load_dataset
from .state import OptimizationState


@dataclass
class FailureAction:
    """
    Result returned by a failure handler when an eval attempt does not pass.
    """

    agent: Agent | None = None
    section_passed: bool = False


FailureHandler = Callable[
    [
        OptimizationState,
        str,  # section content
        str,  # summary
        List[GraderResult],
    ],
    Awaitable[FailureAction],
]


async def self_evolving_loop(state: OptimizationState) -> Agent:
    """
    Standard self-evolving loop with a static metaprompt improvement strategy.
    """

    return await _run_loop(
        state=state,
        handler=_metaprompt_improvement,
        trace_label="Self-evolving Optimization Workflow",
        header=(
            "Starting self-evolving loop | "
            f"Initial prompt v{state.summarization_prompt.current().version}"
        ),
    )


async def self_evolving_loop_with_model_comparison(
    state: OptimizationState,
) -> Agent:
    """
    Self-evolving loop that compares candidate models for each improved prompt.
    """

    return await _run_loop(
        state=state,
        handler=_model_comparison_improvement,
        trace_label="Self-evolving Optimization Workflow: model comparison",
        header=(
            "Starting self-evolving loop (model comparison) | "
            f"Initial prompt v{state.summarization_prompt.current().version}"
        ),
    )


async def _run_loop(
    *,
    state: OptimizationState,
    handler: FailureHandler,
    trace_label: str,
    header: str,
) -> Agent:
    summarization_agent = state.make_summarization_agent(
        state.summarization_prompt.current()
    )
    df = load_dataset()

    _log_loop_start(state, header)
    state.reset_best_trackers()

    with trace(trace_label):
        for _, row in df.iterrows():
            content = row.get("content")
            if pd.isna(content) or (isinstance(content, str) and not content.strip()):
                continue

            section_number = str(row.get("section_number", "?"))
            section = str(content)

            print(f"[Section {section_number}] Using prompt v{state.summarization_prompt.current().version}")
            optimization_success = False

            for attempt in range(1, settings.max_optimization_retries + 1):
                print(f"  Attempt {attempt}: evaluating summary...")

                summary_result = await Runner.run(summarization_agent, section)
                summary = summary_result.final_output

                grader_scores = await state.eval_service.get_eval_grader_scores(
                    section=section, summary=summary
                )
                average_score = state.eval_service.calculate_grader_score(grader_scores)
                total_score = state.eval_service.calculate_total_grader_score(
                    grader_scores
                )
                lenient_passed = state.eval_service.is_lenient_pass(
                    grader_scores, average_score
                )

                print(
                    f"    Scores — avg={average_score:.3f}, "
                    f"total={total_score:.3f}, lenient_passed={lenient_passed}"
                )

                state.record_aggregate_prompt_score(
                    prompt_version=state.summarization_prompt.current().version,
                    prompt_text=state.summarization_prompt.current().prompt,
                    model_name=state.summarization_prompt.current().model,
                    average_score=average_score,
                    total_score=total_score,
                )

                state.update_best_candidate(
                    average_score=average_score,
                    prompt_text=state.summarization_prompt.current().prompt,
                    model_name=state.summarization_prompt.current().model,
                    summary_text=summary,
                    metadata={
                        "section": section_number,
                        "average_score": average_score,
                        "grader_results": grader_scores,
                        "prompt_version": state.summarization_prompt.current().version,
                    },
                    lenient_passed=lenient_passed,
                    prompt_version=state.summarization_prompt.current().version,
                    total_score=total_score,
                )

                if lenient_passed:
                    optimization_success = True
                    print(
                        f"    Passed with prompt v{state.summarization_prompt.current().version}"
                    )
                    break

                print("    Failed eval. Improving prompt...")
                action = await handler(
                    state,
                    section,
                    summary,
                    grader_scores,
                )

                if action.agent is not None:
                    summarization_agent = action.agent

                if action.section_passed:
                    optimization_success = True
                    break

            if not optimization_success:
                print(
                    "    All attempts failed; keeping latest prompt version "
                    f"v{state.summarization_prompt.current().version} for the next section."
                )

    return _finalize_loop(state)


def _log_loop_start(state: OptimizationState, header: str) -> None:
    print(header)
    print(f"Prompt:\n{state.summarization_prompt.current().prompt}")
    print("-" * 80)


def _finalize_loop(state: OptimizationState) -> Agent:
    summarization_agent = state.apply_best_candidate_if_needed()

    print("-" * 80)
    print("Completed optimization loop.")
    print(f"Final prompt version: v{state.summarization_prompt.current().version}")
    if state.best_candidate.score > float("-inf"):
        print(
            f"Best lenient prompt: v{state.best_candidate.version} "
            f"(avg={state.best_candidate.score:.3f})"
        )

    aggregate_best = state.select_best_aggregate_prompt()
    if aggregate_best:
        per_section = (
            aggregate_best.total_average / aggregate_best.count
            if aggregate_best.count
            else 0.0
        )
        print(
            f"Aggregate best prompt: v{aggregate_best.version} "
            f"(total={aggregate_best.total_score:.3f}, "
            f"avg/section={per_section:.3f}, model={aggregate_best.model})"
        )

    print(f"Final prompt:\n{state.summarization_prompt.current().prompt}")
    return summarization_agent


async def _metaprompt_improvement(
    state: OptimizationState,
    section: str,
    summary: str,
    grader_scores: List[GraderResult],
) -> FailureAction:
    """
    Improve the prompt via the metaprompt agent and retry the same section.
    """
    eval_feedback = state.eval_service.collect_grader_feedback(grader_scores)

    metaprompt_input = METAPROMPT_TEMPLATE.format(
        original_prompt=state.summarization_prompt.current().prompt,
        section=section,
        summary=summary,
        reasoning=eval_feedback,
    )
    improved_prompt = await state.metaprompt_agent.run(metaprompt_input)

    state.summarization_prompt.update(
        new_prompt=improved_prompt,
        metadata={"section": section, "summary": summary},
    )
    new_agent = state.make_summarization_agent(state.summarization_prompt.current())

    print(
        f"    Prompt improved → v{state.summarization_prompt.current().version}"
    )
    return FailureAction(agent=new_agent, section_passed=False)


async def _model_comparison_improvement(
    state: OptimizationState,
    section: str,
    summary: str,
    grader_scores: List[GraderResult],
) -> FailureAction:
    """
    Improve the prompt via model comparison. If a candidate passes the eval it is
    adopted immediately and the section is considered optimized.
    """
    eval_feedback = state.eval_service.collect_grader_feedback(grader_scores)
    new_agent = await state.compare_model_candidates(
        eval_feedback=eval_feedback,
        section=section,
        summary=summary,
    )

    if new_agent:
        print(
            f"    Prompt improved → v{state.summarization_prompt.current().version} "
            f"(model={state.summarization_prompt.current().model})"
        )
        return FailureAction(agent=new_agent, section_passed=True)

    return FailureAction()
