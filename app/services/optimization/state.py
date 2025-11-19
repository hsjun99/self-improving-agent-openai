from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ...core.agents import Agent, Runner
from ...core.config import settings
from ...core.openai_client import get_openai_client
from ...core.prompts import METAPROMPT_TEMPLATE
from ...core.prompt_versioning import PromptVersionEntry, VersionedPrompt
from ..evals import EvalService


@dataclass
class BestCandidate:
    score: float = float("-inf")
    prompt: str = ""
    model: str = ""
    summary: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    version: int = 0
    total_score: float = float("-inf")


@dataclass
class AggregateStats:
    version: int
    prompt: str
    model: str
    total_score: float = 0.0
    total_average: float = 0.0
    count: int = 0


@dataclass
class OptimizationState:
    """
    Encapsulates mutable state for the self-evolving loop.
    """

    summarization_prompt: VersionedPrompt
    metaprompt_agent: Agent
    eval_service: EvalService

    best_candidate: BestCandidate = field(default_factory=BestCandidate)
    aggregate_prompt_stats: Dict[int, AggregateStats] = field(default_factory=dict)

    def reset_best_candidate(self) -> None:
        current = self.summarization_prompt.current()
        self.best_candidate = BestCandidate(
            prompt=current.prompt,
            model=current.model,
            version=current.version,
        )

    def reset_best_trackers(self) -> None:
        self.reset_best_candidate()
        self.aggregate_prompt_stats.clear()

    def update_best_candidate(
        self,
        *,
        average_score: Optional[float],
        prompt_text: str,
        model_name: str,
        summary_text: Optional[str],
        metadata: Optional[Dict[str, Any]],
        lenient_passed: bool,
        prompt_version: Optional[int],
        total_score: Optional[float] = None,
    ) -> None:
        if not lenient_passed or average_score is None:
            return

        if prompt_version is None:
            prompt_version = self.summarization_prompt.current().version

        # Always keep the best lenient-passing candidate by average score.
        if average_score > self.best_candidate.score:
            self.best_candidate.score = average_score
            self.best_candidate.prompt = prompt_text
            self.best_candidate.model = model_name
            self.best_candidate.summary = summary_text
            self.best_candidate.metadata = metadata
            self.best_candidate.version = prompt_version
            if total_score is not None:
                self.best_candidate.total_score = total_score

    def apply_best_candidate_if_needed(self) -> Agent:
        """
        Ensure summarization_prompt reflects the best prompt candidate.
        """
        if self.best_candidate.score <= float("-inf"):
            return self.make_summarization_agent(self.summarization_prompt.current())

        current = self.summarization_prompt.current()
        target = self.best_candidate

        if (
            current.prompt != target.prompt
            or current.model != target.model
            or current.version != target.version
        ):
            self.summarization_prompt.update(
                new_prompt=target.prompt,
                model=target.model,
                metadata=target.metadata,
            )
            target.version = self.summarization_prompt.current().version

        return self.make_summarization_agent(self.summarization_prompt.current())

    def record_aggregate_prompt_score(
        self,
        *,
        prompt_version: int,
        prompt_text: str,
        model_name: str,
        average_score: float,
        total_score: Optional[float] = None,
    ) -> None:
        stats = self.aggregate_prompt_stats.setdefault(
            prompt_version,
            AggregateStats(
                version=prompt_version,
                prompt=prompt_text,
                model=model_name,
            ),
        )
        stats.total_score += total_score if total_score is not None else average_score
        stats.total_average += average_score
        stats.count += 1
        stats.prompt = prompt_text
        stats.model = model_name

    def select_best_aggregate_prompt(self) -> Optional[AggregateStats]:
        if not self.aggregate_prompt_stats:
            return None
        return max(
            self.aggregate_prompt_stats.values(),
            key=lambda entry: (
                entry.total_score,
                entry.version,
            ),
        )

    @staticmethod
    def make_summarization_agent(prompt_entry: PromptVersionEntry) -> Agent:
        return Agent(
            name="SummarizationAgent",
            instructions=prompt_entry.prompt,
            model=prompt_entry.model,
        )

    async def eval_agent_candidate(
        self, agent: Agent, section: str, prompt_text: str, model_name: str
    ) -> Dict[str, Any]:
        """
        Evaluate a single agent candidate (prompt + model) against a section.
        """
        summary_result = await Runner.run(agent, section)
        summary = summary_result.final_output

        scores = await self.eval_service.get_eval_grader_scores(
            section=section, summary=summary
        )
        average = self.eval_service.calculate_grader_score(scores)
        lenient_passed = self.eval_service.is_lenient_pass(scores, average)
        passed = all(entry.get("passed") is True for entry in scores)

        self.update_best_candidate(
            average_score=average,
            prompt_text=prompt_text,
            model_name=model_name,
            summary_text=summary,
            metadata={
                "section": section,
                "average_score": average,
                "grader_results": scores,
            },
            lenient_passed=lenient_passed,
            prompt_version=None,  # Candidate doesn't have a version yet
        )

        return {
            "summary": summary,
            "scores": scores,
            "average": average,
            "passed": passed,
            "lenient_passed": lenient_passed,
        }

    async def compare_model_candidates(
        self,
        eval_feedback: str,
        section: str,
        summary: str,
        model_candidates: Optional[List[str]] = None,
    ) -> Optional[Agent]:
        """
        Improve the prompt, evaluate it across candidate models, and adopt the top performer.
        """
        if model_candidates is None:
            model_candidates = settings.model_candidates

        metaprompt_input = METAPROMPT_TEMPLATE.format(
            original_prompt=self.summarization_prompt.current().prompt,
            section=section,
            summary=summary,
            reasoning=eval_feedback,
        )
        improved_prompt = await self.metaprompt_agent.run(metaprompt_input)

        best = {
            "average": float("-inf"),
            "passed": False,
            "agent": None,
            "model": None,
            "summary": None,
        }

        # Run sequentially for simplicity in sync environment
        for model_name in model_candidates:
            candidate_agent = Agent(
                name=f"SummarizationAgent:{model_name}",
                instructions=improved_prompt,
                model=model_name,
            )
            result = await self.eval_agent_candidate(
                candidate_agent, section, improved_prompt, model_name
            )

            print(
                f"    Candidate average — {model_name}: {result['average']:.4f} "
                f"(passed={result.get('passed', False)})"
            )

            if result["average"] > best["average"]:
                best.update(
                    {
                        "average": result["average"],
                        "model": model_name,
                        "summary": result.get("summary"),
                        "agent": candidate_agent,
                        "passed": result.get("passed", False),
                        "lenient_passed": result.get("lenient_passed", False),
                    }
                )

        if best["passed"] and best["model"]:
            self.summarization_prompt.update(
                new_prompt=improved_prompt,
                model=best["model"],
                metadata={"section": section, "summary": best["summary"]},
            )
            print(
                f"    Updated summarization_prompt with passing model: {best['model']}"
            )
            return self.make_summarization_agent(self.summarization_prompt.current())

        print(
            f"    No passing models. Best candidate (model={best['model']}, "
            f"avg={best['average']:.4f}) did not pass. Prompt not updated."
        )
        return None


def create_default_optimization_state(
    eval_service: Optional[EvalService] = None,
) -> OptimizationState:
    """
    Initialize an OptimizationState with cookbook-aligned defaults.
    """
    if eval_service is None:
        eval_service = EvalService(client=get_openai_client(), eval_id=settings.eval_id)

    metaprompt_agent = Agent(
        name="MetapromptAgent",
        instructions="You are a prompt optimizer.",
        model=settings.openai_model,
    )

    summarization_prompt = VersionedPrompt(
        initial_prompt=(
            "You are a summarization assistant.\n"
            "Given a section of text, produce a summary."
        ),
        model=settings.openai_model,
    )

    state = OptimizationState(
        summarization_prompt=summarization_prompt,
        metaprompt_agent=metaprompt_agent,
        eval_service=eval_service,
    )
    state.reset_best_trackers()
    return state
