from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from openai import AsyncOpenAI

from ...core.config import settings
from .graders import CHEMICAL_NAME_GRADER_SOURCE, WORD_LENGTH_DEVIATION_GRADER_SOURCE

GraderResult = Dict[str, Any]

DATA_SOURCE_CONFIG: Dict[str, Any] = {
    "type": "custom",
    "item_schema": {
        "type": "object",
        "properties": {
            "section": {"type": "string"},
            "summary": {"type": "string"},
        },
        "required": ["section", "summary"],
    },
    "include_sample_schema": False,
}

LLM_JUDGE_SYSTEM_PROMPT = (
    "You are an expert technical summarization evaluator. "
    "Evaluate whether the summary captures and preserves the important technical "
    "facts and specific details from the section, allowing for occasional minor "
    "rewording or omissions of less important points, but not major technical "
    "inaccuracies or information loss.\n\n"
    "Scoring Guidelines:\n"
    "- Return a numerical score between 0 and 1 (with up to two decimal places).\n"
    "- A score of 1 means the summary is almost flawless: it is comprehensive, highly "
    "faithful, and technically accurate, with virtually no important or meaningful "
    "details missing, and no significant misstatements or distortions.\n"
    "- 0.75-0.99 indicates excellent work: all main facts are represented, but there "
    "may be trivial omissions or very minor rewording that do not materially affect "
    "understanding.\n"
    "- 0.5-0.75 indicates good but imperfect: most technical information is retained "
    "and correctly presented, some less critical details might be missing or slightly "
    "rephrased, but overall fidelity is preserved.\n"
    "- 0.3-0.5 means significant information is missing, or some technical "
    "inaccuracies are present, but the summary retains a reasonable portion of key "
    "facts.\n"
    "- 0.0-0.3 means there are major omissions, misunderstandings, or a failure to "
    "capture the most important technical content.\n\n"
    "Respond only with a single number between 0 and 1 indicating summary quality by "
    "these criteria."
)

LLM_JUDGE_USER_PROMPT = (
    "Section:\n{{item.section}}\n"
    "Summary:\n{{sample.output_text}}"
)

DEFAULT_PASSING_FEEDBACK = (
    "All graders passed; tighten factual coverage, chemical completeness, and "
    "conciseness."
)


def _build_testing_criteria() -> List[Dict[str, Any]]:
    """
    Compose the testing criteria payload used when creating the eval.
    """
    return [
        {
            "type": "python",
            "name": "chemical_name_grader",
            "image_tag": "2025-05-08",
            "pass_threshold": 0.8,
            "source": CHEMICAL_NAME_GRADER_SOURCE,
        },
        {
            "type": "python",
            "name": "word_length_deviation_grader",
            "image_tag": "2025-05-08",
            "pass_threshold": 0.85,
            "source": WORD_LENGTH_DEVIATION_GRADER_SOURCE,
        },
        {
            "name": "cosine_similarity",
            "type": "text_similarity",
            "input": "{{ item.summary }}",
            "reference": "{{ item.section }}",
            "evaluation_metric": "cosine",
            "pass_threshold": 0.85,
        },
        {
            "name": "llm_as_judge",
            "type": "score_model",
            "model": settings.openai_judge_model,
            "input": [
                {"role": "system", "content": LLM_JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": LLM_JUDGE_USER_PROMPT},
            ],
            "range": [0, 1],
            "pass_threshold": 0.85,
        },
    ]


def _extract_reasoning(result: Any) -> Optional[str]:
    """
    Safely extract the reasoning blob emitted by score_model graders.
    """
    try:
        sample = result.sample
        if not sample:
            return None
        content = sample["output"][0]["content"]
        content_json = json.loads(content)
        steps = content_json["steps"]
        return " ".join(step["conclusion"] for step in steps)
    except Exception:
        return None


@dataclass
class EvalService:
    """
    Wraps OpenAI Evals usage: creation, running, polling, and score utilities.

    This is a structured version of the cookbook's eval helpers.
    """

    client: AsyncOpenAI
    eval_id: Optional[str] = None
    _cache: Dict[Tuple[str, str], List[GraderResult]] = field(
        default_factory=dict, init=False
    )

    async def ensure_eval(self) -> str:
        """
        Create the eval configuration on demand and return its ID.
        """
        if self.eval_id:
            return self.eval_id

        eval_obj = await self.client.evals.create(
            name="self_evolving_eval",
            data_source_config=DATA_SOURCE_CONFIG,
            testing_criteria=_build_testing_criteria(),
        )
        self.eval_id = eval_obj.id
        return self.eval_id

    async def run_eval(self, section: str, summary: str) -> Any:
        """
        Submit a single section/summary pair to the configured eval.
        """
        eval_id = await self.ensure_eval()
        return await self.client.evals.runs.create(
            eval_id=eval_id,
            name="self-evolving-eval",
            data_source={
                "type": "jsonl",
                "source": {
                    "type": "file_content",
                    "content": [
                        {
                            "item": {
                                "section": section,
                                "summary": summary,
                            }
                        }
                    ],
                },
            },
        )

    async def poll_eval_run(
        self,
        run_id: str,
        max_polls: int = 10,
        sleep_seconds: int = 5,
    ) -> Any:
        """
        Poll an eval run until completion and return the output items handle.
        """
        eval_id = await self.ensure_eval()
        run = None
        for attempt in range(1, max_polls + 1):
            run = await self.client.evals.runs.retrieve(eval_id=eval_id, run_id=run_id)
            if run.status == "completed":
                break
            if attempt == max_polls:
                raise RuntimeError(
                    "Eval run did not complete within the polling limit."
                )
            await asyncio.sleep(sleep_seconds)

        return await self.client.evals.runs.output_items.list(
            eval_id=eval_id, run_id=run_id
        )

    async def get_eval_grader_scores(
        self, section: str, summary: str
    ) -> List[GraderResult]:
        """
        Retrieve grader scores for a section-summary pair with caching.
        """
        key = (section, summary)
        if key in self._cache:
            return self._cache[key]

        run = await self.run_eval(section=section, summary=summary)
        out_items = await self.poll_eval_run(run_id=run.id)
        results = self.parse_eval_run_output(out_items)
        self._cache[key] = results
        return results

    @staticmethod
    def parse_eval_run_output(items: Any) -> List[GraderResult]:
        """
        Extract all grader scores and any available conclusion outputs.
        """
        all_results: List[GraderResult] = []

        for item in items.data:
            for result in item.results:
                all_results.append(
                    {
                        "grader_name": result.name,
                        "score": result.score,
                        "passed": result.passed,
                        "reasoning": _extract_reasoning(result),
                    }
                )

        return all_results

    @staticmethod
    def calculate_grader_score(grader_scores: List[GraderResult]) -> float:
        """
        Simple average score of all graders from the eval.
        """
        if not grader_scores:
            return 0.0
        return sum(entry.get("score", 0.0) for entry in grader_scores) / len(
            grader_scores
        )

    @staticmethod
    def calculate_total_grader_score(grader_scores: List[GraderResult]) -> float:
        """
        Sum of all grader scores for aggregate tracking.
        """
        if not grader_scores:
            return 0.0
        return sum(entry.get("score", 0.0) for entry in grader_scores)

    def is_lenient_pass(
        self, grader_scores: List[GraderResult], average_score: float
    ) -> bool:
        """
        Determine whether a summary passes under lenient criteria.
        """
        if not grader_scores:
            return False

        passed_count = sum(1 for entry in grader_scores if entry.get("passed"))
        total_graders = len(grader_scores)

        if (
            total_graders
            and (passed_count / total_graders) >= settings.lenient_pass_ratio
        ):
            return True
        return average_score >= settings.lenient_average_threshold

    @staticmethod
    def collect_grader_feedback(grader_scores: List[GraderResult]) -> str:
        """
        Consolidate grader reasoning into actionable feedback for the metaprompt agent.
        """
        feedback_lines: List[str] = []

        for entry in grader_scores:
            grader = entry.get("grader_name", "")
            passed = entry.get("passed", False)
            reasoning = entry.get("reasoning")

            if passed:
                continue

            if grader.startswith("chemical_name_grader"):
                feedback_lines.append(
                    "Not all chemical names in the input section were included in the summary."
                )
            elif grader.startswith("word_length_deviation_grader"):
                feedback_lines.append(
                    "The summary length deviates too much from the expected length."
                )
            elif grader.startswith("cosine_similarity"):
                feedback_lines.append(
                    "The summary is not sufficiently similar to the source section (cosine similarity too low)."
                )
            elif grader.startswith("llm_as_judge") and reasoning:
                feedback_lines.append(reasoning)

        if not feedback_lines:
            feedback_lines.append(DEFAULT_PASSING_FEEDBACK)

        return " ".join(feedback_lines)
