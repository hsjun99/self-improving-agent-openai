from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import settings
from .openai_client import get_openai_client


@dataclass
class Agent:
    """
    Minimal agent abstraction mirroring the cookbook's `Agent` concept.

    It wraps an OpenAI chat completion call with a system prompt (`instructions`).
    """

    name: str
    instructions: str
    model: str | None = None

    async def run(self, input_text: str) -> str:
        """
        Run the agent asynchronously and return the final output text.
        """
        client = get_openai_client()
        model_name = self.model or settings.openai_model

        response = await client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": self.instructions},
                {"role": "user", "content": input_text},
            ],
        )
        return (response.choices[0].message.content or "").strip()


class Runner:
    """
    Lightweight equivalent of the cookbook's `Runner`.
    """

    @staticmethod
    async def run(agent: Agent, input_text: str) -> "RunResult":
        output = await agent.run(input_text)
        return RunResult(final_output=output, raw=None)


@dataclass
class RunResult:
    """
    Simple container mirroring the Agents SDK result shape used in the cookbook.
    """

    final_output: str
    raw: Any | None = None


class trace:
    """
    No-op context manager emulating `agents.trace` for structural similarity.

    In a production setting, this could be wired into real tracing/observability.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    def __enter__(self) -> "trace":
        # You could hook in logging here if desired.
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # No-op; hook trace completion or error logging here if needed.
        return None
