from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


class Settings(BaseModel):
    """
    Application configuration.

    Values are intentionally simple and loaded once at startup. Environment
    variables are respected via a getenv pattern inside the loader.
    """

    openai_api_key: str = Field(..., description="OpenAI API key", repr=False)
    openai_model: str = Field(
        "gpt-5.1",
        description="Default model for summarization and metaprompt agents.",
    )
    openai_judge_model: str = Field(
        "gpt-4.1",
        description="Model used for LLM-as-a-judge grader.",
    )
    model_candidates: list[str] = Field(
        default_factory=lambda: ["gpt-5.1", "gpt-5-mini"],
        description="List of model candidates for comparison optimization.",
    )
    eval_id: Optional[str] = Field(
        default=None,
        description="Pre-created Eval ID. If not provided, one can be created via the API.",
    )

    dataset_path: Path = Field(
        default=Path("data/dataset.csv"),
        description="CSV file with at least 'section_number' and 'content' columns.",
    )

    lenient_pass_ratio: float = Field(
        0.75,
        description="Fraction of graders that must pass for a lenient pass.",
        ge=0.0,
        le=1.0,
    )
    lenient_average_threshold: float = Field(
        0.85,
        description="Average grader score threshold for lenient pass.",
        ge=0.0,
        le=1.0,
    )

    max_optimization_retries: int = Field(
        3,
        ge=1,
        description="Max retries per section in the self-evolving loop.",
    )

    class Config:
        extra = "ignore"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Load settings from environment variables.
    """
    import os

    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-5.1"),
        openai_judge_model=os.getenv("OPENAI_JUDGE_MODEL", "gpt-4.1"),
        eval_id=os.getenv("OPENAI_EVAL_ID") or None,
        dataset_path=Path(
            os.getenv("DATASET_PATH", "data/dataset.csv")
        ),  # relative to project root
        lenient_pass_ratio=float(os.getenv("LENIENT_PASS_RATIO", "0.75")),
        lenient_average_threshold=float(os.getenv("LENIENT_AVERAGE_THRESHOLD", "0.85")),
        max_optimization_retries=int(os.getenv("MAX_OPTIMIZATION_RETRIES", "3")),
    )


settings = get_settings()
