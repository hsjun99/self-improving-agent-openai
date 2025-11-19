from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PromptVersionEntry(BaseModel):
    """
    Data model for a prompt and associated data for observability.

    Mirrors the cookbook's structure while remaining framework-agnostic.
    """

    version: int = Field(
        ...,
        ge=0,
        description="Version number of the prompt (increments monotonically).",
    )
    model: str = Field(
        "gpt-5.1",
        min_length=1,
        description="Model version to use for this version of the prompt.",
    )
    prompt: str = Field(
        ...,
        min_length=1,
        description="The prompt text for this version.",
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="UTC timestamp when this version was created.",
    )
    eval_id: Optional[str] = Field(
        None, description="ID of the evaluation associated with this prompt version."
    )
    run_id: Optional[str] = Field(
        None, description="ID of the eval run associated with this prompt version."
    )
    metadata: Optional[Dict[str, Any]] = Field(
        None, description="Free-form metadata dict (e.g., section, summary, metrics)."
    )

    model_config = ConfigDict(
        str_strip_whitespace=True,
        validate_assignment=True,
        extra="forbid",
    )

    @field_validator("prompt")
    @classmethod
    def prompt_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("prompt must not be blank or only whitespace")
        return v


@dataclass
class VersionedPrompt:
    """
    Manages a collection of prompt versions and provides controlled updates and rollbacks.
    """

    initial_prompt: str
    model: str = "gpt-5.1"
    eval_id: Optional[str] = None
    run_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    _versions: List[PromptVersionEntry] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        if not self.initial_prompt or not self.initial_prompt.strip():
            raise ValueError("initial_prompt must be non-empty")

        first_entry = PromptVersionEntry(
            version=0,
            prompt=self.initial_prompt,
            model=self.model,
            eval_id=self.eval_id,
            run_id=self.run_id,
            metadata=self.metadata,
        )
        self._versions.append(first_entry)

    def update(
        self,
        new_prompt: str,
        model: Optional[str] = None,
        eval_id: Optional[str] = None,
        run_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PromptVersionEntry:
        """
        Add a new prompt version with optional metadata.
        """
        if not new_prompt or not new_prompt.strip():
            raise ValueError("new_prompt must be non-empty")

        latest = self.current()
        version = latest.version + 1
        entry = PromptVersionEntry(
            version=version,
            prompt=new_prompt,
            model=model or latest.model,
            eval_id=eval_id or latest.eval_id,
            run_id=run_id or latest.run_id,
            metadata=metadata,
        )
        self._versions.append(entry)
        return entry

    def current(self) -> PromptVersionEntry:
        """
        Return the latest prompt version.
        """
        return self._versions[-1]

    def revert_to_version(self, version: int) -> PromptVersionEntry:
        """
        Roll back to a specific version, discarding newer ones.
        """
        idx = None
        for i, entry in enumerate(self._versions):
            if entry.version == version:
                idx = i
                break

        if idx is None:
            raise ValueError(f"No version found with version={version}")

        self._versions = self._versions[: idx + 1]
        return self._versions[-1]

    def history(self) -> List[PromptVersionEntry]:
        """
        Return all versions for inspection or observability.
        """
        return list(self._versions)
