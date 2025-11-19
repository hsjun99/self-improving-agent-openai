"""
Core primitives and configuration for the self-evolving agent.

This module re-exports the most commonly used core objects:

- Configuration and settings
- OpenAI client factory
- Prompt versioning utilities
- Minimal Agent abstraction
"""

from .config import Settings, get_settings, settings
from .openai_client import get_openai_client
from .prompt_versioning import PromptVersionEntry, VersionedPrompt
from .agents import Agent, Runner, trace

__all__ = [
    "Settings",
    "get_settings",
    "settings",
    "get_openai_client",
    "PromptVersionEntry",
    "VersionedPrompt",
    "Agent",
    "Runner",
    "trace",
]
