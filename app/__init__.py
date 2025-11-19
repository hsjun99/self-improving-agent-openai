"""
Self-evolving summarization agent service.

This package implements the cookbook's self-improving loop using:

- `core`: configuration, OpenAI client, prompt versioning, and minimal Agent.
- `services`: eval integration and optimization logic.
- `web`: FastAPI dependencies and routers.
- `api`: FastAPI application entrypoint (`app`).
"""

__all__ = ["core", "services", "web"]
