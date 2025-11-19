from functools import lru_cache

from openai import AsyncOpenAI

from .config import settings


@lru_cache(maxsize=1)
def get_openai_client() -> AsyncOpenAI:
    """
    Lazily create a singleton AsyncOpenAI client using the configured API key.
    """

    if not settings.openai_api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Please configure it in your environment."
        )

    return AsyncOpenAI(api_key=settings.openai_api_key)
