from __future__ import annotations

from fastapi import FastAPI
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from .web.routers import optimization, summarization


app = FastAPI(
    title="Self-Evolving Summarization Agent",
    description=(
        "A simple but robust implementation of the self-evolving agent cookbook, "
        "powered by FastAPI and Poetry."
    ),
    version="0.1.0",
)


app.include_router(summarization.router)
app.include_router(optimization.router)
