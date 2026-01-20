"""
FastAPI application entry point.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from snomed_ct_linker_api.config import settings
from snomed_ct_linker_api.routers import health, extract, mentions, link, concepts


# Global thread pool for blocking model operations
model_executor: ThreadPoolExecutor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application lifecycle - startup and shutdown.
    """
    global model_executor

    # Startup
    model_executor = ThreadPoolExecutor(max_workers=settings.max_workers)

    # TODO: Load models here on startup
    # from snomed_ct_linker_api.services.mention_detector import MentionDetectorService
    # from snomed_ct_linker_api.services.concept_linker import ConceptLinkerService
    # app.state.mention_detector = MentionDetectorService.load()
    # app.state.concept_linker = ConceptLinkerService.load()

    yield

    # Shutdown
    if model_executor:
        model_executor.shutdown(wait=True)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title=settings.api_title,
        version=settings.api_version,
        description="REST API for SNOMED-CT entity linking - detects medical mentions in clinical text and links them to SNOMED-CT concepts.",
        lifespan=lifespan,
    )

    # Include routers
    app.include_router(health.router, prefix=settings.api_prefix, tags=["Health"])
    app.include_router(extract.router, prefix=settings.api_prefix, tags=["Entity Linking"])
    app.include_router(mentions.router, prefix=settings.api_prefix, tags=["Mention Detection"])
    app.include_router(link.router, prefix=settings.api_prefix, tags=["Concept Linking"])
    app.include_router(concepts.router, prefix=settings.api_prefix, tags=["SNOMED Concepts"])

    return app


app = create_app()


def run():
    """Entry point for the `serve` script command."""
    uvicorn.run(
        "snomed_ct_linker_api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.debug,
    )


if __name__ == "__main__":
    run()
