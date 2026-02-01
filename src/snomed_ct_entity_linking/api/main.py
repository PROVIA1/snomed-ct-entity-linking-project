"""
FastAPI application entry point.
"""

import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI

from snomed_ct_entity_linking.api.config import settings

logger = logging.getLogger(__name__)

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

    # Load entity linking pipeline
    if settings.enable_pipeline:
        try:
            from snomed_ct_entity_linking import EntityLinkingPipeline

            pipeline = EntityLinkingPipeline(
                gliner_model_path=settings.gliner_model_path,
                entity_types_path=settings.entity_types_path,
                surface_forms_path=settings.surface_forms_path,
                blacklist_path=settings.blacklist_path,
                bm25_encoder_path=settings.bm25_encoder_path,
                qdrant_url=settings.qdrant_url,
                qdrant_collection=settings.qdrant_collection,
                sapbert_model=settings.sapbert_model,
                use_gliner=settings.enable_gliner,
                use_dictionary=settings.enable_dictionary,
                gliner_threshold=settings.gliner_threshold,
            )
            pipeline.load()
            app.state.pipeline = pipeline
            logger.info("Entity linking pipeline loaded successfully")
        except Exception as e:
            logger.warning(f"Failed to load entity linking pipeline: {e}")
            app.state.pipeline = None
    else:
        app.state.pipeline = None

    # Load concept linker (standalone, for /link endpoint)
    if settings.enable_concept_linking:
        try:
            from snomed_ct_entity_linking import ConceptLinkerService

            app.state.concept_linker = ConceptLinkerService.load(
                sapbert_model=settings.sapbert_model,
                bm25_encoder_path=settings.bm25_encoder_path,
                qdrant_url=settings.qdrant_url,
                collection_name=settings.qdrant_collection,
            )
            logger.info("Concept linker loaded successfully")
        except Exception as e:
            logger.warning(f"Failed to load concept linker: {e}")
            app.state.concept_linker = None
    else:
        app.state.concept_linker = None

    # Load SNOMED graph
    if settings.enable_snomed_graph:
        snomed_graph_path = Path(settings.snomed_graph_path)

        if snomed_graph_path.exists():
            try:
                from snomed_ct_entity_linking import SnomedService

                app.state.snomed_service = SnomedService.from_serialized(snomed_graph_path)
                logger.info("SNOMED graph loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load SNOMED graph: {e}")
                app.state.snomed_service = None
        else:
            logger.warning(f"SNOMED graph file not found: {snomed_graph_path}")
            app.state.snomed_service = None
    else:
        app.state.snomed_service = None

    yield

    # Shutdown
    if model_executor:
        model_executor.shutdown(wait=True)


def get_executor() -> ThreadPoolExecutor:
    """Get the global thread pool executor."""
    if model_executor is None:
        raise RuntimeError("Executor not initialized")
    return model_executor


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    from snomed_ct_entity_linking.api.routers import (
        concepts,
        extract,
        health,
        link,
        mentions,
    )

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
        "snomed_ct_entity_linking.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.debug,
    )


if __name__ == "__main__":
    run()
