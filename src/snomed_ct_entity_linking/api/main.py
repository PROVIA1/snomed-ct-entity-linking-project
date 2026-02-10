"""FastAPI application for SNOMED CT Entity Linking.

Usage:
    serve  # Starts on port 8000

Or directly:
    uvicorn snomed_ct_entity_linking.api.main:app --host 0.0.0.0 --port 8000
"""

import os
import time
from contextlib import asynccontextmanager

import uvicorn
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .dependencies import check_pipeline_health, get_pipeline
from .models import (
    ErrorResponse,
    HealthResponse,
    LinkBatchRequest,
    LinkRequest,
    LinkResponse,
    LinkTextRequest,
    LinkTextResponse,
)
from .pipeline import EntityLinkingPipeline


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Startup/shutdown lifecycle handler."""
    # Startup: Force eager loading of pipeline
    print("Starting SNOMED CT Entity Linking API...")
    try:
        get_pipeline()
        print("Pipeline loaded successfully!")
    except Exception as e:
        print(f"Warning: Pipeline failed to load: {e}")
        print("The API will start but /link endpoints will fail.")

    yield

    # Shutdown
    print("Shutting down SNOMED CT Entity Linking API...")


app = FastAPI(
    title="SNOMED CT Entity Linking API",
    description=(
        "Extract clinical mentions from text and link them to SNOMED CT concepts. "
        "Uses GLiNER for neural NER, Aho-Corasick for dictionary matching, "
        "and KRISSBERT embeddings with Qdrant for entity linking."
    ),
    version="1.0.0",
    lifespan=lifespan,
    responses={
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
)

# CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# Endpoints
# =============================================================================


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health() -> HealthResponse:
    """
    Health check endpoint.

    Returns the service status, model loading status, and Qdrant connection status.
    """
    health_status = check_pipeline_health()

    return HealthResponse(
        status="healthy" if health_status["initialized"] else "starting",
        qdrant_connected=health_status["qdrant_connected"],
        models_loaded=health_status["gliner_loaded"] and health_status["linker_loaded"],
        version="1.0.0",
    )


@app.get("/health/ready", response_model=HealthResponse, tags=["Health"])
async def readiness_check() -> HealthResponse:
    """
    Readiness probe for orchestration systems.

    Returns 503 if pipeline is not fully initialized.
    Use this for Kubernetes readiness probes.
    """
    health_status = check_pipeline_health()

    is_ready = (
        health_status["initialized"]
        and health_status["qdrant_connected"]
        and health_status["gliner_loaded"]
        and health_status["linker_loaded"]
    )

    if not is_ready:
        raise HTTPException(status_code=503, detail="Service not ready")

    return HealthResponse(
        status="healthy",
        qdrant_connected=health_status["qdrant_connected"],
        models_loaded=True,
        version="1.0.0",
    )


@app.post("/link", response_model=LinkResponse, tags=["Entity Linking"])
async def link(
    request: LinkRequest,
    pipeline: EntityLinkingPipeline = Depends(get_pipeline),
) -> LinkResponse:
    """
    Link mentions in a clinical note to SNOMED CT concepts.

    Detects medical mentions using GLiNER (neural NER) and Aho-Corasick
    (dictionary matching), then links each mention to SNOMED CT concepts
    using KRISSBERT embeddings and vector search.

    Args:
        request: Note ID and text to process

    Returns:
        Detected spans with ranked SNOMED concept candidates
    """
    start_time = time.perf_counter()

    try:
        spans = pipeline.link(request.note_id, request.text)
        processing_time = (time.perf_counter() - start_time) * 1000
        return LinkResponse(
            note_id=request.note_id,
            spans=spans,
            processing_time_ms=round(processing_time, 2),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/link-batch", response_model=list[LinkResponse], tags=["Entity Linking"])
async def link_batch(
    request: LinkBatchRequest,
    pipeline: EntityLinkingPipeline = Depends(get_pipeline),
) -> list[LinkResponse]:
    """
    Link mentions in multiple clinical notes.

    Processes multiple notes and returns results for each.
    Notes are processed sequentially.

    Args:
        request: List of notes to process

    Returns:
        List of responses, one per note
    """
    results = []
    for note in request.notes:
        start_time = time.perf_counter()
        try:
            spans = pipeline.link(note.note_id, note.text)
            processing_time = (time.perf_counter() - start_time) * 1000
            results.append(
                LinkResponse(
                    note_id=note.note_id,
                    spans=spans,
                    processing_time_ms=round(processing_time, 2),
                )
            )
        except Exception:
            # Include error in response but continue processing
            processing_time = (time.perf_counter() - start_time) * 1000
            results.append(
                LinkResponse(
                    note_id=note.note_id,
                    spans=[],
                    processing_time_ms=round(processing_time, 2),
                )
            )

    return results


@app.post("/link-text", response_model=LinkTextResponse, tags=["Entity Linking"])
async def link_text(
    request: LinkTextRequest,
    pipeline: EntityLinkingPipeline = Depends(get_pipeline),
) -> LinkTextResponse:
    """
    Link a single term or phrase to SNOMED CT concepts.

    Useful for interactive lookups or term normalization.
    Does not use surrounding context - suitable for dictionary-style queries.

    Args:
        request: Term/phrase to link and number of candidates

    Returns:
        Ranked list of SNOMED concept candidates
    """
    start_time = time.perf_counter()

    try:
        candidates = pipeline.link_text(request.text, topk=request.topk)
        processing_time = (time.perf_counter() - start_time) * 1000
        return LinkTextResponse(
            text=request.text,
            candidates=candidates,
            processing_time_ms=round(processing_time, 2),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


# =============================================================================
# Entry Point
# =============================================================================


def run() -> None:
    """Run the API server with uvicorn."""
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    reload = os.getenv("RELOAD", "false").lower() == "true"

    print(f"Starting server on {host}:{port}")

    uvicorn.run(
        "snomed_ct_entity_linking.api.main:app",
        host=host,
        port=port,
        reload=reload,
    )


if __name__ == "__main__":
    run()
