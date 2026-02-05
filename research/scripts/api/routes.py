"""
API route handlers for SNOMED CT Entity Linking.
"""
import time

from fastapi import APIRouter, HTTPException

from .models import (
    ExtractionRequest,
    ExtractionResponse,
    ExtractedEntity,
    HealthResponse,
    HierarchyResponse,
    SnomedCandidate,
)
from .pipeline_service import (
    PipelineNotInitializedError,
    pipeline_service,
)
from .graph_service import (
    GraphNotInitializedError,
    ConceptNotFoundError,
    graph_service,
)

router = APIRouter()


@router.post(
    "/api/v1/extract",
    response_model=ExtractionResponse,
    summary="Extract entities and link to SNOMED",
    description="Process clinical text to extract medical entities and link them to SNOMED CT concepts.",
)
async def extract_entities(request: ExtractionRequest) -> ExtractionResponse:
    """
    Extract clinical entities from text and link to SNOMED CT.

    Returns a list of extracted entities, each with ranked SNOMED candidate concepts.
    """
    start_time = time.perf_counter()

    try:
        raw_results = pipeline_service.extract_entities(
            text=request.text,
            top_k=request.top_k,
        )
    except PipelineNotInitializedError:
        raise HTTPException(
            status_code=503,
            detail="Pipeline not initialized. Service is starting up.",
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Pipeline error: {str(e)}",
        )

    # Convert to response models
    entities = [
        ExtractedEntity(
            mention=r["mention"],
            type=r["type"],
            start=r["start"],
            end=r["end"],
            candidates=[SnomedCandidate(**c) for c in r["candidates"]],
        )
        for r in raw_results
    ]

    processing_time = (time.perf_counter() - start_time) * 1000

    return ExtractionResponse(
        entities=entities,
        text=request.text,
        processing_time_ms=round(processing_time, 2),
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Basic health check endpoint.",
)
async def health_check() -> HealthResponse:
    """Basic health check - always returns if server is running."""
    health = pipeline_service.check_health()

    return HealthResponse(
        status="healthy" if health["initialized"] else "starting",
        qdrant_connected=health["qdrant_connected"],
        models_loaded=health["gliner_loaded"] and health["krissbert_loaded"],
        version="1.0.0",
    )


@router.get(
    "/health/ready",
    response_model=HealthResponse,
    summary="Readiness probe",
    description="Readiness check - returns 503 if not fully initialized.",
)
async def readiness_check() -> HealthResponse:
    """
    Readiness probe for orchestration systems.

    Returns 503 if pipeline is not fully initialized.
    """
    health = pipeline_service.check_health()

    is_ready = (
        health["initialized"]
        and health["qdrant_connected"]
        and health["gliner_loaded"]
        and health["krissbert_loaded"]
    )

    if not is_ready:
        raise HTTPException(
            status_code=503,
            detail="Service not ready",
        )

    return HealthResponse(
        status="healthy",
        qdrant_connected=health["qdrant_connected"],
        models_loaded=True,
        version="1.0.0",
    )


@router.get(
    "/api/v1/concepts/{concept_id}/hierarchy",
    response_model=HierarchyResponse,
    summary="Get SNOMED concept hierarchy",
    description="Get parents, children, and relationships for a SNOMED CT concept.",
)
async def get_concept_hierarchy(concept_id: str) -> HierarchyResponse:
    """
    Get hierarchy information for a SNOMED CT concept.

    Returns parents (is-a going up), children (is-a going down),
    and attribute relationships (finding site, etc.).
    """
    try:
        hierarchy = graph_service.get_hierarchy(concept_id)
    except GraphNotInitializedError:
        raise HTTPException(
            status_code=503,
            detail="SNOMED graph not loaded. Service is starting up.",
        )
    except ConceptNotFoundError as e:
        raise HTTPException(
            status_code=404,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Graph query error: {str(e)}",
        )

    return HierarchyResponse(**hierarchy)
