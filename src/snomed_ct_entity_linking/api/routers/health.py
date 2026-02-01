"""
Health check endpoint.
"""

from fastapi import APIRouter, Request

from snomed_ct_entity_linking.api.config import settings
from snomed_ct_entity_linking.api.models import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check(req: Request) -> HealthResponse:
    """
    Check the health status of the API.

    Returns service status, loaded models, and connection states.
    """
    models_loaded = []

    # Check NER model
    mention_detector = getattr(req.app.state, "mention_detector", None)
    if mention_detector is not None:
        models_loaded.append("ner")

    # Check concept linker
    concept_linker = getattr(req.app.state, "concept_linker", None)
    if concept_linker is not None:
        models_loaded.append("sapbert")

    # Check SNOMED graph
    snomed_service = getattr(req.app.state, "snomed_service", None)
    if snomed_service is not None:
        models_loaded.append("snomed_graph")

    # Check Qdrant connection
    qdrant_connected = False
    if concept_linker is not None:
        try:
            qdrant_connected = await concept_linker.check_connection()
        except Exception:
            qdrant_connected = False

    # Determine overall status
    status = "healthy" if models_loaded else "degraded"

    return HealthResponse(
        status=status,
        models_loaded=models_loaded,
        qdrant_connected=qdrant_connected,
        version=settings.api_version,
    )
