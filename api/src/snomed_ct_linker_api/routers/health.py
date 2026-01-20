"""
Health check endpoint.
"""

from fastapi import APIRouter

from snomed_ct_linker_api.config import settings
from snomed_ct_linker_api.models import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """
    Check the health status of the API.

    Returns service status, loaded models, and connection states.
    """
    # TODO: Implement actual health checks
    # - Check if models are loaded in app.state
    # - Check Qdrant connection
    # - Check SNOMED graph availability

    return HealthResponse(
        status="healthy",
        models_loaded=[],  # TODO: Populate from app.state
        qdrant_connected=False,  # TODO: Check Qdrant
        version=settings.api_version,
    )
