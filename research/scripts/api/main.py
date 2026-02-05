"""
FastAPI application for SNOMED CT Entity Linking.

Usage:
    uvicorn research.scripts.api.main:app --host 0.0.0.0 --port 8000

    Or use the run_api.py script:
    python run_api.py
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .pipeline_service import PrerequisitesNotMetError, pipeline_service
from .graph_service import graph_service
from .routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup/shutdown events.

    Models are loaded once when the server starts.
    """
    # Startup: Load models
    print("=" * 60)
    print("Initializing SNOMED CT Entity Linking Pipeline...")
    print("=" * 60)

    try:
        pipeline_service.initialize(validate_data=False)
        print("=" * 60)
        print("Pipeline ready!")
        print("=" * 60)
    except PrerequisitesNotMetError as e:
        print(f"\nERROR: {e}")
        print("\nServer will start but /api/v1/extract will return 503.")
        print("Fix the prerequisites and restart the server.")

    # Load SNOMED graph for hierarchy lookups
    print("=" * 60)
    print("Loading SNOMED CT Graph for hierarchy lookups...")
    print("=" * 60)

    try:
        graph_service.initialize()
        print("=" * 60)
        print("Graph loaded!")
        print("=" * 60)
    except Exception as e:
        print(f"\nWARNING: Failed to load SNOMED graph: {e}")
        print("Hierarchy endpoints will return 503.")

    print("=" * 60)
    print("Server accepting requests.")
    print("=" * 60)

    yield

    # Shutdown: Cleanup (if needed)
    print("Shutting down SNOMED CT Entity Linking API...")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="SNOMED CT Entity Linking API",
        description=(
            "Extract clinical entities from text and link them to SNOMED CT concepts.\n\n"
            "## Features\n"
            "- **Entity Extraction**: Uses GLiNER to detect medical entities\n"
            "- **SNOMED Linking**: Links entities to SNOMED CT using KRISSBERT + Qdrant\n"
            "- **Ranked Candidates**: Returns top-k SNOMED candidates with confidence scores\n"
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # CORS middleware for frontend access
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routes
    app.include_router(router)

    return app


app = create_app()
