"""FastAPI REST API for SNOMED CT Entity Linking.

This package provides:
- POST /link: Link mentions in clinical notes to SNOMED concepts
- POST /link-text: Link a single term/phrase to SNOMED concepts
- GET /health: Health check endpoint

Usage:
    serve  # Starts FastAPI on port 8000
"""

from .main import app

__all__ = ["app"]
