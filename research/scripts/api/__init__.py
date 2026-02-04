"""
SNOMED CT Entity Linking API.

A FastAPI service for extracting clinical entities from text
and linking them to SNOMED CT concepts.
"""

from .pipeline_service import pipeline_service

__all__ = ["pipeline_service"]
