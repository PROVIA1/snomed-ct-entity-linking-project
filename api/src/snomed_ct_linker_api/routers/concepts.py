"""
SNOMED concept lookup endpoint.
"""

from fastapi import APIRouter, HTTPException

from snomed_ct_linker_api.models import ConceptDetail

router = APIRouter()


@router.get("/concepts/{concept_id}", response_model=ConceptDetail)
async def get_concept(concept_id: str) -> ConceptDetail:
    """
    Get detailed information about a SNOMED-CT concept.

    Returns the concept's fully specified name, preferred term,
    semantic tag, synonyms, and hierarchical relationships.
    """
    # TODO: Implement SNOMED concept lookup
    # 1. Get SNOMED service from app.state
    # 2. Look up concept in graph
    # 3. Return details or 404

    # Placeholder - return 404 until implemented
    raise HTTPException(
        status_code=404,
        detail=f"Concept {concept_id} not found",
    )
