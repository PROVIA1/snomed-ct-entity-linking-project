"""
SNOMED concept lookup endpoint.
"""

from fastapi import APIRouter, HTTPException, Request

from snomed_ct_entity_linking.api.models import ConceptDetail

router = APIRouter()


@router.get("/concepts/{concept_id}", response_model=ConceptDetail)
async def get_concept(concept_id: str, req: Request) -> ConceptDetail:
    """
    Get detailed information about a SNOMED-CT concept.

    Returns the concept's fully specified name, preferred term,
    semantic tag, synonyms, and hierarchical relationships.
    """
    snomed_service = getattr(req.app.state, "snomed_service", None)

    if snomed_service is None:
        raise HTTPException(
            status_code=503,
            detail="SNOMED graph not loaded. Check server logs.",
        )

    concept = snomed_service.get_concept(concept_id)

    if concept is None:
        raise HTTPException(
            status_code=404,
            detail=f"Concept {concept_id} not found",
        )

    return ConceptDetail(
        id=concept.concept_id,
        fully_specified_name=concept.fully_specified_name,
        preferred_term=concept.preferred_term,
        semantic_tag=concept.semantic_tag,
        synonyms=concept.synonyms,
        parents=concept.parent_ids,
        children=concept.child_ids,
    )


@router.get("/concepts/{concept_id}/parents", response_model=list[str])
async def get_concept_parents(concept_id: str, req: Request) -> list[str]:
    """
    Get parent concept IDs for a SNOMED-CT concept.
    """
    snomed_service = getattr(req.app.state, "snomed_service", None)

    if snomed_service is None:
        raise HTTPException(
            status_code=503,
            detail="SNOMED graph not loaded. Check server logs.",
        )

    return snomed_service.get_parents(concept_id)


@router.get("/concepts/{concept_id}/children", response_model=list[str])
async def get_concept_children(concept_id: str, req: Request) -> list[str]:
    """
    Get child concept IDs for a SNOMED-CT concept.
    """
    snomed_service = getattr(req.app.state, "snomed_service", None)

    if snomed_service is None:
        raise HTTPException(
            status_code=503,
            detail="SNOMED graph not loaded. Check server logs.",
        )

    return snomed_service.get_children(concept_id)


@router.get("/concepts/{concept_id}/ancestors", response_model=list[str])
async def get_concept_ancestors(concept_id: str, req: Request) -> list[str]:
    """
    Get all ancestor concept IDs for a SNOMED-CT concept.
    """
    snomed_service = getattr(req.app.state, "snomed_service", None)

    if snomed_service is None:
        raise HTTPException(
            status_code=503,
            detail="SNOMED graph not loaded. Check server logs.",
        )

    return snomed_service.get_ancestors(concept_id)


@router.get("/concepts/{concept_id}/descendants", response_model=list[str])
async def get_concept_descendants(concept_id: str, req: Request) -> list[str]:
    """
    Get all descendant concept IDs for a SNOMED-CT concept.
    """
    snomed_service = getattr(req.app.state, "snomed_service", None)

    if snomed_service is None:
        raise HTTPException(
            status_code=503,
            detail="SNOMED graph not loaded. Check server logs.",
        )

    return snomed_service.get_descendants(concept_id)
