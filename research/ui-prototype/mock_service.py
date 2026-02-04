"""
Mock Entity Linking Service.

Simulates the FastAPI service that wraps the full pipeline.
Replace this with actual API calls once the service is ready.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SNOMEDCandidate:
    concept_id: str
    term: str
    fsn: str
    semantic_tag: str
    score: float


@dataclass
class LinkedEntity:
    mention: str
    entity_type: str
    start: int
    end: int
    candidates: list[SNOMEDCandidate] = field(default_factory=list)


@dataclass
class EntityLinkingResponse:
    text: str
    entities: list[LinkedEntity]
    processing_time_ms: float


# Mock data for specific example inputs
MOCK_RESPONSES: dict[str, list[LinkedEntity]] = {
    "Patient has chest pain and fever": [
        LinkedEntity(
            mention="chest pain",
            entity_type="Clinical finding",
            start=12,
            end=22,
            candidates=[
                SNOMEDCandidate(
                    concept_id="29857009",
                    term="Chest pain",
                    fsn="Chest pain (finding)",
                    semantic_tag="finding",
                    score=0.9523,
                ),
                SNOMEDCandidate(
                    concept_id="426396005",
                    term="Cardiac chest pain",
                    fsn="Cardiac chest pain (finding)",
                    semantic_tag="finding",
                    score=0.8891,
                ),
                SNOMEDCandidate(
                    concept_id="274668005",
                    term="Acute chest pain",
                    fsn="Acute chest pain (finding)",
                    semantic_tag="finding",
                    score=0.8756,
                ),
                SNOMEDCandidate(
                    concept_id="102588006",
                    term="Non-cardiac chest pain",
                    fsn="Non-cardiac chest pain (finding)",
                    semantic_tag="finding",
                    score=0.8234,
                ),
                SNOMEDCandidate(
                    concept_id="25064002",
                    term="Headache",
                    fsn="Headache (finding)",
                    semantic_tag="finding",
                    score=0.5123,
                ),
            ],
        ),
        LinkedEntity(
            mention="fever",
            entity_type="Clinical finding",
            start=27,
            end=32,
            candidates=[
                SNOMEDCandidate(
                    concept_id="386661006",
                    term="Fever",
                    fsn="Fever (finding)",
                    semantic_tag="finding",
                    score=0.9812,
                ),
                SNOMEDCandidate(
                    concept_id="248427009",
                    term="High temperature",
                    fsn="High temperature (finding)",
                    semantic_tag="finding",
                    score=0.8934,
                ),
                SNOMEDCandidate(
                    concept_id="426000000",
                    term="Fever with chills",
                    fsn="Fever with chills (finding)",
                    semantic_tag="finding",
                    score=0.8456,
                ),
                SNOMEDCandidate(
                    concept_id="164288004",
                    term="Pyrexia of unknown origin",
                    fsn="Pyrexia of unknown origin (finding)",
                    semantic_tag="finding",
                    score=0.7823,
                ),
                SNOMEDCandidate(
                    concept_id="62507009",
                    term="Low grade fever",
                    fsn="Low grade fever (finding)",
                    semantic_tag="finding",
                    score=0.7654,
                ),
            ],
        ),
    ],
    "Patient presents with shortness of breath and swelling in the lower extremities": [
        LinkedEntity(
            mention="shortness of breath",
            entity_type="Clinical finding",
            start=22,
            end=41,
            candidates=[
                SNOMEDCandidate(
                    concept_id="267036007",
                    term="Dyspnea",
                    fsn="Dyspnea (finding)",
                    semantic_tag="finding",
                    score=0.9645,
                ),
                SNOMEDCandidate(
                    concept_id="230145002",
                    term="Difficulty breathing",
                    fsn="Difficulty breathing (finding)",
                    semantic_tag="finding",
                    score=0.9234,
                ),
                SNOMEDCandidate(
                    concept_id="60845006",
                    term="Dyspnea on exertion",
                    fsn="Dyspnea on exertion (finding)",
                    semantic_tag="finding",
                    score=0.8567,
                ),
                SNOMEDCandidate(
                    concept_id="161941007",
                    term="Shortness of breath at rest",
                    fsn="Shortness of breath at rest (finding)",
                    semantic_tag="finding",
                    score=0.8234,
                ),
                SNOMEDCandidate(
                    concept_id="23141003",
                    term="Gasping",
                    fsn="Gasping (finding)",
                    semantic_tag="finding",
                    score=0.6789,
                ),
            ],
        ),
        LinkedEntity(
            mention="swelling",
            entity_type="Clinical finding",
            start=46,
            end=54,
            candidates=[
                SNOMEDCandidate(
                    concept_id="65124004",
                    term="Swelling",
                    fsn="Swelling (finding)",
                    semantic_tag="finding",
                    score=0.9423,
                ),
                SNOMEDCandidate(
                    concept_id="267038008",
                    term="Edema",
                    fsn="Edema (finding)",
                    semantic_tag="finding",
                    score=0.9156,
                ),
                SNOMEDCandidate(
                    concept_id="102572006",
                    term="Peripheral edema",
                    fsn="Peripheral edema (finding)",
                    semantic_tag="finding",
                    score=0.8734,
                ),
                SNOMEDCandidate(
                    concept_id="271808009",
                    term="Ankle swelling",
                    fsn="Ankle swelling (finding)",
                    semantic_tag="finding",
                    score=0.8123,
                ),
                SNOMEDCandidate(
                    concept_id="248490000",
                    term="Tissue swelling",
                    fsn="Tissue swelling (finding)",
                    semantic_tag="finding",
                    score=0.7567,
                ),
            ],
        ),
        LinkedEntity(
            mention="lower extremities",
            entity_type="Body structure",
            start=62,
            end=79,
            candidates=[
                SNOMEDCandidate(
                    concept_id="61685007",
                    term="Lower extremity",
                    fsn="Lower limb structure (body structure)",
                    semantic_tag="body structure",
                    score=0.9734,
                ),
                SNOMEDCandidate(
                    concept_id="30021000",
                    term="Lower leg",
                    fsn="Lower leg structure (body structure)",
                    semantic_tag="body structure",
                    score=0.8923,
                ),
                SNOMEDCandidate(
                    concept_id="362793004",
                    term="Leg",
                    fsn="Entire lower limb (body structure)",
                    semantic_tag="body structure",
                    score=0.8456,
                ),
                SNOMEDCandidate(
                    concept_id="56459004",
                    term="Foot",
                    fsn="Foot structure (body structure)",
                    semantic_tag="body structure",
                    score=0.7234,
                ),
                SNOMEDCandidate(
                    concept_id="72696002",
                    term="Knee",
                    fsn="Knee region structure (body structure)",
                    semantic_tag="body structure",
                    score=0.6892,
                ),
            ],
        ),
    ],
    "Performed laparoscopic cholecystectomy for gallstones": [
        LinkedEntity(
            mention="laparoscopic cholecystectomy",
            entity_type="Procedure",
            start=10,
            end=38,
            candidates=[
                SNOMEDCandidate(
                    concept_id="45595009",
                    term="Laparoscopic cholecystectomy",
                    fsn="Laparoscopic cholecystectomy (procedure)",
                    semantic_tag="procedure",
                    score=0.9867,
                ),
                SNOMEDCandidate(
                    concept_id="38102005",
                    term="Cholecystectomy",
                    fsn="Cholecystectomy (procedure)",
                    semantic_tag="procedure",
                    score=0.9234,
                ),
                SNOMEDCandidate(
                    concept_id="173780001",
                    term="Open cholecystectomy",
                    fsn="Open cholecystectomy (procedure)",
                    semantic_tag="procedure",
                    score=0.8567,
                ),
                SNOMEDCandidate(
                    concept_id="234319005",
                    term="Laparoscopic surgery",
                    fsn="Laparoscopic surgical procedure (procedure)",
                    semantic_tag="procedure",
                    score=0.7892,
                ),
                SNOMEDCandidate(
                    concept_id="116028008",
                    term="Biliary operation",
                    fsn="Surg proc on biliary tract (procedure)",
                    semantic_tag="procedure",
                    score=0.7234,
                ),
            ],
        ),
        LinkedEntity(
            mention="gallstones",
            entity_type="Clinical finding",
            start=43,
            end=53,
            candidates=[
                SNOMEDCandidate(
                    concept_id="235919008",
                    term="Cholelithiasis",
                    fsn="Cholelithiasis (disorder)",
                    semantic_tag="disorder",
                    score=0.9645,
                ),
                SNOMEDCandidate(
                    concept_id="266474003",
                    term="Gallstone",
                    fsn="Gallstone (finding)",
                    semantic_tag="finding",
                    score=0.9423,
                ),
                SNOMEDCandidate(
                    concept_id="60513005",
                    term="Calculus of gallbladder",
                    fsn="Calculus of gallbladder (disorder)",
                    semantic_tag="disorder",
                    score=0.9123,
                ),
                SNOMEDCandidate(
                    concept_id="36118008",
                    term="Biliary calculus",
                    fsn="Calculus in biliary tract (disorder)",
                    semantic_tag="disorder",
                    score=0.8567,
                ),
                SNOMEDCandidate(
                    concept_id="235920002",
                    term="Cholecystolithiasis",
                    fsn="Cholecystolithiasis (disorder)",
                    semantic_tag="disorder",
                    score=0.8234,
                ),
            ],
        ),
    ],
}

# Default response for unknown texts
DEFAULT_ENTITY = LinkedEntity(
    mention="medical condition",
    entity_type="Clinical finding",
    start=0,
    end=17,
    candidates=[
        SNOMEDCandidate(
            concept_id="64572001",
            term="Disease",
            fsn="Disease (disorder)",
            semantic_tag="disorder",
            score=0.7500,
        ),
        SNOMEDCandidate(
            concept_id="404684003",
            term="Clinical finding",
            fsn="Clinical finding (finding)",
            semantic_tag="finding",
            score=0.7000,
        ),
    ],
)


def link_entities(
    text: str,
    top_k: int = 5,
    threshold: float = 0.5,
    simulate_latency: bool = True,
) -> EntityLinkingResponse:
    """
    Mock entity linking function.

    Args:
        text: Input clinical text
        top_k: Number of SNOMED candidates per entity
        threshold: Score threshold for filtering candidates
        simulate_latency: Whether to simulate processing time

    Returns:
        EntityLinkingResponse with linked entities
    """
    start_time = time.time()

    # Simulate model inference latency
    if simulate_latency:
        time.sleep(0.5)  # 500ms simulated latency

    # Check for exact match first
    if text in MOCK_RESPONSES:
        entities = MOCK_RESPONSES[text]
    else:
        # Try partial matching for demo purposes
        entities = []
        for mock_text, mock_entities in MOCK_RESPONSES.items():
            for entity in mock_entities:
                if entity.mention.lower() in text.lower():
                    # Adjust positions for the actual text
                    start = text.lower().find(entity.mention.lower())
                    if start >= 0:
                        entities.append(
                            LinkedEntity(
                                mention=text[start : start + len(entity.mention)],
                                entity_type=entity.entity_type,
                                start=start,
                                end=start + len(entity.mention),
                                candidates=entity.candidates[:top_k],
                            )
                        )

    # Filter candidates by threshold and limit to top_k
    for entity in entities:
        entity.candidates = [
            c for c in entity.candidates if c.score >= threshold
        ][:top_k]

    processing_time = (time.time() - start_time) * 1000

    return EntityLinkingResponse(
        text=text,
        entities=entities,
        processing_time_ms=processing_time,
    )


# Request/Response models matching expected FastAPI schema
def get_example_request() -> dict:
    """Return example request payload for API documentation."""
    return {
        "text": "Patient has chest pain and fever",
        "top_k": 5,
        "threshold": 0.5,
    }


def get_example_response() -> dict:
    """Return example response payload for API documentation."""
    response = link_entities("Patient has chest pain and fever", simulate_latency=False)
    return {
        "text": response.text,
        "entities": [
            {
                "mention": e.mention,
                "entity_type": e.entity_type,
                "start": e.start,
                "end": e.end,
                "candidates": [
                    {
                        "concept_id": c.concept_id,
                        "term": c.term,
                        "fsn": c.fsn,
                        "semantic_tag": c.semantic_tag,
                        "score": c.score,
                    }
                    for c in e.candidates
                ],
            }
            for e in response.entities
        ],
        "processing_time_ms": response.processing_time_ms,
    }


if __name__ == "__main__":
    # Demo
    print("Example Request:")
    print(get_example_request())
    print("\nExample Response:")
    import json
    print(json.dumps(get_example_response(), indent=2))
