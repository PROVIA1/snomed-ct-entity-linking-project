"""Shared pytest fixtures for SNOMED CT Entity Linking tests."""

from unittest.mock import MagicMock

import pytest

from snomed_ct_entity_linking.types import LinkingCandidate


@pytest.fixture
def sample_note():
    """Sample clinical note for testing."""
    return {
        "note_id": "test-001",
        "text": "Patient presents with chest pain and shortness of breath. "
        "History of myocardial infarction. Recommend cardiac catheterization.",
    }


@pytest.fixture
def sample_annotations():
    """Sample annotations for testing."""
    return [
        {"note_id": "test-001", "start": 22, "end": 32, "concept_id": "29857009"},  # chest pain
        {
            "note_id": "test-001",
            "start": 37,
            "end": 56,
            "concept_id": "267036007",
        },  # shortness of breath
        {
            "note_id": "test-001",
            "start": 69,
            "end": 90,
            "concept_id": "22298006",
        },  # myocardial infarction
    ]


@pytest.fixture
def sample_candidates():
    """Sample linking candidates for testing."""
    return [
        LinkingCandidate(
            concept_id="29857009",
            score=0.95,
            matched_term="chest pain",
            semantic_tag="finding",
            source="snomed",
        ),
        LinkingCandidate(
            concept_id="22298006",
            score=0.88,
            matched_term="myocardial infarction",
            semantic_tag="disorder",
            source="snomed",
        ),
    ]


@pytest.fixture
def mock_pipeline():
    """Create a mock EntityLinkingPipeline."""
    pipeline = MagicMock()

    # Mock link method
    pipeline.link.return_value = [
        {
            "start": 22,
            "end": 32,
            "mention": "chest pain",
            "entity_type": "finding",
            "source": "gliner",
            "candidates": [
                {
                    "concept_id": "29857009",
                    "score": 0.95,
                    "matched_term": "chest pain",
                    "fsn": "chest pain (finding)",
                    "semantic_tag": "finding",
                    "source": "snomed",
                }
            ],
        }
    ]

    # Mock link_text method
    pipeline.link_text.return_value = [
        {
            "concept_id": "22298006",
            "score": 0.92,
            "matched_term": "myocardial infarction",
            "fsn": "myocardial infarction (disorder)",
            "semantic_tag": "disorder",
            "source": "snomed",
        }
    ]

    return pipeline


@pytest.fixture
def mock_config():
    """Create a mock Config object."""
    config = MagicMock()
    config.data.snomed.concept_file = "data/rf2/concept.txt"
    config.data.snomed.description_file = "data/rf2/description.txt"
    config.data.snomed.relationship_file = "data/rf2/relationship.txt"
    config.data.snomed.text_definition_file = None
    config.data.physionet.train_notes = "data/train_notes.csv"
    config.data.physionet.train_annotations = "data/train_annotations.csv"
    config.data.athena.concept_file = "data/athena/CONCEPT.csv"
    config.data.athena.relationship_file = "data/athena/CONCEPT_RELATIONSHIP.csv"
    config.data.terms_parquet = "data/terms.parquet"
    config.models.gliner = "snomedproject/snomed-gliner"
    config.models.krissbert = "microsoft/BiomedNLP-KRISSBERT-PubMed-UMLS-EL"
    config.infrastructure.qdrant_url = "http://localhost:6333"
    config.infrastructure.qdrant_collection = "test_collection"
    config.api = MagicMock()
    config.api.gliner_threshold = 0.5
    config.api.gliner_labels = ["procedure", "finding", "body structure"]
    config.api.topk = 10
    config.api.surface_forms = None
    config.api.blacklist = None
    return config
