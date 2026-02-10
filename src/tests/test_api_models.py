"""Tests for API Pydantic models."""

import pytest
from pydantic import ValidationError

from snomed_ct_entity_linking.api.models import (
    CandidateResponse,
    HealthResponse,
    LinkedSpan,
    LinkRequest,
    LinkResponse,
    LinkTextRequest,
    LinkTextResponse,
    LinkBatchRequest,
)


class TestLinkRequest:
    """Tests for LinkRequest model."""

    def test_valid_request(self):
        """Test valid request creation."""
        request = LinkRequest(note_id="test-001", text="Patient has chest pain.")
        assert request.note_id == "test-001"
        assert request.text == "Patient has chest pain."

    def test_missing_note_id(self):
        """Test that missing note_id raises validation error."""
        with pytest.raises(ValidationError):
            LinkRequest(text="Patient has chest pain.")

    def test_missing_text(self):
        """Test that missing text raises validation error."""
        with pytest.raises(ValidationError):
            LinkRequest(note_id="test-001")

    def test_empty_text_not_allowed(self):
        """Test that empty text raises validation error (min_length=1)."""
        with pytest.raises(ValidationError):
            LinkRequest(note_id="test-001", text="")

    def test_empty_note_id_allowed(self):
        """Test that empty note_id is allowed."""
        request = LinkRequest(note_id="", text="Some text")
        assert request.note_id == ""


class TestLinkTextRequest:
    """Tests for LinkTextRequest model."""

    def test_valid_request_defaults(self):
        """Test valid request with default topk."""
        request = LinkTextRequest(text="myocardial infarction")
        assert request.text == "myocardial infarction"
        assert request.topk == 10  # default

    def test_custom_topk(self):
        """Test custom topk value."""
        request = LinkTextRequest(text="chest pain", topk=5)
        assert request.topk == 5

    def test_topk_validation_min(self):
        """Test that topk must be >= 1."""
        with pytest.raises(ValidationError):
            LinkTextRequest(text="test", topk=0)

    def test_topk_validation_max(self):
        """Test that topk must be <= 100."""
        with pytest.raises(ValidationError):
            LinkTextRequest(text="test", topk=101)


class TestCandidateResponse:
    """Tests for CandidateResponse model."""

    def test_valid_candidate(self):
        """Test valid candidate creation."""
        candidate = CandidateResponse(
            concept_id="22298006",
            score=0.95,
            matched_term="myocardial infarction",
            fsn="myocardial infarction (disorder)",
            semantic_tag="disorder",
            source="snomed",
        )
        assert candidate.concept_id == "22298006"
        assert candidate.score == 0.95
        assert candidate.fsn == "myocardial infarction (disorder)"
        assert candidate.semantic_tag == "disorder"

    def test_optional_fields(self):
        """Test that semantic_tag is optional."""
        candidate = CandidateResponse(
            concept_id="22298006",
            score=0.95,
            matched_term="myocardial infarction",
            fsn="myocardial infarction",
        )
        assert candidate.semantic_tag is None
        assert candidate.source == "snomed"  # default


class TestLinkedSpan:
    """Tests for LinkedSpan model."""

    def test_valid_span(self):
        """Test valid span creation."""
        span = LinkedSpan(
            start=10,
            end=20,
            mention="chest pain",
            candidates=[],
        )
        assert span.start == 10
        assert span.end == 20
        assert span.mention == "chest pain"
        assert span.candidates == []

    def test_span_with_candidates(self):
        """Test span with candidate list."""
        candidate = CandidateResponse(
            concept_id="29857009",
            score=0.95,
            matched_term="chest pain",
            fsn="chest pain (finding)",
            semantic_tag="finding",
        )
        span = LinkedSpan(
            start=10,
            end=20,
            mention="chest pain",
            entity_type="finding",
            candidates=[candidate],
        )
        assert len(span.candidates) == 1
        assert span.candidates[0].concept_id == "29857009"
        assert span.entity_type == "finding"


class TestLinkResponse:
    """Tests for LinkResponse model."""

    def test_valid_response(self):
        """Test valid response creation."""
        response = LinkResponse(
            note_id="test-001",
            spans=[],
            processing_time_ms=123.45,
        )
        assert response.note_id == "test-001"
        assert response.spans == []
        assert response.processing_time_ms == 123.45

    def test_response_with_spans(self):
        """Test response with span list."""
        span = LinkedSpan(start=10, end=20, mention="test")
        response = LinkResponse(note_id="test-001", spans=[span], processing_time_ms=50.0)
        assert len(response.spans) == 1
        assert response.processing_time_ms == 50.0


class TestLinkBatchRequest:
    """Tests for LinkBatchRequest model."""

    def test_valid_batch_request(self):
        """Test valid batch request creation."""
        notes = [
            LinkRequest(note_id="1", text="First note"),
            LinkRequest(note_id="2", text="Second note"),
        ]
        request = LinkBatchRequest(notes=notes)
        assert len(request.notes) == 2

    def test_empty_batch(self):
        """Test empty batch is valid."""
        request = LinkBatchRequest(notes=[])
        assert request.notes == []


class TestHealthResponse:
    """Tests for HealthResponse model."""

    def test_healthy_response(self):
        """Test healthy status response."""
        response = HealthResponse(
            status="healthy",
            qdrant_connected=True,
            models_loaded=True,
            version="1.0.0",
        )
        assert response.status == "healthy"
        assert response.qdrant_connected is True
        assert response.models_loaded is True
        assert response.version == "1.0.0"

    def test_degraded_response(self):
        """Test degraded status response."""
        response = HealthResponse(
            status="starting",
            qdrant_connected=False,
            models_loaded=False,
        )
        assert response.status == "starting"
        assert response.qdrant_connected is False
        assert response.models_loaded is False
        assert response.version == "1.0.0"  # default
