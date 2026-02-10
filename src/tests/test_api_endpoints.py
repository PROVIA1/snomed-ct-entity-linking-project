"""Tests for FastAPI endpoints."""

import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from snomed_ct_entity_linking.api.main import app
from snomed_ct_entity_linking.api.dependencies import get_pipeline


@pytest.fixture
def client(mock_pipeline):
    """Create test client with mocked pipeline."""
    # Override the dependency
    app.dependency_overrides[get_pipeline] = lambda: mock_pipeline

    with TestClient(app) as client:
        yield client

    # Clean up
    app.dependency_overrides.clear()


class TestHealthEndpoint:
    """Tests for /health endpoint."""

    def test_health_check(self, client):
        """Test health endpoint returns ok status."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "models_loaded" in data
        assert "qdrant_connected" in data
        assert "version" in data


class TestLinkEndpoint:
    """Tests for /link endpoint."""

    def test_link_valid_request(self, client, sample_note):
        """Test link endpoint with valid request."""
        response = client.post("/link", json=sample_note)
        assert response.status_code == 200
        data = response.json()
        assert data["note_id"] == sample_note["note_id"]
        assert "spans" in data
        assert "processing_time_ms" in data
        assert data["processing_time_ms"] >= 0

    def test_link_returns_spans(self, client, sample_note):
        """Test that link endpoint returns detected spans."""
        response = client.post("/link", json=sample_note)
        data = response.json()
        assert len(data["spans"]) > 0
        span = data["spans"][0]
        assert "start" in span
        assert "end" in span
        assert "mention" in span
        assert "candidates" in span

    def test_link_candidates_have_required_fields(self, client, sample_note):
        """Test that candidates have all required fields."""
        response = client.post("/link", json=sample_note)
        data = response.json()
        if data["spans"] and data["spans"][0]["candidates"]:
            candidate = data["spans"][0]["candidates"][0]
            assert "concept_id" in candidate
            assert "score" in candidate
            assert "matched_term" in candidate
            assert "fsn" in candidate

    def test_link_missing_note_id(self, client):
        """Test link endpoint rejects missing note_id."""
        response = client.post("/link", json={"text": "test"})
        assert response.status_code == 422  # Validation error

    def test_link_missing_text(self, client):
        """Test link endpoint rejects missing text."""
        response = client.post("/link", json={"note_id": "test"})
        assert response.status_code == 422  # Validation error


class TestLinkTextEndpoint:
    """Tests for /link-text endpoint."""

    def test_link_text_valid_request(self, client):
        """Test link-text endpoint with valid request."""
        response = client.post(
            "/link-text",
            json={"text": "myocardial infarction"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["text"] == "myocardial infarction"
        assert "candidates" in data
        assert "processing_time_ms" in data
        assert data["processing_time_ms"] >= 0

    def test_link_text_custom_topk(self, client):
        """Test link-text endpoint with custom topk."""
        response = client.post(
            "/link-text",
            json={"text": "chest pain", "topk": 5}
        )
        assert response.status_code == 200

    def test_link_text_returns_candidates(self, client):
        """Test that link-text returns candidates."""
        response = client.post(
            "/link-text",
            json={"text": "myocardial infarction"}
        )
        data = response.json()
        assert len(data["candidates"]) > 0
        candidate = data["candidates"][0]
        assert "concept_id" in candidate
        assert "score" in candidate
        assert "fsn" in candidate

    def test_link_text_missing_text(self, client):
        """Test link-text endpoint rejects missing text."""
        response = client.post("/link-text", json={})
        assert response.status_code == 422


class TestLinkBatchEndpoint:
    """Tests for /link-batch endpoint."""

    def test_link_batch_valid_request(self, client):
        """Test link-batch endpoint with valid request."""
        notes = [
            {"note_id": "1", "text": "Patient has fever."},
            {"note_id": "2", "text": "Chest pain noted."},
        ]
        response = client.post("/link-batch", json={"notes": notes})
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2
        assert data[0]["note_id"] == "1"
        assert data[1]["note_id"] == "2"
        assert "processing_time_ms" in data[0]
        assert "processing_time_ms" in data[1]

    def test_link_batch_empty_list(self, client):
        """Test link-batch with empty notes list."""
        response = client.post("/link-batch", json={"notes": []})
        assert response.status_code == 200
        data = response.json()
        assert data == []

    def test_link_batch_single_note(self, client, sample_note):
        """Test link-batch with single note."""
        response = client.post("/link-batch", json={"notes": [sample_note]})
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
