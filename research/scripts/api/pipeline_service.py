"""
Pipeline service that manages model lifecycle and inference.

Loads models once at startup and reuses them for all requests,
avoiding the ~30-60 second model loading time per request.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

# Setup path for imports from parent scripts directory
SCRIPTS_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from config import (
    get_infrastructure_config,
    get_model_config,
    load_config,
)


class PipelineNotInitializedError(Exception):
    """Raised when pipeline methods are called before initialization."""

    pass


class PrerequisitesNotMetError(Exception):
    """Raised when required prerequisites are not available."""

    pass


def resolve_gliner_model(config: dict, model_arg: str = None) -> str:
    """Resolve GLiNER model - supports local path or HuggingFace ID."""
    models = get_model_config(config)
    if model_arg:
        return model_arg
    gliner_local = models.get("gliner_local")
    if gliner_local:
        local_path = Path(gliner_local)
        if local_path.exists():
            return str(local_path)
    return models["gliner"]


def load_entity_types(model_id: str) -> list:
    """Load entity types from local path, HuggingFace, or use defaults."""
    import json

    default_types = ["Body structure", "Clinical finding", "Procedure"]
    local_path = Path(model_id)

    if local_path.exists() and (local_path / "entity_types.json").exists():
        with open(local_path / "entity_types.json") as f:
            return json.load(f)

    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id=model_id, filename="entity_types.json")
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default_types


def check_qdrant_running(qdrant_url: str) -> bool:
    """Check if Qdrant is running."""
    try:
        from qdrant_client import QdrantClient

        client = QdrantClient(url=qdrant_url, timeout=5)
        client.get_collections()
        return True
    except Exception:
        return False


def check_collection_exists(qdrant_url: str, collection_name: str) -> bool:
    """Check if Qdrant collection exists with data."""
    try:
        from qdrant_client import QdrantClient

        client = QdrantClient(url=qdrant_url, timeout=30)
        info = client.get_collection(collection_name)
        return info.points_count > 0
    except Exception:
        return False


class PipelineService:
    """
    Singleton service for SNOMED entity linking.

    Loads models once at startup and reuses them for all requests.
    """

    # KRISSBERT constants
    KRISSBERT_MODEL = "microsoft/BiomedNLP-KRISSBERT-PubMed-UMLS-EL"
    ENT_START = "<ENT>"
    ENT_END = "</ENT>"
    FETCH_LIMIT = 5000

    def __init__(self):
        self.config: Optional[dict] = None
        self.gliner_model = None
        self.krissbert_model = None
        self.krissbert_tokenizer = None
        self.qdrant_client = None
        self.entity_types: List[str] = []
        self.device: str = "cpu"
        self.qdrant_url: str = ""
        self.qdrant_collection: str = ""
        self._initialized = False
        self._gliner_model_id: str = ""

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def initialize(self, gliner_model_id: str = None, validate_data: bool = False) -> None:
        """
        Initialize the pipeline by loading all models.

        Args:
            gliner_model_id: Optional GLiNER model path or HuggingFace ID.
                           If None, uses config default.
            validate_data: If True, validates all data files exist.
                          Set to False for API mode (only needs models + Qdrant).

        Raises:
            PrerequisitesNotMetError: If Qdrant or other prerequisites not available.
        """
        from gliner import GLiNER
        from qdrant_client import QdrantClient
        from transformers import AutoModel, AutoTokenizer

        # Load config (skip data validation for API mode)
        self.config = load_config(validate=validate_data)

        # Get infrastructure config
        infra = get_infrastructure_config(self.config)
        self.qdrant_url = infra["qdrant_url"]
        self.qdrant_collection = infra["qdrant_collection"]

        # Resolve GLiNER model
        self._gliner_model_id = resolve_gliner_model(self.config, gliner_model_id)

        # Check prerequisites
        if not check_qdrant_running(self.qdrant_url):
            raise PrerequisitesNotMetError(
                f"Qdrant not running at {self.qdrant_url}. "
                "Start with: docker start qdrant"
            )

        if not check_collection_exists(self.qdrant_url, self.qdrant_collection):
            raise PrerequisitesNotMetError(
                f"Qdrant collection '{self.qdrant_collection}' not found or empty. "
                "Run: python research/scripts/run_full_pipeline.py --setup"
            )

        # Determine device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")

        # Load GLiNER
        print(f"Loading GLiNER model: {self._gliner_model_id}")
        self.gliner_model = GLiNER.from_pretrained(self._gliner_model_id)
        self.gliner_model.eval()
        if self.device == "cuda":
            self.gliner_model.to("cuda")

        # Load entity types
        self.entity_types = load_entity_types(self._gliner_model_id)
        print(f"Entity types: {self.entity_types}")

        # Connect to Qdrant
        print(f"Connecting to Qdrant: {self.qdrant_url}")
        self.qdrant_client = QdrantClient(url=self.qdrant_url, timeout=30)

        # Load KRISSBERT
        print(f"Loading KRISSBERT model: {self.KRISSBERT_MODEL}")
        self.krissbert_tokenizer = AutoTokenizer.from_pretrained(self.KRISSBERT_MODEL)
        self.krissbert_model = AutoModel.from_pretrained(self.KRISSBERT_MODEL)
        self.krissbert_model.to(self.device).eval()

        # Add entity markers to tokenizer
        special_tokens = [self.ENT_START, self.ENT_END]
        existing = set(self.krissbert_tokenizer.get_vocab().keys())
        to_add = [t for t in special_tokens if t not in existing]
        if to_add:
            self.krissbert_tokenizer.add_special_tokens(
                {"additional_special_tokens": to_add}
            )
            self.krissbert_model.resize_token_embeddings(len(self.krissbert_tokenizer))

        self._initialized = True
        print("Pipeline initialization complete!")

    def extract_entities(self, text: str, top_k: int = 10) -> List[dict]:
        """
        Extract entities from text and link to SNOMED.

        Args:
            text: Clinical text to process
            top_k: Number of SNOMED candidates per entity

        Returns:
            List of entity dictionaries with SNOMED candidates

        Raises:
            PipelineNotInitializedError: If initialize() not called
        """
        if not self._initialized:
            raise PipelineNotInitializedError(
                "Pipeline not initialized. Call initialize() first."
            )

        results = []

        # Stage 1: Entity extraction with GLiNER
        entities = self.gliner_model.predict_entities(
            text, self.entity_types, threshold=0.5
        )

        if not entities:
            return results

        # Stage 2: Link each entity to SNOMED
        for ent in entities:
            mention = ent["text"]
            ent_type = ent["label"]
            start, end = ent["start"], ent["end"]

            # Build query with context
            left_ctx = text[:start].split()[-10:]
            right_ctx = text[end:].split()[:10]
            query_text = (
                " ".join(left_ctx)
                + f" {self.ENT_START} {mention} {self.ENT_END} "
                + " ".join(right_ctx)
            )

            # Encode with KRISSBERT
            with torch.inference_mode():
                batch = self.krissbert_tokenizer(
                    [query_text],
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                ).to(self.device)

                out = self.krissbert_model(**batch)
                cls_emb = out.last_hidden_state[:, 0, :]
                query_vec = (
                    F.normalize(cls_emb, p=2, dim=1).cpu().numpy().astype(np.float32)[0]
                )

            # Search Qdrant
            search_results = self.qdrant_client.query_points(
                collection_name=self.qdrant_collection,
                query=query_vec.tolist(),
                limit=self.FETCH_LIMIT,
                with_payload=True,
            )

            # Deduplicate by concept_id, keep best score
            concept_best = {}
            for r in search_results.points:
                concept_id = r.payload.get("concept_id")
                if concept_id is None:
                    continue

                if (
                    concept_id not in concept_best
                    or r.score > concept_best[concept_id]["score"]
                ):
                    term = r.payload.get("term")
                    semantic_tag = r.payload.get("semantic_tag")
                    fsn = f"{term} ({semantic_tag})" if semantic_tag else term

                    concept_best[concept_id] = {
                        "concept_id": str(concept_id),
                        "score": float(r.score),
                        "term": term,
                        "fsn": fsn,
                        "semantic_tag": semantic_tag,
                    }

            # Sort and take top-k
            sorted_concepts = sorted(
                concept_best.values(), key=lambda x: x["score"], reverse=True
            )[:top_k]

            results.append(
                {
                    "mention": mention,
                    "type": ent_type,
                    "start": start,
                    "end": end,
                    "candidates": sorted_concepts,
                }
            )

        return results

    def check_health(self) -> dict:
        """
        Check health of all components.

        Returns:
            Dictionary with health status of each component
        """
        qdrant_ok = False
        collection_ok = False

        if self.qdrant_url:
            qdrant_ok = check_qdrant_running(self.qdrant_url)
            if qdrant_ok and self.qdrant_collection:
                collection_ok = check_collection_exists(
                    self.qdrant_url, self.qdrant_collection
                )

        return {
            "initialized": self._initialized,
            "qdrant_connected": qdrant_ok,
            "collection_exists": collection_ok,
            "gliner_loaded": self.gliner_model is not None,
            "krissbert_loaded": self.krissbert_model is not None,
            "device": self.device,
            "gliner_model": self._gliner_model_id,
        }


# Global singleton instance
pipeline_service = PipelineService()
