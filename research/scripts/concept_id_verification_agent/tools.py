"""
Tool definitions for the Concept ID Verification Agent.

This module defines the tools available to the Claude agent for verifying
SNOMED concept assignments. Each tool has:
- A JSON schema definition for Claude's tool use API
- A handler function that executes the tool
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Optional
from functools import lru_cache

import pandas as pd
import numpy as np

# Add parent directory to path for imports
SCRIPTS_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from config import load_config, get_rf2_paths, get_terms_parquet_path, get_infrastructure_config, get_physionet_paths

# Load config once at module level
_config = None

def _get_config():
    """Get or load the config.

    Uses validate=False so tools fail gracefully per-call when data
    files are missing, rather than crashing the whole process.
    """
    global _config
    if _config is None:
        _config = load_config(validate=False)
    return _config

# ============================================================================
# TOOL DEFINITIONS (JSON Schemas for Claude API)
# ============================================================================

TOOL_DEFINITIONS = [
    # ----- SNOMED Knowledge Tools -----
    {
        "name": "get_concept_details",
        "description": "Get full details for a SNOMED concept including FSN, all synonyms, semantic tag, and active status. Use this to understand what a concept represents.",
        "input_schema": {
            "type": "object",
            "properties": {
                "concept_id": {
                    "type": "string",
                    "description": "The SNOMED CT concept ID (e.g., '22298006')"
                }
            },
            "required": ["concept_id"]
        }
    },
    {
        "name": "get_concept_parents",
        "description": "Get the parent concepts (IS-A relationships) for a SNOMED concept. Returns immediate parents in the hierarchy. Use this to understand where a concept fits in the ontology.",
        "input_schema": {
            "type": "object",
            "properties": {
                "concept_id": {
                    "type": "string",
                    "description": "The SNOMED CT concept ID"
                },
                "include_ancestors": {
                    "type": "boolean",
                    "description": "If true, return all ancestors up to root. If false (default), return only direct parents.",
                    "default": False
                }
            },
            "required": ["concept_id"]
        }
    },
    {
        "name": "get_concept_children",
        "description": "Get the child concepts (more specific concepts) for a SNOMED concept. Use this to find more specific alternatives if the current concept is too broad.",
        "input_schema": {
            "type": "object",
            "properties": {
                "concept_id": {
                    "type": "string",
                    "description": "The SNOMED CT concept ID"
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of children to return",
                    "default": 20
                }
            },
            "required": ["concept_id"]
        }
    },
    {
        "name": "get_concept_relationships",
        "description": "Get defining relationships for a SNOMED concept (finding site, associated morphology, causative agent, etc.). Use this to understand the clinical meaning and context of a concept.",
        "input_schema": {
            "type": "object",
            "properties": {
                "concept_id": {
                    "type": "string",
                    "description": "The SNOMED CT concept ID"
                }
            },
            "required": ["concept_id"]
        }
    },
    {
        "name": "search_snomed_by_term",
        "description": "Search SNOMED CT for concepts matching a term. Use this to find alternative concepts when the candidates don't seem right.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search term (e.g., 'chest pain', 'myocardial infarction')"
                },
                "semantic_tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Filter by semantic tags (e.g., ['disorder', 'finding']). Leave empty for all types."
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum results to return",
                    "default": 10
                }
            },
            "required": ["query"]
        }
    },
    # ----- Context Tools -----
    {
        "name": "get_note_text",
        "description": "Get the full text of a clinical note given its ID. Use this to retrieve the note content when you need to understand the broader context.",
        "input_schema": {
            "type": "object",
            "properties": {
                "note_id": {
                    "type": "string",
                    "description": "The note/document ID"
                }
            },
            "required": ["note_id"]
        }
    },
    {
        "name": "get_clinical_context",
        "description": "Get the clinical context surrounding a mention in the note. Returns the sentence containing the mention plus surrounding sentences for context.",
        "input_schema": {
            "type": "object",
            "properties": {
                "note_id": {
                    "type": "string",
                    "description": "The note/document ID"
                },
                "start": {
                    "type": "integer",
                    "description": "Start character position of the mention"
                },
                "end": {
                    "type": "integer",
                    "description": "End character position of the mention"
                },
                "context_sentences": {
                    "type": "integer",
                    "description": "Number of sentences before/after to include",
                    "default": 2
                }
            },
            "required": ["note_id", "start", "end"]
        }
    },
    {
        "name": "get_note_section",
        "description": "Get the clinical section (e.g., 'History of Present Illness', 'Assessment and Plan') where a mention appears. Section context helps interpret the mention.",
        "input_schema": {
            "type": "object",
            "properties": {
                "note_id": {
                    "type": "string",
                    "description": "The note/document ID"
                },
                "start": {
                    "type": "integer",
                    "description": "Start character position of the mention"
                }
            },
            "required": ["note_id", "start"]
        }
    },
    # ----- Qdrant Search Tools -----
    {
        "name": "search_similar_concepts",
        "description": "Search Qdrant vector database for concepts similar to a query. Uses embedding-based semantic search. Good for finding concepts when you have a description but not the exact term.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query_text": {
                    "type": "string",
                    "description": "Text to search for (will be embedded and searched)"
                },
                "context_left": {
                    "type": "string",
                    "description": "Left context words (optional, improves search quality)"
                },
                "context_right": {
                    "type": "string",
                    "description": "Right context words (optional, improves search quality)"
                },
                "semantic_tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Filter by semantic tags"
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum results",
                    "default": 10
                }
            },
            "required": ["query_text"]
        }
    },
    # ----- Web Search Tool -----
    {
        "name": "web_search_medical",
        "description": "Search the web for medical information about a term, abbreviation, or concept. Use this for: 1) Medical abbreviations (ETOH, MI, CHF), 2) Disambiguating similar terms, 3) Understanding clinical context, 4) Edge cases where SNOMED alone isn't sufficient.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query (e.g., 'ETOH medical abbreviation meaning', 'difference between angina and myocardial infarction')"
                },
                "focus": {
                    "type": "string",
                    "enum": ["definition", "disambiguation", "clinical_context", "general"],
                    "description": "What aspect to focus on: 'definition' for term meanings, 'disambiguation' to differentiate similar terms, 'clinical_context' for usage in clinical settings, 'general' for broad search",
                    "default": "general"
                }
            },
            "required": ["query"]
        }
    },
    # ----- Enhanced Context Tools -----
    {
        "name": "expand_context",
        "description": "Get a larger context window around the mention. Use when the initial context is insufficient to determine the correct concept.",
        "input_schema": {
            "type": "object",
            "properties": {
                "note_id": {
                    "type": "string",
                    "description": "The note/document ID"
                },
                "start": {
                    "type": "integer",
                    "description": "Start character position of the mention"
                },
                "end": {
                    "type": "integer",
                    "description": "End character position of the mention"
                },
                "window_chars": {
                    "type": "integer",
                    "description": "Number of characters to include before and after (default: 500)",
                    "default": 500
                }
            },
            "required": ["note_id", "start", "end"]
        }
    },
    {
        "name": "get_related_entities",
        "description": "Find other medical entities mentioned in the same note or nearby context. Useful for understanding what conditions, procedures, or anatomical structures are mentioned together.",
        "input_schema": {
            "type": "object",
            "properties": {
                "note_id": {
                    "type": "string",
                    "description": "The note/document ID"
                },
                "start": {
                    "type": "integer",
                    "description": "Start position of current mention (to find nearby entities)"
                },
                "search_window": {
                    "type": "integer",
                    "description": "Character window to search for related entities (default: 1000)",
                    "default": 1000
                }
            },
            "required": ["note_id"]
        }
    },
    {
        "name": "get_full_section",
        "description": "Get the complete text of a clinical section (e.g., 'Physical Exam', 'Assessment and Plan'). Useful when you need the full context of a section to understand a mention.",
        "input_schema": {
            "type": "object",
            "properties": {
                "note_id": {
                    "type": "string",
                    "description": "The note/document ID"
                },
                "section_name": {
                    "type": "string",
                    "description": "Name of the section to retrieve (e.g., 'Physical Exam', 'Assessment', 'History of Present Illness')"
                }
            },
            "required": ["note_id", "section_name"]
        }
    },
    # ----- Decision Tools -----
    {
        "name": "submit_verification",
        "description": "Submit the final verification decision. Call this when you've determined the best concept for the mention.",
        "input_schema": {
            "type": "object",
            "properties": {
                "verified_concept_id": {
                    "type": "string",
                    "description": "The concept ID you've determined is correct (can be from original candidates or a new one you found)"
                },
                "confidence": {
                    "type": "string",
                    "enum": ["high", "medium", "low"],
                    "description": "Your confidence in this assignment"
                },
                "reasoning": {
                    "type": "string",
                    "description": "Brief explanation of why this concept is correct"
                },
                "alternative_concept_id": {
                    "type": "string",
                    "description": "Optional: second-best concept if confidence is not high"
                }
            },
            "required": ["verified_concept_id", "confidence", "reasoning"]
        }
    },
    {
        "name": "flag_for_review",
        "description": "Flag this mention for human review. Use when you cannot determine the correct concept with reasonable confidence.",
        "input_schema": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Why this needs human review (ambiguous mention, no good candidates, etc.)"
                },
                "best_guess_concept_id": {
                    "type": "string",
                    "description": "Your best guess, if any"
                },
                "notes": {
                    "type": "string",
                    "description": "Additional notes for the reviewer"
                }
            },
            "required": ["reason"]
        }
    }
]


# ============================================================================
# DATA LOADERS (Cached for efficiency)
# ============================================================================

@lru_cache(maxsize=1)
def load_snomed_descriptions() -> pd.DataFrame:
    """Load SNOMED descriptions (FSN + synonyms) from RF2."""
    rf2_paths = get_rf2_paths(_get_config())
    desc_path = rf2_paths["description"]

    df = pd.read_csv(
        desc_path,
        sep="\t",
        dtype=str,
        usecols=["conceptId", "term", "typeId", "active"]
    )
    # Keep only active descriptions
    df = df[df["active"] == "1"].copy()
    return df


@lru_cache(maxsize=1)
def load_snomed_relationships() -> pd.DataFrame:
    """Load SNOMED relationships from RF2."""
    rf2_paths = get_rf2_paths(_get_config())
    rel_path = rf2_paths["relationship"]

    df = pd.read_csv(
        rel_path,
        sep="\t",
        dtype=str,
        usecols=["sourceId", "destinationId", "typeId", "active"]
    )
    # Keep only active relationships
    df = df[df["active"] == "1"].copy()
    return df


@lru_cache(maxsize=1)
def load_snomed_concepts() -> pd.DataFrame:
    """Load SNOMED concepts (for active status check)."""
    rf2_paths = get_rf2_paths(_get_config())
    # Concept file is in same directory as description file
    desc_path = Path(rf2_paths["description"])
    concept_path = desc_path.parent / "sct2_Concept_Snapshot_INT_20251101.txt"

    df = pd.read_csv(
        concept_path,
        sep="\t",
        dtype=str,
        usecols=["id", "active"]
    )
    return df


@lru_cache(maxsize=1)
def load_terms_parquet() -> pd.DataFrame:
    """Load pre-processed terms parquet for fast lookup."""
    terms_path = get_terms_parquet_path(_get_config())
    return pd.read_parquet(terms_path)


@lru_cache(maxsize=1)
def load_notes_data() -> dict[str, str]:
    """Load clinical notes into a dict {note_id: text}."""
    paths = get_physionet_paths(_get_config())

    notes = {}
    for key in ["train_notes", "test_notes"]:
        if key in paths and paths[key].exists():
            df = pd.read_csv(paths[key], dtype=str)
            # Assume columns: note_id (or similar) and text
            id_col = "note_id" if "note_id" in df.columns else df.columns[0]
            text_col = "text" if "text" in df.columns else df.columns[1]
            for _, row in df.iterrows():
                notes[str(row[id_col])] = row[text_col]

    return notes


# ============================================================================
# RELATIONSHIP TYPE MAPPINGS
# ============================================================================

RELATIONSHIP_TYPES = {
    "116680003": "Is a",
    "363698007": "Finding site",
    "116676008": "Associated morphology",
    "260686004": "Method",
    "363714003": "Interprets",
    "405813007": "Procedure site - Direct",
    "370135005": "Pathological process",
    "42752001": "Due to",
    "246075003": "Causative agent",
    "363700003": "Direct morphology",
    "405814001": "Procedure site - Indirect",
    "363704007": "Procedure site",
    "260870009": "Priority",
    "408729009": "Finding context",
    "408730004": "Procedure context",
    "408731000": "Temporal context",
    "408732007": "Subject relationship context",
    "246090004": "Associated finding",
    "47429007": "Associated with",
}

FSN_TYPE_ID = "900000000000003001"
SYNONYM_TYPE_ID = "900000000000013009"
IS_A_TYPE_ID = "116680003"


# ============================================================================
# TOOL HANDLERS
# ============================================================================

class ToolHandlers:
    """Handlers for each tool the agent can use."""

    def __init__(self):
        """Initialize with lazy loading."""
        self._descriptions = None
        self._relationships = None
        self._concepts = None
        self._terms = None
        self._notes = None
        self._qdrant_client = None
        self._encoder = None

    @property
    def descriptions(self) -> pd.DataFrame:
        if self._descriptions is None:
            self._descriptions = load_snomed_descriptions()
        return self._descriptions

    @property
    def relationships(self) -> pd.DataFrame:
        if self._relationships is None:
            self._relationships = load_snomed_relationships()
        return self._relationships

    @property
    def concepts(self) -> pd.DataFrame:
        if self._concepts is None:
            self._concepts = load_snomed_concepts()
        return self._concepts

    @property
    def terms(self) -> pd.DataFrame:
        if self._terms is None:
            self._terms = load_terms_parquet()
        return self._terms

    @property
    def notes(self) -> dict[str, str]:
        if self._notes is None:
            self._notes = load_notes_data()
        return self._notes

    def get_qdrant_client(self):
        """Get or create Qdrant client."""
        if self._qdrant_client is None:
            from qdrant_client import QdrantClient
            infra = get_infrastructure_config(_get_config())
            self._qdrant_client = QdrantClient(
                url=infra["qdrant_url"],
                timeout=60
            )
        return self._qdrant_client

    # ----- SNOMED Knowledge Tools -----

    def get_concept_details(self, concept_id: str) -> dict[str, Any]:
        """Get full details for a SNOMED concept."""
        desc_df = self.descriptions
        concept_df = self.concepts

        # Check if concept exists and is active
        concept_row = concept_df[concept_df["id"] == concept_id]
        if concept_row.empty:
            return {"error": f"Concept {concept_id} not found in SNOMED CT"}

        is_active = concept_row.iloc[0]["active"] == "1"

        # Get all descriptions for this concept
        concept_descs = desc_df[desc_df["conceptId"] == concept_id]

        if concept_descs.empty:
            return {"error": f"No descriptions found for concept {concept_id}"}

        # Extract FSN and synonyms
        fsn_row = concept_descs[concept_descs["typeId"] == FSN_TYPE_ID]
        fsn = fsn_row.iloc[0]["term"] if not fsn_row.empty else None

        # Extract semantic tag from FSN
        semantic_tag = None
        if fsn and "(" in fsn and fsn.endswith(")"):
            semantic_tag = fsn[fsn.rfind("(")+1:-1]

        synonyms = concept_descs[concept_descs["typeId"] == SYNONYM_TYPE_ID]["term"].tolist()

        return {
            "concept_id": concept_id,
            "fsn": fsn,
            "semantic_tag": semantic_tag,
            "synonyms": synonyms[:20],  # Limit to 20 synonyms
            "is_active": is_active,
            "synonym_count": len(synonyms)
        }

    def get_concept_parents(self, concept_id: str, include_ancestors: bool = False) -> dict[str, Any]:
        """Get parent concepts via IS-A relationships."""
        rel_df = self.relationships

        # Get direct parents (IS-A relationships where this concept is the source)
        is_a_rels = rel_df[
            (rel_df["sourceId"] == concept_id) &
            (rel_df["typeId"] == IS_A_TYPE_ID)
        ]

        parent_ids = is_a_rels["destinationId"].tolist()

        # Get details for each parent
        parents = []
        for pid in parent_ids[:20]:  # Limit
            details = self.get_concept_details(pid)
            if "error" not in details:
                parents.append({
                    "concept_id": pid,
                    "fsn": details.get("fsn"),
                    "semantic_tag": details.get("semantic_tag")
                })

        result = {
            "concept_id": concept_id,
            "direct_parents": parents,
            "parent_count": len(parent_ids)
        }

        # Optionally get all ancestors
        if include_ancestors:
            ancestors = set(parent_ids)
            to_process = list(parent_ids)

            while to_process and len(ancestors) < 100:  # Limit depth
                current = to_process.pop(0)
                current_parents = rel_df[
                    (rel_df["sourceId"] == current) &
                    (rel_df["typeId"] == IS_A_TYPE_ID)
                ]["destinationId"].tolist()

                for p in current_parents:
                    if p not in ancestors:
                        ancestors.add(p)
                        to_process.append(p)

            result["all_ancestor_ids"] = list(ancestors)[:50]
            result["ancestor_count"] = len(ancestors)

        return result

    def get_concept_children(self, concept_id: str, limit: int = 20) -> dict[str, Any]:
        """Get child concepts (more specific)."""
        rel_df = self.relationships

        # Get children (IS-A relationships where this concept is the destination)
        is_a_rels = rel_df[
            (rel_df["destinationId"] == concept_id) &
            (rel_df["typeId"] == IS_A_TYPE_ID)
        ]

        child_ids = is_a_rels["sourceId"].tolist()

        # Get details for each child
        children = []
        for cid in child_ids[:limit]:
            details = self.get_concept_details(cid)
            if "error" not in details:
                children.append({
                    "concept_id": cid,
                    "fsn": details.get("fsn"),
                    "semantic_tag": details.get("semantic_tag")
                })

        return {
            "concept_id": concept_id,
            "children": children,
            "total_children": len(child_ids)
        }

    def get_concept_relationships(self, concept_id: str) -> dict[str, Any]:
        """Get defining relationships for a concept."""
        rel_df = self.relationships

        # Get all relationships where this concept is the source (excluding IS-A)
        rels = rel_df[
            (rel_df["sourceId"] == concept_id) &
            (rel_df["typeId"] != IS_A_TYPE_ID)
        ]

        relationships = []
        for _, row in rels.iterrows():
            type_id = row["typeId"]
            dest_id = row["destinationId"]

            type_name = RELATIONSHIP_TYPES.get(type_id, f"Unknown ({type_id})")
            dest_details = self.get_concept_details(dest_id)

            relationships.append({
                "relationship_type": type_name,
                "relationship_type_id": type_id,
                "target_concept_id": dest_id,
                "target_fsn": dest_details.get("fsn") if "error" not in dest_details else None
            })

        return {
            "concept_id": concept_id,
            "relationships": relationships[:30],  # Limit
            "relationship_count": len(rels)
        }

    def search_snomed_by_term(
        self,
        query: str,
        semantic_tags: list[str] = None,
        limit: int = 10
    ) -> dict[str, Any]:
        """Search SNOMED terms by text."""
        terms_df = self.terms

        # Case-insensitive search
        query_lower = query.lower()
        mask = terms_df["term"].str.lower().str.contains(query_lower, na=False, regex=False)

        # Filter by semantic tags if provided
        if semantic_tags:
            tags_lower = [t.lower() for t in semantic_tags]
            mask &= terms_df["semantic_tag"].str.lower().isin(tags_lower)

        matches = terms_df[mask].head(limit * 2)  # Get extra for deduplication

        # Deduplicate by concept_id, keeping first (usually most relevant)
        seen_concepts = set()
        results = []

        for _, row in matches.iterrows():
            cid = row["concept_id"]
            if cid not in seen_concepts:
                seen_concepts.add(cid)
                results.append({
                    "concept_id": cid,
                    "term": row["term"],
                    "semantic_tag": row["semantic_tag"],
                    "is_fsn": row["desc_type_id"] == FSN_TYPE_ID
                })
                if len(results) >= limit:
                    break

        return {
            "query": query,
            "results": results,
            "result_count": len(results)
        }

    # ----- Context Tools -----

    def get_note_text(self, note_id: str) -> dict[str, Any]:
        """Get the full text of a clinical note."""
        notes = self.notes

        if note_id not in notes:
            return {"error": f"Note {note_id} not found"}

        text = notes[note_id]
        return {
            "note_id": note_id,
            "text": text,
            "length": len(text)
        }

    def get_clinical_context(
        self,
        note_id: str,
        start: int,
        end: int,
        context_sentences: int = 2
    ) -> dict[str, Any]:
        """Get clinical context around a mention."""
        notes = self.notes

        if note_id not in notes:
            return {"error": f"Note {note_id} not found"}

        text = notes[note_id]
        mention = text[start:end]

        # Simple sentence splitting
        import re
        sentences = re.split(r'(?<=[.!?])\s+', text)

        # Find which sentence contains the mention
        char_pos = 0
        mention_sentence_idx = 0

        for i, sent in enumerate(sentences):
            sent_end = char_pos + len(sent)
            if char_pos <= start < sent_end:
                mention_sentence_idx = i
                break
            char_pos = sent_end + 1  # +1 for space

        # Get surrounding sentences
        start_idx = max(0, mention_sentence_idx - context_sentences)
        end_idx = min(len(sentences), mention_sentence_idx + context_sentences + 1)

        context_sents = sentences[start_idx:end_idx]

        return {
            "note_id": note_id,
            "mention": mention,
            "mention_position": {"start": start, "end": end},
            "context": " ".join(context_sents),
            "sentence_index": mention_sentence_idx,
            "total_sentences": len(sentences)
        }

    def get_note_section(self, note_id: str, start: int) -> dict[str, Any]:
        """Get the clinical section for a position in the note."""
        notes = self.notes

        if note_id not in notes:
            return {"error": f"Note {note_id} not found"}

        text = notes[note_id]

        # Section headings to look for
        SECTION_HEADINGS = [
            "Chief Complaint:", "History of Present Illness:", "Past Medical History:",
            "Social History:", "Family History:", "Allergies:", "Medications:",
            "Physical Exam:", "Physical Examination:", "Review of Systems:",
            "Assessment and Plan:", "Assessment:", "Plan:", "Impression:",
            "Hospital Course:", "Discharge Diagnosis:", "Discharge Instructions:",
            "Labs:", "Laboratory Data:", "Imaging:", "Radiology:",
            "Vital Signs:", "Vitals:", "Procedures:", "Operations:",
        ]

        # Find section boundaries
        section_positions = []
        text_lower = text.lower()

        for heading in SECTION_HEADINGS:
            pos = text_lower.find(heading.lower())
            if pos != -1:
                section_positions.append((pos, heading.rstrip(":")))

        section_positions.sort(key=lambda x: x[0])

        # Find which section contains our position
        current_section = "Unknown"
        for i, (pos, heading) in enumerate(section_positions):
            if pos > start:
                break
            current_section = heading

        return {
            "note_id": note_id,
            "position": start,
            "section": current_section,
            "sections_found": [h for _, h in section_positions]
        }

    # ----- Qdrant Search Tools -----

    def search_similar_concepts(
        self,
        query_text: str,
        context_left: str = "",
        context_right: str = "",
        semantic_tags: list[str] = None,
        limit: int = 10
    ) -> dict[str, Any]:
        """Search Qdrant for similar concepts using embeddings."""
        try:
            import torch
            import torch.nn.functional as F
            from transformers import AutoModel, AutoTokenizer
            from qdrant_client.models import Filter, FieldCondition, MatchAny

            # Initialize encoder if needed
            if self._encoder is None:
                model_name = "microsoft/BiomedNLP-KRISSBERT-PubMed-UMLS-EL"
                self._tokenizer = AutoTokenizer.from_pretrained(model_name)
                self._encoder = AutoModel.from_pretrained(model_name)
                self._encoder.eval()

                # Add entity markers
                special_tokens = ["<ENT>", "</ENT>"]
                self._tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
                self._encoder.resize_token_embeddings(len(self._tokenizer))

                if torch.cuda.is_available():
                    self._encoder = self._encoder.cuda()

            # Format query with entity markers
            query = f"{context_left} <ENT> {query_text} </ENT> {context_right}".strip()

            # Encode
            device = "cuda" if torch.cuda.is_available() else "cpu"
            with torch.inference_mode():
                batch = self._tokenizer(
                    [query],
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt"
                ).to(device)

                out = self._encoder(**batch)
                cls_emb = out.last_hidden_state[:, 0, :]
                query_vec = F.normalize(cls_emb, p=2, dim=1).cpu().numpy().astype(np.float32)[0]

            # Build filter
            search_filter = None
            if semantic_tags:
                search_filter = Filter(
                    must=[FieldCondition(
                        key="semantic_tag",
                        match=MatchAny(any=[t.lower() for t in semantic_tags])
                    )]
                )

            # Search
            client = self.get_qdrant_client()
            infra = get_infrastructure_config(_get_config())
            collection = infra.get("qdrant_collection", "snomed_krissbert")

            results = client.query_points(
                collection_name=collection,
                query=query_vec.tolist(),
                query_filter=search_filter,
                limit=limit * 3,  # Get extra for deduplication
                with_payload=True
            )

            # Deduplicate by concept_id
            seen = set()
            concepts = []
            for point in results.points:
                cid = point.payload.get("concept_id")
                if cid and cid not in seen:
                    seen.add(cid)
                    concepts.append({
                        "concept_id": cid,
                        "term": point.payload.get("term"),
                        "semantic_tag": point.payload.get("semantic_tag"),
                        "score": round(point.score, 4)
                    })
                    if len(concepts) >= limit:
                        break

            return {
                "query": query_text,
                "results": concepts,
                "result_count": len(concepts)
            }

        except Exception as e:
            return {"error": f"Qdrant search failed: {str(e)}"}

    # ----- Web Search Tool -----

    def web_search_medical(self, query: str, focus: str = "general") -> dict[str, Any]:
        """
        Search the web for medical information using DuckDuckGo.
        Focuses search on medical/clinical sources.
        """
        try:
            from ddgs import DDGS

            # Enhance query based on focus
            if focus == "definition":
                enhanced_query = f"{query} medical definition meaning"
            elif focus == "disambiguation":
                enhanced_query = f"{query} vs difference medical"
            elif focus == "clinical_context":
                enhanced_query = f"{query} clinical use healthcare"
            else:
                enhanced_query = f"{query} medical"

            # Perform search
            with DDGS() as ddgs:
                results = list(ddgs.text(
                    enhanced_query,
                    max_results=5,
                    safesearch="moderate"
                ))

            if not results:
                return {
                    "query": query,
                    "focus": focus,
                    "results": [],
                    "note": "No results found"
                }

            # Format results
            formatted = []
            for r in results:
                formatted.append({
                    "title": r.get("title", ""),
                    "snippet": r.get("body", "")[:500],
                    "url": r.get("href", "")
                })

            return {
                "query": query,
                "focus": focus,
                "results": formatted,
                "result_count": len(formatted)
            }

        except ImportError:
            # Fallback: try using requests directly
            try:
                import requests
                from urllib.parse import quote_plus

                search_url = f"https://html.duckduckgo.com/html/?q={quote_plus(query + ' medical')}"
                headers = {"User-Agent": "Mozilla/5.0 (compatible; MedicalSearch/1.0)"}

                resp = requests.get(search_url, headers=headers, timeout=10)

                if resp.status_code == 200:
                    # Simple extraction of snippets
                    import re
                    snippets = re.findall(r'class="result__snippet"[^>]*>([^<]+)', resp.text)
                    titles = re.findall(r'class="result__a"[^>]*>([^<]+)', resp.text)

                    results = []
                    for title, snippet in zip(titles[:5], snippets[:5]):
                        results.append({
                            "title": title.strip(),
                            "snippet": snippet.strip()[:500]
                        })

                    return {
                        "query": query,
                        "focus": focus,
                        "results": results,
                        "result_count": len(results),
                        "note": "Using fallback search method"
                    }

            except Exception as e:
                pass

            return {
                "query": query,
                "error": "Web search unavailable. Install duckduckgo-search: pip install duckduckgo-search",
                "suggestion": "Use SNOMED knowledge tools instead"
            }

        except Exception as e:
            return {"error": f"Web search failed: {str(e)}"}

    # ----- Enhanced Context Tools -----

    def expand_context(
        self,
        note_id: str,
        start: int,
        end: int,
        window_chars: int = 500
    ) -> dict[str, Any]:
        """Get a larger context window around the mention."""
        notes = self.notes

        if note_id not in notes:
            return {"error": f"Note {note_id} not found"}

        text = notes[note_id]
        mention = text[start:end]

        # Calculate expanded window
        context_start = max(0, start - window_chars)
        context_end = min(len(text), end + window_chars)

        # Get the expanded context
        left_context = text[context_start:start]
        right_context = text[end:context_end]

        # Clean up (preserve some structure but normalize whitespace)
        full_context = f"{left_context}[[[{mention}]]]{right_context}"

        return {
            "note_id": note_id,
            "mention": mention,
            "expanded_context": full_context,
            "context_chars": len(left_context) + len(right_context),
            "position": {"start": start, "end": end},
            "window_used": window_chars
        }

    def get_related_entities(
        self,
        note_id: str,
        start: int = None,
        search_window: int = 1000
    ) -> dict[str, Any]:
        """
        Find medical entities mentioned nearby in the note.
        Uses simple pattern matching for common medical terms.
        """
        notes = self.notes

        if note_id not in notes:
            return {"error": f"Note {note_id} not found"}

        text = notes[note_id]

        # Define search region
        if start is not None:
            region_start = max(0, start - search_window)
            region_end = min(len(text), start + search_window)
            search_text = text[region_start:region_end]
        else:
            search_text = text
            region_start = 0

        # Common medical entity patterns
        import re

        # Look for potential medical entities
        entities_found = []

        # Anatomical structures (capitalized body parts)
        anatomy_pattern = r'\b(chest|abdomen|lung|heart|liver|kidney|brain|spine|thorax|pelvis|extremit(?:y|ies))\b'
        for match in re.finditer(anatomy_pattern, search_text, re.IGNORECASE):
            entities_found.append({
                "text": match.group(),
                "type": "anatomy",
                "position": region_start + match.start()
            })

        # Findings/symptoms
        finding_pattern = r'\b(pain|swelling|fever|cough|dyspnea|edema|mass|lesion|tenderness|discharge)\b'
        for match in re.finditer(finding_pattern, search_text, re.IGNORECASE):
            entities_found.append({
                "text": match.group(),
                "type": "finding",
                "position": region_start + match.start()
            })

        # Procedures
        procedure_pattern = r'\b(CT|MRI|X-ray|ultrasound|biopsy|surgery|exam(?:ination)?|assessment)\b'
        for match in re.finditer(procedure_pattern, search_text, re.IGNORECASE):
            entities_found.append({
                "text": match.group(),
                "type": "procedure",
                "position": region_start + match.start()
            })

        # Medications (common suffixes)
        med_pattern = r'\b\w+(?:cin|mab|nib|pril|olol|statin|sartan|azole|mycin)\b'
        for match in re.finditer(med_pattern, search_text, re.IGNORECASE):
            entities_found.append({
                "text": match.group(),
                "type": "medication",
                "position": region_start + match.start()
            })

        # Deduplicate by text
        seen = set()
        unique_entities = []
        for e in entities_found:
            key = e["text"].lower()
            if key not in seen:
                seen.add(key)
                unique_entities.append(e)

        # Sort by position
        unique_entities.sort(key=lambda x: x["position"])

        return {
            "note_id": note_id,
            "search_region": f"chars {region_start}-{region_start + len(search_text)}",
            "entities_found": unique_entities[:20],  # Limit to 20
            "entity_count": len(unique_entities)
        }

    def get_full_section(self, note_id: str, section_name: str) -> dict[str, Any]:
        """Get the complete text of a clinical section."""
        notes = self.notes

        if note_id not in notes:
            return {"error": f"Note {note_id} not found"}

        text = notes[note_id]
        text_lower = text.lower()
        section_lower = section_name.lower()

        # Common section headings (with variations)
        SECTION_HEADINGS = [
            "Chief Complaint", "History of Present Illness", "Past Medical History",
            "Social History", "Family History", "Allergies", "Medications",
            "Physical Exam", "Physical Examination", "Review of Systems",
            "Assessment and Plan", "Assessment", "Plan", "Impression",
            "Hospital Course", "Discharge Diagnosis", "Discharge Instructions",
            "Labs", "Laboratory Data", "Imaging", "Radiology",
            "Vital Signs", "Vitals", "Procedures", "Operations",
            "HPI", "PMH", "ROS", "PE", "A/P"
        ]

        # Find the target section
        section_start = -1
        section_heading = None

        for heading in SECTION_HEADINGS:
            if section_lower in heading.lower() or heading.lower() in section_lower:
                pos = text_lower.find(heading.lower())
                if pos != -1:
                    section_start = pos
                    section_heading = heading
                    break

        if section_start == -1:
            # Try direct search
            pos = text_lower.find(section_lower)
            if pos != -1:
                section_start = pos
                section_heading = section_name

        if section_start == -1:
            return {
                "error": f"Section '{section_name}' not found in note",
                "available_sections": self._find_sections(text)
            }

        # Find section end (next section heading or end of document)
        section_end = len(text)

        for heading in SECTION_HEADINGS:
            pos = text_lower.find(heading.lower() + ":", section_start + len(section_heading))
            if pos == -1:
                pos = text_lower.find("\n" + heading.lower(), section_start + len(section_heading))
            if pos != -1 and pos < section_end:
                section_end = pos

        section_text = text[section_start:section_end].strip()

        return {
            "note_id": note_id,
            "section_name": section_heading,
            "section_text": section_text[:3000],  # Limit length
            "section_length": len(section_text),
            "truncated": len(section_text) > 3000
        }

    def _find_sections(self, text: str) -> list[str]:
        """Helper to find all section headings in a note."""
        SECTION_HEADINGS = [
            "Chief Complaint", "History of Present Illness", "Past Medical History",
            "Social History", "Family History", "Allergies", "Medications",
            "Physical Exam", "Physical Examination", "Review of Systems",
            "Assessment and Plan", "Assessment", "Plan", "Impression",
            "Hospital Course", "Discharge Diagnosis", "Discharge Instructions",
            "Labs", "Laboratory", "Imaging", "Radiology", "Vital Signs"
        ]

        found = []
        text_lower = text.lower()
        for heading in SECTION_HEADINGS:
            if heading.lower() in text_lower:
                found.append(heading)
        return found

    # ----- Decision Tools -----

    def submit_verification(
        self,
        verified_concept_id: str,
        confidence: str,
        reasoning: str,
        alternative_concept_id: str = None
    ) -> dict[str, Any]:
        """Record the verification decision."""
        result = {
            "status": "verified",
            "verified_concept_id": verified_concept_id,
            "confidence": confidence,
            "reasoning": reasoning,
        }

        if alternative_concept_id:
            result["alternative_concept_id"] = alternative_concept_id

        # Try to get concept details, but don't fail if lookup fails
        try:
            details = self.get_concept_details(verified_concept_id)
            result["concept_valid"] = "error" not in details
            if "error" not in details:
                result["verified_fsn"] = details.get("fsn")
                result["verified_semantic_tag"] = details.get("semantic_tag")
        except Exception as e:
            result["concept_valid"] = False
            result["lookup_error"] = str(e)

        return result

    def flag_for_review(
        self,
        reason: str,
        best_guess_concept_id: str = None,
        notes: str = None
    ) -> dict[str, Any]:
        """Flag for human review."""
        result = {
            "status": "flagged_for_review",
            "reason": reason
        }

        if best_guess_concept_id:
            result["best_guess_concept_id"] = best_guess_concept_id
            details = self.get_concept_details(best_guess_concept_id)
            if "error" not in details:
                result["best_guess_fsn"] = details.get("fsn")

        if notes:
            result["reviewer_notes"] = notes

        return result

    def execute(self, tool_name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
        """Execute a tool by name with given input."""
        handlers = {
            "get_concept_details": self.get_concept_details,
            "get_concept_parents": self.get_concept_parents,
            "get_concept_children": self.get_concept_children,
            "get_concept_relationships": self.get_concept_relationships,
            "search_snomed_by_term": self.search_snomed_by_term,
            "get_note_text": self.get_note_text,
            "get_clinical_context": self.get_clinical_context,
            "get_note_section": self.get_note_section,
            "search_similar_concepts": self.search_similar_concepts,
            "web_search_medical": self.web_search_medical,
            "expand_context": self.expand_context,
            "get_related_entities": self.get_related_entities,
            "get_full_section": self.get_full_section,
            "submit_verification": self.submit_verification,
            "flag_for_review": self.flag_for_review,
        }

        if tool_name not in handlers:
            return {"error": f"Unknown tool: {tool_name}"}

        try:
            return handlers[tool_name](**tool_input)
        except Exception as e:
            return {"error": f"Tool execution failed: {str(e)}"}


# Global handlers instance
_handlers = None

def get_tool_handlers() -> ToolHandlers:
    """Get or create the global tool handlers instance."""
    global _handlers
    if _handlers is None:
        _handlers = ToolHandlers()
    return _handlers
