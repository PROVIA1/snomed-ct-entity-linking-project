"""Constants for SNOMED CT Entity Linking.

This module contains shared constants used across Stage 2 components:
- Entity markers for KRISSBERT encoding
- Section headers for clinical note parsing
- SNOMED relationship types for ontology context
- Type mappings for semantic filtering
- Vocabulary exclusion lists
"""

# =============================================================================
# KRISSBERT Entity Markers
# =============================================================================

ENT_START = "<ENT>"
ENT_END = "</ENT>"
DEFAULT_MAX_LEN = 128
DEFAULT_CONTEXT_WINDOW = 25
DEFAULT_BATCH_SIZE = 256


# =============================================================================
# Clinical Note Section Headers
# =============================================================================

DEFAULT_SECTION_HEADERS = [
    "Name:",
    "Unit No:",
    "Admission Date:",
    "Discharge Date:",
    "Date of Birth:",
    "Sex:",
    "Service:",
    "Allergies:",
    "Attending:",
    "Chief Complaint:",
    "History of Present Illness:",
    "Past Medical History:",
    "Social History:",
    "Family History:",
    "Physical Exam:",
    "Pathology:",
    "Brief Hospital Course:",
    "Medications on Admission:",
    "Discharge Medications:",
    "Discharge Disposition:",
    "Discharge Diagnosis:",
    "Discharge Condition:",
    "Discharge Instructions:",
    "Followup Instructions:",
    "Discharge:",
    "Pertinent Results:",
    "Studies:",
    "Major Surgical or Invasive Procedure:",
    "Review of systems:",
    "REVIEW OF SYSTEMS:",
    "ROS:",
    "Labs:",
    "Imaging:",
    "LABS:",
    "Vitals:",
    "Active Issues:",
    "Chronic Issues:",
    "Transitional Issues:",
    "FINAL DIAGNOSIS:",
    "Assessment and Plan:",
]

# Sections to skip (admin/metadata, not clinical content)
NOISY_SECTIONS = {
    "Name:",
    "Unit No:",
    "Admission Date:",
    "Discharge Date:",
    "Date of Birth:",
    "Sex:",
    "Service:",
    "Attending:",
    "Medications on Admission:",
    "Discharge Medications:",
    "Followup Instructions:",
}

# Sections where context doesn't help (structured lists)
# Use term only, no surrounding context
NO_CONTEXT_SECTIONS = {
    "Chief Complaint:",
    "Allergies:",
    "Major Surgical or Invasive Procedure:",
}


# =============================================================================
# SNOMED Relationship Types (for ontology pseudo-sentences)
# =============================================================================

RELATIONSHIP_TYPES = {
    "116680003": "Is a",
    "363698007": "Finding site",
    "116676008": "Associated morphology",
    "260686004": "Method",
    "363714003": "Interprets",
    "405813007": "Procedure site",
    "370135005": "Pathological process",
    "42752001": "Due to",
    "246075003": "Causative agent",
    "363700003": "Direct morphology",
    "405814001": "Procedure site indirect",
}


# =============================================================================
# Semantic Type Mapping (for filtered search)
# =============================================================================

TYPE_TO_PARENT = {
    # Procedure types
    "procedure": "procedure",
    "regime/therapy": "procedure",
    "Procedure": "procedure",
    "Regime/therapy": "procedure",
    # Body structure types
    "body structure": "body structure",
    "morphologic abnormality": "body structure",
    "cell structure": "body structure",
    "Body structure": "body structure",
    "Morphologic abnormality": "body structure",
    "Cell structure": "body structure",
    # Finding types
    "finding": "finding",
    "disorder": "finding",
    "clinical finding": "finding",
    "Finding": "finding",
    "Disorder": "finding",
    "Clinical finding": "finding",
}

VALID_PARENT_TYPES = {"procedure", "body structure", "finding"}

# Semantic tags to include for term extraction (clinical concepts)
DEFAULT_SEMANTIC_TAGS = {
    "procedure",
    "body structure",
    "finding",
    "disorder",
    "morphologic abnormality",
    "regime/therapy",
    "cell structure",
}


# =============================================================================
# Athena/OMOP Vocabulary Exclusions
# =============================================================================

# Vocabularies to exclude when loading Athena synonyms
# These are either the source vocabulary or have quality/relevance issues
INVALID_VOCABS = (
    "SNOMED",
    "CAP",
    "CPT4",
    "MedDRA",
    "Gemscript",
    "ICD10CN",
    "ICD10GM",
    "ICD9ProcCN",
    "OPS",
)


# =============================================================================
# SNOMED RF2 Type IDs
# =============================================================================

FSN_TYPE_ID = "900000000000003001"  # Fully Specified Name
SYNONYM_TYPE_ID = "900000000000013009"  # Synonym
INFERRED_RELATIONSHIP_TYPE = "900000000000011006"  # Inferred relationship
