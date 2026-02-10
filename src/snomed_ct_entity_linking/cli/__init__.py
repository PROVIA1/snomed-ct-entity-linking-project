"""CLI entry points for SNOMED CT Entity Linking setup tasks.

This package provides command-line tools for offline setup:
- extract-terms: Extract SNOMED CT terms from RF2 files to parquet
- build-index: Build Qdrant KRISSBERT vector index
- generate-blacklist: Generate blacklist from training predictions
- extract-surface-forms: Extract surface forms for Aho-Corasick matching
"""
