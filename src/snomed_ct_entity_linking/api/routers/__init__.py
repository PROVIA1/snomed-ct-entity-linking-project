"""
API routers.
"""

from snomed_ct_entity_linking.api.routers import concepts, extract, health, link, mentions

__all__ = ["health", "extract", "mentions", "link", "concepts"]
