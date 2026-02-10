"""FastAPI dependency injection for the Entity Linking API."""

import os
from functools import lru_cache

from ..config import load_config
from .pipeline import EntityLinkingPipeline


@lru_cache
def get_pipeline() -> EntityLinkingPipeline:
    """
    Singleton pipeline instance loaded once at startup.

    Configuration priority (highest to lowest):
    1. Environment variables (SURFACE_FORMS_PATH, BLACKLIST_PATH, etc.)
    2. Config file (config.yaml api section)
    3. Defaults

    Returns:
        Fully initialized EntityLinkingPipeline
    """
    config = load_config()
    api_config = config.api

    # Defaults
    gliner_threshold = 0.5
    gliner_labels = None
    topk = 10
    surface_forms_path = None
    blacklist_path = None

    # Load from config if available
    if api_config:
        gliner_threshold = api_config.gliner_threshold
        gliner_labels = api_config.gliner_labels
        topk = api_config.topk
        surface_forms_path = api_config.surface_forms
        blacklist_path = api_config.blacklist

    # Override with environment variables if set
    if os.getenv("SURFACE_FORMS_PATH"):
        surface_forms_path = os.getenv("SURFACE_FORMS_PATH")
    if os.getenv("BLACKLIST_PATH"):
        blacklist_path = os.getenv("BLACKLIST_PATH")
    if os.getenv("GLINER_THRESHOLD"):
        gliner_threshold = float(os.getenv("GLINER_THRESHOLD"))
    if os.getenv("TOPK"):
        topk = int(os.getenv("TOPK"))

    return EntityLinkingPipeline(
        gliner_threshold=gliner_threshold,
        gliner_labels=gliner_labels,
        surface_forms_path=surface_forms_path,
        blacklist_path=blacklist_path,
        topk=topk,
    )


def get_pipeline_status() -> dict:
    """
    Check if pipeline is loaded without triggering initialization.

    Returns:
        Dict with 'loaded' boolean and optional 'error' message
    """
    try:
        # Check if cached
        if get_pipeline.cache_info().currsize > 0:
            return {"loaded": True}
        return {"loaded": False}
    except Exception as e:
        return {"loaded": False, "error": str(e)}


def check_pipeline_health() -> dict:
    """
    Check health of all pipeline components.

    Returns:
        Dict with health status of each component:
        - initialized: Whether pipeline is loaded
        - qdrant_connected: Whether Qdrant is reachable
        - gliner_loaded: Whether GLiNER model is loaded
        - linker_loaded: Whether EntityLinker is loaded
    """
    status = {
        "initialized": False,
        "qdrant_connected": False,
        "gliner_loaded": False,
        "linker_loaded": False,
    }

    try:
        # Check if pipeline is cached (initialized)
        if get_pipeline.cache_info().currsize > 0:
            pipeline = get_pipeline()
            status["initialized"] = True
            status["gliner_loaded"] = pipeline.gliner is not None
            status["linker_loaded"] = pipeline.linker is not None

            # Check Qdrant connection via linker's client
            if pipeline.linker is not None and hasattr(pipeline.linker, "client"):
                try:
                    pipeline.linker.client.get_collections()
                    status["qdrant_connected"] = True
                except Exception:
                    status["qdrant_connected"] = False
    except Exception:
        pass

    return status
