#!/usr/bin/env python3
"""
Entry point for the SNOMED CT Entity Linking API.

Usage:
    python run_api.py
    python run_api.py --host 0.0.0.0 --port 8080
    python run_api.py --reload  # Development mode with auto-reload

Prerequisites:
    1. Qdrant must be running: docker start qdrant
    2. SNOMED index must exist in Qdrant
    3. Run setup if needed: python research/scripts/run_full_pipeline.py --setup
"""
import argparse

import uvicorn


def main():
    parser = argparse.ArgumentParser(
        description="Run the SNOMED CT Entity Linking API"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host to bind to (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind to (default: 8000)",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development",
    )
    args = parser.parse_args()

    print()
    print("=" * 60)
    print("  SNOMED CT Entity Linking API")
    print("=" * 60)
    print(f"  Host: {args.host}")
    print(f"  Port: {args.port}")
    print(f"  Swagger docs: http://localhost:{args.port}/docs")
    print("=" * 60)
    print()

    uvicorn.run(
        "research.scripts.api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
