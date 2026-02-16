# SNOMED CT Entity Linking Project Makefile

SHELL := /bin/bash

# Configuration
PYTHON ?= python3
GDRIVE_FILE_ID := 1QdBR7Xw4u0cZaDq-hPv-J8Kq3EWcHiaw
DATA_DIR := research/data
TEMP_ZIP := temp_data.zip
TEMP_EXTRACT_DIR := temp_extract
QDRANT_CONTAINER := qdrant
QDRANT_IMAGE := qdrant/qdrant
QDRANT_PORT_HTTP := 6333
QDRANT_PORT_GRPC := 6334

.PHONY: help get-data clean-data start-qdrant stop-qdrant setup-index api ui test health

help:
	@echo "SNOMED CT Entity Linking - common commands"
	@echo ""
	@echo "Data setup:"
	@echo "  make get-data      Download and unpack challenge data into $(DATA_DIR)/"
	@echo "  make clean-data    Remove files under $(DATA_DIR)/"
	@echo ""
	@echo "Runtime:"
	@echo "  make start-qdrant  Start (or create) local Qdrant container"
	@echo "  make stop-qdrant   Stop local Qdrant container"
	@echo "  make setup-index   Build required SNOMED index artifacts"
	@echo "  make api           Run FastAPI server on :8000"
	@echo "  make ui            Run frontend dev server on :5173"
	@echo "  make health        Check API health endpoint"
	@echo ""
	@echo "Quality:"
	@echo "  make test          Run Python tests via uv"

get-data:
	@echo "Downloading data from Google Drive..."
	@$(PYTHON) -m gdown $(GDRIVE_FILE_ID) -O $(TEMP_ZIP)
	@echo "Extracting data..."
	@mkdir -p $(TEMP_EXTRACT_DIR)
	@unzip -q $(TEMP_ZIP) -d $(TEMP_EXTRACT_DIR)
	@echo "Organizing data..."
	@mkdir -p $(DATA_DIR)
	@cp -r $(TEMP_EXTRACT_DIR)/snomed-research-data/* $(DATA_DIR)/
	@echo "Cleaning up temporary files..."
	@rm -rf $(TEMP_ZIP) $(TEMP_EXTRACT_DIR)
	@find $(DATA_DIR) -name '__MACOSX' -type d -exec rm -rf {} + 2>/dev/null || true
	@find $(DATA_DIR) -name '.DS_Store' -type f -delete 2>/dev/null || true
	@find $(DATA_DIR) -name '._*' -type f -delete 2>/dev/null || true
	@echo "Data setup complete in $(DATA_DIR)/"

clean-data:
	@echo "Removing files under $(DATA_DIR)/..."
	@rm -rf $(DATA_DIR)/*
	@echo "Data cleaned."

start-qdrant:
	@if docker ps -a --format '{{.Names}}' | grep -q '^$(QDRANT_CONTAINER)$$'; then \
		echo "Starting existing $(QDRANT_CONTAINER) container..."; \
		docker start $(QDRANT_CONTAINER) >/dev/null; \
	else \
		echo "Creating $(QDRANT_CONTAINER) container..."; \
		docker run -d --name $(QDRANT_CONTAINER) \
			-p $(QDRANT_PORT_HTTP):6333 -p $(QDRANT_PORT_GRPC):6334 \
			$(QDRANT_IMAGE) >/dev/null; \
	fi
	@echo "Qdrant is available on http://localhost:$(QDRANT_PORT_HTTP)"

stop-qdrant:
	@if docker ps --format '{{.Names}}' | grep -q '^$(QDRANT_CONTAINER)$$'; then \
		echo "Stopping $(QDRANT_CONTAINER)..."; \
		docker stop $(QDRANT_CONTAINER) >/dev/null; \
	else \
		echo "$(QDRANT_CONTAINER) is not running."; \
	fi

setup-index:
	@$(PYTHON) research/scripts/run_full_pipeline.py --setup --linker-model krissbert

api:
	@$(PYTHON) run_api.py --reload

ui:
	@cd frontend && npm install && npm run dev

test:
	@UV_CACHE_DIR=/tmp/uv-cache PYTHONPYCACHEPREFIX=/tmp uv run --no-sync pytest -v

health:
	@curl -sS http://localhost:8000/health | $(PYTHON) -m json.tool
