# SNOMED CT Entity Linking Project Makefile

# Configuration
GDRIVE_FILE_ID := 1QdBR7Xw4u0cZaDq-hPv-J8Kq3EWcHiaw
DATA_DIR := research/data
TEMP_ZIP := temp_data.zip
TEMP_EXTRACT_DIR := temp_extract

.PHONY: get-data clean-data help

help:
	@echo "Available commands:"
	@echo "  make get-data   - Download and set up research data from Google Drive"
	@echo "  make clean-data - Remove all data files"

get-data:
	@echo "Downloading data from Google Drive..."
	python -m gdown $(GDRIVE_FILE_ID) -O $(TEMP_ZIP)
	@echo "Extracting data..."
	mkdir -p $(TEMP_EXTRACT_DIR)
	unzip -q $(TEMP_ZIP) -d $(TEMP_EXTRACT_DIR)
	@echo "Organizing data..."
	mkdir -p $(DATA_DIR)
	cp -r $(TEMP_EXTRACT_DIR)/snomed-research-data/* $(DATA_DIR)/
	@echo "Cleaning up..."
	rm -rf $(TEMP_ZIP) $(TEMP_EXTRACT_DIR)
	find $(DATA_DIR) -name '__MACOSX' -type d -exec rm -rf {} + 2>/dev/null || true
	find $(DATA_DIR) -name '.DS_Store' -type f -delete 2>/dev/null || true
	find $(DATA_DIR) -name '._*' -type f -delete 2>/dev/null || true
	@echo "Data setup complete! Files are in $(DATA_DIR)/"

clean-data:
	@echo "Removing data files..."
	rm -rf $(DATA_DIR)/*
	@echo "Data cleaned."
