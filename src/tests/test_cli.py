"""Tests for CLI modules."""

from unittest.mock import MagicMock, mock_open, patch

import pytest


class TestExtractTermsCLI:
    """Tests for extract_terms CLI module."""

    @patch("snomed_ct_entity_linking.cli.extract_terms.load_config")
    @patch("snomed_ct_entity_linking.cli.extract_terms.extract_snomed_terms")
    @patch("snomed_ct_entity_linking.cli.extract_terms.save_to_parquet")
    def test_main_calls_extract_and_save(self, mock_save, mock_extract, mock_config):
        """Test that main() calls extract_snomed_terms and save_to_parquet."""
        from snomed_ct_entity_linking.cli.extract_terms import main

        # Setup mocks
        mock_config.return_value.data.snomed.concept_file = "concept.txt"
        mock_config.return_value.data.snomed.description_file = "description.txt"
        mock_config.return_value.data.terms_parquet = "terms.parquet"
        mock_extract.return_value = [{"concept_id": "123", "term": "test"}]

        # Run
        main()

        # Verify
        mock_extract.assert_called_once_with(
            "concept.txt",
            "description.txt",
        )
        mock_save.assert_called_once()

    @patch("snomed_ct_entity_linking.cli.extract_terms.load_config")
    @patch("snomed_ct_entity_linking.cli.extract_terms.extract_snomed_terms")
    @patch("snomed_ct_entity_linking.cli.extract_terms.save_to_parquet")
    def test_main_uses_config_paths(self, _mock_save, mock_extract, mock_config):
        """Test that main() uses paths from config."""
        from snomed_ct_entity_linking.cli.extract_terms import main

        mock_config.return_value.data.snomed.concept_file = "/custom/concept.txt"
        mock_config.return_value.data.snomed.description_file = "/custom/desc.txt"
        mock_config.return_value.data.terms_parquet = "/output/terms.parquet"
        mock_extract.return_value = []

        main()

        mock_extract.assert_called_once_with(
            "/custom/concept.txt",
            "/custom/desc.txt",
        )


class TestExtractSurfaceFormsCLI:
    """Tests for extract_surface_forms CLI module."""

    @patch("snomed_ct_entity_linking.cli.extract_surface_forms.load_config")
    @patch("snomed_ct_entity_linking.cli.extract_surface_forms.load_notes")
    @patch("snomed_ct_entity_linking.cli.extract_surface_forms.load_annotations")
    @patch("snomed_ct_entity_linking.cli.extract_surface_forms.extract_surface_forms")
    @patch("builtins.open", new_callable=mock_open)
    @patch("snomed_ct_entity_linking.cli.extract_surface_forms.Path")
    def test_main_extracts_and_saves(
        self,
        mock_path,
        _mock_file,
        mock_extract_sf,
        mock_load_ann,
        mock_load_notes,
        mock_config,
    ):
        """Test that main() extracts surface forms and saves to JSON."""
        import sys

        from snomed_ct_entity_linking.cli.extract_surface_forms import main

        # Setup mocks
        mock_config.return_value.data.physionet.train_notes = "notes.csv"
        mock_config.return_value.data.physionet.train_annotations = "annotations.csv"
        mock_load_notes.return_value = [{"note_id": "1", "text": "test note"}]
        mock_load_ann.return_value = [{"note_id": "1", "start": 0, "end": 4}]
        mock_extract_sf.return_value = {"test", "note"}

        # Mock Path
        mock_path_instance = MagicMock()
        mock_path_instance.parent.mkdir = MagicMock()
        mock_path.return_value = mock_path_instance

        # Mock sys.argv for argparse
        with patch.object(sys, "argv", ["extract-surface-forms"]):
            main()

        # Verify extraction was called
        mock_load_notes.assert_called_once()
        mock_load_ann.assert_called_once()
        mock_extract_sf.assert_called_once()


class TestGenerateBlacklistCLI:
    """Tests for generate_blacklist CLI module."""

    def test_load_predictions_parses_csv(self, tmp_path):
        """Test load_predictions parses CSV correctly."""
        from snomed_ct_entity_linking.cli.generate_blacklist import load_predictions

        # Create test CSV
        csv_content = "note_id,start,end,text\n1,0,5,fever\n1,10,15,cough\n"
        csv_path = tmp_path / "predictions.csv"
        csv_path.write_text(csv_content)

        predictions = load_predictions(csv_path)

        assert len(predictions) == 2
        assert predictions[0]["note_id"] == "1"
        assert predictions[0]["start"] == 0
        assert predictions[0]["end"] == 5
        assert predictions[0]["text"] == "fever"

    def test_load_predictions_handles_mention_column(self, tmp_path):
        """Test load_predictions handles 'mention' column name."""
        from snomed_ct_entity_linking.cli.generate_blacklist import load_predictions

        csv_content = "note_id,start,end,mention\n1,0,5,fever\n"
        csv_path = tmp_path / "predictions.csv"
        csv_path.write_text(csv_content)

        predictions = load_predictions(csv_path)

        assert predictions[0]["text"] == "fever"

    def test_load_predictions_file_not_found(self):
        """Test load_predictions raises FileNotFoundError."""
        from snomed_ct_entity_linking.cli.generate_blacklist import load_predictions

        with pytest.raises(FileNotFoundError):
            load_predictions("/nonexistent/file.csv")


class TestBuildIndexCLI:
    """Tests for build_index CLI module."""

    @patch("snomed_ct_entity_linking.cli.build_index.load_config")
    @patch("snomed_ct_entity_linking.cli.build_index.load_snomed_terms_for_indexing")
    @patch("snomed_ct_entity_linking.cli.build_index.load_train_mentions_with_context")
    @patch("snomed_ct_entity_linking.cli.build_index.load_athena_synonyms")
    @patch("snomed_ct_entity_linking.cli.build_index.KrissbertEncoder")
    @patch("snomed_ct_entity_linking.cli.build_index.connect_qdrant")
    @patch("snomed_ct_entity_linking.cli.build_index.SnomedIndexBuilder")
    def test_main_loads_all_data_sources(
        self,
        mock_builder,
        _mock_qdrant,
        _mock_encoder,
        mock_athena,
        mock_train,
        mock_snomed,
        mock_config,
    ):
        """Test that main() loads all data sources."""
        import sys

        import pandas as pd

        # Setup config mock
        mock_config.return_value.data.terms_parquet = "terms.parquet"
        mock_config.return_value.data.physionet.train_notes = "notes.csv"
        mock_config.return_value.data.physionet.train_annotations = "annotations.csv"
        mock_config.return_value.data.athena.concept_file = "concept.csv"
        mock_config.return_value.data.athena.relationship_file = "rel.csv"
        mock_config.return_value.data.snomed.relationship_file = None
        mock_config.return_value.infrastructure.qdrant_collection = "test"

        # Setup data mocks
        mock_snomed.return_value = pd.DataFrame(
            {
                "concept_id": ["123"],
                "term": ["test"],
                "semantic_tag": ["finding"],
                "source": ["snomed"],
                "section": [None],
                "left_ctx": [""],
                "right_ctx": [""],
            }
        )
        mock_train.return_value = pd.DataFrame()
        mock_athena.return_value = pd.DataFrame()

        # Setup builder mock
        mock_builder_instance = MagicMock()
        mock_builder_instance.build.return_value = 100
        mock_builder.return_value = mock_builder_instance

        # Import and run with mocked argv
        from snomed_ct_entity_linking.cli.build_index import main

        with patch.object(sys, "argv", ["build-index"]):
            main()

        # Verify data loading was called
        mock_snomed.assert_called_once()
        mock_train.assert_called_once()
        mock_athena.assert_called_once()
        mock_builder_instance.build.assert_called_once()
