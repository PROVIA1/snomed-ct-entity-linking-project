import pytest
import tempfile
import json
from pathlib import Path

from snomed_ct_entity_linking.data import (
    extract_mention_text,
    create_note_text_lookup,
    build_parent_map,
    get_descendants,
    clean_annotations,
    load_blacklist,
)


class TestExtractMentionText:
    """Test bounds checking for mention extraction."""

    def test_valid_extraction(self):
        assert extract_mention_text("hello world", 0, 5) == "hello"

    def test_negative_start(self):
        assert extract_mention_text("hello", -1, 3) is None

    def test_negative_end(self):
        assert extract_mention_text("hello", 0, -1) is None

    def test_start_greater_than_end(self):
        assert extract_mention_text("hello", 5, 3) is None

    def test_end_beyond_text_length(self):
        assert extract_mention_text("hello", 0, 100) is None

    def test_exact_bounds(self):
        assert extract_mention_text("hello", 0, 5) == "hello"


class TestCreateNoteTextLookup:

    def test_creates_dict_from_notes(self):
        notes = [
            {"note_id": "A", "text": "First note"},
            {"note_id": "B", "text": "Second note"},
        ]
        lookup = create_note_text_lookup(notes)
        assert lookup["A"] == "First note"
        assert lookup["B"] == "Second note"
        assert len(lookup) == 2

    def test_empty_notes(self):
        assert create_note_text_lookup([]) == {}


class TestBuildParentMap:
    """Test parent map construction from relationships."""

    def test_builds_child_to_parent_mapping(self):
        relationships = [
            {"source_id": 1, "destination_id": 10, "type_id": 116680003},
            {"source_id": 2, "destination_id": 10, "type_id": 116680003},
            {"source_id": 3, "destination_id": 1, "type_id": 116680003},
        ]
        parent_map = build_parent_map(relationships)

        assert parent_map[1] == {10}
        assert parent_map[2] == {10}
        assert parent_map[3] == {1}
        assert 10 not in parent_map  # Root has no parents

    def test_multiple_parents(self):
        # Concept 5 has two parents: 10 and 20
        relationships = [
            {"source_id": 5, "destination_id": 10, "type_id": 116680003},
            {"source_id": 5, "destination_id": 20, "type_id": 116680003},
        ]
        parent_map = build_parent_map(relationships)
        assert parent_map[5] == {10, 20}

    def test_empty_relationships(self):
        assert build_parent_map([]) == {}


class TestGetDescendants:
    """Test BFS traversal for finding descendants."""

    def test_finds_all_descendants(self):
        # Tree: 100 -> 10,20 -> 1,2,3
        #       100
        #      /   \
        #    10     20
        #   / \      \
        #  1   2      3
        parent_map = {
            10: {100},
            20: {100},
            1: {10},
            2: {10},
            3: {20},
        }
        descendants = get_descendants(100, parent_map)
        assert descendants == {10, 20, 1, 2, 3}

    def test_leaf_node_has_no_descendants(self):
        parent_map = {1: {10}, 2: {10}}
        descendants = get_descendants(1, parent_map)
        assert descendants == set()

    def test_root_not_in_parent_map(self):
        # Root 100 has children but isn't in parent_map itself
        parent_map = {10: {100}, 20: {100}}
        descendants = get_descendants(100, parent_map)
        assert descendants == {10, 20}

    def test_empty_parent_map(self):
        assert get_descendants(100, {}) == set()


class TestCleanAnnotations:
    """Test annotation filtering by clinical hierarchy."""

    def test_keeps_procedure_annotations(self):
        annotations = [{"note_id": "1", "start": 0, "end": 5, "concept_id": "123"}]
        active = {123}
        proc_set = {123}
        find_set = set()
        body_set = set()

        result = clean_annotations(annotations, active, proc_set, find_set, body_set)
        assert len(result) == 1

    def test_keeps_finding_annotations(self):
        annotations = [{"note_id": "1", "start": 0, "end": 5, "concept_id": "456"}]
        active = {456}
        proc_set = set()
        find_set = {456}
        body_set = set()

        result = clean_annotations(annotations, active, proc_set, find_set, body_set)
        assert len(result) == 1

    def test_removes_inactive_concepts(self):
        annotations = [{"note_id": "1", "start": 0, "end": 5, "concept_id": "999"}]
        active = {123}  # 999 not active
        proc_set = {999}
        find_set = set()
        body_set = set()

        result = clean_annotations(annotations, active, proc_set, find_set, body_set)
        assert len(result) == 0

    def test_removes_non_clinical_concepts(self):
        annotations = [{"note_id": "1", "start": 0, "end": 5, "concept_id": "888"}]
        active = {888}  # Active but not in any clinical hierarchy
        proc_set = set()
        find_set = set()
        body_set = set()

        result = clean_annotations(annotations, active, proc_set, find_set, body_set)
        assert len(result) == 0

    def test_handles_invalid_concept_id(self):
        annotations = [{"note_id": "1", "start": 0, "end": 5, "concept_id": "not_a_number"}]
        result = clean_annotations(annotations, {123}, {123}, set(), set())
        assert len(result) == 0

    def test_mixed_annotations(self):
        annotations = [
            {"note_id": "1", "start": 0, "end": 5, "concept_id": "100"},   # procedure
            {"note_id": "1", "start": 10, "end": 15, "concept_id": "200"}, # finding
            {"note_id": "1", "start": 20, "end": 25, "concept_id": "999"}, # inactive
            {"note_id": "1", "start": 30, "end": 35, "concept_id": "888"}, # not clinical
        ]
        active = {100, 200, 888}
        proc_set = {100}
        find_set = {200}
        body_set = set()

        result = clean_annotations(annotations, active, proc_set, find_set, body_set)
        assert len(result) == 2
        concept_ids = {a["concept_id"] for a in result}
        assert concept_ids == {"100", "200"}


class TestLoadBlacklist:
    """Test blacklist loading from JSON with two formats."""

    def test_loads_list_format(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(["Term One", "TERM TWO", "  term three  "], f)
            path = f.name

        try:
            result = load_blacklist(path)
            assert result == {"term one", "term two", "term three"}
        finally:
            Path(path).unlink()

    def test_loads_dict_format(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"blacklist": ["Alpha", "Beta"]}, f)
            path = f.name

        try:
            result = load_blacklist(path)
            assert result == {"alpha", "beta"}
        finally:
            Path(path).unlink()

    def test_invalid_format_raises(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"wrong_key": ["a", "b"]}, f)
            path = f.name

        try:
            with pytest.raises(ValueError, match="Invalid blacklist format"):
                load_blacklist(path)
        finally:
            Path(path).unlink()

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_blacklist("/nonexistent/path.json")
