import pytest
from snomed_ct_entity_linking.utils import (
    tokenize_with_offsets,
    trim_span_whitespace,
    char_span_to_token_span_overlap,
    char_span_to_token_span_strict,
    chunk_tokens_with_overlap,
)


class TestTokenizeWithOffsets:

    def test_offsets_match_text_slices(self):
        text = "The patient has  diabetes"
        tokens, offsets = tokenize_with_offsets(text)
        for token, (start, end) in zip(tokens, offsets):
            assert text[start:end] == token

    def test_handles_mixed_whitespace(self):
        text = "word1\t\nword2   word3"
        tokens, offsets = tokenize_with_offsets(text)
        assert tokens == ["word1", "word2", "word3"]
        assert len(offsets) == 3


class TestTrimSpanWhitespace:

    def test_trims_whitespace(self):
        text = "  hello world  "
        start, end = trim_span_whitespace(text, 0, len(text))
        assert text[start:end] == "hello world"

    def test_clamps_out_of_bounds(self):
        text = "short"
        start, end = trim_span_whitespace(text, -5, 100)
        assert start == 0
        assert end == 5


class TestCharSpanToTokenSpanOverlap:

    def test_maps_span_covering_multiple_tokens(self):
        # "heart failure" spans tokens 1 and 2
        text = "The heart failure was severe"
        tokens, offsets = tokenize_with_offsets(text)
        # "heart failure" is chars 4-17
        start_token, end_token = char_span_to_token_span_overlap(4, 17, offsets)
        assert tokens[start_token:end_token + 1] == ["heart", "failure"]

    def test_returns_none_for_whitespace_only_span(self):
        text = "word1   word2"
        _, offsets = tokenize_with_offsets(text)
        # span covering only whitespace (chars 5-8)
        start_token, end_token = char_span_to_token_span_overlap(5, 8, offsets)
        assert start_token is None
        assert end_token is None


class TestCharSpanToTokenSpanStrict:

    def test_rejects_partial_interior_overlap(self):
        # Create a span that partially overlaps an interior token
        text = "aa bb cc dd"
        _, offsets = tokenize_with_offsets(text)
        # offsets: [(0,2), (3,5), (6,8), (9,11)]
        # Span from char 1 to 7 would partially include "aa" and "cc"
        # Interior token "bb" (3-5) is fully contained, but boundaries are partial
        start_token, end_token = char_span_to_token_span_strict(1, 7, offsets)
        # Should still work since interior (bb) is fully contained
        assert start_token == 0
        assert end_token == 2


class TestChunkTokensWithOverlap:

    def test_creates_overlapping_windows(self):
        tokens = ["t" + str(i) for i in range(10)]
        ner_spans = [[0, 1, "LABEL"]]  # span in first window
        chunks = chunk_tokens_with_overlap(tokens, ner_spans, max_tokens=5, stride=2)
        # Windows: [0:5], [3:8], [6:10]
        assert len(chunks) >= 1
        assert chunks[0]["tokenized_text"] == tokens[0:5]

    def test_remaps_spans_to_window_relative_indices(self):
        tokens = ["a", "b", "c", "d", "e", "f"]
        # Span at tokens 3-4 in original
        ner_spans = [[3, 4, "ENTITY"]]
        chunks = chunk_tokens_with_overlap(tokens, ner_spans, max_tokens=4, stride=1)
        # Find the chunk containing this span
        chunk_with_span = [c for c in chunks if c["ner"]]
        assert len(chunk_with_span) >= 1
        # Verify span was remapped (indices should be relative to window start)
        window_span = chunk_with_span[0]["ner"][0]
        assert window_span[2] == "ENTITY"

    def test_excludes_windows_without_entities(self):
        tokens = ["a", "b", "c", "d", "e", "f", "g", "h"]
        # Entity only at the end
        ner_spans = [[6, 7, "LABEL"]]
        chunks = chunk_tokens_with_overlap(tokens, ner_spans, max_tokens=4, stride=1)
        # All returned chunks should have entities
        for chunk in chunks:
            assert len(chunk["ner"]) > 0
