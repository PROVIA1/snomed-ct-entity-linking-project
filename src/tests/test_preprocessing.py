"""Tests for the preprocessing module."""

from snomed_ct_entity_linking.preprocessing import (
    SpanFilter,
    SpanFilterConfig,
    _is_anon,
    _is_digits_only,
    _is_header_label,
    _is_lab_value_pattern,
    _is_punct_or_space,
    _is_stopword,
)


class TestHelperFunctions:
    """Tests for private helper functions."""

    def test_is_punct_or_space_punctuation(self):
        """Punctuation-only strings are detected."""
        assert _is_punct_or_space("...")
        assert _is_punct_or_space("!!!")
        assert _is_punct_or_space(".,;:")

    def test_is_punct_or_space_whitespace(self):
        """Whitespace-only strings are detected."""
        assert _is_punct_or_space("   ")
        assert _is_punct_or_space("\t\n")

    def test_is_punct_or_space_underscores(self):
        """Underscores are treated as punctuation."""
        assert _is_punct_or_space("___")
        assert _is_punct_or_space("_")

    def test_is_punct_or_space_mixed_text(self):
        """Mixed text with letters is not punctuation-only."""
        assert not _is_punct_or_space("hello!")
        assert not _is_punct_or_space("a")

    def test_is_anon_triple_underscore(self):
        """Triple underscore patterns are anonymous."""
        assert _is_anon("___")
        assert _is_anon("Patient ___")
        assert _is_anon("___ years old")

    def test_is_anon_underscore_only(self):
        """Pure underscore strings are anonymous."""
        assert _is_anon("_____")
        assert _is_anon("__")

    def test_is_anon_regular_text(self):
        """Regular text is not anonymous."""
        assert not _is_anon("patient")
        assert not _is_anon("hello_world")  # single underscore

    def test_is_stopword_common_words(self):
        """Common stopwords are detected."""
        assert _is_stopword("the")
        assert _is_stopword("and")
        assert _is_stopword("is")
        assert _is_stopword("a")

    def test_is_stopword_case_insensitive(self):
        """Stopword check is case-insensitive."""
        assert _is_stopword("THE")
        assert _is_stopword("The")

    def test_is_stopword_non_stopwords(self):
        """Non-stopwords are not detected."""
        assert not _is_stopword("diabetes")
        assert not _is_stopword("fever")

    def test_is_stopword_mixed_text(self):
        """Mixed text with numbers/punctuation is not a stopword."""
        assert not _is_stopword("the1")
        assert not _is_stopword("the!")

    def test_is_digits_only(self):
        """Numeric-only strings are detected."""
        assert _is_digits_only("123")
        assert _is_digits_only("0")
        assert _is_digits_only("999999")

    def test_is_digits_only_with_text(self):
        """Text with numbers is not digits-only."""
        assert not _is_digits_only("12a")
        assert not _is_digits_only("a12")

    def test_is_digits_only_with_decimals(self):
        """Decimals are not digits-only (contains period)."""
        assert not _is_digits_only("12.5")

    def test_is_lab_value_pattern_simple(self):
        """Simple lab value patterns are detected (requires 2-10 letter prefix)."""
        assert _is_lab_value_pattern("Na-139")
        assert _is_lab_value_pattern("KK-4.2")  # Single letter "K" doesn't match {2,10}
        assert _is_lab_value_pattern("Hgb-12.5")

    def test_is_lab_value_pattern_complex(self):
        """Complex lab value patterns with multiple parts."""
        assert _is_lab_value_pattern("wbc-rbc-12.5")
        assert _is_lab_value_pattern("pt-inr-1.2")

    def test_is_lab_value_pattern_non_lab(self):
        """Non-lab patterns are not detected."""
        assert not _is_lab_value_pattern("diabetes")
        assert not _is_lab_value_pattern("123")
        assert not _is_lab_value_pattern("-139")  # No prefix

    def test_is_header_label_exact_match(self):
        """Exact header matches are detected."""
        headers = ["allergies:", "past medical history:"]
        assert _is_header_label("allergies:", headers)
        assert _is_header_label("past medical history:", headers)

    def test_is_header_label_case_insensitive(self):
        """Header matching is case-insensitive."""
        headers = ["allergies:"]
        assert _is_header_label("ALLERGIES:", headers)
        assert _is_header_label("Allergies:", headers)

    def test_is_header_label_non_header(self):
        """Non-headers are not matched."""
        headers = ["allergies:", "past medical history:"]
        assert not _is_header_label("diabetes", headers)
        assert not _is_header_label("allergy", headers)  # Close but not exact


class TestSpanFilterConfig:
    """Tests for SpanFilterConfig."""

    def test_default_values(self):
        """Default config has expected values."""
        config = SpanFilterConfig()
        assert config.filter_headers is True
        assert config.filter_stopwords is True
        assert config.filter_anonymous is True
        assert config.filter_punctuation is True
        assert config.filter_digits_only is True
        assert config.filter_lab_values is True
        assert config.filter_excluded_sections is True
        assert config.header_overlap_threshold == 0.80

    def test_custom_values(self):
        """Custom config values are respected."""
        config = SpanFilterConfig(
            filter_stopwords=False,
            filter_headers=False,
            header_overlap_threshold=0.5,
        )
        assert config.filter_stopwords is False
        assert config.filter_headers is False
        assert config.header_overlap_threshold == 0.5

    def test_default_section_headers(self):
        """Default section headers are populated."""
        config = SpanFilterConfig()
        assert len(config.section_headers) > 0
        assert "past medical history:" in config.section_headers

    def test_default_excluded_sections(self):
        """Default excluded sections are populated."""
        config = SpanFilterConfig()
        assert "discharge medications:" in config.excluded_sections


class TestSpanFilter:
    """Tests for SpanFilter class."""

    def test_filter_removes_stopwords(self):
        """Stopwords are filtered out."""
        config = SpanFilterConfig(
            filter_stopwords=True,
            filter_headers=False,
            filter_excluded_sections=False,
        )
        f = SpanFilter(config)

        spans = [
            {"note_id": "1", "start": 0, "end": 3, "text": "the"},
            {"note_id": "1", "start": 10, "end": 18, "text": "diabetes"},
        ]
        notes = {"1": "the patient has diabetes"}

        kept, dropped = f.filter(spans, notes)
        assert len(kept) == 1
        assert len(dropped) == 1
        assert kept[0]["text"] == "diabetes"
        assert dropped[0]["drop_reason"] == "stopword"

    def test_filter_removes_anonymous_patterns(self):
        """Anonymous patterns are filtered out."""
        config = SpanFilterConfig(
            filter_anonymous=True,
            filter_stopwords=False,
            filter_headers=False,
            filter_excluded_sections=False,
        )
        f = SpanFilter(config)

        spans = [
            {"note_id": "1", "start": 0, "end": 3, "text": "___"},
            {"note_id": "1", "start": 10, "end": 15, "text": "valid"},
        ]
        notes = {"1": "___ some text valid"}

        kept, dropped = f.filter(spans, notes)
        assert len(kept) == 1
        assert dropped[0]["drop_reason"] == "anonymous_pattern"

    def test_filter_removes_punctuation_only(self):
        """Punctuation-only spans are filtered out."""
        config = SpanFilterConfig(
            filter_punctuation=True,
            filter_stopwords=False,
            filter_headers=False,
            filter_excluded_sections=False,
        )
        f = SpanFilter(config)

        spans = [
            {"note_id": "1", "start": 0, "end": 3, "text": "..."},
            {"note_id": "1", "start": 10, "end": 15, "text": "valid"},
        ]
        notes = {"1": "... some text valid"}

        kept, dropped = f.filter(spans, notes)
        assert len(kept) == 1
        assert dropped[0]["drop_reason"] == "punctuation_only"

    def test_filter_removes_digits_only(self):
        """Digit-only spans are filtered out."""
        config = SpanFilterConfig(
            filter_digits_only=True,
            filter_stopwords=False,
            filter_headers=False,
            filter_excluded_sections=False,
        )
        f = SpanFilter(config)

        spans = [
            {"note_id": "1", "start": 0, "end": 3, "text": "123"},
            {"note_id": "1", "start": 10, "end": 15, "text": "12mg"},
        ]
        notes = {"1": "123 some text 12mg"}

        kept, dropped = f.filter(spans, notes)
        assert len(kept) == 1
        assert kept[0]["text"] == "12mg"
        assert dropped[0]["drop_reason"] == "digits_only"

    def test_filter_removes_lab_values(self):
        """Lab value patterns are filtered out."""
        config = SpanFilterConfig(
            filter_lab_values=True,
            filter_stopwords=False,
            filter_headers=False,
            filter_excluded_sections=False,
        )
        f = SpanFilter(config)

        spans = [
            {"note_id": "1", "start": 0, "end": 6, "text": "Na-139"},
            {"note_id": "1", "start": 10, "end": 15, "text": "fever"},
        ]
        notes = {"1": "Na-139 and fever"}

        kept, dropped = f.filter(spans, notes)
        assert len(kept) == 1
        assert kept[0]["text"] == "fever"
        assert dropped[0]["drop_reason"] == "lab_value_pattern"

    def test_filter_removes_header_labels(self):
        """Spans matching header text are filtered."""
        config = SpanFilterConfig(
            filter_headers=True,
            filter_stopwords=False,
            filter_excluded_sections=False,
        )
        f = SpanFilter(config)

        # Create a span that exactly matches a header text
        spans = [
            {"note_id": "1", "start": 0, "end": 10, "text": "allergies:"},
            {"note_id": "1", "start": 20, "end": 25, "text": "valid"},
        ]
        notes = {"1": "allergies: patient info valid"}

        kept, dropped = f.filter(spans, notes)
        assert len(kept) == 1
        assert kept[0]["text"] == "valid"
        # Caught by header_label (text match) before header_overlap (position)
        assert dropped[0]["drop_reason"] == "header_label"

    def test_filter_respects_excluded_sections(self):
        """Spans in excluded sections are filtered."""
        config = SpanFilterConfig(
            filter_excluded_sections=True,
            filter_headers=False,
            filter_stopwords=False,
            excluded_sections={"medications on admission:"},
            # Must include the section header in section_headers for detection
            section_headers=["medications on admission:", "discharge:"],
        )
        f = SpanFilter(config)

        # Text with a section
        note_text = "medications on admission: aspirin 81mg\ndischarge: healthy"
        spans = [
            {"note_id": "1", "start": 26, "end": 33, "text": "aspirin"},  # In excluded section
            {
                "note_id": "1",
                "start": 49,
                "end": 56,
                "text": "healthy",
            },  # In "discharge:" section (not excluded)
        ]
        notes = {"1": note_text}

        kept, dropped = f.filter(spans, notes)
        assert len(kept) == 1
        assert kept[0]["text"] == "healthy"
        assert "excluded_section" in dropped[0]["drop_reason"]

    def test_filter_config_disables_filters(self):
        """Disabled filters don't remove spans."""
        config = SpanFilterConfig(
            filter_stopwords=False,
            filter_anonymous=False,
            filter_punctuation=False,
            filter_digits_only=False,
            filter_lab_values=False,
            filter_headers=False,
            filter_excluded_sections=False,
        )
        f = SpanFilter(config)

        spans = [
            {"note_id": "1", "start": 0, "end": 3, "text": "the"},  # stopword
            {"note_id": "1", "start": 5, "end": 8, "text": "___"},  # anonymous
            {"note_id": "1", "start": 10, "end": 13, "text": "..."},  # punctuation
            {"note_id": "1", "start": 15, "end": 18, "text": "123"},  # digits
        ]
        notes = {"1": "the ___ ... 123"}

        kept, dropped = f.filter(spans, notes)
        assert len(kept) == 4
        assert len(dropped) == 0

    def test_filter_single_method(self):
        """filter_single returns correct keep/reason tuple."""
        f = SpanFilter(
            SpanFilterConfig(
                filter_stopwords=True,
                filter_headers=False,
                filter_excluded_sections=False,
            )
        )

        # Should be kept
        span = {"text": "diabetes", "start": 0, "end": 8}
        keep, reason = f.filter_single(span, "diabetes is a condition")
        assert keep is True
        assert reason is None

        # Should be dropped
        span = {"text": "the", "start": 0, "end": 3}
        keep, reason = f.filter_single(span, "the patient")
        assert keep is False
        assert reason == "stopword"

    def test_filter_with_blacklist(self):
        """Blacklisted terms are filtered."""
        config = SpanFilterConfig(
            filter_stopwords=False,
            filter_headers=False,
            filter_excluded_sections=False,
            blacklist={"noisy", "unwanted"},
        )
        f = SpanFilter(config)

        spans = [
            {"note_id": "1", "start": 0, "end": 5, "text": "noisy"},
            {"note_id": "1", "start": 10, "end": 15, "text": "valid"},
        ]
        notes = {"1": "noisy and valid text"}

        kept, dropped = f.filter(spans, notes)
        assert len(kept) == 1
        assert kept[0]["text"] == "valid"
        assert dropped[0]["drop_reason"] == "blacklisted"

    def test_filter_empty_input(self):
        """Empty input returns empty results."""
        f = SpanFilter()
        kept, dropped = f.filter([], {})
        assert kept == []
        assert dropped == []

    def test_filter_missing_note(self):
        """Spans with missing notes are still processed."""
        f = SpanFilter(
            SpanFilterConfig(
                filter_stopwords=True,
                filter_headers=False,
                filter_excluded_sections=False,
            )
        )

        spans = [{"note_id": "missing", "start": 0, "end": 8, "text": "diabetes"}]
        notes = {}  # No notes

        kept, dropped = f.filter(spans, notes)
        assert len(kept) == 1  # Still kept since "diabetes" is not a stopword

    def test_filter_preserves_original_span_keys(self):
        """Original span keys are preserved in output."""
        f = SpanFilter(
            SpanFilterConfig(
                filter_stopwords=False,
                filter_headers=False,
                filter_excluded_sections=False,
            )
        )

        spans = [
            {
                "note_id": "1",
                "start": 0,
                "end": 8,
                "text": "diabetes",
                "score": 0.95,
                "custom_key": "preserved",
            }
        ]
        notes = {"1": "diabetes test"}

        kept, dropped = f.filter(spans, notes)
        assert kept[0]["score"] == 0.95
        assert kept[0]["custom_key"] == "preserved"
