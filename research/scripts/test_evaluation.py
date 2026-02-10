"""
Unit tests for evaluation.py

These tests use small, simple examples that can be verified by inspection.
Each test is designed to be obvious and easy to understand.
"""

import pytest
import pandas as pd
from evaluation import iou_per_class, macro_iou


class TestIOUPerClass:
    """Test the IOU calculation for individual concepts."""

    def test_perfect_match_single_span(self):
        """
        Perfect match: GT and pred are identical for one concept.
        Expected IOU: 1.0
        """
        # Both have concept 123 at positions 0-10 in document "doc1"
        gt = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [123],
            'start': [0],
            'end': [10]
        })
        pred = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [123],
            'start': [0],
            'end': [10]
        })

        ious = iou_per_class(pred, gt)

        assert len(ious) == 1
        assert ious[0] == 1.0

    def test_complete_miss(self):
        """
        Complete miss: Concept in GT but not in predictions.
        Expected IOU: 0.0
        """
        # GT has concept 123, pred has nothing
        gt = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [123],
            'start': [0],
            'end': [10]
        })
        pred = pd.DataFrame({
            'note_id': [],
            'concept_id': [],
            'start': [],
            'end': []
        })

        ious = iou_per_class(pred, gt)

        assert len(ious) == 1
        assert ious[0] == 0.0

    def test_wrong_concept(self):
        """
        Wrong concept: Pred has different concept than GT.
        Expected IOUs: [0.0, 0.0] - both concepts have zero overlap
        """
        # GT has concept 123, pred has concept 456 at same position
        gt = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [123],
            'start': [0],
            'end': [10]
        })
        pred = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [456],
            'start': [0],
            'end': [10]
        })

        ious = iou_per_class(pred, gt)

        # Two concepts total: 123 and 456
        assert len(ious) == 2
        assert all(iou == 0.0 for iou in ious)

    def test_partial_overlap_same_concept(self):
        """
        Partial overlap: Same concept, overlapping character spans.

        GT:   [0-10)  = 10 chars (positions 0,1,2,3,4,5,6,7,8,9)
        Pred: [5-15)  = 10 chars (positions 5,6,7,8,9,10,11,12,13,14)

        Intersection: [5-10) = 5 chars (positions 5,6,7,8,9)
        Union: [0-15) = 15 chars

        Expected IOU: 5/15 = 0.3333...
        """
        gt = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [123],
            'start': [0],
            'end': [10]
        })
        pred = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [123],
            'start': [5],
            'end': [15]
        })

        ious = iou_per_class(pred, gt)

        assert len(ious) == 1
        assert abs(ious[0] - 5/15) < 0.0001  # Approximately 0.3333

    def test_no_overlap_same_concept(self):
        """
        No overlap: Same concept but different positions (zero character overlap).

        GT:   [0-10)
        Pred: [20-30)

        Intersection: 0 chars
        Union: 20 chars

        Expected IOU: 0.0
        """
        gt = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [123],
            'start': [0],
            'end': [10]
        })
        pred = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [123],
            'start': [20],
            'end': [30]
        })

        ious = iou_per_class(pred, gt)

        assert len(ious) == 1
        assert ious[0] == 0.0

    def test_multiple_instances_same_concept(self):
        """
        Multiple instances of same concept: All instances aggregated.

        GT:   concept 123 at [0-10) and [20-30) = 20 chars total
        Pred: concept 123 at [0-10) and [20-30) = 20 chars total

        Intersection: 20 chars (both spans match perfectly)
        Union: 20 chars

        Expected IOU: 20/20 = 1.0
        """
        gt = pd.DataFrame({
            'note_id': ['doc1', 'doc1'],
            'concept_id': [123, 123],
            'start': [0, 20],
            'end': [10, 30]
        })
        pred = pd.DataFrame({
            'note_id': ['doc1', 'doc1'],
            'concept_id': [123, 123],
            'start': [0, 20],
            'end': [10, 30]
        })

        ious = iou_per_class(pred, gt)

        assert len(ious) == 1
        assert ious[0] == 1.0

    def test_multiple_instances_partial_match(self):
        """
        Multiple instances with partial matching.

        GT:   concept 123 at [0-10) and [20-30) = 20 chars total
        Pred: concept 123 at [0-10) only = 10 chars

        Intersection: 10 chars (positions 0-9 match)
        Union: 20 chars (positions 0-9 and 20-29, all covered by GT or pred)

        Expected IOU: 10/20 = 0.5
        """
        gt = pd.DataFrame({
            'note_id': ['doc1', 'doc1'],
            'concept_id': [123, 123],
            'start': [0, 20],
            'end': [10, 30]
        })
        pred = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [123],
            'start': [0],
            'end': [10]
        })

        ious = iou_per_class(pred, gt)

        assert len(ious) == 1
        assert abs(ious[0] - 0.5) < 0.0001

    def test_multiple_concepts(self):
        """
        Multiple different concepts with different IOUs.

        Concept 111: Perfect match [0-5)
        Concept 222: Complete miss (only in GT)
        Concept 333: Wrong prediction (only in pred)

        Expected IOUs:
        - 111: 1.0 (perfect match, 5 chars intersection / 5 chars union)
        - 222: 0.0 (missed)
        - 333: 0.0 (wrong)
        """
        gt = pd.DataFrame({
            'note_id': ['doc1', 'doc1'],
            'concept_id': [111, 222],
            'start': [0, 10],
            'end': [5, 15]
        })
        pred = pd.DataFrame({
            'note_id': ['doc1', 'doc1'],
            'concept_id': [111, 333],
            'start': [0, 20],
            'end': [5, 25]
        })

        ious = iou_per_class(pred, gt)

        # Should have 3 concepts: 111, 222, 333
        assert len(ious) == 3
        # One perfect match (1.0) and two zeros (0.0, 0.0)
        assert sorted(ious) == [0.0, 0.0, 1.0]

    def test_multiple_documents(self):
        """
        Same concept across different documents.

        doc1: concept 123 at [0-10) in both GT and pred
        doc2: concept 123 at [0-10) in both GT and pred

        Total: 20 chars match / 20 chars union = 1.0
        """
        gt = pd.DataFrame({
            'note_id': ['doc1', 'doc2'],
            'concept_id': [123, 123],
            'start': [0, 0],
            'end': [10, 10]
        })
        pred = pd.DataFrame({
            'note_id': ['doc1', 'doc2'],
            'concept_id': [123, 123],
            'start': [0, 0],
            'end': [10, 10]
        })

        ious = iou_per_class(pred, gt)

        assert len(ious) == 1
        assert ious[0] == 1.0

    def test_one_char_off_boundary(self):
        """
        Boundary test: Prediction is off by one character.

        GT:   [0-10) = chars 0,1,2,3,4,5,6,7,8,9
        Pred: [0-9)  = chars 0,1,2,3,4,5,6,7,8

        Intersection: 9 chars
        Union: 10 chars

        Expected IOU: 9/10 = 0.9
        """
        gt = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [123],
            'start': [0],
            'end': [10]
        })
        pred = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [123],
            'start': [0],
            'end': [9]
        })

        ious = iou_per_class(pred, gt)

        assert len(ious) == 1
        assert abs(ious[0] - 0.9) < 0.0001


class TestMacroIOU:
    """Test the macro-averaged IOU calculation."""

    def test_macro_iou_perfect_match(self):
        """
        All concepts perfect match.
        Expected macro IOU: 1.0
        """
        gt = pd.DataFrame({
            'note_id': ['doc1', 'doc1'],
            'concept_id': [111, 222],
            'start': [0, 10],
            'end': [5, 15]
        })
        pred = pd.DataFrame({
            'note_id': ['doc1', 'doc1'],
            'concept_id': [111, 222],
            'start': [0, 10],
            'end': [5, 15]
        })

        macro = macro_iou(pred, gt)

        assert macro == 1.0

    def test_macro_iou_all_miss(self):
        """
        All concepts missed.
        Expected macro IOU: 0.0
        """
        gt = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [111],
            'start': [0],
            'end': [10]
        })
        pred = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [222],
            'start': [0],
            'end': [10]
        })

        macro = macro_iou(pred, gt)

        assert macro == 0.0

    def test_macro_iou_mixed(self):
        """
        Mixed performance: one perfect, one complete miss.

        Concept 111: IOU = 1.0 (perfect)
        Concept 222: IOU = 0.0 (missed)

        Expected macro IOU: (1.0 + 0.0) / 2 = 0.5
        """
        gt = pd.DataFrame({
            'note_id': ['doc1', 'doc1'],
            'concept_id': [111, 222],
            'start': [0, 20],
            'end': [10, 30]
        })
        pred = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [111],
            'start': [0],
            'end': [10]
        })

        macro = macro_iou(pred, gt)

        assert macro == 0.5

    def test_macro_iou_empty_predictions(self):
        """
        Empty predictions.
        Expected macro IOU: 0.0
        """
        gt = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [111],
            'start': [0],
            'end': [10]
        })
        pred = pd.DataFrame({
            'note_id': [],
            'concept_id': [],
            'start': [],
            'end': []
        })

        macro = macro_iou(pred, gt)

        assert macro == 0.0

    def test_macro_iou_empty_ground_truth(self):
        """
        Empty ground truth but has predictions (all hallucinations).
        Expected macro IOU: 0.0
        """
        gt = pd.DataFrame({
            'note_id': [],
            'concept_id': [],
            'start': [],
            'end': []
        })
        pred = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [111],
            'start': [0],
            'end': [10]
        })

        macro = macro_iou(pred, gt)

        assert macro == 0.0


class TestEdgeCases:
    """Test edge cases and special scenarios."""

    def test_zero_length_span(self):
        """
        Zero-length span (start == end).
        This is technically invalid but should not crash.
        """
        gt = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [123],
            'start': [5],
            'end': [5]  # Zero-length span
        })
        pred = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [123],
            'start': [5],
            'end': [10]
        })

        ious = iou_per_class(pred, gt)

        # Should complete without error
        assert len(ious) == 1
        assert ious[0] == 0.0  # No intersection with zero-length span

    def test_large_concept_ids(self):
        """
        Large concept IDs (like SNOMED-CT codes).
        """
        gt = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [73211009],  # Real SNOMED-CT code
            'start': [0],
            'end': [10]
        })
        pred = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [73211009],
            'start': [0],
            'end': [10]
        })

        ious = iou_per_class(pred, gt)

        assert len(ious) == 1
        assert ious[0] == 1.0

    def test_overlapping_spans_same_concept(self):
        """
        Overlapping spans of same concept in GT (annotation error scenario).

        GT: [0-10) and [5-15) for same concept = should cover [0-15) = 15 chars
        Pred: [0-15) = 15 chars

        Expected IOU: 15/15 = 1.0

        NOTE: This edge case of the metric is a bit odd.
        Predicted annotation is technically different from ground-truth but scores perfectly.
        NER can be wrong but full pipeline evaluation can still be perfect as long as
        all characters are covered by some annotation of the correct concept.
        """
        gt = pd.DataFrame({
            'note_id': ['doc1', 'doc1'],
            'concept_id': [123, 123],
            'start': [0, 5],
            'end': [10, 15]
        })
        pred = pd.DataFrame({
            'note_id': ['doc1'],
            'concept_id': [123],
            'start': [0],
            'end': [15]
        })

        ious = iou_per_class(pred, gt)

        assert len(ious) == 1
        # Both GT spans get marked in matrix, pred matches all marked positions
        assert ious[0] == 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
