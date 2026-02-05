"""
Tests for the core evaluation logic.
"""

import pytest
import pandas as pd
import numpy as np

from model_overlap_eval import evaluate_models, EvaluationResult


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def simple_df():
    """Simple DataFrame for basic tests."""
    return pd.DataFrame({
        'entity': ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'],
        'model_score_1': [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05],
        'model_score_2': [0.85, 0.75, 0.65, 0.95, 0.45, 0.35, 0.25, 0.15, 0.55, 0.05],
        'label': [1, 1, 0, 1, 0, 0, 1, 0, 1, 0]
    })


@pytest.fixture
def identical_rankings_df():
    """DataFrame where both models have identical rankings."""
    return pd.DataFrame({
        'entity': ['A', 'B', 'C', 'D', 'E'],
        'model_score_1': [0.9, 0.8, 0.7, 0.6, 0.5],
        'model_score_2': [0.95, 0.85, 0.75, 0.65, 0.55],
        'label': [1, 1, 0, 0, 0]
    })


@pytest.fixture
def no_overlap_df():
    """DataFrame where top-k selections have no overlap."""
    return pd.DataFrame({
        'entity': ['A', 'B', 'C', 'D', 'E', 'F'],
        'model_score_1': [0.9, 0.8, 0.7, 0.1, 0.2, 0.3],
        'model_score_2': [0.1, 0.2, 0.3, 0.9, 0.8, 0.7],
        'label': [1, 0, 1, 1, 0, 0]
    })


# =============================================================================
# Parameter Validation Tests
# =============================================================================

class TestParameterValidation:
    """Tests for parameter validation."""
    
    def test_requires_top_k_or_percentile(self, simple_df):
        """Should raise error if neither top_k nor percentile provided."""
        with pytest.raises(ValueError, match="Exactly one of"):
            evaluate_models(simple_df)
    
    def test_rejects_both_top_k_and_percentile(self, simple_df):
        """Should raise error if both top_k and percentile provided."""
        with pytest.raises(ValueError, match="Exactly one of"):
            evaluate_models(simple_df, top_k=5, percentile=50)
    
    def test_rejects_negative_top_k(self, simple_df):
        """Should raise error for negative top_k."""
        with pytest.raises(ValueError, match="positive integer"):
            evaluate_models(simple_df, top_k=-1)
    
    def test_rejects_zero_top_k(self, simple_df):
        """Should raise error for zero top_k."""
        with pytest.raises(ValueError, match="positive integer"):
            evaluate_models(simple_df, top_k=0)
    
    def test_rejects_percentile_zero(self, simple_df):
        """Should raise error for percentile=0."""
        with pytest.raises(ValueError, match="range"):
            evaluate_models(simple_df, percentile=0)
    
    def test_rejects_percentile_over_100(self, simple_df):
        """Should raise error for percentile>100."""
        with pytest.raises(ValueError, match="range"):
            evaluate_models(simple_df, percentile=101)
    
    def test_rejects_missing_columns(self, simple_df):
        """Should raise error for missing columns."""
        with pytest.raises(ValueError, match="Missing required columns"):
            evaluate_models(simple_df, top_k=5, entity_col='nonexistent')


# =============================================================================
# Top-k Selection Tests
# =============================================================================

class TestTopKSelection:
    """Tests for top-k selection logic."""
    
    def test_top_k_selects_correct_count(self, simple_df):
        """Top-k should select exactly k entities per model."""
        result = evaluate_models(simple_df, top_k=5)
        assert len(result.positives_model1) == 5
        assert len(result.positives_model2) == 5
    
    def test_top_k_selects_highest_scores_model1(self, simple_df):
        """Top-k should select entities with highest scores for model 1."""
        result = evaluate_models(simple_df, top_k=3)
        # Model 1 top 3: A (0.9), B (0.8), C (0.7)
        assert result.positives_model1 == frozenset(['A', 'B', 'C'])
    
    def test_top_k_selects_highest_scores_model2(self, simple_df):
        """Top-k should select entities with highest scores for model 2."""
        result = evaluate_models(simple_df, top_k=3)
        # Model 2 top 3: D (0.95), A (0.85), B (0.75)
        assert result.positives_model2 == frozenset(['D', 'A', 'B'])
    
    def test_top_k_clamped_to_total(self, simple_df):
        """Top-k larger than total entities should be clamped."""
        result = evaluate_models(simple_df, top_k=100)
        assert len(result.positives_model1) == 10  # Only 10 entities exist
    
    def test_higher_is_better_false(self, simple_df):
        """Should select lowest scores when higher_is_better=False."""
        result = evaluate_models(simple_df, top_k=3, higher_is_better=False)
        # Model 1 bottom 3: J (0.05), I (0.1), H (0.2)
        assert result.positives_model1 == frozenset(['J', 'I', 'H'])


# =============================================================================
# Percentile Selection Tests
# =============================================================================

class TestPercentileSelection:
    """Tests for percentile selection logic."""
    
    def test_percentile_50_selects_half(self, simple_df):
        """50th percentile should select ~half the entities."""
        result = evaluate_models(simple_df, percentile=50)
        # 50% of 10 = 5
        assert result.k_used == 5
        assert len(result.positives_model1) == 5
    
    def test_percentile_100_selects_all(self, simple_df):
        """100th percentile should select all entities."""
        result = evaluate_models(simple_df, percentile=100)
        assert result.k_used == 10
        assert len(result.positives_model1) == 10
    
    def test_percentile_10_selects_at_least_one(self, simple_df):
        """Small percentile should select at least 1 entity."""
        result = evaluate_models(simple_df, percentile=1)
        assert result.k_used >= 1
        assert len(result.positives_model1) >= 1


# =============================================================================
# Overlap Calculation Tests
# =============================================================================

class TestOverlapCalculation:
    """Tests for overlap and unique set calculations."""
    
    def test_overlap_calculation(self, simple_df):
        """Overlap should be the intersection of positives."""
        result = evaluate_models(simple_df, top_k=3)
        # Model 1: A, B, C
        # Model 2: D, A, B
        # Overlap: A, B
        assert result.overlap == frozenset(['A', 'B'])
    
    def test_unique_sets(self, simple_df):
        """Unique sets should be positives minus overlap."""
        result = evaluate_models(simple_df, top_k=3)
        # Model 1: A, B, C -> unique: C
        # Model 2: D, A, B -> unique: D
        assert result.unique_model1 == frozenset(['C'])
        assert result.unique_model2 == frozenset(['D'])
    
    def test_identical_rankings_full_overlap(self, identical_rankings_df):
        """Identical rankings should have 100% overlap."""
        result = evaluate_models(identical_rankings_df, top_k=3)
        assert result.overlap == result.positives_model1
        assert result.overlap == result.positives_model2
        assert len(result.unique_model1) == 0
        assert len(result.unique_model2) == 0
    
    def test_no_overlap_case(self, no_overlap_df):
        """Completely different rankings should have no overlap."""
        result = evaluate_models(no_overlap_df, top_k=3)
        # Model 1 top 3: A, B, C
        # Model 2 top 3: D, E, F
        assert len(result.overlap) == 0
        assert result.unique_model1 == result.positives_model1
        assert result.unique_model2 == result.positives_model2


# =============================================================================
# Precision Calculation Tests
# =============================================================================

class TestPrecisionCalculation:
    """Tests for precision metric calculations."""
    
    def test_precision_model1(self, simple_df):
        """Precision should be correctly calculated for model 1."""
        result = evaluate_models(simple_df, top_k=3)
        # Model 1 top 3: A (label=1), B (label=1), C (label=0)
        # Precision = 2/3
        assert abs(result.precision_model1 - 2/3) < 1e-10
    
    def test_precision_model2(self, simple_df):
        """Precision should be correctly calculated for model 2."""
        result = evaluate_models(simple_df, top_k=3)
        # Model 2 top 3: D (label=1), A (label=1), B (label=1)
        # Precision = 3/3 = 1.0
        assert result.precision_model2 == 1.0
    
    def test_precision_overlap(self, simple_df):
        """Precision should be correctly calculated for overlap."""
        result = evaluate_models(simple_df, top_k=3)
        # Overlap: A (label=1), B (label=1)
        # Precision = 2/2 = 1.0
        assert result.precision_overlap == 1.0
    
    def test_precision_unique_model1(self, simple_df):
        """Precision should be correctly calculated for model 1 unique."""
        result = evaluate_models(simple_df, top_k=3)
        # Unique model 1: C (label=0)
        # Precision = 0/1 = 0.0
        assert result.precision_unique_model1 == 0.0
    
    def test_precision_unique_model2(self, simple_df):
        """Precision should be correctly calculated for model 2 unique."""
        result = evaluate_models(simple_df, top_k=3)
        # Unique model 2: D (label=1)
        # Precision = 1/1 = 1.0
        assert result.precision_unique_model2 == 1.0
    
    def test_precision_none_when_empty_overlap(self, no_overlap_df):
        """Precision should be None when overlap is empty."""
        result = evaluate_models(no_overlap_df, top_k=3)
        assert result.precision_overlap is None
    
    def test_precision_none_when_empty_unique(self, identical_rankings_df):
        """Precision should be None when unique set is empty."""
        result = evaluate_models(identical_rankings_df, top_k=3)
        assert result.precision_unique_model1 is None
        assert result.precision_unique_model2 is None


# =============================================================================
# Percentage Calculation Tests
# =============================================================================

class TestPercentageCalculation:
    """Tests for overlap percentage calculations."""
    
    def test_overlap_percent_of_total(self, simple_df):
        """Overlap percentage of total should be correct."""
        result = evaluate_models(simple_df, top_k=3)
        # Overlap: 2 entities, Total: 10 entities
        # Percentage = 2/10 * 100 = 20%
        assert result.overlap_percent_of_total == 20.0
    
    def test_overlap_percent_of_union(self, simple_df):
        """Overlap percentage of union (Jaccard) should be correct."""
        result = evaluate_models(simple_df, top_k=3)
        # Overlap: 2, Union: 4 (A, B, C, D)
        # Jaccard = 2/4 * 100 = 50%
        assert result.overlap_percent_of_union == 50.0
    
    def test_full_overlap_percentages(self, identical_rankings_df):
        """Full overlap should give 100% Jaccard."""
        result = evaluate_models(identical_rankings_df, top_k=3)
        assert result.overlap_percent_of_union == 100.0
    
    def test_no_overlap_percentages(self, no_overlap_df):
        """No overlap should give 0% Jaccard."""
        result = evaluate_models(no_overlap_df, top_k=3)
        assert result.overlap_percent_of_union == 0.0


# =============================================================================
# Edge Cases Tests
# =============================================================================

class TestEdgeCases:
    """Tests for edge cases and data handling."""
    
    def test_handles_missing_entity_values(self):
        """Should drop rows with missing entity values."""
        df = pd.DataFrame({
            'entity': ['A', 'B', None, 'D', 'E'],
            'model_score_1': [0.9, 0.8, 0.7, 0.6, 0.5],
            'model_score_2': [0.85, 0.75, 0.65, 0.55, 0.45],
            'label': [1, 1, 0, 1, 0]
        })
        result = evaluate_models(df, top_k=2)
        # Should have 4 entities after dropping None
        assert result.total_entities == 4
    
    def test_handles_missing_score_values(self):
        """Should drop rows with missing score values."""
        df = pd.DataFrame({
            'entity': ['A', 'B', 'C', 'D', 'E'],
            'model_score_1': [0.9, None, 0.7, 0.6, 0.5],
            'model_score_2': [0.85, 0.75, None, 0.55, 0.45],
            'label': [1, 1, 0, 1, 0]
        })
        result = evaluate_models(df, top_k=2)
        # Should have 3 entities after dropping rows with missing scores
        assert result.total_entities == 3
    
    def test_handles_duplicate_entities(self):
        """Should aggregate duplicate entities (keep max score)."""
        df = pd.DataFrame({
            'entity': ['A', 'A', 'B', 'B', 'C'],
            'model_score_1': [0.9, 0.5, 0.8, 0.7, 0.6],
            'model_score_2': [0.85, 0.75, 0.65, 0.95, 0.45],
            'label': [1, 0, 1, 0, 1]
        })
        result = evaluate_models(df, top_k=2)
        # Should have 3 unique entities
        assert result.total_entities == 3
        # A should use max scores: 0.9 for model1, 0.85 for model2
        # B should use max scores: 0.8 for model1, 0.95 for model2
    
    def test_handles_boolean_labels(self):
        """Should handle boolean labels."""
        df = pd.DataFrame({
            'entity': ['A', 'B', 'C', 'D', 'E'],
            'model_score_1': [0.9, 0.8, 0.7, 0.6, 0.5],
            'model_score_2': [0.85, 0.75, 0.65, 0.55, 0.45],
            'label': [True, True, False, True, False]
        })
        result = evaluate_models(df, top_k=3)
        # Should work same as 0/1 labels
        assert result.precision_model1 == 2/3
    
    def test_deterministic_tie_breaking(self):
        """Should produce deterministic results with tied scores."""
        df = pd.DataFrame({
            'entity': ['A', 'B', 'C', 'D', 'E'],
            'model_score_1': [0.9, 0.9, 0.9, 0.6, 0.5],  # A, B, C have same score
            'model_score_2': [0.85, 0.75, 0.65, 0.55, 0.45],
            'label': [1, 1, 0, 1, 0]
        })
        # Run multiple times to verify determinism
        results = [evaluate_models(df, top_k=2) for _ in range(5)]
        # All results should be identical
        assert all(r.positives_model1 == results[0].positives_model1 for r in results)
    
    def test_custom_column_names(self):
        """Should work with custom column names."""
        df = pd.DataFrame({
            'id': ['A', 'B', 'C', 'D', 'E'],
            'score_a': [0.9, 0.8, 0.7, 0.6, 0.5],
            'score_b': [0.85, 0.75, 0.65, 0.55, 0.45],
            'is_positive': [1, 1, 0, 1, 0]
        })
        result = evaluate_models(
            df,
            entity_col='id',
            score1_col='score_a',
            score2_col='score_b',
            label_col='is_positive',
            top_k=3,
        )
        assert len(result.positives_model1) == 3


# =============================================================================
# EvaluationResult Tests
# =============================================================================

class TestEvaluationResult:
    """Tests for EvaluationResult dataclass."""
    
    def test_result_is_frozen(self, simple_df):
        """EvaluationResult should be immutable."""
        result = evaluate_models(simple_df, top_k=3)
        with pytest.raises(AttributeError):
            result.k_used = 10
    
    def test_summary_method(self, simple_df):
        """Summary method should return a string."""
        result = evaluate_models(simple_df, top_k=3)
        summary = result.summary()
        assert isinstance(summary, str)
        assert "Model Overlap Evaluation Summary" in summary
        assert "Precision" in summary
    
    def test_repr(self, simple_df):
        """Repr should return a useful string."""
        result = evaluate_models(simple_df, top_k=3)
        repr_str = repr(result)
        assert "EvaluationResult" in repr_str
        assert "k_used=3" in repr_str
