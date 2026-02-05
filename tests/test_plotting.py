"""
Tests for the plotting module.
"""

import pytest
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing
import matplotlib.pyplot as plt

from model_overlap_eval import evaluate_models, plot_venn
from model_overlap_eval.plotting import plot_comparison_grid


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
def result(simple_df):
    """Evaluation result for testing."""
    return evaluate_models(simple_df, top_k=5)


@pytest.fixture(autouse=True)
def cleanup_plots():
    """Clean up matplotlib figures after each test."""
    yield
    plt.close('all')


# =============================================================================
# Basic Plotting Tests
# =============================================================================

class TestPlotVenn:
    """Tests for plot_venn function."""
    
    def test_returns_figure_and_axes(self, result):
        """Should return a tuple of (Figure, Axes)."""
        fig, ax = plot_venn(result)
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
    
    def test_creates_new_figure_when_no_ax(self, result):
        """Should create new figure when ax is not provided."""
        fig, ax = plot_venn(result)
        assert fig is not None
        assert ax is not None
    
    def test_uses_provided_axes(self, result):
        """Should use provided axes."""
        existing_fig, existing_ax = plt.subplots()
        fig, ax = plot_venn(result, ax=existing_ax)
        assert ax is existing_ax
    
    def test_sets_title(self, result):
        """Should set title when provided."""
        fig, ax = plot_venn(result, title="Test Title")
        assert ax.get_title() == "Test Title"
    
    def test_custom_model_labels(self, result):
        """Should use custom model labels."""
        fig, ax = plot_venn(result, model1_label="XGBoost", model2_label="LightGBM")
        # Check that the plot was created (labels are in the Venn diagram, not directly accessible)
        assert fig is not None


# =============================================================================
# Percentage Display Tests
# =============================================================================

class TestPercentageDisplay:
    """Tests for percentage display options."""
    
    def test_show_percent_of_total(self, result):
        """Should display percentages of total when specified."""
        fig, ax = plot_venn(result, show_percent='of_total')
        # Plot should be created without errors
        assert fig is not None
    
    def test_show_percent_of_union(self, result):
        """Should display percentages of union when specified."""
        fig, ax = plot_venn(result, show_percent='of_union')
        assert fig is not None
    
    def test_show_percent_none(self, result):
        """Should show only counts when show_percent='none'."""
        fig, ax = plot_venn(result, show_percent='none')
        assert fig is not None


# =============================================================================
# Precision Annotation Tests
# =============================================================================

class TestPrecisionAnnotations:
    """Tests for precision annotations."""
    
    def test_show_precision_true(self, result):
        """Should show precision annotations when enabled."""
        fig, ax = plot_venn(result, show_precision=True)
        # Check that text annotations exist
        texts = [child for child in ax.get_children() 
                 if hasattr(child, 'get_text') and 'Precision' in str(child.get_text())]
        assert len(texts) > 0
    
    def test_show_precision_false(self, result):
        """Should not show precision annotations when disabled."""
        fig, ax = plot_venn(result, show_precision=False)
        # Check that precision text annotations don't exist
        texts = [child for child in ax.get_children() 
                 if hasattr(child, 'get_text') and 'Precision:' in str(child.get_text())]
        assert len(texts) == 0


# =============================================================================
# Edge Cases Tests
# =============================================================================

class TestPlottingEdgeCases:
    """Tests for edge cases in plotting."""
    
    def test_full_overlap(self):
        """Should handle full overlap case."""
        df = pd.DataFrame({
            'entity': ['A', 'B', 'C', 'D', 'E'],
            'model_score_1': [0.9, 0.8, 0.7, 0.6, 0.5],
            'model_score_2': [0.95, 0.85, 0.75, 0.65, 0.55],
            'label': [1, 1, 0, 0, 0]
        })
        result = evaluate_models(df, top_k=3)
        fig, ax = plot_venn(result)
        assert fig is not None
    
    def test_no_overlap(self):
        """Should handle no overlap case."""
        df = pd.DataFrame({
            'entity': ['A', 'B', 'C', 'D', 'E', 'F'],
            'model_score_1': [0.9, 0.8, 0.7, 0.1, 0.2, 0.3],
            'model_score_2': [0.1, 0.2, 0.3, 0.9, 0.8, 0.7],
            'label': [1, 0, 1, 1, 0, 0]
        })
        result = evaluate_models(df, top_k=3)
        fig, ax = plot_venn(result)
        assert fig is not None
    
    def test_single_entity_selection(self):
        """Should handle selecting just one entity."""
        df = pd.DataFrame({
            'entity': ['A', 'B', 'C'],
            'model_score_1': [0.9, 0.8, 0.7],
            'model_score_2': [0.85, 0.95, 0.65],
            'label': [1, 1, 0]
        })
        result = evaluate_models(df, top_k=1)
        fig, ax = plot_venn(result)
        assert fig is not None


# =============================================================================
# Grid Plotting Tests
# =============================================================================

class TestPlotComparisonGrid:
    """Tests for plot_comparison_grid function."""
    
    def test_single_result(self, simple_df):
        """Should handle single result."""
        result = evaluate_models(simple_df, top_k=5)
        results = {'k=5': result}
        fig, axes = plot_comparison_grid(results)
        assert isinstance(fig, plt.Figure)
        assert len(axes) == 1
    
    def test_multiple_results(self, simple_df):
        """Should handle multiple results."""
        results = {
            'k=3': evaluate_models(simple_df, top_k=3),
            'k=5': evaluate_models(simple_df, top_k=5),
            'k=7': evaluate_models(simple_df, top_k=7),
        }
        fig, axes = plot_comparison_grid(results)
        assert len(axes) == 3
    
    def test_with_suptitle(self, simple_df):
        """Should set suptitle when provided."""
        result = evaluate_models(simple_df, top_k=5)
        results = {'k=5': result}
        fig, axes = plot_comparison_grid(results, suptitle="Comparison")
        assert fig._suptitle is not None
    
    def test_empty_results_raises(self):
        """Should raise error for empty results dict."""
        with pytest.raises(ValueError, match="At least one result"):
            plot_comparison_grid({})


# =============================================================================
# Figure Size Tests
# =============================================================================

class TestFigureSize:
    """Tests for figure size options."""
    
    def test_custom_figsize(self, result):
        """Should use custom figsize."""
        fig, ax = plot_venn(result, figsize=(12, 10))
        assert fig.get_size_inches()[0] == pytest.approx(12, rel=0.1)
        assert fig.get_size_inches()[1] == pytest.approx(10, rel=0.1)
    
    def test_default_figsize(self, result):
        """Should use default figsize."""
        fig, ax = plot_venn(result)
        # Default is (10, 8)
        assert fig.get_size_inches()[0] == pytest.approx(10, rel=0.1)
        assert fig.get_size_inches()[1] == pytest.approx(8, rel=0.1)
