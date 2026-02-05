"""
Plotting utilities for model-overlap-eval.

This module provides Venn diagram visualization for model comparison results.
"""

from typing import Optional, Tuple, Literal

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes

try:
    from matplotlib_venn import venn2, venn2_circles
    HAS_VENN = True
except ImportError:
    HAS_VENN = False

from .types import EvaluationResult


def plot_venn(
    result: EvaluationResult,
    *,
    ax: Optional[Axes] = None,
    title: Optional[str] = None,
    show_percent: Literal['of_total', 'of_union', 'none'] = 'of_total',
    model1_label: str = 'Model 1',
    model2_label: str = 'Model 2',
    show_precision: bool = True,
    show_precision_in_regions: bool = False,
    precision_decimals: int = 3,
    figsize: Tuple[float, float] = (10, 8),
) -> Tuple[Figure, Axes]:
    """
    Plot a Venn diagram showing the overlap between two model predictions.
    
    Parameters
    ----------
    result : EvaluationResult
        Result from evaluate_models().
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, creates a new figure.
    title : str, optional
        Title for the plot.
    show_percent : {'of_total', 'of_union', 'none'}, default 'of_total'
        How to display percentages:
        - 'of_total': percentage of total entities
        - 'of_union': percentage of union (Jaccard-style)
        - 'none': show only counts
    model1_label : str, default 'Model 1'
        Label for the first model's circle.
    model2_label : str, default 'Model 2'
        Label for the second model's circle.
    show_precision : bool, default True
        If True, show precision values in annotations.
    show_precision_in_regions : bool, default False
        If True, include unique-region precision values inside the Venn labels.
    precision_decimals : int, default 3
        Number of decimals to display for precision values.
    figsize : tuple, default (10, 8)
        Figure size if creating a new figure.
    
    Returns
    -------
    tuple[Figure, Axes]
        The matplotlib Figure and Axes objects.
    
    Raises
    ------
    ImportError
        If matplotlib-venn is not installed.
    
    Examples
    --------
    >>> result = evaluate_models(df, top_k=10)
    >>> fig, ax = plot_venn(result, title="Model Comparison")
    >>> fig.savefig("venn.png")
    """
    if not HAS_VENN:
        raise ImportError(
            "matplotlib-venn is required for plotting. "
            "Install it with: pip install matplotlib-venn"
        )
    
    # Create figure if needed
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        fig = ax.get_figure()
    
    # Extract counts
    unique1_count = len(result.unique_model1)
    unique2_count = len(result.unique_model2)
    overlap_count = len(result.overlap)
    
    # Create Venn diagram
    # venn2 takes subsets as (Ab, aB, AB) where:
    # Ab = only in set A (unique to model 1)
    # aB = only in set B (unique to model 2)
    # AB = in both sets (overlap)
    v = venn2(
        subsets=(unique1_count, unique2_count, overlap_count),
        set_labels=(model1_label, model2_label),
        ax=ax,
    )
    
    # Add circles for better visibility
    venn2_circles(
        subsets=(unique1_count, unique2_count, overlap_count),
        ax=ax,
        linewidth=1.5,
    )
    
    # Format labels with counts and optional percentages
    _format_venn_labels(
        v,
        result,
        show_percent,
        show_precision_in_regions=show_precision_in_regions,
        precision_decimals=precision_decimals,
    )
    
    # Set title
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    # Add precision annotations
    if show_precision:
        _add_precision_annotations(
            ax,
            result,
            model1_label,
            model2_label,
            precision_decimals=precision_decimals,
        )
    
    # Add summary text
    _add_summary_text(ax, result)
    
    plt.tight_layout()
    
    return fig, ax


def _format_venn_labels(
    v,
    result: EvaluationResult,
    show_percent: str,
    *,
    show_precision_in_regions: bool,
    precision_decimals: int,
) -> None:
    """Format Venn diagram labels with counts and percentages."""
    unique1_count = len(result.unique_model1)
    unique2_count = len(result.unique_model2)
    overlap_count = len(result.overlap)
    total = result.total_entities
    union_size = unique1_count + unique2_count + overlap_count
    
    # Calculate percentages based on mode
    if show_percent == 'of_total':
        unique1_pct = unique1_count / total * 100 if total > 0 else 0
        unique2_pct = unique2_count / total * 100 if total > 0 else 0
        overlap_pct = overlap_count / total * 100 if total > 0 else 0
    elif show_percent == 'of_union':
        unique1_pct = unique1_count / union_size * 100 if union_size > 0 else 0
        unique2_pct = unique2_count / union_size * 100 if union_size > 0 else 0
        overlap_pct = overlap_count / union_size * 100 if union_size > 0 else 0
    else:  # 'none'
        unique1_pct = unique2_pct = overlap_pct = None
    
    # Update labels
    # Region '10' is unique to set 1 (model 1 only)
    if v.get_label_by_id('10'):
        label = f"{unique1_count}"
        if unique1_pct is not None:
            label += f"\n({unique1_pct:.1f}%)"
        if show_precision_in_regions and result.precision_unique_model1 is not None:
            label += f"\nprec={result.precision_unique_model1:.{precision_decimals}f}"
        v.get_label_by_id('10').set_text(label)
    
    # Region '01' is unique to set 2 (model 2 only)
    if v.get_label_by_id('01'):
        label = f"{unique2_count}"
        if unique2_pct is not None:
            label += f"\n({unique2_pct:.1f}%)"
        if show_precision_in_regions and result.precision_unique_model2 is not None:
            label += f"\nprec={result.precision_unique_model2:.{precision_decimals}f}"
        v.get_label_by_id('01').set_text(label)
    
    # Region '11' is the overlap
    if v.get_label_by_id('11'):
        label = f"{overlap_count}"
        if overlap_pct is not None:
            label += f"\n({overlap_pct:.1f}%)"
        v.get_label_by_id('11').set_text(label)


def _add_precision_annotations(
    ax: Axes,
    result: EvaluationResult,
    model1_label: str,
    model2_label: str,
    *,
    precision_decimals: int,
) -> None:
    """Add precision annotations below the Venn diagram."""
    # Build precision text
    lines = ["Precision:"]
    
    # Overall precision for each model
    lines.append(f"  {model1_label} (all): {result.precision_model1:.{precision_decimals}f}")
    lines.append(f"  {model2_label} (all): {result.precision_model2:.{precision_decimals}f}")
    
    # Overlap precision
    if result.precision_overlap is not None:
        lines.append(f"  Overlap: {result.precision_overlap:.{precision_decimals}f}")
    
    # Unique precision (the key metric after removing overlap)
    if result.precision_unique_model1 is not None:
        lines.append(
            f"  {model1_label} unique: {result.precision_unique_model1:.{precision_decimals}f}"
        )
    if result.precision_unique_model2 is not None:
        lines.append(
            f"  {model2_label} unique: {result.precision_unique_model2:.{precision_decimals}f}"
        )
    
    precision_text = "\n".join(lines)
    
    # Position in axes coordinates (bottom-left area)
    ax.text(
        0.02, 0.02, precision_text,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment='bottom',
        horizontalalignment='left',
        fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
    )


def _add_summary_text(ax: Axes, result: EvaluationResult) -> None:
    """Add summary statistics text."""
    summary_lines = [
        f"Total entities: {result.total_entities}",
        f"Selection: top {result.k_used}",
        f"Jaccard index: {result.overlap_percent_of_union:.1f}%",
    ]
    summary_text = "\n".join(summary_lines)
    
    # Position in axes coordinates (bottom-right area)
    ax.text(
        0.98, 0.02, summary_text,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment='bottom',
        horizontalalignment='right',
        fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5),
    )


def plot_comparison_grid(
    results: dict,
    *,
    figsize: Optional[Tuple[float, float]] = None,
    suptitle: Optional[str] = None,
) -> Tuple[Figure, list]:
    """
    Plot multiple Venn diagrams in a grid for comparing different k values or settings.
    
    Parameters
    ----------
    results : dict
        Dictionary mapping labels to EvaluationResult objects.
        E.g., {'k=10': result1, 'k=20': result2, ...}
    figsize : tuple, optional
        Figure size. Auto-calculated if None.
    suptitle : str, optional
        Super title for the entire figure.
    
    Returns
    -------
    tuple[Figure, list[Axes]]
        The matplotlib Figure and list of Axes objects.
    """
    if not HAS_VENN:
        raise ImportError(
            "matplotlib-venn is required for plotting. "
            "Install it with: pip install matplotlib-venn"
        )
    
    n = len(results)
    if n == 0:
        raise ValueError("At least one result is required")
    
    # Determine grid layout
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    
    if figsize is None:
        figsize = (5 * ncols, 5 * nrows)
    
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    
    # Flatten axes array for easy iteration
    if n == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    
    # Plot each result
    for idx, (label, result) in enumerate(results.items()):
        ax = axes[idx]
        plot_venn(result, ax=ax, title=label, show_precision=True)
    
    # Hide unused axes
    for idx in range(n, len(axes)):
        axes[idx].set_visible(False)
    
    if suptitle:
        fig.suptitle(suptitle, fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    return fig, axes[:n]
