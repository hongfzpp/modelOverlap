"""
Core evaluation logic for model-overlap-eval.

This module provides the main evaluation function that compares two model
score rankings via top-k or percentile selection.
"""

import math
from typing import Optional, Set, Dict
import pandas as pd

from .types import EvaluationResult


def evaluate_models(
    df: pd.DataFrame,
    *,
    entity_col: str = 'entity',
    score1_col: str = 'model_score_1',
    score2_col: str = 'model_score_2',
    label_col: str = 'label',
    top_k: Optional[int] = None,
    percentile: Optional[float] = None,
    higher_is_better: bool = True,
    dropna_entity: bool = True,
) -> EvaluationResult:
    """
    Evaluate two model rankings by comparing their top-k or top percentile predictions.
    
    This function:
    1. Selects top entities by score for each model
    2. Computes overlap and unique sets
    3. Calculates precision metrics using ground-truth labels
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing entity identifiers, model scores, and ground-truth labels.
    entity_col : str, default 'entity'
        Column name for entity identifiers.
    score1_col : str, default 'model_score_1'
        Column name for first model's scores.
    score2_col : str, default 'model_score_2'
        Column name for second model's scores.
    label_col : str, default 'label'
        Column name for ground-truth labels (0/1, bool, or convertible to bool).
    top_k : int, optional
        Number of top entities to select. Mutually exclusive with `percentile`.
    percentile : float, optional
        Percentile (0-100) of entities to select. Mutually exclusive with `top_k`.
    higher_is_better : bool, default True
        If True, higher scores indicate better/more positive predictions.
    dropna_entity : bool, default True
        If True, drop rows with missing entity values.
    
    Returns
    -------
    EvaluationResult
        Dataclass containing all computed metrics and sets.
    
    Raises
    ------
    ValueError
        If both or neither of top_k and percentile are provided,
        or if required columns are missing.
    
    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({
    ...     'entity': ['A', 'B', 'C', 'D', 'E'],
    ...     'model_score_1': [0.9, 0.8, 0.7, 0.6, 0.5],
    ...     'model_score_2': [0.85, 0.75, 0.95, 0.55, 0.45],
    ...     'label': [1, 1, 0, 1, 0]
    ... })
    >>> result = evaluate_models(df, top_k=3)
    >>> print(len(result.overlap))
    2
    """
    # Validate parameters
    _validate_params(df, entity_col, score1_col, score2_col, label_col, top_k, percentile)
    
    # Prepare data
    data = _prepare_data(df, entity_col, score1_col, score2_col, label_col, dropna_entity)
    
    # Calculate k
    total_entities = len(data)
    k = _calculate_k(top_k, percentile, total_entities)
    
    # Select top-k entities for each model
    positives1 = _select_top_k(data, entity_col, score1_col, k, higher_is_better)
    positives2 = _select_top_k(data, entity_col, score2_col, k, higher_is_better)
    
    # Compute sets
    overlap = positives1 & positives2
    unique1 = positives1 - overlap
    unique2 = positives2 - overlap
    union = positives1 | positives2
    
    # Create entity -> label mapping
    label_map = _create_label_map(data, entity_col, label_col)
    
    # Calculate precision metrics
    precision1 = _calculate_precision(positives1, label_map)
    precision2 = _calculate_precision(positives2, label_map)
    precision_overlap = _calculate_precision(overlap, label_map) if overlap else None
    precision_unique1 = _calculate_precision(unique1, label_map) if unique1 else None
    precision_unique2 = _calculate_precision(unique2, label_map) if unique2 else None
    
    # Calculate percentages
    overlap_pct_total = (len(overlap) / total_entities * 100) if total_entities > 0 else 0.0
    overlap_pct_union = (len(overlap) / len(union) * 100) if union else 0.0
    overlap_pct_model1 = (len(overlap) / len(positives1) * 100) if positives1 else 0.0
    overlap_pct_model2 = (len(overlap) / len(positives2) * 100) if positives2 else 0.0
    
    return EvaluationResult(
        positives_model1=frozenset(positives1),
        positives_model2=frozenset(positives2),
        overlap=frozenset(overlap),
        unique_model1=frozenset(unique1),
        unique_model2=frozenset(unique2),
        precision_model1=precision1,
        precision_model2=precision2,
        precision_overlap=precision_overlap,
        precision_unique_model1=precision_unique1,
        precision_unique_model2=precision_unique2,
        overlap_percent_of_total=overlap_pct_total,
        overlap_percent_of_union=overlap_pct_union,
        overlap_percent_of_model1=overlap_pct_model1,
        overlap_percent_of_model2=overlap_pct_model2,
        total_entities=total_entities,
        k_used=k,
    )


def _validate_params(
    df: pd.DataFrame,
    entity_col: str,
    score1_col: str,
    score2_col: str,
    label_col: str,
    top_k: Optional[int],
    percentile: Optional[float],
) -> None:
    """Validate input parameters."""
    # Check mutually exclusive parameters
    if (top_k is None) == (percentile is None):
        raise ValueError(
            "Exactly one of 'top_k' or 'percentile' must be provided, not both or neither."
        )
    
    # Validate top_k
    if top_k is not None:
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"'top_k' must be a positive integer, got {top_k}")
    
    # Validate percentile
    if percentile is not None:
        if not (0 < percentile <= 100):
            raise ValueError(f"'percentile' must be in range (0, 100], got {percentile}")
    
    # Check required columns
    required_cols = [entity_col, score1_col, score2_col, label_col]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")


def _prepare_data(
    df: pd.DataFrame,
    entity_col: str,
    score1_col: str,
    score2_col: str,
    label_col: str,
    dropna_entity: bool,
) -> pd.DataFrame:
    """
    Prepare data by handling missing values and ensuring one row per entity.
    
    For duplicate entities, keeps the row with the maximum score for each model
    (averaged if comparing). This ensures deterministic behavior.
    """
    # Select relevant columns
    data = df[[entity_col, score1_col, score2_col, label_col]].copy()
    
    # Drop rows with missing entity values
    if dropna_entity:
        data = data.dropna(subset=[entity_col])
    
    # Drop rows with missing scores or labels
    data = data.dropna(subset=[score1_col, score2_col, label_col])
    
    # Convert entity to string for consistent handling
    data[entity_col] = data[entity_col].astype(str)
    
    # Normalize labels to 0/1
    data[label_col] = data[label_col].astype(bool).astype(int)
    
    # Handle duplicate entities: keep max score per entity
    # For each entity, we aggregate by taking max of both scores and max of label
    # (max label is used since if an entity is ever positive, it should be positive)
    data = data.groupby(entity_col, as_index=False).agg({
        score1_col: 'max',
        score2_col: 'max',
        label_col: 'max',
    })
    
    return data


def _calculate_k(
    top_k: Optional[int],
    percentile: Optional[float],
    total_entities: int,
) -> int:
    """Calculate the actual k value to use for selection."""
    if top_k is not None:
        # Clamp to available entities
        return min(top_k, total_entities)
    
    # Convert percentile to k
    # Use ceiling to ensure at least 1 entity if percentile > 0
    k = math.ceil(percentile / 100 * total_entities)
    return max(1, min(k, total_entities))


def _select_top_k(
    data: pd.DataFrame,
    entity_col: str,
    score_col: str,
    k: int,
    higher_is_better: bool,
) -> Set[str]:
    """
    Select top-k entities by score.
    
    Uses stable sort with entity as secondary key for deterministic results
    when there are ties at the cutoff.
    """
    # Sort by score (and entity for deterministic tie-breaking)
    ascending = not higher_is_better
    sorted_data = data.sort_values(
        by=[score_col, entity_col],
        ascending=[ascending, True],  # Always sort entity ascending for stability
    )
    
    # Select top k
    top_entities = sorted_data.head(k)[entity_col].tolist()
    return set(top_entities)


def _create_label_map(
    data: pd.DataFrame,
    entity_col: str,
    label_col: str,
) -> Dict[str, int]:
    """Create a mapping from entity to ground-truth label."""
    return dict(zip(data[entity_col], data[label_col]))


def _calculate_precision(
    entities: Set[str],
    label_map: Dict[str, int],
) -> float:
    """
    Calculate precision for a set of entities.
    
    Precision = TP / (TP + FP) = (# true positives) / (# predicted positives)
    
    Returns 0.0 if the set is empty.
    """
    if not entities:
        return 0.0
    
    true_positives = sum(1 for e in entities if label_map.get(e, 0) == 1)
    return true_positives / len(entities)
