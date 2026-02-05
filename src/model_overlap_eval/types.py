"""
Type definitions and dataclasses for model-overlap-eval.
"""

from dataclasses import dataclass
from typing import FrozenSet, Optional


@dataclass(frozen=True)
class EvaluationResult:
    """
    Result of evaluating two model score rankings.
    
    Attributes:
        positives_model1: Set of entities predicted positive by model 1
        positives_model2: Set of entities predicted positive by model 2
        overlap: Set of entities in both predictions (intersection)
        unique_model1: Entities only in model 1's predictions
        unique_model2: Entities only in model 2's predictions
        precision_model1: Precision for all model 1 positives
        precision_model2: Precision for all model 2 positives
        precision_overlap: Precision for the overlap set
        precision_unique_model1: Precision for model 1's unique positives (after removing overlap)
        precision_unique_model2: Precision for model 2's unique positives (after removing overlap)
        overlap_percent_of_total: Overlap count as percentage of total entities
        overlap_percent_of_union: Overlap count as percentage of union (Jaccard index)
        overlap_percent_of_model1: Overlap count as percentage of model 1's positives
        overlap_percent_of_model2: Overlap count as percentage of model 2's positives
        total_entities: Total number of unique entities in the dataset
        k_used: Actual k value used for selection
    """
    positives_model1: FrozenSet[str]
    positives_model2: FrozenSet[str]
    overlap: FrozenSet[str]
    unique_model1: FrozenSet[str]
    unique_model2: FrozenSet[str]
    precision_model1: float
    precision_model2: float
    precision_overlap: Optional[float]  # None if overlap is empty
    precision_unique_model1: Optional[float]  # None if unique set is empty
    precision_unique_model2: Optional[float]  # None if unique set is empty
    overlap_percent_of_total: float
    overlap_percent_of_union: float
    overlap_percent_of_model1: float
    overlap_percent_of_model2: float
    total_entities: int
    k_used: int

    def __repr__(self) -> str:
        return (
            f"EvaluationResult(\n"
            f"  k_used={self.k_used}, total_entities={self.total_entities},\n"
            f"  model1_positives={len(self.positives_model1)}, "
            f"model2_positives={len(self.positives_model2)},\n"
            f"  overlap={len(self.overlap)}, "
            f"unique_model1={len(self.unique_model1)}, "
            f"unique_model2={len(self.unique_model2)},\n"
            f"  precision_model1={self.precision_model1:.4f}, "
            f"precision_model2={self.precision_model2:.4f},\n"
            f"  precision_overlap={self._fmt_prec(self.precision_overlap)}, "
            f"precision_unique_model1={self._fmt_prec(self.precision_unique_model1)}, "
            f"precision_unique_model2={self._fmt_prec(self.precision_unique_model2)},\n"
            f"  overlap_percent_of_total={self.overlap_percent_of_total:.2f}%, "
            f"overlap_percent_of_union={self.overlap_percent_of_union:.2f}%\n"
            f")"
        )
    
    @staticmethod
    def _fmt_prec(val: Optional[float]) -> str:
        return f"{val:.4f}" if val is not None else "N/A"
    
    def summary(self) -> str:
        """Return a human-readable summary of the evaluation."""
        lines = [
            "=== Model Overlap Evaluation Summary ===",
            f"Selection: top {self.k_used} entities (of {self.total_entities} total)",
            "",
            "--- Counts ---",
            f"Model 1 positives: {len(self.positives_model1)}",
            f"Model 2 positives: {len(self.positives_model2)}",
            f"Overlap: {len(self.overlap)}",
            f"Unique to Model 1: {len(self.unique_model1)}",
            f"Unique to Model 2: {len(self.unique_model2)}",
            "",
            "--- Precision ---",
            f"Model 1 (all positives): {self.precision_model1:.4f}",
            f"Model 2 (all positives): {self.precision_model2:.4f}",
            f"Overlap: {self._fmt_prec(self.precision_overlap)}",
            f"Model 1 unique (excl. overlap): {self._fmt_prec(self.precision_unique_model1)}",
            f"Model 2 unique (excl. overlap): {self._fmt_prec(self.precision_unique_model2)}",
            "",
            "--- Overlap Percentages ---",
            f"Of total entities: {self.overlap_percent_of_total:.2f}%",
            f"Of union (Jaccard): {self.overlap_percent_of_union:.2f}%",
            f"Of Model 1 positives: {self.overlap_percent_of_model1:.2f}%",
            f"Of Model 2 positives: {self.overlap_percent_of_model2:.2f}%",
        ]
        return "\n".join(lines)
