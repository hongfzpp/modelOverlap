"""
model-overlap-eval: Evaluate and compare model rankings via overlap and precision metrics.
"""

from .core import evaluate_models
from .plotting import plot_venn
from .types import EvaluationResult

__version__ = "0.1.0"
__all__ = ["evaluate_models", "plot_venn", "EvaluationResult"]
