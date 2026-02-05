# model-overlap-eval

A Python package to evaluate and compare model rankings via top-k/percentile overlap, Venn visualization, and precision metrics.

## Features

- Compare two model scores by selecting top-k or top percentile entities
- Compute overlap and unique sets between model predictions
- Calculate precision metrics for overlap and non-overlap regions using ground-truth labels
- Generate publication-ready Venn diagrams with counts and percentages

## Installation

### From source (development)

```bash
git clone https://github.com/yourusername/model-overlap-eval.git
cd model-overlap-eval
pip install -e ".[dev]"
```

### From PyPI (coming soon)

```bash
pip install model-overlap-eval
```

## Quick Start

```python
import pandas as pd
from model_overlap_eval import evaluate_models, plot_venn

# Create sample data
df = pd.DataFrame({
    'entity': ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'],
    'model_score_1': [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05],
    'model_score_2': [0.85, 0.75, 0.65, 0.95, 0.45, 0.35, 0.25, 0.15, 0.55, 0.05],
    'label': [1, 1, 0, 1, 0, 0, 1, 0, 1, 0]
})

# Evaluate with top_k
result = evaluate_models(df, top_k=5)
print(result)

# Or use percentile
result = evaluate_models(df, percentile=50)

# Plot Venn diagram
fig, ax = plot_venn(result, title="Model Comparison")
fig.savefig("venn_comparison.png")
```

## Example Output

![Venn diagram example](docs/venn_example.png)

## API Reference

### `evaluate_models()`

```python
evaluate_models(
    df: pd.DataFrame,
    *,
    entity_col: str = 'entity',
    score1_col: str = 'model_score_1',
    score2_col: str = 'model_score_2',
    label_col: str = 'label',
    top_k: int | None = None,
    percentile: float | None = None,
    higher_is_better: bool = True,
    dropna_entity: bool = True
) -> EvaluationResult
```

**Parameters:**

- `df`: pandas DataFrame containing the data
- `entity_col`: Column name for entity identifiers (default: `'entity'`)
- `score1_col`: Column name for first model's scores (default: `'model_score_1'`)
- `score2_col`: Column name for second model's scores (default: `'model_score_2'`)
- `label_col`: Column name for ground-truth labels (default: `'label'`)
- `top_k`: Number of top entities to select (mutually exclusive with `percentile`)
- `percentile`: Percentile of entities to select, 0-100 (mutually exclusive with `top_k`)
- `higher_is_better`: If True, higher scores are better (default: `True`)
- `dropna_entity`: If True, drop rows with missing entity values (default: `True`)

**Returns:** `EvaluationResult` dataclass with:

- `positives_model1`: Set of entities predicted positive by model 1
- `positives_model2`: Set of entities predicted positive by model 2
- `overlap`: Set of entities in both predictions
- `unique_model1`: Entities only in model 1's predictions
- `unique_model2`: Entities only in model 2's predictions
- `precision_model1`: Precision for all model 1 positives
- `precision_model2`: Precision for all model 2 positives
- `precision_overlap`: Precision for overlap set
- `precision_unique_model1`: Precision for model 1's unique positives
- `precision_unique_model2`: Precision for model 2's unique positives
- `overlap_percent_of_total`: Overlap as percentage of total entities
- `overlap_percent_of_union`: Overlap as percentage of union (Jaccard index)
- `total_entities`: Total number of unique entities
- `k_used`: Actual k value used for selection

### `plot_venn()`

```python
plot_venn(
    result: EvaluationResult,
    *,
    ax: matplotlib.axes.Axes | None = None,
    title: str | None = None,
    show_percent: str = 'of_total',
    model1_label: str = 'Model 1',
    model2_label: str = 'Model 2',
    show_precision_in_regions: bool = False,
    precision_decimals: int = 3
) -> tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
```

**Parameters:**

- `result`: EvaluationResult from `evaluate_models()`
- `ax`: Matplotlib axes to plot on (creates new figure if None)
- `title`: Plot title
- `show_percent`: Percentage basis - `'of_total'`, `'of_union'`, or `'none'`
- `model1_label`: Label for model 1 in the diagram
- `model2_label`: Label for model 2 in the diagram
- `show_precision_in_regions`: If True, include unique-region precision inside Venn labels
- `precision_decimals`: Number of decimals for precision display

**Returns:** Tuple of (figure, axes)

## Metric Definitions

### Selection Logic

- **top_k**: Select the top `k` entities by score (descending if `higher_is_better=True`)
- **percentile**: Convert to count `k = ceil(percentile/100 * N)` where N is the number of entities

### Sets

- **Overlap**: `positives_model1 ∩ positives_model2`
- **Unique Model 1**: `positives_model1 - overlap`
- **Unique Model 2**: `positives_model2 - overlap`

### Precision

Precision is calculated using the ground-truth `label` column:

```
precision = (number of true positives) / (number of predicted positives)
```

For unique sets, precision is calculated after removing the overlap:

```
precision_unique_model1 = mean(label == 1 for entity in unique_model1)
```

## Development

### Running Tests

```bash
pip install -e ".[dev]"
pytest
```

### Running the Demo Notebook

```bash
jupyter notebook notebooks/demo.ipynb
```

## License

MIT License - see [LICENSE](LICENSE) for details.
