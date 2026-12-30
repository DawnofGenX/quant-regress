"""quant-regress — zero-GPU paired statistical regression gate for LLM eval artifacts."""

__version__ = "2.1.0"

from .gate import (
    DiffError,
    DiffReport,
    GatePolicy,
    MetricDiff,
    Verdict,
    diff_artifacts,
    diff_series,
)
from .loaders import LoaderError, SampleItem, SampleSeries, SeriesKey, load_artifact
from .render import (
    render_json,
    render_junit,
    render_markdown,
    render_text,
    report_to_dict,
)
from .stats import mcnemar_exact_pvalue, paired_bootstrap_ci

__all__ = [
    "DiffError",
    "DiffReport",
    "GatePolicy",
    "LoaderError",
    "MetricDiff",
    "SampleItem",
    "SampleSeries",
    "SeriesKey",
    "Verdict",
    "__version__",
    "diff_artifacts",
    "diff_series",
    "load_artifact",
    "mcnemar_exact_pvalue",
    "paired_bootstrap_ci",
    "render_json",
    "render_junit",
    "render_markdown",
    "render_text",
    "report_to_dict",
]
