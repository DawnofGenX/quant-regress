"""Streaming loaders for lm-eval, BFCL v3/v4, and generic JSONL eval artifacts."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

_LM_EVAL_TS_RE = re.compile(
    r"^samples_(.+)_\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}(?:\.\d+)?$"
)
_LM_EVAL_META_KEYS = frozenset(
    {
        "doc_id",
        "doc",
        "target",
        "arguments",
        "resps",
        "filtered_resps",
        "filter",
        "metrics",
        "doc_hash",
        "prompt_hash",
        "target_hash",
    }
)


class LoaderError(RuntimeError):
    """Raised when an eval artifact cannot be parsed or is ambiguous."""


@dataclass(frozen=True, order=True)
class SeriesKey:
    """Canonical identity pairing one (task, filter, metric) slice across runs."""

    task: str
    filter_name: str
    metric: str

    @property
    def label(self) -> str:
        if self.filter_name and self.filter_name != "none":
            return f"{self.task}[{self.filter_name}]/{self.metric}"
        return f"{self.task}/{self.metric}"


@dataclass(frozen=True)
class SampleItem:
    item_id: str
    score: float
    doc_hash: str | None = None
    target_hash: str | None = None
    prompt_hash: str | None = None


@dataclass
class SampleSeries:
    key: SeriesKey
    items: dict[str, SampleItem] = field(default_factory=dict)
    source_format: str = "generic"

    @property
    def task(self) -> str:
        return self.key.task

    @property
    def filter_name(self) -> str:
        return self.key.filter_name

    @property
    def metric(self) -> str:
        return self.key.metric

    @property
    def label(self) -> str:
        return self.key.label


def _extract_lm_eval_task_name(path: Path) -> str:
    stem = path.stem
    m = _LM_EVAL_TS_RE.match(stem)
    if m:
        return m.group(1)
    if stem.startswith("samples_"):
        return stem[len("samples_"):]
    return stem


def _opt_str(value: object) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s if s else None


def _coerce_finite_float(value: object, *, allow_bool: bool, context: str) -> float:
    if isinstance(value, bool):
        if not allow_bool:
            raise LoaderError(f"{context}: expected numeric score, got boolean {value!r}")
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        fval = float(value)
        if not math.isfinite(fval):
            raise LoaderError(f"{context}: score must be finite, got {value!r}")
        return fval
    raise LoaderError(
        f"{context}: expected numeric score, got {type(value).__name__} ({value!r})"
    )


def _detect_format(first_row: dict, path: Path) -> str:
    from .bfcl import is_bfcl_header, is_bfcl_item_row

    if "doc_id" in first_row and any(
        k in first_row for k in ("metrics", "filtered_resps", "resps")
    ):
        return "lm_eval"
    if is_bfcl_header(first_row) or is_bfcl_item_row(first_row):
        return "bfcl"
    if "id" in first_row and ("score" in first_row or "correct" in first_row):
        return "generic"
    raise LoaderError(
        f"{path}: unrecognized JSONL schema on first record. Expected lm-eval "
        "sample log ('doc_id' + 'metrics'/'resps'/'filtered_resps'), BFCL v3/v4 "
        "score artifact (summary header or 'id' + boolean 'valid'), or generic "
        "JSONL ('id' + 'score' or 'correct')."
    )


def _discover_files(path: Path) -> list[Path]:
    """Return sample JSONL or BFCL score JSON files discovered from a path."""
    from .bfcl import extract_bfcl_category

    if not path.exists():
        raise LoaderError(f"artifact path does not exist: {path}")
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise LoaderError(f"artifact path is neither a file nor directory: {path}")

    sample_files = sorted(p for p in path.rglob("samples_*.jsonl") if p.is_file())
    if sample_files:
        seen_tasks: dict[str, Path] = {}
        for f in sample_files:
            task = _extract_lm_eval_task_name(f)
            if task in seen_tasks:
                raise LoaderError(
                    f"ambiguous lm-eval artifact directory {path}: multiple files map "
                    f"to task {task!r}: {seen_tasks[task]} and {f}. Pass explicit "
                    "sample file paths instead."
                )
            seen_tasks[task] = f
        return sample_files

    bfcl_files = sorted(p for p in path.rglob("*_score.json") if p.is_file())
    if bfcl_files:
        seen_cats: dict[str, Path] = {}
        for f in bfcl_files:
            cat = extract_bfcl_category(f)
            if cat in seen_cats:
                raise LoaderError(
                    f"ambiguous BFCL artifact directory {path}: multiple files map "
                    f"to category {cat!r}: {seen_cats[cat]} and {f}. Pass explicit "
                    "score file paths instead."
                )
            seen_cats[cat] = f
        return bfcl_files

    generic_files = sorted(p for p in path.glob("*.jsonl") if p.is_file())
    if generic_files:
        return generic_files

    raise LoaderError(
        f"no JSONL sample or BFCL score files found in {path} (checked "
        "samples_*.jsonl recursively, *_score.json recursively, and *.jsonl at top level)"
    )


def _iter_jsonl_rows(path: Path) -> Iterator[tuple[int, dict]]:
    """Stream ``(lineno, dict)`` records line-by-line from a JSONL file."""
    found = False
    try:
        fh = path.open("r", encoding="utf-8")
    except OSError as exc:
        raise LoaderError(f"could not read {path}: {exc}") from exc

    with fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise LoaderError(f"{path}:{lineno}: invalid JSON: {exc.msg}") from exc
            if not isinstance(obj, dict):
                raise LoaderError(
                    f"{path}:{lineno}: expected JSON object, got {type(obj).__name__}"
                )
            found = True
            yield (lineno, obj)

    if not found:
        raise LoaderError(f"{path}: file contains no JSON records")


def _parse_lm_eval_row(
    path: Path,
    lineno: int,
    row: dict,
    default_task: str,
    metric_allow: set[str] | None,
    filter_allow: set[str] | None,
) -> list[tuple[SeriesKey, SampleItem]]:
    if "doc_id" not in row:
        raise LoaderError(f"{path}:{lineno}: missing required 'doc_id' field")
    item_id = str(row["doc_id"])
    filter_name = _opt_str(row.get("filter")) or "none"
    if filter_allow is not None and filter_name not in filter_allow:
        return []

    declared = row.get("metrics")
    if declared is not None:
        if not isinstance(declared, list):
            raise LoaderError(
                f"{path}:{lineno}: 'metrics' must be a list, got {type(declared).__name__}"
            )
        metric_names = [str(m) for m in declared]
    else:
        metric_names = [
            k
            for k, v in row.items()
            if k not in _LM_EVAL_META_KEYS and isinstance(v, (int, float, bool))
        ]

    doc_hash = _opt_str(row.get("doc_hash"))
    target_hash = _opt_str(row.get("target_hash"))
    prompt_hash = _opt_str(row.get("prompt_hash"))

    parsed: list[tuple[SeriesKey, SampleItem]] = []
    for mname in metric_names:
        if metric_allow is not None and mname not in metric_allow:
            continue
        if mname not in row:
            if metric_allow is not None:
                raise LoaderError(
                    f"{path}:{lineno}: requested metric {mname!r} is missing from record"
                )
            continue
        raw_val = row[mname]
        if isinstance(raw_val, (bool, int, float)):
            score = _coerce_finite_float(
                raw_val, allow_bool=True, context=f"{path}:{lineno} metric {mname!r}"
            )
        else:
            if metric_allow is not None:
                raise LoaderError(
                    f"{path}:{lineno}: requested metric {mname!r} is non-scalar "
                    f"({type(raw_val).__name__}: {raw_val!r})"
                )
            continue

        key = SeriesKey(task=default_task, filter_name=filter_name, metric=mname)
        item = SampleItem(
            item_id=item_id,
            score=score,
            doc_hash=doc_hash,
            target_hash=target_hash,
            prompt_hash=prompt_hash,
        )
        parsed.append((key, item))
    return parsed


def _parse_generic_row(
    path: Path,
    lineno: int,
    row: dict,
    default_task: str,
    metric_allow: set[str] | None,
    filter_allow: set[str] | None,
) -> list[tuple[SeriesKey, SampleItem]]:
    if "id" not in row or row["id"] is None:
        raise LoaderError(f"{path}:{lineno}: missing required 'id' field")
    item_id = str(row["id"])
    task = _opt_str(row.get("task")) or default_task
    filter_name = _opt_str(row.get("filter")) or "none"
    if filter_allow is not None and filter_name not in filter_allow:
        return []

    has_score = "score" in row
    has_correct = "correct" in row
    if not has_score and not has_correct:
        raise LoaderError(
            f"{path}:{lineno}: generic record must contain 'score' or 'correct'"
        )

    if has_score:
        mname = _opt_str(row.get("metric")) or "score"
        score = _coerce_finite_float(
            row["score"], allow_bool=False, context=f"{path}:{lineno} field 'score'"
        )
    else:
        mname = _opt_str(row.get("metric")) or "correct"
        raw_c = row["correct"]
        if isinstance(raw_c, bool):
            score = 1.0 if raw_c else 0.0
        elif isinstance(raw_c, int) and raw_c in (0, 1):
            score = float(raw_c)
        else:
            raise LoaderError(
                f"{path}:{lineno}: field 'correct' must be a bool or 0/1, got {raw_c!r}"
            )

    if metric_allow is not None and mname not in metric_allow:
        return []

    key = SeriesKey(task=task, filter_name=filter_name, metric=mname)
    item = SampleItem(
        item_id=item_id,
        score=score,
        doc_hash=_opt_str(row.get("doc_hash")),
        target_hash=_opt_str(row.get("target_hash")),
        prompt_hash=_opt_str(row.get("prompt_hash")),
    )
    return [(key, item)]


class _SeriesAccumulator:
    """Shared series creation and duplicate-item enforcement across row adapters."""

    def __init__(self) -> None:
        self.series: dict[SeriesKey, SampleSeries] = {}

    def add(
        self,
        key: SeriesKey,
        item: SampleItem,
        *,
        source_format: str,
        path: Path,
        lineno: int,
    ) -> None:
        series = self.series.get(key)
        if series is None:
            series = SampleSeries(key=key, source_format=source_format)
            self.series[key] = series
        if item.item_id in series.items:
            id_field = "doc_id" if source_format == "lm_eval" else "id"
            raise LoaderError(
                f"{path}:{lineno}: duplicate {id_field} {item.item_id!r} for {key.label}"
            )
        series.items[item.item_id] = item


_ROW_ADAPTERS = {
    "lm_eval": (_extract_lm_eval_task_name, _parse_lm_eval_row),
    "generic": (lambda p: p.stem, _parse_generic_row),
}


def _first_non_ws_char(path: Path) -> str:
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.lstrip()
                if stripped:
                    return stripped[0]
    except OSError as exc:
        raise LoaderError(f"could not read {path}: {exc}") from exc
    return ""


def load_artifact(
    path: str | Path,
    *,
    metrics: Sequence[str] | None = None,
    filters: Sequence[str] | None = None,
) -> dict[SeriesKey, SampleSeries]:
    """Stream and load an eval artifact (file or directory) into keyed SampleSeries."""
    from .bfcl import parse_bfcl_file

    target = Path(path)
    files = _discover_files(target)
    metric_allow = {m.strip() for m in metrics if m.strip()} if metrics else None
    filter_allow = {f.strip() for f in filters if f.strip()} if filters else None

    acc = _SeriesAccumulator()
    for file_path in files:
        if file_path.suffix.lower() == ".json" or _first_non_ws_char(file_path) == "[":
            for key, item, lineno in parse_bfcl_file(
                file_path, metric_allow=metric_allow, filter_allow=filter_allow
            ):
                acc.add(key, item, source_format="bfcl", path=file_path, lineno=lineno)
            continue

        row_iter = _iter_jsonl_rows(file_path)
        first_lineno, first_row = next(row_iter)
        fmt = _detect_format(first_row, file_path)
        if fmt == "bfcl":
            for key, item, lineno in parse_bfcl_file(
                file_path, metric_allow=metric_allow, filter_allow=filter_allow
            ):
                acc.add(key, item, source_format="bfcl", path=file_path, lineno=lineno)
            continue

        task_fn, parse_fn = _ROW_ADAPTERS[fmt]
        default_task = task_fn(file_path)

        for key, item in parse_fn(
            file_path, first_lineno, first_row, default_task, metric_allow, filter_allow
        ):
            acc.add(key, item, source_format=fmt, path=file_path, lineno=first_lineno)

        for lineno, row in row_iter:
            for key, item in parse_fn(
                file_path, lineno, row, default_task, metric_allow, filter_allow
            ):
                acc.add(key, item, source_format=fmt, path=file_path, lineno=lineno)

    if not acc.series:
        raise LoaderError(
            f"no matching records found in {target} "
            f"(metrics={sorted(metric_allow) if metric_allow else 'all'}, "
            f"filters={sorted(filter_allow) if filter_allow else 'all'})"
        )
    return acc.series
