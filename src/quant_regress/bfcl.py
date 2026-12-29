"""Streaming parser and 4-bucket failure classifier for BFCL v3/v4 score artifacts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .loaders import SampleItem, SeriesKey

BFCL_FAILURE_BUCKETS: tuple[str, ...] = (
    "syntax_schema_break",
    "silent_arg_drift",
    "abstention_collapse",
    "state_cascade",
)
BFCL_OTHER_BUCKET = "other_failure"
BFCL_SCORE_FILENAME_RE = re.compile(r"^(?:BFCL_v\d+_)?(.+)_score\.json$", re.IGNORECASE)
_ITEM_INDEX_RE = re.compile(r"^(.+)_(\d+)$")

_SYNTAX_TOKENS = (
    "decode_error",
    "decoder_failed",
    "decoder_output",
    "parse_error",
    "json_decode",
    "missing_required",
    "unexpected_param",
    "invalid_entry_count",
    "wrong_count",
    "schema_error",
)
_STATE_CASCADE_TOKENS = (
    "instance_state_mismatch",
    "state_mismatch",
    "force_terminated",
    "max_turn",
    "max_step",
    "inference_error",
)
_SILENT_DRIFT_TOKENS = (
    "wrong_func_name",
    "execution_response_mismatch",
    "arg_mismatch",
    "param_value",
)
_ITEM_HINT_KEYS = (
    "error_type",
    "possible_answer",
    "model_result_raw",
    "model_result_decoded",
    "inference_log",
    "error",
)


def extract_bfcl_category(path: Path) -> str:
    """Extract the BFCL test category name from a ``*_score.json`` filename."""
    m = BFCL_SCORE_FILENAME_RE.match(path.name)
    if m:
        return m.group(1)
    stem = path.stem
    if stem.endswith("_score"):
        return stem[: -len("_score")]
    return stem


def is_bfcl_header(row: dict) -> bool:
    """Return True if ``row`` matches the BFCL summary header record."""
    return (
        {"accuracy", "correct_count", "total_count"}.issubset(row.keys())
        and "doc_id" not in row
        and "id" not in row
    )


def is_bfcl_item_row(row: dict) -> bool:
    """Return True if ``row`` matches a headerless per-item BFCL JSONL record."""
    return (
        "id" in row
        and isinstance(row.get("valid"), bool)
        and any(k in row for k in _ITEM_HINT_KEYS)
    )


def classify_bfcl_failure(error_type: str | None, category: str) -> str:
    """Map a BFCL ``error_type`` and category to a deterministic failure bucket."""
    cat = category.strip().lower()
    err = (error_type or "").strip().lower()

    if cat in ("irrelevance", "relevance") or cat.endswith(("_irrelevance", "_relevance")):
        return "abstention_collapse"
    if err.startswith(("irrelevance_error", "relevance_error", "abstention")) or (
        "empty_turn_model_response" in err
    ):
        return "abstention_collapse"
    if err.startswith(("ast_decoder", "type_error")) or any(
        tok in err for tok in _SYNTAX_TOKENS
    ):
        return "syntax_schema_break"
    if any(tok in err for tok in _STATE_CASCADE_TOKENS):
        return "state_cascade"
    if err.startswith(("value_error", "exec_", "executable_", "rest_", "sql_")) or any(
        tok in err for tok in _SILENT_DRIFT_TOKENS
    ):
        return "silent_arg_drift"
    return BFCL_OTHER_BUCKET


def read_bfcl_records(path: Path) -> list[tuple[int, dict]]:
    """Read BFCL records from either JSONL or a JSON array file."""
    from .loaders import LoaderError

    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise LoaderError(f"could not read {path}: {exc}") from exc

    stripped = text.strip()
    if not stripped:
        raise LoaderError(f"{path}: file contains no JSON records")

    if stripped.startswith("["):
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise LoaderError(f"{path}: invalid JSON array: {exc.msg}") from exc
        if not isinstance(data, list):
            raise LoaderError(f"{path}: expected JSON array, got {type(data).__name__}")
        if not data:
            raise LoaderError(f"{path}: file contains no JSON records")
        records: list[tuple[int, dict]] = []
        for idx, obj in enumerate(data, 1):
            if not isinstance(obj, dict):
                raise LoaderError(
                    f"{path}:{idx}: expected JSON object in array, got {type(obj).__name__}"
                )
            records.append((idx, obj))
        return records

    records = []
    for lineno, raw in enumerate(text.splitlines(), 1):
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
        records.append((lineno, obj))

    if not records:
        raise LoaderError(f"{path}: file contains no JSON records")
    return records


def _opt_str(value: object) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s if s else None


def _require_non_bool_int(value: object, context: str) -> int:
    from .loaders import LoaderError

    if isinstance(value, bool) or not isinstance(value, int):
        raise LoaderError(f"{context}: expected integer, got {type(value).__name__} ({value!r})")
    return value


def _extract_item_id(row: dict, path: Path, lineno: int) -> str:
    from .loaders import LoaderError

    if "id" not in row or row["id"] is None:
        raise LoaderError(f"{path}:{lineno}: missing required 'id' field")
    item_id = str(row["id"]).strip()
    if not item_id:
        raise LoaderError(f"{path}:{lineno}: 'id' field must not be empty")
    return item_id


def _extract_error_type(row: dict) -> str | None:
    raw = row.get("error_type")
    if raw is None and isinstance(row.get("error"), dict):
        raw = row["error"].get("error_type")
    if raw is None:
        return None
    if isinstance(raw, str):
        return raw.strip() or None
    return str(raw).strip() or None


def _resolve_header_items(
    path: Path,
    category: str,
    header_lineno: int,
    header: dict,
    body_records: list[tuple[int, dict]],
) -> list[tuple[int, str, bool, str | None, str | None, str | None, str | None]]:
    from .loaders import LoaderError

    total_count = _require_non_bool_int(
        header.get("total_count"), f"{path}:{header_lineno} 'total_count'"
    )
    correct_count = _require_non_bool_int(
        header.get("correct_count"), f"{path}:{header_lineno} 'correct_count'"
    )
    if total_count < 1:
        raise LoaderError(
            f"{path}:{header_lineno}: 'total_count' must be >= 1, got {total_count}"
        )
    if not (0 <= correct_count <= total_count):
        raise LoaderError(
            f"{path}:{header_lineno}: 'correct_count' ({correct_count}) must be in "
            f"[0, {total_count}]"
        )

    seen_ids: set[str] = set()
    parsed_rows: list[
        tuple[int, str, dict, str | None, str | None, str | None, str | None]
    ] = []
    for lineno, row in body_records:
        item_id = _extract_item_id(row, path, lineno)
        if item_id in seen_ids:
            raise LoaderError(f"{path}:{lineno}: duplicate id {item_id!r}")
        seen_ids.add(item_id)
        parsed_rows.append(
            (
                lineno,
                item_id,
                row,
                _extract_error_type(row),
                _opt_str(row.get("doc_hash")),
                _opt_str(row.get("target_hash")),
                _opt_str(row.get("prompt_hash")),
            )
        )

    expected_failures = total_count - correct_count

    # Official failed-only layout: header + (total_count - correct_count) failures.
    if len(parsed_rows) == expected_failures and len(parsed_rows) != total_count:
        failures_by_idx: dict[
            int, tuple[int, str, str | None, str | None, str | None, str | None]
        ] = {}
        prefix: str | None = None
        for lineno, item_id, row, err_type, dh, th, ph in parsed_rows:
            if "valid" in row:
                raw_valid = row["valid"]
                if not isinstance(raw_valid, bool):
                    raise LoaderError(
                        f"{path}:{lineno}: 'valid' must be a boolean, got {raw_valid!r}"
                    )
                if raw_valid is True:
                    raise LoaderError(
                        f"{path}:{lineno}: unexpected valid=true row in failed-only "
                        f"BFCL artifact (id={item_id!r})"
                    )
            elif not (
                "error_type" in row
                or (isinstance(row.get("error"), dict) and "error_type" in row["error"])
            ):
                raise LoaderError(
                    f"{path}:{lineno}: failed-only BFCL row must contain 'valid': false "
                    f"or 'error_type' (id={item_id!r})"
                )

            m = _ITEM_INDEX_RE.match(item_id)
            if not m:
                raise LoaderError(
                    f"{path}:{lineno}: cannot infer index from BFCL id {item_id!r} "
                    "(expected '<prefix>_<index>')"
                )
            row_prefix, idx_str = m.group(1), m.group(2)
            idx = int(idx_str)
            if idx < 0 or idx >= total_count:
                raise LoaderError(
                    f"{path}:{lineno}: BFCL id {item_id!r} index {idx} is out of "
                    f"range [0, {total_count})"
                )
            if prefix is None:
                prefix = row_prefix
            elif row_prefix != prefix:
                raise LoaderError(
                    f"{path}:{lineno}: inconsistent BFCL id prefix {row_prefix!r} "
                    f"(expected {prefix!r})"
                )
            if idx in failures_by_idx:
                raise LoaderError(
                    f"{path}:{lineno}: duplicate BFCL index {idx} for prefix {prefix!r}"
                )
            failures_by_idx[idx] = (lineno, item_id, err_type, dh, th, ph)

        final_prefix = prefix if prefix is not None else category
        resolved: list[tuple[int, str, bool, str | None, str | None, str | None, str | None]] = []
        for idx in range(total_count):
            if idx in failures_by_idx:
                lineno, item_id, err_type, dh, th, ph = failures_by_idx[idx]
                resolved.append((lineno, item_id, False, err_type, dh, th, ph))
            else:
                resolved.append((header_lineno, f"{final_prefix}_{idx}", True, None, None, None, None))
        return resolved

    # Full-rows layout: header + all total_count items.
    if len(parsed_rows) == total_count:
        resolved = []
        valid_count = 0
        for lineno, item_id, row, err_type, dh, th, ph in parsed_rows:
            if "valid" in row:
                raw_valid = row["valid"]
                if not isinstance(raw_valid, bool):
                    raise LoaderError(
                        f"{path}:{lineno}: 'valid' must be a boolean, got {raw_valid!r}"
                    )
                is_valid = raw_valid
            elif "result" in row and row["result"] in ("correct", "incorrect"):
                is_valid = row["result"] == "correct"
            else:
                raise LoaderError(
                    f"{path}:{lineno}: BFCL item row must contain boolean 'valid' or "
                    "'result' in ('correct', 'incorrect')"
                )
            if is_valid:
                valid_count += 1
            resolved.append((lineno, item_id, is_valid, None if is_valid else err_type, dh, th, ph))
        if valid_count != correct_count:
            raise LoaderError(
                f"{path}:{header_lineno}: valid item count ({valid_count}) does not "
                f"match header 'correct_count' ({correct_count})"
            )
        return resolved

    raise LoaderError(
        f"{path}:{header_lineno}: BFCL row count mismatch: header declares "
        f"total_count={total_count}, correct_count={correct_count} "
        f"(expected {total_count} full rows or {expected_failures} failed-only rows), "
        f"got {len(parsed_rows)} row(s)"
    )


def _resolve_headerless_items(
    path: Path,
    records: list[tuple[int, dict]],
) -> list[tuple[int, str, bool, str | None, str | None, str | None, str | None]]:
    from .loaders import LoaderError

    seen_ids: set[str] = set()
    resolved: list[tuple[int, str, bool, str | None, str | None, str | None, str | None]] = []
    for lineno, row in records:
        item_id = _extract_item_id(row, path, lineno)
        if item_id in seen_ids:
            raise LoaderError(f"{path}:{lineno}: duplicate id {item_id!r}")
        seen_ids.add(item_id)
        raw_valid = row.get("valid")
        if not isinstance(raw_valid, bool):
            raise LoaderError(
                f"{path}:{lineno}: BFCL item row 'valid' must be a boolean, got {raw_valid!r}"
            )
        err_type = None if raw_valid else _extract_error_type(row)
        resolved.append(
            (
                lineno,
                item_id,
                raw_valid,
                err_type,
                _opt_str(row.get("doc_hash")),
                _opt_str(row.get("target_hash")),
                _opt_str(row.get("prompt_hash")),
            )
        )
    return resolved


def parse_bfcl_file(
    path: Path,
    *,
    metric_allow: set[str] | None,
    filter_allow: set[str] | None,
) -> list[tuple[SeriesKey, SampleItem, int]]:
    """Parse a BFCL v3/v4 score artifact into paired binary SeriesKey/SampleItem tuples."""
    from .loaders import LoaderError, SampleItem, SeriesKey

    if filter_allow is not None and "none" not in filter_allow:
        return []

    records = read_bfcl_records(path)
    category = extract_bfcl_category(path)
    first_lineno, first_row = records[0]

    if is_bfcl_header(first_row):
        resolved = _resolve_header_items(path, category, first_lineno, first_row, records[1:])
    elif is_bfcl_item_row(first_row):
        resolved = _resolve_headerless_items(path, records)
    else:
        raise LoaderError(
            f"{path}:{first_lineno}: unrecognized BFCL schema on first record. "
            "Expected BFCL summary header ('accuracy', 'correct_count', 'total_count') "
            "or per-item record ('id', boolean 'valid')."
        )

    classified: list[tuple[int, str, bool, str | None, str | None, str | None, str | None]] = []
    has_other = False
    for lineno, item_id, is_valid, err_type, dh, th, ph in resolved:
        bucket: str | None = None
        if not is_valid:
            bucket = classify_bfcl_failure(err_type, category)
            if bucket == BFCL_OTHER_BUCKET:
                has_other = True
        classified.append((lineno, item_id, is_valid, bucket, dh, th, ph))

    metric_names = ["accuracy", *BFCL_FAILURE_BUCKETS]
    if has_other:
        metric_names.append(BFCL_OTHER_BUCKET)

    out: list[tuple[SeriesKey, SampleItem, int]] = []
    for lineno, item_id, is_valid, bucket, dh, th, ph in classified:
        for mname in metric_names:
            if metric_allow is not None and mname not in metric_allow:
                continue
            if mname == "accuracy":
                score = 1.0 if is_valid else 0.0
            else:
                score = 1.0 if (not is_valid and bucket == mname) else 0.0
            key = SeriesKey(task=category, filter_name="none", metric=mname)
            item = SampleItem(
                item_id=item_id,
                score=score,
                doc_hash=dh,
                target_hash=th,
                prompt_hash=ph,
            )
            out.append((key, item, lineno))
    return out
