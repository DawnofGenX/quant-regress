from __future__ import annotations

import json
from pathlib import Path

import pytest

from quant_regress.loaders import LoaderError, SeriesKey, load_artifact


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_load_nested_lm_eval_dir_and_multi_filter(tmp_path):
    f = tmp_path / "run" / "meta-llama__Llama-3" / "samples_gsm8k_2026-01-02T03-04-05.123.jsonl"
    _write_jsonl(
        f,
        [
            {
                "doc_id": 0,
                "filter": "strict-match",
                "metrics": ["exact_match"],
                "exact_match": 1.0,
                "doc_hash": "d0",
                "target_hash": "t0",
                "prompt_hash": "p0",
            },
            {
                "doc_id": 0,
                "filter": "flexible-extract",
                "metrics": ["exact_match"],
                "exact_match": 0.0,
                "doc_hash": "d0",
                "target_hash": "t0",
                "prompt_hash": "p0",
            },
        ],
    )
    loaded = load_artifact(tmp_path)
    k_strict = SeriesKey("gsm8k", "strict-match", "exact_match")
    k_flex = SeriesKey("gsm8k", "flexible-extract", "exact_match")
    assert set(loaded.keys()) == {k_strict, k_flex}
    assert loaded[k_strict].label == "gsm8k[strict-match]/exact_match"
    assert loaded[k_strict].items["0"].score == 1.0
    assert loaded[k_flex].items["0"].score == 0.0

    filtered = load_artifact(tmp_path, filters=["strict-match"])
    assert list(filtered.keys()) == [k_strict]


def test_load_lm_eval_bool_and_non_scalar_metrics(tmp_path):
    f = tmp_path / "samples_booltask_2026-01-01T00-00-00.jsonl"
    _write_jsonl(
        f,
        [
            {
                "doc_id": 1,
                "metrics": ["acc", "meta"],
                "acc": True,
                "meta": {"raw": 1},
            }
        ],
    )
    loaded = load_artifact(f)
    k_acc = SeriesKey("booltask", "none", "acc")
    assert list(loaded.keys()) == [k_acc]
    assert loaded[k_acc].items["1"].score == 1.0

    with pytest.raises(LoaderError, match="non-scalar"):
        load_artifact(f, metrics=["meta"])


def test_load_generic_jsonl_score_and_correct_ignores_unknown_fields(tmp_path):
    f_score = _write_jsonl(
        tmp_path / "summ.jsonl",
        [
            {"id": "a", "task": "news", "metric": "rougeL", "score": 0.8, "category": "tech"},
            {"id": "b", "task": "news", "metric": "rougeL", "score": 0.5, "extra": 123},
        ],
    )
    s = load_artifact(f_score)
    k_rouge = SeriesKey("news", "none", "rougeL")
    assert list(s.keys()) == [k_rouge]
    assert not hasattr(s[k_rouge].items["a"], "category")

    f_corr = _write_jsonl(
        tmp_path / "cls.jsonl",
        [
            {"id": "1", "correct": True},
            {"id": "2", "correct": 0},
        ],
    )
    c = load_artifact(f_corr)
    k_corr = SeriesKey("cls", "none", "correct")
    assert list(c.keys()) == [k_corr]
    assert c[k_corr].items["1"].score == 1.0
    assert c[k_corr].items["2"].score == 0.0

    f_bad_bool = _write_jsonl(tmp_path / "bad.jsonl", [{"id": "1", "score": True}])
    with pytest.raises(LoaderError, match="boolean"):
        load_artifact(f_bad_bool)


def test_load_ambiguous_lm_eval_dir_fails(tmp_path):
    for ts in ("2026-01-01T00-00-00", "2026-01-01T01-00-00"):
        _write_jsonl(
            tmp_path / f"samples_gsm8k_{ts}.jsonl",
            [{"doc_id": 0, "metrics": ["exact_match"], "exact_match": 1.0}],
        )
    with pytest.raises(LoaderError, match="ambiguous"):
        load_artifact(tmp_path)


def test_load_rejects_duplicates_malformed_empty_and_unknown(tmp_path):
    dup = _write_jsonl(
        tmp_path / "dup.jsonl",
        [
            {"id": "1", "score": 1.0},
            {"id": "1", "score": 0.0},
        ],
    )
    with pytest.raises(LoaderError, match="duplicate"):
        load_artifact(dup)

    malformed = tmp_path / "malformed.jsonl"
    malformed.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(LoaderError, match="invalid JSON"):
        load_artifact(malformed)

    empty = tmp_path / "empty.jsonl"
    empty.write_text("  \n", encoding="utf-8")
    with pytest.raises(LoaderError, match="no JSON records"):
        load_artifact(empty)

    unknown = _write_jsonl(tmp_path / "unknown.jsonl", [{"foo": "bar"}])
    with pytest.raises(LoaderError, match="unrecognized"):
        load_artifact(unknown)

    with pytest.raises(LoaderError, match="does not exist"):
        load_artifact(tmp_path / "missing.jsonl")
