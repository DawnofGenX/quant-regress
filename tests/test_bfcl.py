"""Tests for BFCL v3/v4 score loading, 4-bucket failure classification, and gating."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from quant_regress.bfcl import (
    BFCL_FAILURE_BUCKETS,
    BFCL_OTHER_BUCKET,
    classify_bfcl_failure,
    extract_bfcl_category,
)
from quant_regress.cli import EXIT_REGRESSION, main
from quant_regress.gate import GatePolicy, Verdict, diff_artifacts
from quant_regress.loaders import LoaderError, SeriesKey, load_artifact

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_extract_bfcl_category_and_failure_classification():
    assert extract_bfcl_category(Path("BFCL_v3_multi_turn_base_score.json")) == "multi_turn_base"
    assert extract_bfcl_category(Path("BFCL_v4_irrelevance_score.json")) == "irrelevance"
    assert extract_bfcl_category(Path("custom_cat_score.json")) == "custom_cat"

    # Abstention category override wins over error_type.
    assert classify_bfcl_failure("ast_decoder:decoder_failed", "irrelevance") == "abstention_collapse"
    assert classify_bfcl_failure("value_error:x", "live_irrelevance") == "abstention_collapse"
    assert classify_bfcl_failure("value_error:x", "live_relevance") == "abstention_collapse"

    # Explicit abstention error types.
    assert classify_bfcl_failure("irrelevance_error:decoder_success", "multi_turn_base") == "abstention_collapse"
    assert classify_bfcl_failure("multi_turn:empty_turn_model_response", "multi_turn_base") == "abstention_collapse"

    # Syntax / schema / decode / type errors.
    assert classify_bfcl_failure("ast_decoder:decoder_failed", "multi_turn_base") == "syntax_schema_break"
    assert classify_bfcl_failure("type_error:nested_type_check", "simple_python") == "syntax_schema_break"
    assert classify_bfcl_failure("simple_function_checker:missing_required_param", "simple") == "syntax_schema_break"
    assert classify_bfcl_failure("invalid_entry_count", "simple") == "syntax_schema_break"

    # State cascade / loop exhaustion.
    assert classify_bfcl_failure("multi_turn:instance_state_mismatch", "multi_turn_base") == "state_cascade"
    assert classify_bfcl_failure("multi_turn:force_terminated", "multi_turn_long_context") == "state_cascade"
    assert classify_bfcl_failure("inference_error", "multi_turn_base") == "state_cascade"

    # Semantic / silent argument & execution drift.
    assert classify_bfcl_failure("simple_function_checker:wrong_func_name", "simple") == "silent_arg_drift"
    assert classify_bfcl_failure("value_error:param_value_mismatch", "multi_turn_base") == "silent_arg_drift"
    assert classify_bfcl_failure("multi_turn:execution_response_mismatch", "multi_turn_base") == "silent_arg_drift"
    assert classify_bfcl_failure("exec_output:mismatch", "exec_simple") == "silent_arg_drift"

    # Unrecognized errors go to other_failure, never silently misclassified.
    assert classify_bfcl_failure("brand_new_vendor_error", "multi_turn_base") == BFCL_OTHER_BUCKET
    assert classify_bfcl_failure(None, "multi_turn_base") == BFCL_OTHER_BUCKET


def test_load_bfcl_failed_only_jsonl_and_all_pass(tmp_path):
    failed_only = _write_jsonl(
        tmp_path / "score" / "model-a" / "multi_turn" / "BFCL_v3_multi_turn_base_score.json",
        [
            {"accuracy": 0.6, "correct_count": 3, "total_count": 5},
            {"id": "multi_turn_base_1", "error_type": "ast_decoder:decoder_failed"},
            {"id": "multi_turn_base_4", "valid": False, "error_type": "mystery_error"},
        ],
    )
    loaded = load_artifact(tmp_path / "score")
    expected_metrics = {"accuracy", *BFCL_FAILURE_BUCKETS, BFCL_OTHER_BUCKET}
    assert {k.metric for k in loaded} == expected_metrics
    assert all(k.task == "multi_turn_base" and k.filter_name == "none" for k in loaded)
    assert all(s.source_format == "bfcl" for s in loaded.values())

    acc = loaded[SeriesKey("multi_turn_base", "none", "accuracy")]
    assert [acc.items[f"multi_turn_base_{i}"].score for i in range(5)] == [1.0, 0.0, 1.0, 1.0, 0.0]
    syn = loaded[SeriesKey("multi_turn_base", "none", "syntax_schema_break")]
    assert syn.items["multi_turn_base_1"].score == 1.0
    assert syn.items["multi_turn_base_4"].score == 0.0
    other = loaded[SeriesKey("multi_turn_base", "none", BFCL_OTHER_BUCKET)]
    assert other.items["multi_turn_base_4"].score == 1.0
    assert failed_only.exists()

    # 100%-passing header-only file reconstructs all items with accuracy=1.0 and no other_failure.
    all_pass = _write_jsonl(
        tmp_path / "pass" / "BFCL_v4_multi_turn_base_score.json",
        [{"accuracy": 1.0, "correct_count": 4, "total_count": 4}],
    )
    loaded_pass = load_artifact(all_pass)
    assert {k.metric for k in loaded_pass} == {"accuracy", *BFCL_FAILURE_BUCKETS}
    acc_pass = loaded_pass[SeriesKey("multi_turn_base", "none", "accuracy")]
    assert len(acc_pass.items) == 4
    assert all(item.score == 1.0 for item in acc_pass.items.values())

    # Metric and filter filtering.
    only_drift = load_artifact(tmp_path / "score", metrics=["silent_arg_drift"])
    assert list(only_drift.keys()) == [SeriesKey("multi_turn_base", "none", "silent_arg_drift")]
    assert load_artifact(all_pass, metrics=["accuracy"], filters=["none"])


def test_load_bfcl_json_array_and_headerless_jsonl(tmp_path):
    arr_path = tmp_path / "BFCL_v3_simple_score.json"
    arr_path.write_text(
        json.dumps(
            [
                {"accuracy": 0.5, "correct_count": 1, "total_count": 2},
                {"id": "simple_0", "valid": True},
                {"id": "simple_1", "valid": False, "error_type": "value_error:bad_arg"},
            ]
        ),
        encoding="utf-8",
    )
    loaded_arr = load_artifact(arr_path)
    assert {k.metric for k in loaded_arr} == {"accuracy", *BFCL_FAILURE_BUCKETS}
    assert loaded_arr[SeriesKey("simple", "none", "accuracy")].items["simple_0"].score == 1.0
    assert loaded_arr[SeriesKey("simple", "none", "silent_arg_drift")].items["simple_1"].score == 1.0

    # Headerless per-item JSONL export.
    item_path = _write_jsonl(
        tmp_path / "BFCL_v4_multi_turn_miss_func_score.json",
        [
            {"id": "miss_0", "valid": True, "model_result_raw": "[]"},
            {
                "id": "miss_1",
                "valid": False,
                "error_type": "multi_turn:empty_turn_model_response",
            },
        ],
    )
    loaded_items = load_artifact(item_path)
    k_abs = SeriesKey("multi_turn_miss_func", "none", "abstention_collapse")
    assert loaded_items[k_abs].items["miss_0"].score == 0.0
    assert loaded_items[k_abs].items["miss_1"].score == 1.0

    # Headerless .jsonl file is also detected as BFCL (not generic).
    jsonl_path = _write_jsonl(
        tmp_path / "traces.jsonl",
        [
            {"id": "t_0", "valid": True, "error_type": None},
            {"id": "t_1", "valid": False, "error_type": "multi_turn:force_terminated"},
        ],
    )
    loaded_jsonl = load_artifact(jsonl_path)
    assert loaded_jsonl[SeriesKey("traces", "none", "state_cascade")].items["t_1"].score == 1.0


def test_load_bfcl_v4_nested_error_type(tmp_path):
    nested_path = _write_jsonl(
        tmp_path / "BFCL_v4_multi_turn_base_score.json",
        [
            {"accuracy": 0.5, "correct_count": 2, "total_count": 4},
            {
                "id": "multi_turn_base_1",
                "valid": False,
                "error": {
                    "error_message": "Model instance does not match state.",
                    "error_type": "multi_turn:instance_state_mismatch",
                },
            },
            {
                "id": "multi_turn_base_3",
                "error": {
                    "error_message": "Execution response mismatch.",
                    "error_type": "multi_turn:execution_response_mismatch",
                },
            },
        ],
    )
    loaded = load_artifact(nested_path)
    assert {k.metric for k in loaded} == {"accuracy", *BFCL_FAILURE_BUCKETS}
    assert BFCL_OTHER_BUCKET not in {k.metric for k in loaded}
    casc = loaded[SeriesKey("multi_turn_base", "none", "state_cascade")]
    drift = loaded[SeriesKey("multi_turn_base", "none", "silent_arg_drift")]
    assert casc.items["multi_turn_base_1"].score == 1.0
    assert drift.items["multi_turn_base_3"].score == 1.0


def test_load_bfcl_ambiguous_dir_and_validation_errors(tmp_path):
    dup_dir = tmp_path / "dup_dir"
    _write_jsonl(
        dup_dir / "v3" / "BFCL_v3_multi_turn_base_score.json",
        [{"accuracy": 1.0, "correct_count": 2, "total_count": 2}],
    )
    _write_jsonl(
        dup_dir / "v4" / "BFCL_v4_multi_turn_base_score.json",
        [{"accuracy": 1.0, "correct_count": 2, "total_count": 2}],
    )
    with pytest.raises(LoaderError, match="ambiguous BFCL"):
        load_artifact(dup_dir)

    bool_total = _write_jsonl(
        tmp_path / "BFCL_v3_bool_total_score.json",
        [{"accuracy": 1.0, "correct_count": 1, "total_count": True}],
    )
    with pytest.raises(LoaderError, match="integer"):
        load_artifact(bool_total)

    bool_correct = _write_jsonl(
        tmp_path / "BFCL_v3_bool_correct_score.json",
        [{"accuracy": 1.0, "correct_count": False, "total_count": 2}],
    )
    with pytest.raises(LoaderError, match="integer"):
        load_artifact(bool_correct)

    bad_count = _write_jsonl(
        tmp_path / "BFCL_v3_bad_count_score.json",
        [
            {"accuracy": 0.5, "correct_count": 2, "total_count": 4},
            {"id": "bad_count_0", "valid": False, "error_type": "ast_decoder:decoder_failed"},
        ],
    )
    with pytest.raises(LoaderError, match="row count mismatch"):
        load_artifact(bad_count)

    valid_in_failed_only = _write_jsonl(
        tmp_path / "BFCL_v3_valid_fail_score.json",
        [
            {"accuracy": 0.5, "correct_count": 1, "total_count": 2},
            {"id": "valid_fail_0", "valid": True, "error_type": "ast_decoder:decoder_failed"},
        ],
    )
    with pytest.raises(LoaderError, match="unexpected valid=true"):
        load_artifact(valid_in_failed_only)

    out_of_range = _write_jsonl(
        tmp_path / "BFCL_v3_oor_score.json",
        [
            {"accuracy": 0.5, "correct_count": 1, "total_count": 2},
            {"id": "oor_5", "valid": False, "error_type": "ast_decoder:decoder_failed"},
        ],
    )
    with pytest.raises(LoaderError, match="out of range"):
        load_artifact(out_of_range)

    mixed_prefix = _write_jsonl(
        tmp_path / "BFCL_v3_prefix_score.json",
        [
            {"accuracy": 0.33, "correct_count": 1, "total_count": 3},
            {"id": "alpha_0", "valid": False, "error_type": "ast_decoder:decoder_failed"},
            {"id": "beta_1", "valid": False, "error_type": "ast_decoder:decoder_failed"},
        ],
    )
    with pytest.raises(LoaderError, match="inconsistent BFCL id prefix"):
        load_artifact(mixed_prefix)

    dup_id = _write_jsonl(
        tmp_path / "BFCL_v3_dupid_score.json",
        [
            {"accuracy": 0.5, "correct_count": 2, "total_count": 4},
            {"id": "dupid_1", "valid": False, "error_type": "ast_decoder:decoder_failed"},
            {"id": "dupid_1", "valid": False, "error_type": "value_error:x"},
        ],
    )
    with pytest.raises(LoaderError, match="duplicate id"):
        load_artifact(dup_id)

    full_mismatch = _write_jsonl(
        tmp_path / "BFCL_v3_full_bad_score.json",
        [
            {"accuracy": 1.0, "correct_count": 2, "total_count": 2},
            {"id": "x_0", "valid": True},
            {"id": "x_1", "valid": False, "error_type": "value_error:x"},
        ],
    )
    with pytest.raises(LoaderError, match="does not match header 'correct_count'"):
        load_artifact(full_mismatch)


def test_bfcl_examples_diff_and_cli(tmp_path, capsys):
    report = diff_artifacts(
        EXAMPLES / "bfcl_baseline",
        EXAMPLES / "bfcl_candidate_drift",
        policy=GatePolicy(max_drop=2.0),
    )
    assert report.verdict == Verdict.FAIL
    by_metric = {d.metric: d for d in report.diffs}
    assert set(by_metric.keys()) == {"accuracy", *BFCL_FAILURE_BUCKETS}

    # Syntax stayed flat at 1/40 (2.5%).
    syn = by_metric["syntax_schema_break"]
    assert syn.higher_is_better is False
    assert syn.unit == "pts"
    assert syn.verdict == Verdict.PASS
    assert math.isclose(syn.degradation, 0.0)

    # Silent argument drift spiked from 2/40 (5.0%) to 7/40 (17.5%).
    drift = by_metric["silent_arg_drift"]
    assert drift.higher_is_better is False
    assert drift.unit == "pts"
    assert drift.scale == 100.0
    assert math.isclose(drift.degradation, 12.5)
    assert drift.verdict == Verdict.FAIL
    assert drift.mcnemar_p is not None
    assert drift.regressed_ids == [
        "multi_turn_base_7",
        "multi_turn_base_14",
        "multi_turn_base_19",
        "multi_turn_base_28",
        "multi_turn_base_36",
    ]

    # State cascade spiked from 1/40 (2.5%) to 4/40 (10.0%).
    casc = by_metric["state_cascade"]
    assert casc.unit == "pts"
    assert math.isclose(casc.degradation, 7.5)
    assert casc.verdict == Verdict.FAIL
    assert casc.regressed_ids == [
        "multi_turn_base_25",
        "multi_turn_base_33",
        "multi_turn_base_38",
    ]

    # CLI text, json, and junit outputs with --metric filter.
    rc_text = main(
        [
            "diff",
            str(EXAMPLES / "bfcl_baseline"),
            str(EXAMPLES / "bfcl_candidate_drift"),
            "--max-drop",
            "2",
        ]
    )
    assert rc_text == EXIT_REGRESSION
    out_text = capsys.readouterr().out
    assert "multi_turn_base/silent_arg_drift" in out_text
    assert "lower is better" in out_text
    assert "+12.50 pts" in out_text

    rc_json = main(
        [
            "diff",
            str(EXAMPLES / "bfcl_baseline"),
            str(EXAMPLES / "bfcl_candidate_drift"),
            "--metric",
            "silent_arg_drift",
            "--output-format",
            "json",
        ]
    )
    assert rc_json == EXIT_REGRESSION
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["metrics"]) == 1
    assert payload["metrics"][0]["metric"] == "silent_arg_drift"
    assert payload["metrics"][0]["unit"] == "pts"
    assert payload["metrics"][0]["higher_is_better"] is False

    junit = tmp_path / "bfcl.xml"
    rc_junit = main(
        [
            "diff",
            str(EXAMPLES / "bfcl_baseline"),
            str(EXAMPLES / "bfcl_candidate_drift"),
            "--output-format",
            "junit",
            "--junit-path",
            str(junit),
        ]
    )
    assert rc_junit == EXIT_REGRESSION
    capsys.readouterr()
    root = ET.parse(junit).getroot()
    assert int(root.attrib["tests"]) == 5
    assert int(root.attrib["failures"]) == 3
