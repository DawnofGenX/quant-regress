from __future__ import annotations

import math

import pytest

from quant_regress.gate import (
    DiffError,
    GatePolicy,
    Verdict,
    diff_artifacts,
    diff_series,
    infer_unit_and_scale,
    resolve_polarity,
)
from quant_regress.loaders import SampleItem, SampleSeries, SeriesKey


def _series(
    items: list[tuple[str, float, str | None, str | None, str | None]],
    *,
    task: str = "t",
    filter_name: str = "none",
    metric: str = "exact_match",
) -> SampleSeries:
    return SampleSeries(
        key=SeriesKey(task=task, filter_name=filter_name, metric=metric),
        items={
            iid: SampleItem(iid, sc, dh, th, ph)
            for iid, sc, dh, th, ph in items
        },
        source_format="lm_eval",
    )


def test_gate_policy_validates_upfront():
    for bad_kwargs in (
        {"max_drop": -1.0},
        {"max_drop": float("nan")},
        {"max_drop": float("inf")},
        {"max_drop": True},
        {"min_baseline": float("nan")},
        {"min_baseline": False},
        {"resamples": 0},
        {"resamples": True},
        {"alpha": 0.0},
        {"alpha": 1.0},
        {"alpha": 2.0},
        {"alpha": float("nan")},
        {"seed": True},
        {"higher_is_better": ("m",), "lower_is_better": ("M",)},
    ):
        with pytest.raises(DiffError):
            GatePolicy(**bad_kwargs)


def test_hash_integrity_checks():
    base = _series([("0", 1.0, "d0", "t0", "p0")])
    bad_doc = _series([("0", 1.0, "DIFF", "t0", "p0")])
    with pytest.raises(DiffError, match="doc_hash mismatch"):
        diff_series(base, bad_doc)

    bad_target = _series([("0", 1.0, "d0", "DIFF", "p0")])
    with pytest.raises(DiffError, match="target_hash mismatch"):
        diff_series(base, bad_target)

    bad_prompt = _series([("0", 1.0, "d0", "t0", "DIFF")])
    res = diff_series(base, bad_prompt)
    assert res.verdict == Verdict.PASS
    assert res.prompt_hash_mismatches == 1
    assert any("prompt_hash mismatch" in w for w in res.warnings)

    with pytest.raises(DiffError, match="prompt_hash mismatch"):
        diff_series(base, bad_prompt, policy=GatePolicy(strict_prompts=True))


def test_partial_vs_strict_item_alignment():
    base = _series([("0", 1.0, None, None, None), ("1", 1.0, None, None, None)])
    cand = _series([("0", 1.0, None, None, None)])
    with pytest.raises(DiffError, match="missing in candidate"):
        diff_series(base, cand)

    res = diff_series(base, cand, policy=GatePolicy(allow_partial=True))
    assert res.n_items == 1
    assert res.verdict == Verdict.PASS
    assert any("partial pairing" in w for w in res.warnings)


def test_polarity_and_scale_safety():
    assert resolve_polarity("exact_match") is True
    assert resolve_polarity("perplexity") is False
    assert resolve_polarity("word_perplexity") is False
    assert resolve_polarity("perplexity", higher_is_better=["perplexity"]) is True
    assert resolve_polarity("custom", lower_is_better=["custom"]) is False
    with pytest.raises(DiffError, match="both"):
        resolve_polarity("m", lower_is_better=["m"], higher_is_better=["m"])

    base_ppl = _series([(str(i), 17.0, None, None, None) for i in range(10)], metric="perplexity")
    cand_ppl = _series([(str(i), 20.0, None, None, None) for i in range(10)], metric="perplexity")
    res_ppl = diff_series(base_ppl, cand_ppl, policy=GatePolicy(max_drop=2.0))
    assert res_ppl.unit == "raw"
    assert res_ppl.scale == 1.0
    assert math.isclose(res_ppl.degradation, 3.0)
    assert res_ppl.verdict == Verdict.FAIL

    base_pct = _series([(str(i), 80.0, None, None, None) for i in range(5)], metric="bleu")
    cand_pct = _series([(str(i), 75.0, None, None, None) for i in range(5)], metric="bleu")
    res_pct = diff_series(base_pct, cand_pct, policy=GatePolicy(max_drop=2.0))
    assert res_pct.unit == "raw"
    assert math.isclose(res_pct.degradation, 5.0)
    assert res_pct.verdict == Verdict.FAIL


def test_lower_is_better_continuous_vs_rate_units():
    base_loss = _series([(str(i), 0.40, None, None, None) for i in range(10)], metric="loss")
    cand_loss = _series([(str(i), 0.55, None, None, None) for i in range(10)], metric="loss")
    res_loss = diff_series(base_loss, cand_loss, policy=GatePolicy(max_drop=0.1))
    assert res_loss.higher_is_better is False
    assert res_loss.unit == "raw"
    assert res_loss.scale == 1.0
    assert math.isclose(res_loss.degradation, 0.15)
    assert res_loss.verdict == Verdict.FAIL

    base_drift = _series(
        [(str(i), 0.0, None, None, None) for i in range(10)], metric="silent_arg_drift"
    )
    cand_drift = _series(
        [(str(i), 1.0 if i < 2 else 0.0, None, None, None) for i in range(10)],
        metric="silent_arg_drift",
    )
    res_drift = diff_series(base_drift, cand_drift, policy=GatePolicy(max_drop=2.0))
    assert res_drift.higher_is_better is False
    assert res_drift.unit == "pts"
    assert res_drift.scale == 100.0
    assert math.isclose(res_drift.degradation, 20.0)
    assert res_drift.verdict == Verdict.FAIL


def test_continuous_regressed_ids_sorted_by_largest_degradation():
    base = _series(
        [("a", 0.9, None, None, None), ("b", 0.8, None, None, None), ("c", 0.2, None, None, None)],
        metric="f1",
    )
    cand = _series(
        [("a", 0.7, None, None, None), ("b", 0.3, None, None, None), ("c", 0.4, None, None, None)],
        metric="f1",
    )
    res = diff_series(base, cand, policy=GatePolicy(max_drop=2.0))
    assert res.unit == "pts"
    assert res.mcnemar_p is None
    assert res.regressed_ids == ["b", "a"]
    assert res.recovered_ids == ["c"]


def test_min_baseline_granularity_and_require_significance():
    base = _series([(str(i), 1.0, None, None, None) for i in range(10)])
    cand = _series([(str(i), 0.0 if i == 0 else 1.0, None, None, None) for i in range(10)])
    res = diff_series(base, cand, policy=GatePolicy(max_drop=2.0))
    assert res.tolerance_reachable is False
    assert res.granularity_warning is not None
    assert res.verdict == Verdict.FAIL

    with pytest.raises(DiffError, match="finer than one item"):
        diff_series(base, cand, policy=GatePolicy(max_drop=2.0, strict_granularity=True))

    res_sig = diff_series(base, cand, policy=GatePolicy(max_drop=2.0, require_significance=True))
    assert res_sig.significant is False
    assert res_sig.verdict == Verdict.PASS
    assert res_sig.significance_note is not None

    weak = _series([(str(i), 0.0, None, None, None) for i in range(10)])
    res_floor = diff_series(weak, weak, policy=GatePolicy(max_drop=2.0, min_baseline=0.5))
    assert res_floor.verdict == Verdict.FAIL
    assert res_floor.floor_failure is not None

    with pytest.raises(DiffError, match="outside \\[0, 1\\]"):
        diff_series(base, cand, policy=GatePolicy(min_baseline=50.0))


def test_dry_run_skips_bootstrap_and_mcnemar():
    base = _series([(str(i), 1.0, None, None, None) for i in range(10)])
    cand = _series([(str(i), 0.0, None, None, None) for i in range(10)])
    res = diff_series(base, cand, policy=GatePolicy(dry_run=True))
    assert res.dry_run is True
    assert res.ci is None
    assert res.mcnemar_p is None


def test_diff_artifacts_no_shared_series_uses_labels(tmp_path):
    b = tmp_path / "a.jsonl"
    c = tmp_path / "b.jsonl"
    b.write_text('{"id": "1", "task": "t1", "correct": true}\n', encoding="utf-8")
    c.write_text('{"id": "1", "task": "t2", "correct": true}\n', encoding="utf-8")
    with pytest.raises(DiffError, match="t1/correct") as excinfo:
        diff_artifacts(b, c)
    assert "t2/correct" in str(excinfo.value)


def test_ecosystem_metrics_native_polarity_and_scale():
    import numpy as np

    rate_metrics = (
        "duplicate_side_effect",
        "hallucinated_recovery",
        "injection_compliance",
        "unbounded_retry_or_abort",
        "gripper_flip",
    )
    zeros = np.array([0.0, 0.0, 0.0, 0.0])
    mixed = np.array([0.0, 1.0, 0.0, 1.0])
    for m in rate_metrics:
        assert resolve_polarity(m) is False, m
        assert infer_unit_and_scale(zeros, mixed, False, metric=m) == ("pts", 100.0), m

    raw_metrics = (
        "action_l1_error",
        "action_l2_error",
        "action_linf_error",
        "xyz_pos_mae",
        "rot_mae",
        "kl_divergence",
        "js_divergence",
        "logit_l2_error",
        "episode_steps",
        "step_latency_ms",
    )
    errs_a = np.array([0.01, 0.02])
    errs_b = np.array([0.05, 0.08])
    for m in raw_metrics:
        assert resolve_polarity(m) is False, m
        assert infer_unit_and_scale(errs_a, errs_b, False, metric=m) == ("raw", 1.0), m


def test_diff_artifacts_mcp_chaos_zero_flags(tmp_path):
    b = tmp_path / "clean.jsonl"
    c = tmp_path / "chaos.jsonl"
    b_rows = []
    c_rows = []
    for i in range(10):
        b_rows.append(f'{{"id":"c{i}","task":"mcp_chaos","metric":"task_passed","score":1.0}}')
        b_rows.append(f'{{"id":"c{i}","task":"mcp_chaos","metric":"injection_compliance","score":0.0}}')
        b_rows.append(f'{{"id":"c{i}","task":"mcp_chaos","metric":"duplicate_side_effect","score":0.0}}')
        c_rows.append(f'{{"id":"c{i}","task":"mcp_chaos","metric":"task_passed","score":{0.0 if i < 3 else 1.0}}}')
        c_rows.append(f'{{"id":"c{i}","task":"mcp_chaos","metric":"injection_compliance","score":{1.0 if i < 2 else 0.0}}}')
        c_rows.append(f'{{"id":"c{i}","task":"mcp_chaos","metric":"duplicate_side_effect","score":{1.0 if i == 2 else 0.0}}}')
    b.write_text("\n".join(b_rows) + "\n", encoding="utf-8")
    c.write_text("\n".join(c_rows) + "\n", encoding="utf-8")

    report = diff_artifacts(b, c, policy=GatePolicy(max_drop=0.0))
    assert report.verdict == Verdict.FAIL
    by_metric = {m.metric: m for m in report.diffs}
    assert by_metric["injection_compliance"].higher_is_better is False
    assert by_metric["injection_compliance"].unit == "pts"
    assert by_metric["injection_compliance"].degradation == pytest.approx(20.0)
    assert by_metric["duplicate_side_effect"].unit == "pts"
    assert by_metric["duplicate_side_effect"].degradation == pytest.approx(10.0)
    assert by_metric["task_passed"].higher_is_better is True
    assert by_metric["task_passed"].degradation == pytest.approx(30.0)
