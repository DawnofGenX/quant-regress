"""Pure in-memory tests for all four output adapters in quant_regress.render."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

from quant_regress.gate import DiffReport, GatePolicy, MetricDiff, Verdict
from quant_regress.loaders import SeriesKey
from quant_regress.render import (
    render_json,
    render_junit,
    render_markdown,
    render_text,
    report_to_dict,
)


def _sample_report(
    *,
    alpha: float = 0.05,
    unit: str = "pts",
    scale: float = 100.0,
    higher_is_better: bool = True,
    metric: str = "exact_match",
    baseline_mean: float = 0.8,
    candidate_mean: float = 0.4,
    degradation: float = 40.0,
    floor_failure: str | None = None,
    regressed_ids: list[str] | None = None,
    dry_run: bool = False,
) -> DiffReport:
    ids = regressed_ids if regressed_ids is not None else [str(i) for i in range(14)]
    policy = GatePolicy(alpha=alpha, dry_run=dry_run, max_drop=2.0, resamples=500, seed=7)
    diff = MetricDiff(
        key=SeriesKey(task="gsm8k", filter_name="strict-match", metric=metric),
        source_format="lm_eval",
        n_items=30,
        higher_is_better=higher_is_better,
        unit=unit,
        scale=scale,
        is_binary=(unit == "pts"),
        baseline_mean=baseline_mean,
        candidate_mean=candidate_mean,
        degradation=degradation,
        max_drop=2.0,
        verdict=Verdict.FAIL,
        ci=None if dry_run else (20.0, 60.0),
        significant=None if dry_run else True,
        mcnemar_p=None if (dry_run or unit != "pts") else 0.0005,
        regressed_count=len(ids),
        recovered_count=1,
        regressed_ids=ids,
        recovered_ids=["r0"],
        floor_failure=floor_failure,
        dry_run=dry_run,
    )
    return DiffReport(
        baseline_path="base",
        candidate_path="cand",
        diffs=[diff],
        verdict=Verdict.FAIL,
        policy=policy,
    )


def test_render_json_uses_alpha_honest_ci_key():
    report = _sample_report(alpha=0.01)
    data = json.loads(render_json(report))
    assert data == report_to_dict(report)
    assert data["statistics"]["alpha"] == 0.01
    assert data["statistics"]["confidence_level"] == 99.0
    m = data["metrics"][0]
    assert "ci_95" not in m
    assert m["ci"] == [20.0, 60.0]


def test_render_text_and_markdown_alpha_and_truncation():
    report = _sample_report(alpha=0.01)
    text = render_text(report)
    md = render_markdown(report)
    assert "99% CI:" in text
    assert "(+4 more)" in text
    assert "99% CI" in md
    assert "(+4 more)" in md
    assert "80.00%" in text and "40.00%" in md


def test_render_raw_perplexity_units():
    report = _sample_report(
        unit="raw",
        scale=1.0,
        higher_is_better=False,
        metric="perplexity",
        baseline_mean=17.0159,
        candidate_mean=25.5,
        degradation=8.4841,
        regressed_ids=["doc-0"],
    )
    text = render_text(report)
    md = render_markdown(report)
    assert "17.0159" in text and "25.5000" in text and "+8.4841" in text
    assert "lower is better" in text
    assert "mcnemar_p" not in text
    assert "| - |" in md


def test_render_junit_failure_types_and_alpha_property():
    reg_report = _sample_report(alpha=0.01)
    xml_reg = render_junit(reg_report)
    assert xml_reg.startswith("<?xml")
    root = ET.fromstring(xml_reg)
    props = {p.attrib["name"]: p.attrib["value"] for p in root.findall("./properties/property")}
    assert "ci_99_gsm8k[strict-match]/exact_match" in props
    assert "ci_95_gsm8k[strict-match]/exact_match" not in props
    failure = root.find("./testcase/failure")
    assert failure is not None
    assert failure.attrib["type"] == "quantRegression"
    assert "ci_99=" in (failure.text or "")

    floor_report = _sample_report(floor_failure="baseline below floor")
    root_floor = ET.fromstring(render_junit(floor_report))
    floor_failure = root_floor.find("./testcase/failure")
    assert floor_failure is not None
    assert floor_failure.attrib["type"] == "baselineFloor"
    assert floor_failure.attrib["message"] == "baseline below floor"


def test_render_junit_truncates_more_than_20_regressed_ids():
    report = _sample_report(regressed_ids=[f"id-{i}" for i in range(25)])
    root = ET.fromstring(render_junit(report))
    failure = root.find("./testcase/failure")
    assert failure is not None
    assert "(+5 more)" in (failure.text or "")


def test_render_dry_run_omits_ci_and_mcnemar():
    report = _sample_report(dry_run=True)
    text = render_text(report)
    md = render_markdown(report)
    data = report_to_dict(report)
    assert "dry-run" in text
    assert "CI:" not in text
    assert "mcnemar_p" not in text
    assert "| - | - |" in md
    assert data["dry_run"] is True
    assert data["metrics"][0]["ci"] is None
    assert data["metrics"][0]["mcnemar_p"] is None
