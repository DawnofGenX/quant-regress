from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

from quant_regress import __version__
from quant_regress.cli import EXIT_OK, EXIT_REGRESSION, EXIT_USAGE, main

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


def test_version_flag_prints_version_and_exits_zero(capsys):
    rc = main(["--version"])
    assert rc == EXIT_OK
    assert f"quant-regress {__version__}" in capsys.readouterr().out


def test_examples_pass_fail_and_missing(tmp_path, capsys):
    report_pass = tmp_path / "pass.json"
    rc_pass = main(
        [
            "diff",
            str(EXAMPLES / "lm_eval_baseline"),
            str(EXAMPLES / "lm_eval_candidate_pass"),
            "--max-drop",
            "2",
            "--report",
            str(report_pass),
        ]
    )
    assert rc_pass == EXIT_OK
    data_pass = json.loads(report_pass.read_text(encoding="utf-8"))
    assert data_pass["verdict"] == "pass"
    assert data_pass["statistics"]["confidence_level"] == 95.0
    assert len(data_pass["metrics"]) == 2
    assert "ci" in data_pass["metrics"][0]
    assert "ci_95" not in data_pass["metrics"][0]

    rc_fail = main(
        [
            "diff",
            str(EXAMPLES / "lm_eval_baseline"),
            str(EXAMPLES / "lm_eval_candidate_fail"),
            "--max-drop",
            "2",
        ]
    )
    assert rc_fail == EXIT_REGRESSION
    out_fail = capsys.readouterr().out
    assert "FAIL" in out_fail
    assert "gsm8k[strict-match]/exact_match" in out_fail
    assert "gsm8k[flexible-extract]/exact_match" in out_fail

    rc_missing = main(
        [
            "diff",
            str(EXAMPLES / "lm_eval_baseline"),
            str(tmp_path / "does_not_exist"),
        ]
    )
    assert rc_missing == EXIT_USAGE


def test_json_junit_and_step_summary_outputs(tmp_path, monkeypatch, capsys):
    summary = tmp_path / "summary.md"
    junit = tmp_path / "results.xml"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))

    rc = main(
        [
            "diff",
            str(EXAMPLES / "lm_eval_baseline"),
            str(EXAMPLES / "lm_eval_candidate_fail"),
            "--max-drop",
            "2",
            "--output-format",
            "junit",
            "--junit-path",
            str(junit),
            "--summary-file",
            "auto",
        ]
    )
    assert rc == EXIT_REGRESSION
    capsys.readouterr()

    root = ET.parse(junit).getroot()
    assert root.tag == "testsuite"
    assert int(root.attrib["tests"]) == 2
    assert int(root.attrib["failures"]) == 2
    props = {p.attrib["name"] for p in root.findall("./properties/property")}
    assert "ci_95_gsm8k[strict-match]/exact_match" in props
    assert any(tc.find("failure") is not None for tc in root.findall("testcase"))

    md = summary.read_text(encoding="utf-8")
    assert "| metric |" in md
    assert "FAIL" in md

    rc_json = main(
        [
            "diff",
            str(EXAMPLES / "lm_eval_baseline"),
            str(EXAMPLES / "lm_eval_candidate_pass"),
            "--output-format",
            "json",
        ]
    )
    assert rc_json == EXIT_OK
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["verdict"] == "pass"
    assert "ci" in parsed["metrics"][0]


def test_dry_run_exits_zero_and_rejects_bad_alpha_pre_io(capsys):
    rc = main(
        [
            "diff",
            str(EXAMPLES / "lm_eval_baseline"),
            str(EXAMPLES / "lm_eval_candidate_fail"),
            "--dry-run",
        ]
    )
    assert rc == EXIT_OK
    capsys.readouterr()

    # Invalid alpha must fail fast BEFORE checking paths under --dry-run.
    rc_bad = main(
        [
            "diff",
            "/nonexistent/base",
            "/nonexistent/cand",
            "--dry-run",
            "--alpha",
            "2.0",
        ]
    )
    assert rc_bad == EXIT_USAGE
    assert "alpha must be in (0, 1)" in capsys.readouterr().err


def test_bad_summary_path_warns_without_changing_exit_code(tmp_path, capsys):
    rc = main(
        [
            "diff",
            str(EXAMPLES / "lm_eval_baseline"),
            str(EXAMPLES / "lm_eval_candidate_pass"),
            "--summary-file",
            str(tmp_path / "nonexistent_dir" / "summary.md"),
        ]
    )
    assert rc == EXIT_OK
    assert "warning: could not write step summary" in capsys.readouterr().err
