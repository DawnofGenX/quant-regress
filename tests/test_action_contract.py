"""In-process contract tests for action.yml, options.py, and quant_regress.action."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

import quant_regress.action as action_mod
from quant_regress.options import ACTION_OPTION_SPECS

ROOT = Path(__file__).resolve().parent.parent
ACTION_YML = ROOT / "action.yml"


def _make_paths(tmp_path: Path) -> tuple[Path, Path]:
    base_dir = tmp_path / "base_dir"
    base_dir.mkdir(exist_ok=True)
    cand_file = tmp_path / "cand.jsonl"
    cand_file.write_text('{"id": "1", "correct": true}\n', encoding="utf-8")
    return base_dir, cand_file


def test_action_yaml_matches_shared_option_table():
    action = yaml.safe_load(ACTION_YML.read_text(encoding="utf-8"))
    inputs = set(action["inputs"].keys())
    args = action["runs"]["args"]
    passed_flags = {tok for tok in args if isinstance(tok, str) and tok.startswith("--")}

    expected_inputs = {"baseline", "candidate"} | {spec.input_name for spec in ACTION_OPTION_SPECS}
    expected_flags = {"--baseline", "--candidate"} | {spec.flag for spec in ACTION_OPTION_SPECS}

    assert inputs == expected_inputs, (
        f"action.yml inputs out of sync with options.ACTION_OPTION_SPECS: "
        f"missing={sorted(expected_inputs - inputs)}, extra={sorted(inputs - expected_inputs)}"
    )
    assert passed_flags == expected_flags, (
        f"action.yml args out of sync with options.ACTION_OPTION_SPECS: "
        f"missing={sorted(expected_flags - passed_flags)}, extra={sorted(passed_flags - expected_flags)}"
    )


def test_entrypoint_handles_dir_and_file_and_drops_empty_optionals(tmp_path):
    base_dir, cand_file = _make_paths(tmp_path)
    recorded: list[str] = []

    def fake_runner(argv):
        recorded.extend(argv)
        return 0

    rc = action_mod.main(
        [
            "--baseline", str(base_dir),
            "--candidate", str(cand_file),
            "--metric", "",
            "--filter", "",
            "--max-drop", "2",
            "--min-baseline", "",
            "--higher-is-better", "",
            "--lower-is-better", "",
            "--require-significance", "false",
            "--strict-granularity", "false",
            "--strict-prompts", "false",
            "--allow-partial", "false",
            "--output-format", "text",
            "--report", "quant-regress-report.json",
            "--junit-path", "",
            "--summary-file", "auto",
        ],
        runner=fake_runner,
    )
    assert rc == 0
    assert recorded[:3] == ["diff", str(base_dir), str(cand_file)]
    for dropped in (
        "--metric",
        "--filter",
        "--min-baseline",
        "--higher-is-better",
        "--lower-is-better",
        "--junit-path",
        "--require-significance",
        "--strict-granularity",
        "--strict-prompts",
        "--allow-partial",
    ):
        assert dropped not in recorded
    assert "--summary-file" in recorded and "auto" in recorded


def test_entrypoint_defaults_summary_file_to_auto_and_allows_empty_skip(tmp_path):
    base_dir, cand_file = _make_paths(tmp_path)
    recorded_default: list[str] = []
    rc = action_mod.main(
        ["--baseline", str(base_dir), "--candidate", str(cand_file)],
        runner=lambda argv: recorded_default.extend(argv) or 0,
    )
    assert rc == 0
    assert "--summary-file" in recorded_default and "auto" in recorded_default

    recorded_skip: list[str] = []
    rc_skip = action_mod.main(
        ["--baseline", str(base_dir), "--candidate", str(cand_file), "--summary-file", ""],
        runner=lambda argv: recorded_skip.extend(argv) or 0,
    )
    assert rc_skip == 0
    assert "--summary-file" not in recorded_skip


@pytest.mark.parametrize(
    "flag",
    [
        "--require-significance",
        "--strict-granularity",
        "--strict-prompts",
        "--allow-partial",
    ],
)
def test_entrypoint_boolean_flags_forwarded_and_validated(tmp_path, capsys, flag):
    base_dir, cand_file = _make_paths(tmp_path)
    recorded: list[str] = []
    rc = action_mod.main(
        ["--baseline", str(base_dir), "--candidate", str(cand_file), flag, "true"],
        runner=lambda argv: recorded.extend(argv) or 0,
    )
    assert rc == 0
    assert recorded.count(flag) == 1
    assert "true" not in recorded

    rc_bad = action_mod.main(
        ["--baseline", str(base_dir), "--candidate", str(cand_file), flag, "maybe"],
        runner=lambda _: 0,
    )
    assert rc_bad == 2
    assert "must be true or false" in capsys.readouterr().out


def test_entrypoint_rejects_missing_paths_missing_values_and_unknown_flags(tmp_path, capsys):
    base_dir, cand_file = _make_paths(tmp_path)

    assert action_mod.main(["--baseline", str(tmp_path / "missing"), "--candidate", str(cand_file)]) == 2
    assert "::error::baseline artifact not found" in capsys.readouterr().out

    assert action_mod.main(["--baseline", str(base_dir), "--candidate", str(tmp_path / "missing")]) == 2
    assert "::error::candidate artifact not found" in capsys.readouterr().out

    assert action_mod.main(["--baseline", str(base_dir), "--candidate", str(cand_file), "--bogus", "1"]) == 2
    assert "::error::unknown argument" in capsys.readouterr().out

    assert action_mod.main(["--baseline", str(base_dir), "--candidate"]) == 2
    assert "::error::missing value for --candidate" in capsys.readouterr().out


def test_entrypoint_groups_json_report_output(tmp_path, capsys):
    base_dir, cand_file = _make_paths(tmp_path)
    report = tmp_path / "report.json"

    def fake_runner(argv):
        report.write_text('{"verdict": "pass"}', encoding="utf-8")
        return 0

    rc = action_mod.main(
        [
            "--baseline", str(base_dir),
            "--candidate", str(cand_file),
            "--report", str(report),
        ],
        runner=fake_runner,
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "::group::quant-regress report" in out
    assert '{"verdict": "pass"}' in out
    assert "::endgroup::" in out


def test_entrypoint_shell_script_is_deleted():
    assert not (ROOT / "entrypoint.sh").exists()
