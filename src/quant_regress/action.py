"""Pure-Python GitHub Action / Docker container entrypoint for quant-regress."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Sequence

from .cli import EXIT_USAGE, main as cli_main
from .options import ACTION_OPTION_SPECS, OptionSpec, parse_action_bool


def _error(message: str) -> int:
    print(f"::error::{message}")
    return EXIT_USAGE


def translate_action_args(argv: Sequence[str]) -> tuple[list[str], str | None]:
    """Translate Action ``--flag value`` arguments into ``quant-regress diff`` argv.

    Returns ``(cli_argv, report_path)``. Raises ``ValueError`` on unknown flags,
    missing values, invalid booleans, or missing baseline/candidate paths.
    """
    specs_by_flag: dict[str, OptionSpec] = {
        spec.flag: spec for spec in ACTION_OPTION_SPECS
    }
    raw_values: dict[str, str] = {
        spec.flag: spec.action_default
        for spec in ACTION_OPTION_SPECS
        if spec.action_default is not None
    }
    baseline = ""
    candidate = ""

    i = 0
    while i < len(argv):
        flag = argv[i]
        if flag not in ("--baseline", "--candidate") and flag not in specs_by_flag:
            raise ValueError(f"unknown argument to quant-regress: {flag}")
        if i + 1 >= len(argv):
            raise ValueError(f"missing value for {flag}")
        value = argv[i + 1]
        if flag == "--baseline":
            baseline = value
        elif flag == "--candidate":
            candidate = value
        else:
            raw_values[flag] = value
        i += 2

    if not baseline or not Path(baseline).exists():
        raise ValueError(f"baseline artifact not found at '{baseline}'")
    if not candidate or not Path(candidate).exists():
        raise ValueError(f"candidate artifact not found at '{candidate}'")

    cli_argv = ["diff", baseline, candidate]
    report_path: str | None = None

    for spec in ACTION_OPTION_SPECS:
        raw = raw_values.get(spec.flag, "")
        if spec.kind == "bool":
            if parse_action_bool(spec.input_name, raw):
                cli_argv.append(spec.flag)
            continue
        if not raw:
            continue
        cli_argv.extend([spec.flag, raw])
        if spec.flag == "--report":
            report_path = raw

    return cli_argv, report_path


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: Callable[[Sequence[str]], int] = cli_main,
) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    try:
        cli_argv, report_path = translate_action_args(raw_argv)
    except ValueError as exc:
        return _error(str(exc))

    rc = runner(cli_argv)

    if report_path:
        rp = Path(report_path)
        if rp.is_file():
            content = rp.read_text(encoding="utf-8")
            print("::group::quant-regress report")
            print(content, end="" if content.endswith("\n") else "\n")
            print("::endgroup::")

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
