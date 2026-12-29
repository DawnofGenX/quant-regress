"""Command-line interface for quant-regress v2.

Exit codes are the CI contract:
* ``0`` — within tolerance (PASS)
* ``1`` — regression or baseline floor breach (FAIL)
* ``2`` — bad usage, invalid policy, malformed artifact, or broken pairing
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

from .gate import DiffError, DiffReport, Verdict, diff_artifacts
from .loaders import LoaderError
from .options import policy_from_namespace, register_diff_options, split_csv
from .render import render_json, render_junit, render_markdown, render_text

EXIT_OK, EXIT_REGRESSION, EXIT_USAGE = 0, 1, 2


class _VersionAction(argparse.Action):
    def __init__(self, option_strings, dest, **kwargs):
        kwargs.setdefault("nargs", 0)
        kwargs.setdefault("default", argparse.SUPPRESS)
        kwargs.setdefault("help", "print the installed version and exit")
        super().__init__(option_strings, dest, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        from . import __version__

        parser._print_message(f"quant-regress {__version__}\n", sys.stdout)
        parser.exit()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="quant-regress",
        description="Zero-GPU paired statistical regression gate for LLM eval artifacts.",
    )
    p.add_argument("--version", action=_VersionAction)
    sub = p.add_subparsers(dest="command", required=True)
    diff_parser = sub.add_parser(
        "diff",
        help="compare paired baseline and candidate eval artifacts (lm-eval, BFCL v3/v4, or generic JSONL)",
    )
    diff_parser.add_argument(
        "baseline",
        help="baseline sample JSONL, BFCL *_score.json, or eval output directory",
    )
    diff_parser.add_argument(
        "candidate",
        help="candidate sample JSONL, BFCL *_score.json, or eval output directory",
    )
    register_diff_options(diff_parser)
    return p


def _resolve_summary_path(summary_file: str | None) -> Path | None:
    if not summary_file:
        return None
    if summary_file == "auto":
        env_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
        return Path(env_path) if env_path else None
    return Path(summary_file)


def _write_summary(report: DiffReport, summary_file: str | None) -> None:
    path = _resolve_summary_path(summary_file)
    if path is None:
        return
    try:
        with path.open("a", encoding="utf-8") as f:
            f.write(render_markdown(report) + "\n")
    except OSError as exc:
        print(f"warning: could not write step summary to {path}: {exc}", file=sys.stderr)


def _default_junit_path(report_path: str | None) -> Path:
    if report_path:
        return Path(report_path).with_name("quant-regress-junit.xml")
    return Path("quant-regress-junit.xml")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE

    try:
        policy = policy_from_namespace(args)
        report = diff_artifacts(
            args.baseline,
            args.candidate,
            metrics=split_csv(args.metric) or None,
            filters=split_csv(args.filter_name) or None,
            policy=policy,
        )
    except (LoaderError, DiffError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    json_payload: str | None = None
    if args.report or args.output_format == "json":
        json_payload = render_json(report)

    if args.report and json_payload is not None:
        try:
            rp = Path(args.report)
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json_payload + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"error: could not write report {args.report}: {exc}", file=sys.stderr)
            return EXIT_USAGE

    junit_xml: str | None = None
    if args.output_format == "junit" or args.junit_path:
        junit_xml = render_junit(report)
        jp = Path(args.junit_path) if args.junit_path else _default_junit_path(args.report)
        try:
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(junit_xml, encoding="utf-8")
        except OSError as exc:
            print(f"error: could not write JUnit XML {jp}: {exc}", file=sys.stderr)
            return EXIT_USAGE

    _write_summary(report, args.summary_file)

    if args.output_format == "json" and json_payload is not None:
        print(json_payload)
    elif args.output_format == "junit" and junit_xml is not None:
        print(junit_xml)
    else:
        print(render_text(report))

    if report.policy.dry_run:
        return EXIT_OK
    return EXIT_OK if report.verdict == Verdict.PASS else EXIT_REGRESSION


if __name__ == "__main__":
    raise SystemExit(main())
