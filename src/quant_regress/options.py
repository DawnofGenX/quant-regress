"""Single option table shared by the CLI and the GitHub Action entrypoint."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from .gate import GatePolicy

OUTPUT_FORMATS = ("text", "json", "junit")


@dataclass(frozen=True)
class OptionSpec:
    flag: str
    dest: str
    kind: str  # "str", "float", "int", "bool"
    default: object
    help: str
    choices: tuple[str, ...] | None = None
    in_action: bool = True
    action_input: str | None = None
    action_default: str | None = None

    @property
    def input_name(self) -> str:
        return self.action_input or self.flag.lstrip("-")


DIFF_OPTIONS: tuple[OptionSpec, ...] = (
    OptionSpec(
        flag="--metric",
        dest="metric",
        kind="str",
        default=None,
        help="comma-separated metric name(s) to compare (default: all shared metrics)",
    ),
    OptionSpec(
        flag="--filter",
        dest="filter_name",
        kind="str",
        default=None,
        help="comma-separated lm-eval filter name(s) to compare (default: all shared filters)",
    ),
    OptionSpec(
        flag="--max-drop",
        dest="max_drop",
        kind="float",
        default=2.0,
        action_default="2",
        help="maximum allowed degradation (percentage points for [0,1] metrics, raw delta otherwise)",
    ),
    OptionSpec(
        flag="--min-baseline",
        dest="min_baseline",
        kind="float",
        default=None,
        help="fail if baseline is worse than this floor (fraction in [0,1] for 'pts' metrics)",
    ),
    OptionSpec(
        flag="--higher-is-better",
        dest="higher_is_better",
        kind="str",
        default=None,
        help="comma-separated metric name(s) forced to higher-is-better polarity",
    ),
    OptionSpec(
        flag="--lower-is-better",
        dest="lower_is_better",
        kind="str",
        default=None,
        help="comma-separated metric name(s) forced to lower-is-better polarity",
    ),
    OptionSpec(
        flag="--require-significance",
        dest="require_significance",
        kind="bool",
        default=False,
        action_default="false",
        help="PASS a degradation above --max-drop when its paired bootstrap CI includes zero",
    ),
    OptionSpec(
        flag="--strict-granularity",
        dest="strict_granularity",
        kind="bool",
        default=False,
        action_default="false",
        help="exit 2 when --max-drop is finer than one item for binary proportion metrics",
    ),
    OptionSpec(
        flag="--strict-prompts",
        dest="strict_prompts",
        kind="bool",
        default=False,
        action_default="false",
        help="exit 2 on prompt_hash mismatch instead of warning",
    ),
    OptionSpec(
        flag="--allow-partial",
        dest="allow_partial",
        kind="bool",
        default=False,
        action_default="false",
        help="intersect shared item IDs instead of exiting 2 when item sets differ",
    ),
    OptionSpec(
        flag="--resamples",
        dest="resamples",
        kind="int",
        default=10_000,
        help="bootstrap resample count",
        in_action=False,
    ),
    OptionSpec(
        flag="--alpha",
        dest="alpha",
        kind="float",
        default=0.05,
        help="significance level (default: 0.05)",
        in_action=False,
    ),
    OptionSpec(
        flag="--seed",
        dest="seed",
        kind="int",
        default=0,
        help="RNG seed for bootstrap resampling",
        in_action=False,
    ),
    OptionSpec(
        flag="--output-format",
        dest="output_format",
        kind="str",
        default="text",
        choices=OUTPUT_FORMATS,
        action_default="text",
        help="stdout format: text (default), json, or junit",
    ),
    OptionSpec(
        flag="--report",
        dest="report",
        kind="str",
        default=None,
        action_input="report-path",
        action_default="quant-regress-report.json",
        help="write JSON report to this path",
    ),
    OptionSpec(
        flag="--junit-path",
        dest="junit_path",
        kind="str",
        default=None,
        help="write JUnit XML to this path (default: alongside --report or quant-regress-junit.xml)",
    ),
    OptionSpec(
        flag="--summary-file",
        dest="summary_file",
        kind="str",
        default=None,
        action_default="auto",
        help="append markdown table to this file (or 'auto' for $GITHUB_STEP_SUMMARY)",
    ),
    OptionSpec(
        flag="--dry-run",
        dest="dry_run",
        kind="bool",
        default=False,
        help="validate policy, loading, pairing, and hashes without running bootstrap/McNemar",
        in_action=False,
    ),
)

ACTION_OPTION_SPECS: tuple[OptionSpec, ...] = tuple(
    spec for spec in DIFF_OPTIONS if spec.in_action
)


def split_csv(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def parse_action_bool(name: str, raw: str) -> bool:
    """Strictly parse a GitHub Action boolean string."""
    if raw in ("true", "TRUE", "True", "1"):
        return True
    if raw in ("false", "FALSE", "False", "0", ""):
        return False
    raise ValueError(f"{name} must be true or false, got {raw!r}")


def register_diff_options(parser: argparse.ArgumentParser) -> None:
    """Register all shared ``diff`` options on an argparse subparser."""
    for spec in DIFF_OPTIONS:
        if spec.kind == "bool":
            parser.add_argument(
                spec.flag,
                dest=spec.dest,
                action="store_true",
                default=bool(spec.default),
                help=spec.help,
            )
            continue
        kwargs: dict[str, object] = {
            "dest": spec.dest,
            "default": spec.default,
            "help": spec.help,
        }
        if spec.kind == "float":
            kwargs["type"] = float
        elif spec.kind == "int":
            kwargs["type"] = int
        if spec.choices is not None:
            kwargs["choices"] = spec.choices
        parser.add_argument(spec.flag, **kwargs)


def policy_from_namespace(args: argparse.Namespace) -> GatePolicy:
    """Construct and validate a GatePolicy from parsed ``diff`` CLI arguments."""
    return GatePolicy(
        max_drop=args.max_drop,
        min_baseline=args.min_baseline,
        higher_is_better=split_csv(args.higher_is_better),
        lower_is_better=split_csv(args.lower_is_better),
        require_significance=bool(args.require_significance),
        strict_granularity=bool(args.strict_granularity),
        strict_prompts=bool(args.strict_prompts),
        allow_partial=bool(args.allow_partial),
        resamples=args.resamples,
        alpha=args.alpha,
        seed=args.seed,
        dry_run=bool(args.dry_run),
    )
