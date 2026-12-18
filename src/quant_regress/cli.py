"""Command-line entry point.

Exit codes are the contract with CI:

* ``0`` — within tolerance
* ``1`` — accuracy regressed past ``--max-drop-points``
* ``2`` — bad usage / configuration (missing model, unreadable eval set)

A JSON report is written when ``--report`` is given so a workflow can publish
it as an artifact.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from .adapter import AdapterError, build_model_factory
from .evalset import EvalSet, EvalSetError, normalise
from .gguf_backend import build_gguf_factory, compute_gguf_kl_summary, parse_gguf_map
from .harness import (
    SUPPORTED_PRECISIONS,
    QuantHarness,
    Verdict,
    _check_min_accuracy,
    _check_threshold,
)

def _granularity_check(eval_set, max_drop_points, strict):
    """Print the granularity warning and return an exit code when strict.

    Returns 2 when strict and the tolerance is unreachable, else None.
    """
    if not len(eval_set):
        return None
    points_per_case = 100.0 / len(eval_set)
    tolerance_reachable = (
        max_drop_points == 0.0
        or max_drop_points >= points_per_case - 1e-9
    )
    if tolerance_reachable:
        return None
    warning = (
        f"tolerance is finer than the eval set can express: {len(eval_set)} cases "
        f"means one case is {points_per_case:.2f} points, but "
        f"--max-drop-points is {max_drop_points:g}; in effect ANY new error fails "
        f"the run. Widen the set or raise the tolerance to >= {points_per_case:.2f}."
    )
    print(f"warning: {warning}", file=sys.stderr)
    if strict:
        print("error: --strict-granularity and an unreachable tolerance", file=sys.stderr)
        return 2
    return None


EXIT_OK, EXIT_REGRESSION, EXIT_USAGE = 0, 1, 2

#: Output formats the CLI can emit. `text` is the human table, `json` is the
#: machine report, `junit` is for Jenkins/GitLab/GitHub test-result panes.
OUTPUT_FORMATS = ("text", "json", "junit")

#: Scorers exposed on the CLI. Deliberately a fixed pair: accepting an
#: arbitrary expression would be a code-execution hole in a tool people run
#: on arbitrary PRs, and two options cover the real need. Anything more
#: belongs in the library API, where QuantHarness(scorer=...) already exists.
SCORERS = {
    "exact": lambda pred, expected: normalise(pred) == expected,
    "contains": lambda pred, expected: expected in normalise(pred),
}


class _VersionAction(argparse.Action):
    """Print the version and exit, without requiring --eval.

    `store_true` cannot do this: argparse validates required arguments
    (``--eval``) before ``main`` ever sees them, so a plain
    ``--version`` would die with "the following arguments are required".
    A custom action runs during parsing, which is exactly when argparse's
    own ``--version`` behaves.
    """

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
        description="Fail CI when quantization costs you task accuracy.",
    )
    p.add_argument("--eval", required=True, help="path to a JSONL task eval set")
    p.add_argument("--model", default=None, help="HF model id (required for a real run)")
    p.add_argument("--precisions", default="int8",
                   help="comma-separated candidate precisions (default: int8)")
    p.add_argument("--baseline-precision", default="fp32")
    p.add_argument("--max-drop-points", type=float, default=2.0,
                   help="fail if any candidate drops more than this many points")
    p.add_argument("--strict-granularity", action="store_true",
                   help="Exit 2 when --max-drop-points is finer than one case in the eval set.")
    p.add_argument("--require-significance", action="store_true",
                   help="Treat a drop that is not statistically significant as PASS.")
    p.add_argument("--summary-file", default=None,
                   help="Append the markdown report to this path (or 'auto' for "
                        "GITHUB_STEP_SUMMARY). Empty/unset skips.")
    p.add_argument("--min-accuracy", type=float, default=None,
                   help="fail if the BASELINE scores below this fraction "
                        "(0.5 = 50%%). Without it, a model that is wrong at every "
                        "precision yields a 0.00-point drop and PASSes.")
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--report", default=None, help="write a JSON report here")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--scorer", default="exact", choices=sorted(SCORERS),
                   help="how a prediction is matched against `expected`. "
                        "exact = normalised equality (default); contains = "
                        "the expected answer appears anywhere in the "
                        "prediction, for a chatty model.")
    p.add_argument("--system-prompt", default=None,
                   help="prepended to every prompt. Withheld from the "
                        "decoded answer, so a system prompt cannot leak into "
                        "the prediction.")
    p.add_argument("--labels", default=None,
                   help="comma-separated label names for a logits-only model "
                        "that has no id2label, e.g. 'no,yes'")
    p.add_argument("--hf-token", default=None,
                   help="HF access token for a gated model. Falls back to "
                        "$HF_TOKEN. Never logged.")
    p.add_argument("--output-format", default="text", choices=OUTPUT_FORMATS,
                   help="text = human table; json = also write --report; "
                        "junit = test-result XML for CI panes")
    p.add_argument("--junit-path", default=None,
                   help="where to write JUnit XML (default: alongside "
                        "--report, or quant-regress-junit.xml)")
    p.add_argument("--progress-every", type=int, default=25,
                   help="print a progress line every N cases to stderr "
                        "(0 disables). Stdout is never polluted.")
    p.add_argument("--response-cache", default=None,
                   help="directory for a prediction cache keyed by "
                        "(model, precision, prompt). Re-runs skip "
                        "generation for cached cases.")
    p.add_argument("--backend", default="hf", choices=("hf", "gguf"),
                   help="model backend: hf (PyTorch Transformers) or gguf (C++/CUDA llama.cpp)")
    p.add_argument("--gguf-map", default=None,
                   help="comma-separated precision=path mapping for --backend gguf "
                        "(e.g. f16=/path/f16.gguf,q4_k_m=/path/q4_k_m.gguf)")
    p.add_argument("--n-gpu-layers", type=int, default=999,
                   help="GPU layers to offload in --backend gguf (default: 999)")
    p.add_argument("--max-kl", type=float, default=None,
                   help="fail if mean forward KL divergence exceeds this threshold (--backend gguf)")
    p.add_argument("--version", action=_VersionAction)
    p.add_argument("--dry-run", action="store_true",
                   help="validate the configuration (eval set, precisions, "
                        "thresholds) and exit WITHOUT loading a model. "
                        "Catches a typo'd precision before a multi-GB "
                        "download. Exit 0 = config is usable, 2 = it is not.")
    return p


def _markdown(res) -> str:
    b = res.baseline
    lines = [
        "| precision | accuracy | correct | drop | 95% CI (pts) |",
        "|---|---|---|---|---|",
        f"| {b.precision} (baseline) | {b.accuracy*100:.1f}% | {b.correct}/{b.total} | — | — |",
    ]
    for c in res.candidates:
        drop = (b.accuracy - c.accuracy) * 100.0
        ci = res.drop_ci_for(c)
        if ci is None:
            ci_str = "—"
        else:
            ci_str = f"{ci[0]:.1f} to {ci[1]:.1f}"
        lines.append(
            f"| {c.precision} | {c.accuracy*100:.1f}% | {c.correct}/{c.total} | "
            f"{drop:+.1f} pts | {ci_str} |"
        )
    for c in res.candidates:
        if c.per_category:
            lines.append("")
            lines.append(f"Categories ({c.precision}):")
            for cat, (cc, tt) in c.per_category.items():
                label = cat or "uncategorised"
                lines.append(f"- {label}: {cc}/{tt}")
        regressed = res.regressed_ids(c)
        if regressed:
            lines.append(f"Regressed cases ({c.precision}): {', '.join(regressed)}")
    return "\n".join(lines)


def _junit(res) -> ET.Element:
    """One <testcase> per precision; a failing arm carries <failure>.

    JUnit is what Jenkins, GitLab and the GitHub test-results pane read, so
    a regression shows up as a named failing test rather than a log line.
    """
    suite = ET.Element("testsuite", name="quant-regress")
    failures = 0
    # Preserve any pre-existing properties element; create one only if missing.
    props = suite.find("properties")
    if props is None:
        props = ET.SubElement(suite, "properties")
    for c in res.candidates:
        ci = res.drop_ci_for(c)
        if ci is None:
            val = "0.0 to 0.0"
        else:
            val = f"{ci[0]:.1f} to {ci[1]:.1f}"
        ET.SubElement(props, "property",
                      name=f"drop_ci_95_{c.precision}", value=val)
    arms = [(res.baseline.precision, res.baseline, None)]
    for c in res.candidates:
        drop = (res.baseline.accuracy - c.accuracy) * 100.0
        arms.append((c.precision, c, drop))

    for precision, result, drop in arms:
        case = ET.SubElement(suite, "testcase", name=precision, time=f"{result.seconds:.3f}")
        if drop is not None and drop > res.max_drop_points:
            failures += 1
            failed_ids = ",".join(result.misclassified[:20])
            ET.SubElement(
                case, "failure",
                message=f"accuracy dropped {drop:.2f} points past "
                        f"{res.max_drop_points:.2f}",
                type="accuracyRegression",
            ).text = (
                f"{result.correct}/{result.total} correct at {precision}; "
                f"baseline {res.baseline.accuracy * 100:.1f}%, "
                f"candidate {result.accuracy * 100:.1f}%. "
                f"Misclassified: {failed_ids or 'none recorded'}"
            )
        # Per-case entries: one <testcase> per misclassified case id, so a
        # single regression points at the exact cases that flipped.
        for cid in result.misclassified:
            pc = ET.SubElement(
                suite, "testcase",
                classname=f"quant_regress.{precision}",
                name=f"{precision}/{cid}",
            )
            failures += 1
            ET.SubElement(pc, "failure", message=f"misclassified at {precision}")
    if res.floor_failure:
        failures += 1
        case = ET.SubElement(suite, "testcase", name="baseline_quality_floor")
        ET.SubElement(case, "failure", message="baseline below floor",
                      type="qualityFloor").text = res.floor_failure

    suite.set("tests", str(len(suite.findall("testcase"))))
    suite.set("failures", str(failures))
    return suite


def _progress_printer(every: int):
    """A stderr progress callback, or None when disabled.

    Goes to stderr so stdout stays a parseable table -- a workflow that
    greps the summary line must not see progress noise mixed in.
    """
    if every <= 0:
        return None

    def report(done: int, total: int, precision: str) -> None:
        if done == 1 or done % every == 0 or done == total:
            print(
                f"\r[{precision}] {done}/{total} cases",
                end="" if done != total else "\n",
                file=sys.stderr,
            )

    return report


def _validate_config(args) -> tuple[str | None, list[str] | None]:
    """Check everything checkable without a model, and report why it failed.

    Returns ``(error_message, precisions)``. When ``error_message`` is not
    None the configuration is unusable and ``precisions`` is None.

    Every check here runs identically in a dry run and before a real run,
    so a config that passes ``--dry-run`` is a config the real run will
    never reject at this stage -- the whole point of a dry run is that its
    answer means something.
    """
    precisions = [p.strip() for p in args.precisions.split(",") if p.strip()]
    if getattr(args, "backend", "hf") == "hf":
        for p in (args.baseline_precision, *precisions):
            if p not in SUPPORTED_PRECISIONS:
                return (
                    f"unsupported precision {p!r}; supported: "
                    f"{list(SUPPORTED_PRECISIONS)}",
                    None,
                )
    if not precisions:
        return (
            "no candidate precisions given: nothing would be compared "
            "against the baseline, so the run would report PASS without "
            "measuring a quantized model. Pass e.g. --precisions int8.",
            None,
        )
    if args.baseline_precision in precisions:
        return (
            f"baseline precision {args.baseline_precision!r} must not appear "
            f"in candidate precisions {precisions}: the harness would "
            f"compare a model against itself, producing a 0.0-point drop "
            f"and PASS without measuring any quantization regression.",
            None,
        )
    try:
        _check_threshold(args.max_drop_points)
    except ValueError as exc:
        return str(exc), None
    try:
        _check_min_accuracy(args.min_accuracy)
    except ValueError as exc:
        return str(exc), None
    if args.scorer not in SCORERS:
        return (
            f"unknown scorer {args.scorer!r}; supported: {sorted(SCORERS)}",
            None,
        )
    if args.output_format not in OUTPUT_FORMATS:
        return (
            f"unknown output format {args.output_format!r}; supported: "
            f"{list(OUTPUT_FORMATS)}",
            None,
        )
    return None, precisions


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # Validate everything that needs no model BEFORE any model is built. A
    # typo like "int4" otherwise costs a full download to discover, and the
    # error surfaces after minutes of work instead of instantly.
    error, precisions = _validate_config(args)
    if error is not None:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_USAGE
    assert precisions is not None  # an error message is None only when precisions is set

    if args.dry_run:
        # A dry run must not touch the network: the whole point is that a
        # broken config is discovered in milliseconds instead of after a
        # multi-GB download. The checks above are done; the eval set is the
        # last thing that can be validated offline.
        try:
            eval_set = EvalSet.load(args.eval)
        except EvalSetError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_USAGE
        rc = _granularity_check(eval_set, args.max_drop_points, args.strict_granularity)
        if rc is not None:
            return rc
        print(
            f"dry run: configuration is valid "
            f"({len(eval_set)} cases in {args.eval}; "
            f"baseline {args.baseline_precision} vs "
            f"{', '.join(precisions)}; drop threshold "
            f"{args.max_drop_points} pts).",
            file=sys.stderr,
        )
        return EXIT_OK

    try:
        eval_set = EvalSet.load(args.eval)
    except EvalSetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    rc = _granularity_check(eval_set, args.max_drop_points, args.strict_granularity)
    if rc is not None:
        return rc
    if not args.model:
        print(
            "error: --model is required (e.g. --model "
            "meta-llama/Llama-3.2-1B-Instruct)", file=sys.stderr
        )
        return EXIT_USAGE

    scorer = SCORERS[args.scorer]
    labels = (
        [s.strip() for s in args.labels.split(",") if s.strip()]
        if args.labels else None
    )
    hf_token = args.hf_token or os.environ.get("HF_TOKEN")

    gguf_adapters = None
    try:
        if args.backend == "gguf":
            gguf_map = parse_gguf_map(args.gguf_map)
            factory, gguf_adapters = build_gguf_factory(
                args.model,
                gguf_map=gguf_map,
                max_new_tokens=args.max_new_tokens,
                n_gpu_layers=args.n_gpu_layers,
            )
        else:
            factory = build_model_factory(
                args.model, cache_dir=args.cache_dir,
                max_new_tokens=args.max_new_tokens, hf_token=hf_token,
            )
    except AdapterError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    harness_kwargs = dict(
        model_factory=factory,
        max_new_tokens=args.max_new_tokens,
        scorer=scorer,
        system_prompt=args.system_prompt,
        labels=labels,
        progress=_progress_printer(args.progress_every),
        model_name=args.model,
        response_cache_dir=args.response_cache,
    )
    if args.backend == "gguf":
        harness_kwargs["supported_precisions"] = None
    harness = QuantHarness(**harness_kwargs)
    try:
        res = harness.compare(
            eval_set,
            baseline_precision=args.baseline_precision,
            candidate_precisions=precisions,
            max_drop_points=args.max_drop_points,
            min_accuracy=args.min_accuracy,
            require_significance=args.require_significance,
        )
    except (RuntimeError, ValueError) as exc:
        # ValueError covers the argument checks inside compare() -- an
        # unsatisfiable threshold, or no candidate precisions. Those are
        # configuration mistakes, so they must exit 2 like a missing model or
        # unreadable eval set, not traceback out of main().
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    print(_markdown(res))
    for c in res.candidates:
        ci = res.drop_ci_for(c)
        if ci is None:
            lo, hi = 0.0, 0.0
        else:
            lo, hi = ci
        print(
            f"95% CI of the drop ({c.precision}): {lo:.1f} to {hi:.1f} "
            f"points (n={c.total}, {res.statistics['resamples']} resamples)"
        )
    if res.require_significance and res.significance_note:
        print(f"note: {res.significance_note}")
    print(f"\nworst drop: {res.worst_drop_points:+.2f} pts "
          f"(threshold {args.max_drop_points:+.2f}) -> {res.verdict.value.upper()}")
    if res.min_accuracy is not None:
        floor = res.min_accuracy * 100.0
        state = "BELOW" if res.baseline_below_floor else "ok"
        print(f"baseline accuracy: {res.baseline.accuracy * 100:.1f}% "
              f"(floor {floor:.1f}%) -> {state}")
    if res.floor_failure:
        print(f"\n{res.floor_failure}")

    gguf_kl_report: dict[str, dict[str, float | int]] = {}
    kl_failed = False
    if gguf_adapters is not None:
        base_key = args.baseline_precision.lower().strip()
        base_adapter = gguf_adapters.get(base_key)
        if base_adapter is not None:
            print("\nCUDA Full-Vocab KL Divergence vs baseline:")
            print("| precision | mean_fwd_kl | max_fwd_kl | mean_js | top1_agree | measured_dtype |")
            print("|---|---|---|---|---|---|")
            for c in res.candidates:
                cand_adapter = gguf_adapters.get(c.precision.lower().strip())
                if cand_adapter is None:
                    continue
                summary = compute_gguf_kl_summary(base_adapter, cand_adapter)
                gguf_kl_report[c.precision] = summary
                print(
                    f"| {c.precision} | {summary['mean_forward_kl']:.6f} | "
                    f"{summary['max_forward_kl']:.6f} | {summary['mean_js_divergence']:.6f} | "
                    f"{summary['top1_agreement'] * 100:.1f}% | {cand_adapter.measured_dtype} |"
                )
                if args.max_kl is not None and summary["mean_forward_kl"] > args.max_kl:
                    kl_failed = True
            if args.max_kl is not None:
                verdict_kl = "FAIL" if kl_failed else "PASS"
                print(f"KL gate (max_kl={args.max_kl:g}) -> {verdict_kl}")

    if args.output_format == "junit":
        junit_path = args.junit_path or (
            str(Path(args.report).with_suffix(".junit.xml"))
            if args.report else "quant-regress-junit.xml"
        )
        try:
            root = _junit(res)
            ET.indent(root)
            Path(junit_path).parent.mkdir(parents=True, exist_ok=True)
            ET.ElementTree(root).write(
                junit_path, encoding="utf-8", xml_declaration=True
            )
        except OSError as exc:
            print(f"error: could not write JUnit XML to {junit_path}: {exc}",
                  file=sys.stderr)
            return EXIT_USAGE
        print(f"junit report written to {junit_path}", file=sys.stderr)

    if args.report:
        try:
            payload = res.to_dict()
            if gguf_kl_report:
                payload["gguf_kl"] = gguf_kl_report
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8"
            )
        except OSError as exc:
            # The measurement is done and the verdict is in hand. An
            # unhandled OSError here would traceback out of main() and, on
            # CI, surface as exit 1 -- "accuracy regressed" -- for what is
            # actually a disk problem. Report it as a usage error instead.
            print(
                f"error: could not write the report to {args.report}: {exc}",
                file=sys.stderr,
            )
            return EXIT_USAGE

    # --summary-file: append the markdown report so successive runs accumulate
    # one GitHub step summary.
    summary_value = args.summary_file
    summary_path = None
    if summary_value == "auto":
        env_val = os.environ.get("GITHUB_STEP_SUMMARY", "")
        if env_val:
            summary_path = env_val
    elif summary_value:
        summary_path = summary_value
    if summary_path:
        try:
            sp = Path(summary_path)
            sp.parent.mkdir(parents=True, exist_ok=True)
            with open(sp, "a", encoding="utf-8") as f:
                f.write(_markdown(res) + "\n\n")
        except OSError as exc:
            print(
                f"warning: could not write step summary to {summary_path}: {exc}",
                file=sys.stderr,
            )

    passed = (res.verdict is Verdict.PASS) and not kl_failed
    return EXIT_OK if passed else EXIT_REGRESSION


if __name__ == "__main__":
    raise SystemExit(main())
