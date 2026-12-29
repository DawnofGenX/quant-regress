"""Pure report rendering adapters for JSON, text, Markdown, and JUnit XML."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from typing import Sequence

from .gate import DiffReport, MetricDiff, Verdict


def _ci_pct(report: DiffReport) -> int:
    return int(round((1.0 - report.policy.alpha) * 100.0))


def _fmt_score(value: float, unit: str) -> str:
    if unit == "pts":
        return f"{value * 100.0:.2f}%"
    return f"{value:.4f}"


def _fmt_delta(value: float, unit: str) -> str:
    if unit == "pts":
        return f"{value:+.2f} pts"
    return f"{value:+.4f}"


def _fmt_ci(diff: MetricDiff) -> str:
    if diff.ci is None:
        return "-"
    lo, hi = diff.ci
    if diff.unit == "pts":
        return f"{lo:.2f} to {hi:.2f}"
    return f"{lo:.4f} to {hi:.4f}"


def _preview_ids(ids: Sequence[str], limit: int = 10, *, sep: str = ", ") -> str:
    if not ids:
        return ""
    head = sep.join(ids[:limit])
    extra = len(ids) - limit
    if extra > 0:
        return f"{head} (+{extra} more)"
    return head


def _metric_to_dict(diff: MetricDiff) -> dict:
    return {
        "task": diff.task,
        "filter": diff.filter_name,
        "metric": diff.metric,
        "label": diff.label,
        "source_format": diff.source_format,
        "n_items": diff.n_items,
        "higher_is_better": diff.higher_is_better,
        "unit": diff.unit,
        "scale": diff.scale,
        "is_binary": diff.is_binary,
        "baseline_mean": round(diff.baseline_mean, 6),
        "candidate_mean": round(diff.candidate_mean, 6),
        "degradation": round(diff.degradation, 6),
        "max_drop": diff.max_drop,
        "ci": (
            [round(diff.ci[0], 6), round(diff.ci[1], 6)]
            if diff.ci is not None
            else None
        ),
        "significant": diff.significant,
        "mcnemar_p": round(diff.mcnemar_p, 8) if diff.mcnemar_p is not None else None,
        "regressed_count": diff.regressed_count,
        "recovered_count": diff.recovered_count,
        "regressed_ids": list(diff.regressed_ids),
        "recovered_ids": list(diff.recovered_ids),
        "min_baseline": diff.min_baseline,
        "floor_failure": diff.floor_failure,
        "points_per_case": (
            round(diff.points_per_case, 6)
            if diff.points_per_case is not None
            else None
        ),
        "tolerance_reachable": diff.tolerance_reachable,
        "granularity_warning": diff.granularity_warning,
        "significance_note": diff.significance_note,
        "prompt_hash_mismatches": diff.prompt_hash_mismatches,
        "warnings": list(diff.warnings),
        "dry_run": diff.dry_run,
        "verdict": diff.verdict.value,
    }


def report_to_dict(report: DiffReport) -> dict:
    """Serialize a DiffReport to a JSON-compatible dictionary."""
    policy = report.policy
    return {
        "baseline_path": report.baseline_path,
        "candidate_path": report.candidate_path,
        "verdict": report.verdict.value,
        "dry_run": policy.dry_run,
        "statistics": {
            "method": "paired percentile bootstrap",
            "resamples": policy.resamples,
            "alpha": policy.alpha,
            "confidence_level": round((1.0 - policy.alpha) * 100.0, 4),
            "seed": policy.seed,
        },
        "require_significance": policy.require_significance,
        "warnings": list(report.warnings),
        "metrics": [_metric_to_dict(d) for d in report.diffs],
    }


def render_json(report: DiffReport) -> str:
    """Render a DiffReport as pretty-printed JSON."""
    return json.dumps(report_to_dict(report), indent=2)


def render_text(report: DiffReport) -> str:
    """Render a DiffReport as a human-readable terminal table."""
    pct = _ci_pct(report)
    mode = "dry-run" if report.policy.dry_run else report.verdict.value.upper()
    lines = [
        f"quant-regress diff ({mode})",
        f"  baseline : {report.baseline_path}",
        f"  candidate: {report.candidate_path}",
        "",
    ]
    for warning in report.warnings:
        lines.append(f"warning: {warning}")
    if report.warnings:
        lines.append("")

    for d in report.diffs:
        orientation = "higher" if d.higher_is_better else "lower"
        lines.append(
            f"[{d.verdict.value.upper()}] {d.label} (n={d.n_items}, {orientation} is better)"
        )
        lines.append(
            f"  baseline={_fmt_score(d.baseline_mean, d.unit)}  "
            f"candidate={_fmt_score(d.candidate_mean, d.unit)}  "
            f"degradation={_fmt_delta(d.degradation, d.unit)} (max={d.max_drop:g})"
        )
        if not d.dry_run and d.ci is not None:
            ci_line = f"  {pct}% CI: {_fmt_ci(d)} {d.unit}"
            if d.mcnemar_p is not None:
                ci_line += f"  mcnemar_p={d.mcnemar_p:.4g}"
            ci_line += f"  flips(reg/rec)={d.regressed_count}/{d.recovered_count}"
            lines.append(ci_line)
        if d.floor_failure:
            lines.append(f"  floor: {d.floor_failure}")
        if d.significance_note:
            lines.append(f"  {d.significance_note}")
        if d.regressed_ids:
            lines.append(f"  regressed: {_preview_ids(d.regressed_ids, limit=10)}")
        for warning in d.warnings:
            lines.append(f"  warning: {warning}")
    lines.append("")
    lines.append(f"verdict: {report.verdict.value.upper()}")
    return "\n".join(lines)


def render_markdown(report: DiffReport) -> str:
    """Render a DiffReport as a GitHub-flavored Markdown summary table."""
    pct = _ci_pct(report)
    lines = [
        f"| metric | n | baseline | candidate | degradation | {pct}% CI | McNemar p | flips (reg/rec) | verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for d in report.diffs:
        p_str = f"{d.mcnemar_p:.4g}" if d.mcnemar_p is not None else "-"
        lines.append(
            f"| {d.label} | {d.n_items} | {_fmt_score(d.baseline_mean, d.unit)} | "
            f"{_fmt_score(d.candidate_mean, d.unit)} | {_fmt_delta(d.degradation, d.unit)} | "
            f"{_fmt_ci(d)} | {p_str} | {d.regressed_count}/{d.recovered_count} | "
            f"{d.verdict.value.upper()} |"
        )
    notes: list[str] = []
    for d in report.diffs:
        if d.floor_failure:
            notes.append(f"- {d.floor_failure}")
        if d.significance_note:
            notes.append(f"- {d.label}: {d.significance_note}")
        if d.regressed_ids:
            notes.append(f"- Regressed ({d.label}): {_preview_ids(d.regressed_ids, limit=10)}")
    if notes:
        lines.append("")
        lines.extend(notes)
    return "\n".join(lines)


def build_junit_tree(report: DiffReport) -> ET.Element:
    """Build a JUnit XML testsuite element for a DiffReport."""
    pct = _ci_pct(report)
    suite = ET.Element("testsuite", name="quant-regress")
    props = ET.SubElement(suite, "properties")
    failures = 0
    for d in report.diffs:
        if d.ci is not None:
            ET.SubElement(props, "property", name=f"ci_{pct}_{d.label}", value=_fmt_ci(d))
        if d.mcnemar_p is not None:
            ET.SubElement(
                props,
                "property",
                name=f"mcnemar_p_{d.label}",
                value=f"{d.mcnemar_p:.6g}",
            )
        tc = ET.SubElement(suite, "testcase", classname="quant_regress", name=d.label)
        if d.verdict == Verdict.FAIL:
            failures += 1
            reason = d.floor_failure or (
                f"degradation {_fmt_delta(d.degradation, d.unit)} exceeded max {d.max_drop:g}"
            )
            regressed_preview = _preview_ids(d.regressed_ids, limit=20, sep=",") or "none"
            detail = (
                f"baseline={_fmt_score(d.baseline_mean, d.unit)}, "
                f"candidate={_fmt_score(d.candidate_mean, d.unit)}, "
                f"ci_{pct}={_fmt_ci(d)} {d.unit}, "
                f"regressed={regressed_preview}"
            )
            ET.SubElement(
                tc,
                "failure",
                message=reason,
                type="baselineFloor" if d.floor_failure else "quantRegression",
            ).text = detail
    suite.set("tests", str(len(report.diffs)))
    suite.set("failures", str(failures))
    return suite


def render_junit(report: DiffReport) -> str:
    """Render a DiffReport as a UTF-8 JUnit XML document string."""
    root = build_junit_tree(report)
    return ET.tostring(root, encoding="unicode", xml_declaration=True)
