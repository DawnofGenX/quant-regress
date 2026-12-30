"""Pairing validation, upfront GatePolicy invariants, and regression verdicts."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Sequence

import numpy as np

from .loaders import SampleSeries, SeriesKey, load_artifact
from .stats import is_binary_array, mcnemar_exact_pvalue, paired_bootstrap_ci

LOWER_IS_BETTER_RATE_METRICS = frozenset(
    {
        # BFCL v3/v4 trajectory failure buckets
        "syntax_schema_break",
        "silent_arg_drift",
        "abstention_collapse",
        "state_cascade",
        "other_failure",
        # mcp-chaos behavioral failure buckets
        "duplicate_side_effect",
        "hallucinated_recovery",
        "injection_compliance",
        "unbounded_retry_or_abort",
        # Robotics / VLA discrete action flip rate
        "gripper_flip",
    }
)

LOWER_IS_BETTER_METRICS = (
    frozenset(
        {
            "perplexity",
            "word_perplexity",
            "byte_perplexity",
            "bits_per_byte",
            "brier_score",
            "loss",
            "cer",
            "wer",
            "ter",
            # ONNX Runtime / VLA continuous precision & latency metrics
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
        }
    )
    | LOWER_IS_BETTER_RATE_METRICS
)


class DiffError(RuntimeError):
    """Raised on invalid policy/configuration or broken pairing between artifacts."""


class Verdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"


def resolve_polarity(
    metric: str,
    *,
    lower_is_better: Sequence[str] = (),
    higher_is_better: Sequence[str] = (),
) -> bool:
    """Return True if higher values are better for ``metric``."""
    lower_set = {m.strip().lower() for m in lower_is_better if m.strip()}
    higher_set = {m.strip().lower() for m in higher_is_better if m.strip()}
    overlap = lower_set & higher_set
    if overlap:
        raise DiffError(
            "metric(s) listed in both --lower-is-better and --higher-is-better: "
            f"{sorted(overlap)}"
        )
    key = metric.strip().lower()
    if key in lower_set:
        return False
    if key in higher_set:
        return True
    return key not in LOWER_IS_BETTER_METRICS


def infer_unit_and_scale(
    base_vals: np.ndarray,
    cand_vals: np.ndarray,
    higher_is_better: bool,
    metric: str = "",
) -> tuple[str, float]:
    """Infer whether to express deltas as percentage points or raw units."""
    combined_min = float(min(np.min(base_vals), np.min(cand_vals)))
    combined_max = float(max(np.max(base_vals), np.max(cand_vals)))
    if higher_is_better:
        if combined_min >= 0.0 and combined_max <= 1.0:
            return ("pts", 100.0)
        return ("raw", 1.0)
    if (
        metric.strip().lower() in LOWER_IS_BETTER_RATE_METRICS
        and combined_min >= 0.0
        and combined_max <= 1.0
    ):
        return ("pts", 100.0)
    return ("raw", 1.0)


def _check_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise DiffError(f"{name} must be a number, got boolean {value!r}")
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise DiffError(f"{name} must be a number, got {value!r}") from exc
    if math.isnan(fval):
        raise DiffError(
            f"{name} is NaN: comparisons against NaN are always False. Pass a finite number."
        )
    if not math.isfinite(fval):
        raise DiffError(f"{name} must be finite (not inf), got {value!r}.")
    return fval


def _check_max_drop(max_drop: object) -> float:
    value = _check_finite_float(max_drop, "max_drop")
    if value < 0.0:
        raise DiffError(
            f"max_drop must be >= 0, got {value}: a negative threshold inverts "
            "the gate. Use 0 to fail on any degradation."
        )
    return value


def _check_min_baseline_domain(min_baseline: float | None, unit: str) -> float | None:
    if min_baseline is None:
        return None
    if unit == "pts" and (min_baseline < 0.0 or min_baseline > 1.0):
        raise DiffError(
            f"min_baseline is {min_baseline}, which is outside [0, 1] for proportion "
            "metric unit 'pts'. Pass a fraction such as 0.5 for 50%, not 50."
        )
    return min_baseline


def _normalize_metric_names(names: Sequence[str]) -> tuple[str, ...]:
    if isinstance(names, str):
        raise DiffError("metric polarity overrides must be a sequence of names, not str")
    return tuple(dict.fromkeys(m.strip() for m in names if m.strip()))


@dataclass(frozen=True)
class GatePolicy:
    """Self-validating policy governing artifact pairing, statistics, and verdicts."""

    max_drop: float = 2.0
    min_baseline: float | None = None
    higher_is_better: tuple[str, ...] = ()
    lower_is_better: tuple[str, ...] = ()
    require_significance: bool = False
    strict_granularity: bool = False
    strict_prompts: bool = False
    allow_partial: bool = False
    resamples: int = 10_000
    alpha: float = 0.05
    seed: int = 0
    dry_run: bool = False

    def __post_init__(self) -> None:
        max_drop = _check_max_drop(self.max_drop)
        min_baseline = (
            _check_finite_float(self.min_baseline, "min_baseline")
            if self.min_baseline is not None
            else None
        )
        hib = _normalize_metric_names(self.higher_is_better)
        lib = _normalize_metric_names(self.lower_is_better)
        overlap = {m.lower() for m in hib} & {m.lower() for m in lib}
        if overlap:
            raise DiffError(
                "metric(s) listed in both --lower-is-better and --higher-is-better: "
                f"{sorted(overlap)}"
            )
        if isinstance(self.resamples, bool) or not isinstance(self.resamples, int) or self.resamples < 1:
            raise DiffError(f"resamples must be an integer >= 1, got {self.resamples!r}")
        alpha = _check_finite_float(self.alpha, "alpha")
        if not (0.0 < alpha < 1.0):
            raise DiffError(f"alpha must be in (0, 1), got {alpha!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise DiffError(f"seed must be an integer, got {self.seed!r}")

        object.__setattr__(self, "max_drop", max_drop)
        object.__setattr__(self, "min_baseline", min_baseline)
        object.__setattr__(self, "higher_is_better", hib)
        object.__setattr__(self, "lower_is_better", lib)
        object.__setattr__(self, "alpha", alpha)

    def is_higher_better(self, metric: str) -> bool:
        return resolve_polarity(
            metric,
            lower_is_better=self.lower_is_better,
            higher_is_better=self.higher_is_better,
        )


@dataclass
class MetricDiff:
    key: SeriesKey
    source_format: str
    n_items: int
    higher_is_better: bool
    unit: str
    scale: float
    is_binary: bool
    baseline_mean: float
    candidate_mean: float
    degradation: float
    max_drop: float
    verdict: Verdict
    ci: tuple[float, float] | None = None
    significant: bool | None = None
    mcnemar_p: float | None = None
    regressed_count: int = 0
    recovered_count: int = 0
    regressed_ids: list[str] = field(default_factory=list)
    recovered_ids: list[str] = field(default_factory=list)
    min_baseline: float | None = None
    floor_failure: str | None = None
    points_per_case: float | None = None
    tolerance_reachable: bool = True
    granularity_warning: str | None = None
    significance_note: str | None = None
    prompt_hash_mismatches: int = 0
    warnings: list[str] = field(default_factory=list)
    dry_run: bool = False

    @property
    def task(self) -> str:
        return self.key.task

    @property
    def filter_name(self) -> str:
        return self.key.filter_name

    @property
    def metric(self) -> str:
        return self.key.metric

    @property
    def label(self) -> str:
        return self.key.label


@dataclass
class DiffReport:
    baseline_path: str
    candidate_path: str
    diffs: list[MetricDiff]
    verdict: Verdict
    policy: GatePolicy
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _AlignedSamples:
    shared_ids: list[str]
    base_vals: np.ndarray
    cand_vals: np.ndarray
    prompt_hash_mismatches: int
    warnings: list[str]


@dataclass(frozen=True)
class _Measurement:
    n_items: int
    higher_is_better: bool
    unit: str
    scale: float
    is_binary: bool
    baseline_mean: float
    candidate_mean: float
    degradation: float
    ci: tuple[float, float] | None
    significant: bool | None
    mcnemar_p: float | None
    regressed_count: int
    recovered_count: int
    regressed_ids: list[str]
    recovered_ids: list[str]
    min_baseline: float | None
    points_per_case: float | None
    tolerance_reachable: bool
    granularity_warning: str | None
    prompt_hash_mismatches: int
    warnings: list[str]


def _preview_ids(ids: Sequence[str], limit: int = 5) -> str:
    sample = list(ids[:limit])
    suffix = f" (+{len(ids) - limit} more)" if len(ids) > limit else ""
    return ", ".join(sample) + suffix


def _align_and_verify(
    baseline: SampleSeries,
    candidate: SampleSeries,
    policy: GatePolicy,
) -> _AlignedSamples:
    base_keys = set(baseline.items.keys())
    cand_keys = set(candidate.items.keys())
    warnings: list[str] = []

    if base_keys != cand_keys:
        missing = [k for k in baseline.items if k not in cand_keys]
        extra = [k for k in candidate.items if k not in base_keys]
        if not policy.allow_partial:
            parts: list[str] = []
            if missing:
                parts.append(f"{len(missing)} missing in candidate ({_preview_ids(missing)})")
            if extra:
                parts.append(f"{len(extra)} extra in candidate ({_preview_ids(extra)})")
            raise DiffError(
                f"{baseline.label}: item ID mismatch between baseline and candidate: "
                + "; ".join(parts)
                + ". Pass --allow-partial to intersect shared IDs."
            )
        warnings.append(
            f"{baseline.label}: partial pairing skipped {len(missing)} baseline-only "
            f"and {len(extra)} candidate-only item(s)"
        )

    shared_ids = [item_id for item_id in baseline.items if item_id in cand_keys]
    if not shared_ids:
        raise DiffError(
            f"{baseline.label}: no shared item IDs between baseline and candidate"
        )

    prompt_mismatches = 0
    for item_id in shared_ids:
        bi = baseline.items[item_id]
        ci = candidate.items[item_id]
        if bi.doc_hash is not None and ci.doc_hash is not None and bi.doc_hash != ci.doc_hash:
            raise DiffError(
                f"{baseline.label}: doc_hash mismatch on item {item_id!r} "
                f"(baseline={bi.doc_hash}, candidate={ci.doc_hash}). "
                "The runs evaluated different documents."
            )
        if (
            bi.target_hash is not None
            and ci.target_hash is not None
            and bi.target_hash != ci.target_hash
        ):
            raise DiffError(
                f"{baseline.label}: target_hash mismatch on item {item_id!r} "
                f"(baseline={bi.target_hash}, candidate={ci.target_hash}). "
                "The runs scored against different targets."
            )
        if (
            bi.prompt_hash is not None
            and ci.prompt_hash is not None
            and bi.prompt_hash != ci.prompt_hash
        ):
            prompt_mismatches += 1

    if prompt_mismatches > 0:
        msg = (
            f"{baseline.label}: prompt_hash mismatch on {prompt_mismatches}/"
            f"{len(shared_ids)} item(s) (different chat template, system prompt, or few-shot seed?)"
        )
        if policy.strict_prompts:
            raise DiffError(msg)
        warnings.append(msg)

    base_vals = np.array([baseline.items[i].score for i in shared_ids], dtype=np.float64)
    cand_vals = np.array([candidate.items[i].score for i in shared_ids], dtype=np.float64)
    return _AlignedSamples(
        shared_ids=shared_ids,
        base_vals=base_vals,
        cand_vals=cand_vals,
        prompt_hash_mismatches=prompt_mismatches,
        warnings=warnings,
    )


def _measure_and_test(
    key: SeriesKey,
    aligned: _AlignedSamples,
    policy: GatePolicy,
) -> _Measurement:
    higher_is_better = policy.is_higher_better(key.metric)
    unit, scale = infer_unit_and_scale(
        aligned.base_vals, aligned.cand_vals, higher_is_better, metric=key.metric
    )
    min_base_val = _check_min_baseline_domain(policy.min_baseline, unit)
    binary = is_binary_array(aligned.base_vals) and is_binary_array(aligned.cand_vals)
    warnings = list(aligned.warnings)

    n = len(aligned.shared_ids)
    base_mean = float(np.mean(aligned.base_vals))
    cand_mean = float(np.mean(aligned.cand_vals))
    per_item_deg = (
        (aligned.base_vals - aligned.cand_vals) * scale
        if higher_is_better
        else (aligned.cand_vals - aligned.base_vals) * scale
    )
    degradation = float(np.mean(per_item_deg))

    points_per_case: float | None = None
    tolerance_reachable = True
    granularity_warning: str | None = None
    if unit == "pts" and binary:
        points_per_case = 100.0 / n
        tolerance_reachable = (
            policy.max_drop == 0.0 or policy.max_drop >= points_per_case - 1e-9
        )
        if not tolerance_reachable:
            granularity_warning = (
                f"{key.label}: tolerance {policy.max_drop:g} pts is finer than one "
                f"item ({points_per_case:.2f} pts for n={n}); any single flip fails."
            )
            if policy.strict_granularity:
                raise DiffError(granularity_warning)
            warnings.append(granularity_warning)

    reg_pairs = [
        (float(per_item_deg[i]), aligned.shared_ids[i])
        for i in range(n)
        if per_item_deg[i] > 0.0
    ]
    rec_pairs = [
        (float(-per_item_deg[i]), aligned.shared_ids[i])
        for i in range(n)
        if per_item_deg[i] < 0.0
    ]
    if not binary:
        reg_pairs.sort(key=lambda pair: (-pair[0], pair[1]))
        rec_pairs.sort(key=lambda pair: (-pair[0], pair[1]))
    regressed_ids = [item_id for _, item_id in reg_pairs]
    recovered_ids = [item_id for _, item_id in rec_pairs]
    regressed_count = len(regressed_ids)
    recovered_count = len(recovered_ids)

    ci: tuple[float, float] | None = None
    significant: bool | None = None
    mcnemar_p: float | None = None
    if not policy.dry_run:
        ci = paired_bootstrap_ci(
            aligned.base_vals,
            aligned.cand_vals,
            higher_is_better=higher_is_better,
            scale=scale,
            resamples=policy.resamples,
            alpha=policy.alpha,
            seed=policy.seed,
        )
        significant = ci[0] > 0.0
        if binary:
            _, _, mcnemar_p = mcnemar_exact_pvalue(
                aligned.base_vals,
                aligned.cand_vals,
                higher_is_better=higher_is_better,
            )

    return _Measurement(
        n_items=n,
        higher_is_better=higher_is_better,
        unit=unit,
        scale=scale,
        is_binary=binary,
        baseline_mean=base_mean,
        candidate_mean=cand_mean,
        degradation=degradation,
        ci=ci,
        significant=significant,
        mcnemar_p=mcnemar_p,
        regressed_count=regressed_count,
        recovered_count=recovered_count,
        regressed_ids=regressed_ids,
        recovered_ids=recovered_ids,
        min_baseline=min_base_val,
        points_per_case=points_per_case,
        tolerance_reachable=tolerance_reachable,
        granularity_warning=granularity_warning,
        prompt_hash_mismatches=aligned.prompt_hash_mismatches,
        warnings=warnings,
    )


def _decide_verdict(
    key: SeriesKey,
    source_format: str,
    m: _Measurement,
    policy: GatePolicy,
) -> MetricDiff:
    floor_failure: str | None = None
    if m.min_baseline is not None:
        if m.higher_is_better and m.baseline_mean < m.min_baseline:
            floor_failure = (
                f"{key.label}: baseline {m.baseline_mean:.4f} is below --min-baseline "
                f"{m.min_baseline:.4f}"
            )
        elif not m.higher_is_better and m.baseline_mean > m.min_baseline:
            floor_failure = (
                f"{key.label}: baseline {m.baseline_mean:.4f} is worse than (above) "
                f"--min-baseline {m.min_baseline:.4f}"
            )

    ci_pct = int(round((1.0 - policy.alpha) * 100))
    significance_note: str | None = None
    if floor_failure is not None:
        verdict = Verdict.FAIL
    elif m.degradation > policy.max_drop:
        if policy.require_significance and m.ci is not None and not m.significant:
            verdict = Verdict.PASS
            significance_note = (
                f"degradation {m.degradation:+.2f} {m.unit} is inside sampling noise "
                f"({ci_pct}% CI {m.ci[0]:.2f} to {m.ci[1]:.2f} {m.unit}); "
                "--require-significance reports PASS"
            )
        else:
            verdict = Verdict.FAIL
            if m.ci is not None and not m.significant:
                significance_note = (
                    f"note: degradation {m.degradation:+.2f} {m.unit} has {ci_pct}% CI "
                    f"{m.ci[0]:.2f} to {m.ci[1]:.2f} {m.unit} (includes zero)"
                )
    else:
        verdict = Verdict.PASS

    return MetricDiff(
        key=key,
        source_format=source_format,
        n_items=m.n_items,
        higher_is_better=m.higher_is_better,
        unit=m.unit,
        scale=m.scale,
        is_binary=m.is_binary,
        baseline_mean=m.baseline_mean,
        candidate_mean=m.candidate_mean,
        degradation=m.degradation,
        max_drop=policy.max_drop,
        verdict=verdict,
        ci=m.ci,
        significant=m.significant,
        mcnemar_p=m.mcnemar_p,
        regressed_count=m.regressed_count,
        recovered_count=m.recovered_count,
        regressed_ids=m.regressed_ids,
        recovered_ids=m.recovered_ids,
        min_baseline=m.min_baseline,
        floor_failure=floor_failure,
        points_per_case=m.points_per_case,
        tolerance_reachable=m.tolerance_reachable,
        granularity_warning=m.granularity_warning,
        significance_note=significance_note,
        prompt_hash_mismatches=m.prompt_hash_mismatches,
        warnings=m.warnings,
        dry_run=policy.dry_run,
    )


def diff_series(
    baseline: SampleSeries,
    candidate: SampleSeries,
    *,
    policy: GatePolicy | None = None,
) -> MetricDiff:
    """Compare two aligned SampleSeries under ``policy``."""
    active_policy = policy if policy is not None else GatePolicy()
    aligned = _align_and_verify(baseline, candidate, active_policy)
    measurement = _measure_and_test(baseline.key, aligned, active_policy)
    return _decide_verdict(baseline.key, baseline.source_format, measurement, active_policy)


def diff_artifacts(
    baseline_path: str | Path,
    candidate_path: str | Path,
    *,
    metrics: Sequence[str] | None = None,
    filters: Sequence[str] | None = None,
    policy: GatePolicy | None = None,
) -> DiffReport:
    """Validate policy upfront, then load and compare two eval artifacts."""
    active_policy = policy if policy is not None else GatePolicy()
    base_series = load_artifact(baseline_path, metrics=metrics, filters=filters)
    cand_series = load_artifact(candidate_path, metrics=metrics, filters=filters)

    shared_keys = [k for k in sorted(base_series) if k in cand_series]
    if not shared_keys:
        base_labels = [base_series[k].label for k in sorted(base_series)]
        cand_labels = [cand_series[k].label for k in sorted(cand_series)]
        raise DiffError(
            "no shared (task, filter, metric) series between baseline "
            f"({base_labels}) and candidate ({cand_labels})"
        )

    warnings: list[str] = []
    unmatched_base = [
        base_series[k].label for k in sorted(base_series) if k not in cand_series
    ]
    unmatched_cand = [
        cand_series[k].label for k in sorted(cand_series) if k not in base_series
    ]
    if unmatched_base:
        warnings.append(f"baseline-only series skipped: {', '.join(unmatched_base)}")
    if unmatched_cand:
        warnings.append(f"candidate-only series skipped: {', '.join(unmatched_cand)}")

    diffs = [
        diff_series(base_series[key], cand_series[key], policy=active_policy)
        for key in shared_keys
    ]
    verdict = Verdict.FAIL if any(d.verdict == Verdict.FAIL for d in diffs) else Verdict.PASS
    return DiffReport(
        baseline_path=str(baseline_path),
        candidate_path=str(candidate_path),
        diffs=diffs,
        verdict=verdict,
        policy=active_policy,
        warnings=warnings,
    )
