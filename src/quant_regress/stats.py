"""Vectorized NumPy paired statistical tests for eval artifact diffs.

Why paired: baseline and candidate answer the exact same documents/items, so
their outcomes are positively correlated. Resampling both arms independently
treats them as unrelated samples and inflates the standard error of the diff.
Resampling case indices once and computing the mean paired degradation runs in
milliseconds even on 14,000+ item benchmarks (e.g. MMLU) when chunked in NumPy.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _to_finite_1d(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D sequence, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values (NaN or inf)")
    return arr


def is_binary_array(values: np.ndarray) -> bool:
    """True iff ``values`` is non-empty and every element is exactly 0 or 1."""
    return bool(values.size > 0 and np.all((values == 0.0) | (values == 1.0)))


def paired_bootstrap_ci(
    baseline: Sequence[float] | np.ndarray,
    candidate: Sequence[float] | np.ndarray,
    *,
    higher_is_better: bool = True,
    scale: float = 1.0,
    resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Paired percentile bootstrap CI for signed degradation.

    Positive values always mean the candidate degraded relative to baseline:
    * ``higher_is_better=True``:  ``(baseline - candidate) * scale``
    * ``higher_is_better=False``: ``(candidate - baseline) * scale``
    """
    base = _to_finite_1d(baseline, "baseline")
    cand = _to_finite_1d(candidate, "candidate")
    if base.size != cand.size:
        raise ValueError(
            "baseline and candidate must have the same length "
            f"(got {base.size} and {cand.size})"
        )
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"scale must be finite and > 0, got {scale!r}")
    if isinstance(resamples, bool) or int(resamples) < 1:
        raise ValueError(f"resamples must be >= 1, got {resamples!r}")
    resamples = int(resamples)
    if not (0.0 < alpha < 1.0) or not math.isfinite(alpha):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")

    diffs = (base - cand) * scale if higher_is_better else (cand - base) * scale
    n = diffs.size

    # Fast path: identical paired vectors have zero variance.
    if np.all(diffs == diffs[0]):
        val = float(diffs[0])
        return (val, val)

    rng = np.random.default_rng(seed)
    boot_means = np.empty(resamples, dtype=np.float64)

    # Bound temporary index matrix memory to ~16 MB (2M int64 entries).
    chunk_size = max(1, min(resamples, 2_000_000 // max(n, 1)))
    offset = 0
    while offset < resamples:
        end = min(resamples, offset + chunk_size)
        size = end - offset
        idx = rng.integers(0, n, size=(size, n))
        boot_means[offset:end] = diffs[idx].mean(axis=1)
        offset = end

    low, high = np.percentile(boot_means, [alpha / 2.0 * 100.0, (1.0 - alpha / 2.0) * 100.0])
    return (float(low), float(high))


def _log_binom_pmf(i: int, m: int) -> float:
    return (
        math.lgamma(m + 1)
        - math.lgamma(i + 1)
        - math.lgamma(m - i + 1)
        - m * math.log(2.0)
    )


def mcnemar_exact_pvalue(
    baseline: Sequence[float] | np.ndarray,
    candidate: Sequence[float] | np.ndarray,
    *,
    higher_is_better: bool = True,
) -> tuple[int, int, float]:
    """Exact two-sided McNemar test on paired binary (0/1) outcomes.

    Returns ``(regressed, recovered, p_value)`` where:
    * For ``higher_is_better=True``:
      ``regressed = count(base==1 & cand==0)``, ``recovered = count(base==0 & cand==1)``.
    * For ``higher_is_better=False``:
      ``regressed = count(base==0 & cand==1)``, ``recovered = count(base==1 & cand==0)``.
    """
    base = _to_finite_1d(baseline, "baseline")
    cand = _to_finite_1d(candidate, "candidate")
    if base.size != cand.size:
        raise ValueError(
            "baseline and candidate must have the same length "
            f"(got {base.size} and {cand.size})"
        )
    if not is_binary_array(base) or not is_binary_array(cand):
        raise ValueError("mcnemar_exact_pvalue requires binary (0/1) values")

    if higher_is_better:
        regressed = int(np.sum((base == 1.0) & (cand == 0.0)))
        recovered = int(np.sum((base == 0.0) & (cand == 1.0)))
    else:
        regressed = int(np.sum((base == 0.0) & (cand == 1.0)))
        recovered = int(np.sum((base == 1.0) & (cand == 0.0)))

    m = regressed + recovered
    if m == 0:
        return (0, 0, 1.0)

    k = min(regressed, recovered)
    # Sum exact binomial tail in log-space to avoid overflow for large m.
    log_terms = [_log_binom_pmf(i, m) for i in range(k + 1)]
    max_log = max(log_terms)
    tail = math.exp(max_log) * sum(math.exp(lt - max_log) for lt in log_terms)
    p_value = min(1.0, 2.0 * tail)
    return (regressed, recovered, float(p_value))
