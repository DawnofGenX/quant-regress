from __future__ import annotations

import math
import time

import numpy as np
import pytest

from quant_regress.stats import (
    is_binary_array,
    mcnemar_exact_pvalue,
    paired_bootstrap_ci,
)


def test_paired_bootstrap_identical_returns_exact_zero():
    x = [1, 0, 1, 1, 0, 1]
    assert paired_bootstrap_ci(x, x, scale=100.0) == (0.0, 0.0)


def test_paired_bootstrap_determinism_and_direction():
    base = [1] * 25 + [0] * 5
    cand = [1] * 10 + [0] * 20
    ci1 = paired_bootstrap_ci(base, cand, higher_is_better=True, scale=100.0, seed=42)
    ci2 = paired_bootstrap_ci(base, cand, higher_is_better=True, scale=100.0, seed=42)
    assert ci1 == ci2
    assert ci1[0] > 0.0
    assert ci1[0] <= 50.0 <= ci1[1]

    # Inverted polarity flips the sign of degradation.
    ci_inv = paired_bootstrap_ci(base, cand, higher_is_better=False, scale=100.0, seed=42)
    assert ci_inv[1] < 0.0
    assert math.isclose(ci_inv[0], -ci1[1], rel_tol=1e-9)
    assert math.isclose(ci_inv[1], -ci1[0], rel_tol=1e-9)


def test_paired_bootstrap_continuous_and_inverted_metrics():
    base_ppl = [10.0, 11.0, 12.0, 10.5, 9.5, 10.2]
    cand_ppl = [15.0, 16.5, 17.0, 14.0, 13.5, 15.2]
    lo, hi = paired_bootstrap_ci(base_ppl, cand_ppl, higher_is_better=False, scale=1.0, seed=0)
    assert lo > 3.0
    assert hi < 6.0


def test_paired_bootstrap_speed_on_mmlu_scale():
    rng = np.random.default_rng(7)
    n = 14_042
    base = rng.integers(0, 2, size=n).astype(np.float64)
    cand = base.copy()
    flip_idx = rng.choice(n, size=400, replace=False)
    cand[flip_idx] = 1.0 - cand[flip_idx]

    t0 = time.perf_counter()
    lo, hi = paired_bootstrap_ci(base, cand, scale=100.0, resamples=10_000, seed=0)
    elapsed = time.perf_counter() - t0
    assert lo < hi
    assert elapsed < 5.0, f"expected vectorized bootstrap <5s on n={n}, took {elapsed:.2f}s"


@pytest.mark.parametrize(
    "base,cand,kwargs",
    [
        ([], [], {}),
        ([1, 0], [1], {}),
        ([float("nan"), 1.0], [1.0, 1.0], {}),
        ([1.0, float("inf")], [1.0, 1.0], {}),
        ([1.0], [1.0], {"resamples": 0}),
        ([1.0], [1.0], {"alpha": 0.0}),
        ([1.0], [1.0], {"alpha": 1.0}),
        ([1.0], [1.0], {"scale": 0.0}),
    ],
)
def test_paired_bootstrap_rejects_invalid_inputs(base, cand, kwargs):
    with pytest.raises(ValueError):
        paired_bootstrap_ci(base, cand, **kwargs)


def test_mcnemar_exact_pvalue_known_values():
    # No discordant pairs -> p = 1.0
    b, c, p = mcnemar_exact_pvalue([1, 0, 1, 0], [1, 0, 1, 0])
    assert (b, c, p) == (0, 0, 1.0)

    # 10 regressed, 0 recovered -> exact 2 * (0.5)^10 = 2/1024
    base = [1] * 10 + [0] * 5
    cand = [0] * 10 + [0] * 5
    b, c, p = mcnemar_exact_pvalue(base, cand)
    assert b == 10 and c == 0
    assert math.isclose(p, 2.0 / 1024.0, rel_tol=1e-9)

    # Balanced flips -> p = 1.0
    b, c, p = mcnemar_exact_pvalue([1, 1, 0, 0], [0, 0, 1, 1])
    assert (b, c) == (2, 2)
    assert math.isclose(p, 1.0, rel_tol=1e-9)

    # Inverted polarity swaps regressed/recovered
    b_inv, c_inv, p_inv = mcnemar_exact_pvalue(base, cand, higher_is_better=False)
    assert b_inv == 0 and c_inv == 10
    assert math.isclose(p_inv, 2.0 / 1024.0, rel_tol=1e-9)


def test_mcnemar_large_discordant_count_no_overflow():
    base = [1] * 1200 + [0] * 800
    cand = [0] * 1200 + [1] * 800
    b, c, p = mcnemar_exact_pvalue(base, cand)
    assert b == 1200 and c == 800
    assert 0.0 <= p < 1e-10


def test_mcnemar_rejects_non_binary():
    with pytest.raises(ValueError):
        mcnemar_exact_pvalue([0.5, 1.0], [0.0, 1.0])


def test_is_binary_array():
    assert is_binary_array(np.array([0.0, 1.0, 0.0])) is True
    assert is_binary_array(np.array([0.0, 0.5, 1.0])) is False
    assert is_binary_array(np.array([])) is False
