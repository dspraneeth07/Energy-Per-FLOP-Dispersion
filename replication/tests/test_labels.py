"""Six-label truth tables for H1, H2/H3/H5 and H4, in the fixed order of decision D7."""
import math

import numpy as np
import pytest

import analyze_replication as ar
import rep_common as rc
from jouleledger import statistics as st

SUP, EQV, REF, INC, NID, INV = rc.SUPPORTED, rc.EQUIVALENT, rc.REFUTED, rc.INCONCLUSIVE, rc.NOT_IDENTIFIABLE, rc.INVALID


def disp(d, low, high):
    return {"estimate": d, "ci_low": low, "ci_high": high}


@pytest.mark.parametrize("d, low, high, expected", [
    (3.0, 2.0, 5.0, SUP),          # both boundaries inclusive
    (94.4, 78.1, 119.0, SUP),
    (3.0, 1.99, 5.0, INC),         # interval floor not met
    (2.99, 2.5, 4.0, INC),         # estimate below the claim
    (1.2, 1.0, 1.4, EQV),
    (1.2, 1.0, 1.5, REF),          # upper bound 1.5 is not below 1.5
    (1.49, 1.0, 2.99, REF),
    (1.49, 1.0, 3.0, INC),         # upper bound 3 is not below 3
    (1.5, 1.0, 1.4, INC),          # estimate 1.5 is not below the SESOI
    (2.0, 1.6, 2.5, INC),
])
def test_h1_truth_table(d, low, high, expected):
    assert ar.h1_label(disp(d, low, high), valid=True) == expected


def test_h1_invalid_comes_first():
    assert ar.h1_label(disp(94.4, 78.1, 119.0), valid=False) == INV
    assert ar.h1_label(None, valid=False) == INV


@pytest.mark.parametrize("dispersion, flop_ok", [
    (None, True), (disp(10.0, 9.0, 11.0), False), (disp(float("nan"), 1.0, 2.0), True), (disp(2.0, None, 3.0), True),
])
def test_h1_not_identifiable(dispersion, flop_ok):
    assert ar.h1_label(dispersion, valid=True, flop_ok=flop_ok) == NID


def _h1_conditions(d, low, high):
    """Independent restatement of the Section 8 H1 table: first true row wins."""
    rows = [(SUP, d >= 3 and low >= 2), (EQV, d < 1.5 and high < 1.5), (REF, d < 1.5 and 1.5 <= high < 3), (INC, True)]
    return next(label for label, holds in rows if holds)


def test_h1_labels_are_exhaustive_and_match_the_table_on_a_grid():
    rng = np.random.default_rng(0)
    for _ in range(5000):
        d = float(np.exp(rng.uniform(0, 2.5)))
        low = d * float(np.exp(-rng.uniform(0, 1.5)))
        high = d * float(np.exp(rng.uniform(0, 1.5)))
        label = ar.h1_label(disp(d, low, high), valid=True)
        assert label in rc.LABEL_ORDER
        assert label == _h1_conditions(d, low, high)


def test_h1_agrees_with_the_package_rule():
    """SUPPORTED and INCONCLUSIVE coincide with the package's h1_verdict; its REFUTED splits into EQUIVALENT or REFUTED."""
    rng = np.random.default_rng(1)
    for _ in range(3000):
        d = float(np.exp(rng.uniform(0, 2.5)))
        low, high = d * float(np.exp(-rng.uniform(0, 1))), d * float(np.exp(rng.uniform(0, 1)))
        result = st.DispersionResult(d, 0.0, d, low, high, 1.0, 0.5, "a", "b", 10)
        package = st.h1_verdict(result, 3.0, 2.0, 1.5)
        ours = ar.h1_label(disp(d, low, high), valid=True)
        assert ours in {"SUPPORTED": {SUP}, "REFUTED": {EQV, REF}, "INCONCLUSIVE": {INC}}[package]


def est(d, low, high, **extra):
    return {"difference": d, "ci_low_adjusted": low, "ci_high_adjusted": high, **extra}


@pytest.mark.parametrize("estimate, expected, conflict", [
    (est(6.0, 0.1, 12.0), SUP, False),
    (est(5.0, 0.01, 30.0), SUP, False),       # estimate at the SESOI counts
    (est(6.0, 0.5, 4.9), SUP, True),          # supported and the original refutation rule both hold
    (est(5.0, 0.0, 9.0), INC, False),         # lower bound must be strictly positive
    (est(0.0, -4.9, 4.9), EQV, False),
    (est(0.0, -5.0, 4.9), REF, False),        # -5 is not inside (-5, 5)
    (est(-10.0, -20.0, 4.0), REF, False),
    (est(3.0, -2.0, 10.0), INC, False),
    (est(4.0, 0.5, 5.0), INC, False),         # U = 5 is not below 5
])
def test_secondary_truth_table(estimate, expected, conflict):
    assert ar.secondary_label(estimate, valid=True) == (expected, conflict)


@pytest.mark.parametrize("estimate", [None, est(6.0, 1.0, 9.0, not_identifiable=True), est(float("nan"), 0.0, 1.0)])
def test_secondary_not_identifiable(estimate):
    assert ar.secondary_label(estimate, valid=True) == (NID, False)


def test_secondary_invalid_comes_first():
    assert ar.secondary_label(est(6.0, 1.0, 9.0), valid=False) == (INV, False)


def test_secondary_labels_are_exhaustive_on_a_grid():
    rng = np.random.default_rng(2)
    for _ in range(5000):
        d = float(rng.uniform(-30, 30))
        low, high = d - float(rng.uniform(0, 20)), d + float(rng.uniform(0, 20))
        label, conflict = ar.secondary_label(est(d, low, high), valid=True)
        first = next(lab for lab, holds in [(SUP, d >= 5 and low > 0), (EQV, -5 < low and high < 5), (REF, high < 5), (INC, True)] if holds)
        assert label == first
        assert not conflict  # impossible when the estimate lies inside its interval


def pairs(ratios):
    names = ["W1", "W2", "W3", "W4", "W5"]
    out, k = [], 0
    for i in range(5):
        for j in range(i + 1, 5):
            out.append({"a": names[i], "b": names[j], "ratio_a_over_b": ratios[k]})
            k += 1
    return out


def metrics_h4(ratios, random_u=0.03, systematic=0.01):
    return {"pairwise": pairs(ratios), "uncertainty": {"combined_random_relative": random_u, "systematic_bound_relative": systematic}}


def test_h4_supported_when_a_pair_is_within_twice_u():
    ratios = [1.05] + [3.0] * 9  # |ln 1.05| = 0.049 < 2 * 0.04
    result = ar.h4_result(metrics_h4(ratios), valid=True)
    assert result["label"] == SUP and result["pairs_within"] == ["W1/W2"]


def test_h4_refuted_when_every_pair_is_resolved():
    assert ar.h4_result(metrics_h4([1.5] * 10), valid=True)["label"] == REF


def test_h4_boundary_is_strict():
    u = 0.04
    ratio = math.exp(2 * u)
    assert ar.h4_result(metrics_h4([ratio] * 10, 0.03, 0.01), valid=True)["label"] == REF


@pytest.mark.parametrize("metrics", [
    {"pairwise": pairs([1.5] * 10)[:9], "uncertainty": {"combined_random_relative": 0.03, "systematic_bound_relative": 0.01}},
    {"pairwise": None, "uncertainty": {"combined_random_relative": 0.03, "systematic_bound_relative": 0.01}},
    {"pairwise": pairs([1.5] * 10), "uncertainty": {"combined_random_relative": None, "systematic_bound_relative": 0.01}},
])
def test_h4_not_identifiable(metrics):
    assert ar.h4_result(metrics, valid=True)["label"] == NID


def test_h4_invalid():
    assert ar.h4_result(metrics_h4([1.5] * 10), valid=False)["label"] == INV


def test_label_order_is_the_registered_order():
    assert rc.LABEL_ORDER == (INV, NID, SUP, EQV, REF, INC)
