"""Bonferroni intervals, the leave-one-family-out fit and Holm, each against an exact or closed-form reference."""
import numpy as np
import pytest

import analyze_replication as ar
from jouleledger import calibration as cal
from jouleledger import statistics as st


def dataset(seed=0, families=6, per_family=4):
    rng = np.random.default_rng(seed)
    n = families * per_family
    F = rng.uniform(1e9, 7e9, n)
    B = rng.uniform(1e6, 5e7, n)
    T = rng.uniform(0.05, 2.0, n)
    y = 1e-10 * F + 2e-8 * B + 3.0 * T + rng.uniform(0.1, 0.5, n)
    groups = np.repeat([f"fam{k}" for k in range(families)], per_family)
    return cal.Dataset(F, B, T, y, groups)


@pytest.mark.parametrize("baseline, candidate", [("flop_only", "flop_bytes_const"), ("flop_time", "full_ledger"), ("time_only", "full_ledger")])
def test_unadjusted_interval_repeats_the_package_draw_exactly(baseline, candidate):
    data = dataset(3)
    ours = ar.bonferroni_difference(data, cal.MODELS[baseline], cal.MODELS[candidate], 10000, 20261107)
    package = cal.paired_mape_difference(data, cal.MODELS[baseline], cal.MODELS[candidate], 10000, 20261107)
    for key in ("difference", "ci_low", "ci_high", "baseline_mape", "candidate_mape"):
        assert ours[key] == package[key]


def test_adjusted_quantiles_are_alpha_over_2m_of_the_same_draw():
    data = dataset(4)
    terms_b, terms_c = cal.MODELS["flop_only"], cal.MODELS["full_ledger"]
    ours = ar.bonferroni_difference(data, terms_b, terms_c, 10000, 20261107, alpha=0.05, m=3)
    # dense reference: rebuild the per-family table and the draw by hand
    base = np.abs(cal.leave_one_family_out(data, terms_b) - data.y) / data.y * 100
    cand = np.abs(cal.leave_one_family_out(data, terms_c) - data.y) / data.y * 100
    groups = np.unique(data.groups)
    table = np.array([[base[data.groups == g].mean(), cand[data.groups == g].mean()] for g in groups])
    picks = np.random.default_rng(20261107).integers(0, len(groups), size=(10000, len(groups)))
    deltas = np.array([table[p, 0].mean() - table[p, 1].mean() for p in picks])
    assert ours["ci_low_adjusted"] == pytest.approx(np.quantile(deltas, 0.05 / 6), abs=1e-10)
    assert ours["ci_high_adjusted"] == pytest.approx(np.quantile(deltas, 1 - 0.05 / 6), abs=1e-10)
    assert ours["adjusted_level"] == pytest.approx(1 - 0.05 / 3)
    assert ours["ci_low_adjusted"] <= ours["ci_low"] <= ours["ci_high"] <= ours["ci_high_adjusted"]


def test_leave_one_family_out_matches_the_closed_form_single_term_fit():
    """For y ~ aF, minimizing sum(((aF - y)/y)^2) gives a = sum(F/y) / sum((F/y)^2)."""
    data = dataset(5)
    predictions = cal.leave_one_family_out(data, ("F",))
    for group in np.unique(data.groups):
        train = data.groups != group
        r = data.F[train] / data.y[train]
        a = r.sum() / (r ** 2).sum()
        np.testing.assert_allclose(predictions[data.groups == group], a * data.F[data.groups == group], rtol=1e-10)


def test_rank_check_flags_a_collinear_design():
    data = dataset(6)
    collinear = cal.Dataset(data.F, data.B, 2e-9 * data.F, data.y, data.groups)  # T proportional to F
    assert ar.fold_rank_deficient(collinear, ("F", "T"))
    assert not ar.fold_rank_deficient(data, ("F", "B", "T", "1"))


def holm_reference(p):
    """Holm step-down by definition: reject while p_(k) <= alpha / (m - k + 1); adjusted value is the running max."""
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[index]))
        adjusted[index] = running
    return adjusted


def test_package_holm_matches_the_definition():
    rng = np.random.default_rng(7)
    for _ in range(200):
        p = rng.uniform(0, 0.2, size=10).tolist()
        np.testing.assert_allclose(st.holm(p), holm_reference(p), rtol=0, atol=1e-15)
