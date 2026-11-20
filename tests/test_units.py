"""Unit, mathematical and statistical tests for JouleLedger."""
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from jouleledger import calibration as cal
from jouleledger import flop_counter as fc
from jouleledger import memory_model as mm
from jouleledger import statistics as st
from jouleledger import telemetry as tm
from jouleledger import uncertainty as unc
from jouleledger import workloads as wl
from jouleledger.ledger import CalibratedModel, Entry, Ledger, LedgerError, MODEL_TAG

TAG = "measured_windows_emi_rapl_pkg"


# Telemetry

def test_counter_unwraps_a_rollover():
    counter = tm.CounterUnwrapper(1000)
    assert [counter.update(v) for v in (900, 950, 10, 60)] == [0, 50, 110, 160]


def test_counter_without_wrap_rejects_a_backward_step():
    counter = tm.CounterUnwrapper(None)
    counter.update(100)
    with pytest.raises(tm.TelemetryError):
        counter.update(99)


def test_counter_needs_a_positive_wrap():
    with pytest.raises(ValueError):
        tm.CounterUnwrapper(0)


def _fake_rapl(root: Path, energy: int, wrap: int = 10_000) -> Path:
    domain = root / "package-0"  # the real name holds a colon, which Windows folders cannot
    domain.mkdir(parents=True, exist_ok=True)
    (domain / "energy_uj").write_text(str(energy))
    (domain / "max_energy_range_uj").write_text(str(wrap))
    return domain


def test_sysfs_backend_reads_joules_through_a_wrap(tmp_path):
    domain = _fake_rapl(tmp_path, 9_000)
    backend = tm.RaplSysfsBackend(domains=[domain])
    assert backend.read_joules() == 0
    (domain / "energy_uj").write_text("500")
    assert backend.read_joules() == pytest.approx(1_500 * 1e-6)


def test_sysfs_backend_ignores_subdomains():
    assert tm.is_package_domain("intel-rapl:0")
    assert not tm.is_package_domain("intel-rapl:0:0")
    assert not tm.is_package_domain("dtpm")


def test_missing_sensor_raises(tmp_path):
    with pytest.raises(tm.TelemetryError):
        tm.RaplSysfsBackend(tmp_path)


def test_unreadable_sensor_raises(tmp_path):
    domain = _fake_rapl(tmp_path, 1)
    backend = tm.RaplSysfsBackend(domains=[domain])
    (domain / "energy_uj").write_text("garbage")
    with pytest.raises(tm.TelemetryError):
        backend.read_joules()


def test_picowatt_hour_unit():
    assert tm.PICOWATT_HOUR_J == pytest.approx(1e-12 * 3600)


def test_probes_cover_every_considered_source():
    names = {p.backend for p in tm.probe_backends()}
    assert {"linux_powercap_rapl", "windows_emi_rapl", "perf_power_events", "external_power_meter"} <= names


# FLOP counting

def test_linear_train_counts():
    assert fc.linear_train(2, 3, 4).matmul == 6 * 2 * 3 * 4
    assert fc.linear_train(2, 3, 4, first_layer=True).matmul == 4 * 2 * 3 * 4


def test_flops_add_by_component():
    total = fc.FlopBreakdown(1, 2, 3, 4) + fc.FlopBreakdown(10, 20, 30, 40)
    assert (total.matmul, total.elementwise, total.gather, total.fused_attention, total.total) == (11, 22, 33, 44, 110)


@pytest.mark.parametrize("call", [lambda: fc.linear_train(0, 1, 1), lambda: fc.conv_net(1, 0, 8, 3, 1, 2), lambda: fc.gru(1, 0, 1, 1, 1),
                                  lambda: fc.embedding_bag(1, 0, 1, 1), lambda: fc.attention(0, 1, 1, 1, 1)])
def test_zero_operation_workloads_are_rejected(call):
    with pytest.raises(ValueError):
        call()


def test_budget_match_within_tolerance():
    iterations, error = fc.iterations_for_budget(1000, 10)
    assert iterations == 100 and error == 0


def test_budget_refuses_a_coarse_step():
    with pytest.raises(ValueError, match="cannot match"):
        fc.iterations_for_budget(1000, 700)


@pytest.mark.parametrize("family", ["W1_dense", "W2_conv", "W3_recurrent", "A_attention"])
def test_analytic_flops_match_the_profiler(family):
    warnings.simplefilter("ignore")
    work = wl.build(wl.WorkloadSpec(family, 16))
    work.step()
    assert work.flops.matmul == pytest.approx(fc.profiler_matmul_flops(work.step), rel=1e-6)


def test_primary_budget_matches_every_cell_within_two_percent():
    for family in wl.FAMILIES:
        for batch in (16, 64, 128):
            per_step = wl.build(wl.WorkloadSpec(family, batch)).flops.total
            assert abs(fc.iterations_for_budget(6.15e9, per_step, 0.02)[1]) <= 0.02


def test_invalid_specs_are_rejected():
    with pytest.raises(ValueError):
        wl.WorkloadSpec("unknown", 1)
    with pytest.raises(ValueError):
        wl.WorkloadSpec("W4_embedding", 1, "bf16")
    with pytest.raises(ValueError):
        wl.WorkloadSpec("W1_dense", 0)


def test_memory_bound_families_have_low_intensity():
    dense = wl.build(wl.WorkloadSpec("W1_dense", 64))
    embedding = wl.build(wl.WorkloadSpec("W4_embedding", 64))
    assert mm.arithmetic_intensity(embedding.flops.total, embedding.traffic.bytes_moved) < mm.arithmetic_intensity(dense.flops.total, dense.traffic.bytes_moved)


def test_intensity_rejects_zero_bytes():
    with pytest.raises(ValueError):
        mm.arithmetic_intensity(1, 0)


# Statistics

def test_dispersion_definition():
    assert st.dispersion([2.0, 8.0, 4.0]) == 4.0


@pytest.mark.parametrize("bad", [[1.0], [0.0, 1.0], [-1.0, 2.0], [float("nan"), 1.0]])
def test_dispersion_rejects_invalid_input(bad):
    with pytest.raises(ValueError):
        st.dispersion(bad)


def test_max_min_is_biased_upward_and_the_null_shows_it():
    rng = np.random.default_rng(1)
    identical = 1 + 0.05 * rng.standard_normal((10, 5))
    result = st.analyze_dispersion(identical, list("abcde"), 2000, 0)
    assert result.estimate > 1
    assert result.bias > 0
    assert result.null_median > 1
    assert result.null_p > 0.05


def test_real_dispersion_is_detected():
    rng = np.random.default_rng(2)
    table = np.array([1, 1.2, 1.5, 4, 8]) * (1 + 0.02 * rng.standard_normal((10, 5)))
    result = st.analyze_dispersion(table, list("abcde"), 2000, 0)
    assert result.estimate == pytest.approx(8, rel=0.05)
    assert result.ci_low < result.estimate < result.ci_high
    assert result.null_p < 0.01
    assert result.argmax == "e" and result.argmin == "a"


def test_bootstrap_resamples_blocks_not_cells():
    shared = np.linspace(0.5, 1.5, 10)[:, None]
    table = shared * np.array([1.0, 3.0])
    result = st.analyze_dispersion(table, ["a", "b"], 2000, 0)
    assert result.ci_high - result.ci_low < 1e-9  # a block-wide shift cancels in the ratio


def test_analysis_needs_two_blocks():
    with pytest.raises(ValueError):
        st.analyze_dispersion(np.ones((1, 3)), list("abc"))


def test_holm_known_values():
    assert st.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_sign_flip_is_exact():
    assert st.sign_flip_p([1.0, 1.0, 1.0]) == pytest.approx(2 / 8)
    with pytest.raises(ValueError):
        st.sign_flip_p([1.0] * 17)


def test_paired_effect_sign():
    assert st.paired_effect([1.0, 1.2, 0.8, 1.1]) > 0


def test_coefficient_of_variation():
    assert st.coefficient_of_variation([9.0, 11.0]) == pytest.approx(math.sqrt(2) / 10)
    with pytest.raises(ValueError):
        st.coefficient_of_variation([1.0])


@pytest.mark.parametrize("estimate,low,high,expected", [(4.0, 2.5, 6.0, "SUPPORTED"), (1.2, 1.0, 1.6, "REFUTED"), (4.0, 1.5, 6.0, "INCONCLUSIVE"), (2.0, 1.5, 3.5, "INCONCLUSIVE"), (1.2, 1.0, 3.2, "INCONCLUSIVE")])
def test_h1_decision_rule(estimate, low, high, expected):
    result = st.DispersionResult(estimate, 0, estimate, low, high, 1, 0.5, "a", "b", 10)
    assert st.h1_verdict(result, 3.0, 2.0, 1.5) == expected


# Calibration

def _dataset(noise: float = 0.0, seed: int = 0) -> cal.Dataset:
    rng = np.random.default_rng(seed)
    F = rng.uniform(1, 10, 24) * 1e9
    B = rng.uniform(1, 10, 24) * 1e8
    T = rng.uniform(1, 10, 24)
    y = 2e-9 * F + 3e-8 * B + 5.0 * T + 1.0
    return cal.Dataset(F, B, T, y * (1 + noise * rng.standard_normal(24)), np.repeat(list("abcdef"), 4))


def test_fit_recovers_known_coefficients():
    data = _dataset()
    beta = cal.fit_relative(data.design(cal.MODELS["full_ledger"]), data.y)
    assert beta == pytest.approx([2e-9, 3e-8, 5.0, 1.0], rel=1e-6)


def test_holdout_error_is_near_zero_for_the_true_model():
    data = _dataset()
    assert cal.mape(data.y, cal.leave_one_family_out(data, cal.MODELS["full_ledger"])) < 1e-6


def test_leave_one_family_out_has_no_leakage():
    data = _dataset()
    y = data.y.copy()
    y[data.groups == "a"] *= 100
    changed = cal.Dataset(data.F, data.B, data.T, y, data.groups)
    held = data.groups == "a"
    before = cal.leave_one_family_out(data, cal.MODELS["flop_only"])[held]
    after = cal.leave_one_family_out(changed, cal.MODELS["flop_only"])[held]
    assert after == pytest.approx(before)


def test_true_model_beats_flop_only():
    data = _dataset(0.01)
    comparison = cal.paired_mape_difference(data, cal.MODELS["flop_only"], cal.MODELS["full_ledger"], 500)
    assert comparison["difference"] > 0


def test_vif_flags_collinear_terms():
    data = _dataset()
    collinear = cal.Dataset(data.F, data.F * 2 + 1, data.T, data.y, data.groups)
    assert cal.variance_inflation(collinear, ("F", "B"))["F"] > 1e6


def test_constant_flops_are_not_identifiable_without_a_second_budget():
    data = _dataset()
    matched = cal.Dataset(np.full(24, 6.15e9), data.B, data.T, data.y, data.groups)
    assert np.ptp(matched.F) == 0  # the reason the panel has a second budget


def test_coverage_is_a_fraction():
    data = _dataset(0.05)
    coverage = cal.interval_coverage(data, cal.leave_one_family_out(data, cal.MODELS["full_ledger"]))
    assert 0 <= coverage["observed"] <= 1


def test_targets_must_be_positive():
    data = _dataset()
    with pytest.raises(ValueError):
        cal.Dataset(data.F, data.B, data.T, -data.y, data.groups)


# Ledger

def test_not_measured_entry_cannot_carry_energy():
    with pytest.raises(LedgerError):
        Entry("w", 1, 1, 1, 5.0, tm.NOT_MEASURED)


def test_measured_entry_needs_value_and_boundary():
    with pytest.raises(LedgerError):
        Entry("w", 1, 1, 1, None, TAG, "package")
    with pytest.raises(LedgerError):
        Entry("w", 1, 1, 1, 1.0, TAG)


def test_unknown_tag_is_rejected():
    with pytest.raises(LedgerError):
        Entry("w", 1, 1, 1, 1.0, "proxy_guess", "package")


def test_ledger_round_trip(tmp_path):
    ledger = Ledger([Entry("a", 1, 2, 3, 4.0, TAG, "package", "run"), Entry("b", 1, 2, 3, None, tm.NOT_MEASURED)])
    path = tmp_path / "ledger.jsonl"
    ledger.save(path)
    assert Ledger.load(path).entries == ledger.entries


def test_totals_never_mix_sources():
    ledger = Ledger([Entry("a", 1, 1, 1, 4.0, TAG, "package"), Entry("b", 1, 1, 1, 9.0, MODEL_TAG, "package")])
    assert ledger.total_energy(TAG) == 4.0


def _model() -> CalibratedModel:
    return CalibratedModel(("F", "1"), (2.0, 1.0), "hash", "package", 0.1, "test")


def test_model_estimate_is_tagged_as_modelled():
    entry, interval = _model().estimate(flops=2, bytes_moved=0, wall_s=None, environment_hash="hash")
    assert entry.source_tag == MODEL_TAG and entry.energy_j == 5.0
    assert interval == {"low_j": pytest.approx(4.5), "high_j": pytest.approx(5.5)}


def test_model_refuses_other_hardware():
    with pytest.raises(LedgerError):
        _model().estimate(flops=2, bytes_moved=0, wall_s=None, environment_hash="other")


def test_model_round_trip():
    model = _model()
    assert CalibratedModel.from_dict(json.loads(json.dumps(model.to_dict()))) == model


# Uncertainty

def test_boundary_error():
    assert unc.boundary_error(0.01, 2.0) == pytest.approx(0.01)
    with pytest.raises(ValueError):
        unc.boundary_error(0.01, 0)


def test_unresolved_terms_carry_no_number():
    with pytest.raises(ValueError):
        unc.Term("x", unc.UNRESOLVED, 0.1, "m")


def test_budget_keeps_systematic_out_of_the_random_sum():
    terms = [unc.Term("a", unc.RANDOM, 0.03, "m"), unc.Term("b", unc.RANDOM, 0.04, "m"), unc.Term("c", unc.SYSTEMATIC, 0.5, "m")]
    assert unc.combined_random(terms) == pytest.approx(0.05)
    assert unc.systematic_bound(terms) == pytest.approx(0.5)


def test_budget_without_a_sensor_reports_unresolved():
    terms = unc.build_budget(sensor_resolution_j=None, mean_window_j=None, update_period_s=None, mean_window_s=3.0, timer_resolution_s=1e-7,
                             reference_cv=0.02, run_to_run_cv=None, idle_start_w=None, idle_end_w=None, mean_net_power_w=None, foreign_cores=None)
    names = unc.budget_to_dict(terms)["unresolved"]
    assert {"sensor_resolution", "sensor_absolute_accuracy", "idle_baseline_drift", "run_to_run_variability"} <= set(names)
