"""Integration, integrity, reproducibility and end-to-end tests."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

import jouleledger
from jouleledger import cli, validation
from jouleledger import workloads as wl
from jouleledger.measurement import InstrumentReport, InvalidMeasurement, Meter, Session, panel_cells, run_confirmatory, sampling_bias, validate_instrument
from jouleledger.telemetry import EnergyBackend, NOT_MEASURED, SensorSpec

HERE = Path(__file__).resolve().parents[1]
REPO = HERE
SOURCE = HERE / "src"
PACKAGE = SOURCE / "jouleledger"
BUDGET_SECONDS = 300


class SyntheticBackend(EnergyBackend):
    """A test double only. It models 20 W idle plus 30 W per busy core, from real process CPU time."""

    def __init__(self) -> None:
        self.spec = SensorSpec("synthetic_test_double", "measured_windows_emi_rapl_pkg", "test double boundary", "joules", 1e-6, "none", "test", "not a sensor")
        self.start = time.perf_counter()

    def read_joules(self) -> float:
        return 20.0 * (time.perf_counter() - self.start) + 30.0 * time.process_time()


def small_cfg() -> dict:
    return yaml.safe_load((HERE / "config.small.yaml").read_text(encoding="utf-8"))


def valid_report(backend: EnergyBackend) -> InstrumentReport:
    return InstrumentReport(backend.spec.source_tag, backend.spec.to_dict(), True, [], 1e-4, 0.01, 0.1, 20.0, 0.1, 50.0, 30.0, 0.1, 1e-7, 0.0)


def context(cfg: dict) -> dict:
    hardware = {"python_version": "3", "library_versions": {}, "cpu_model": "test"}
    return {"hardware": hardware, "environment_sha256": "x", "git": {}, "probes": [], "flop_validation": [], "unsupported": {},
            "provenance": {"run_id": "test"}}


@pytest.fixture(scope="module")
def measured_session() -> tuple[dict, list]:
    cfg = small_cfg()
    cfg.update(batches=[16, 64], blocks=3, families=["W1_dense", "W2_conv", "W3_recurrent", "W5_elementwise_sparse", "A_attention"],
               panel_families=["W1_dense", "W2_conv", "W3_recurrent", "W5_elementwise_sparse"], budget_flops=4e8, min_window_seconds=0.2,
               block_idle_seconds=0.3, reference_seconds=0.2)  # long enough that 15.6 ms process-time ticks stay small
    backend = SyntheticBackend()
    session = Session(Meter(backend), 2)
    run_confirmatory(session, cfg, 1)
    return cfg, session.rows


def analysis(cfg: dict, rows: list, report: InstrumentReport, mode: str = "full") -> dict:
    cfg = {**cfg, "mode": mode, "coefficient_bootstrap": 5}
    return cli.analyze(rows, cfg, report, [], context(cfg))


def test_measured_path_produces_tagged_energy_results(measured_session):
    cfg, rows = measured_session
    cfg = {**cfg, "quality": {"max_reference_cv": 10.0, "max_foreign_cores": 1000.0}}
    metrics = analysis(cfg, rows, valid_report(SyntheticBackend()))
    assert metrics["execution_mode"] == "MEASURED_CPU_ENERGY"
    assert metrics["dispersion_D"] > 1
    assert metrics["D_ci"][0] <= metrics["D_ci"][1]
    assert metrics["ledger_models"]["full_ledger"]["holdout_mape"] >= 0
    assert metrics["quantities"]["energy_joules"]["source_tag"] == metrics["energy_source"]
    assert metrics["hypothesis_verdict"] in ("SUPPORTED", "REFUTED", "INCONCLUSIVE")
    validation.validate_metrics(metrics)
    assert "GAIConstruct" in cli.numbers_tex(metrics)


def test_reference_cv_uses_per_call_values_once(measured_session):
    cfg, rows = measured_session
    cfg = {**cfg, "quality": {"max_reference_cv": 10.0, "max_foreign_cores": 1000.0}}
    report = valid_report(SyntheticBackend())
    steady = [{**r, "energy_total_j": 0.5, "calls": 7 + i} if r["phase"] == "reference" else r for i, r in enumerate(rows)]
    assert analysis(cfg, steady, report)["ref_kernel_cv"] == pytest.approx(0.0, abs=1e-12)


def test_exploratory_drops_only_overloaded_blocks(measured_session):
    cfg, rows = measured_session
    cfg = {**cfg, "quality": {"max_reference_cv": 10.0, "max_foreign_cores": 50.0}}
    loaded = [{**r, "foreign_cores": 99.0} if r["block"] == 0 and r["phase"] == "reference" else r for r in rows]
    result = analysis(cfg, loaded, valid_report(SyntheticBackend()))["exploratory"]
    assert result["excluded_blocks"] == [0]
    assert result["time_dispersion"]["blocks"] == 2  # the synthetic sensor's coarse clock can make tiny net energies negative


def test_sessions_tex_reads_each_session(tmp_path, measured_session):
    cfg, rows = measured_session
    cfg = {**cfg, "quality": {"max_reference_cv": 10.0, "max_foreign_cores": 1000.0}}
    metrics = analysis(cfg, rows, valid_report(SyntheticBackend()))
    folder = tmp_path / "results" / "cpu-session-1"
    folder.mkdir(parents=True)
    (folder / "metrics.json").write_text(json.dumps(metrics, default=float), encoding="utf-8")
    text = cli.sessions_tex(tmp_path)
    assert "\\SesCpuOneD}" in text and "\\SesCpuOneQuality}{valid}" in text
    assert "SesGpuOne" not in text


def test_raw_data_round_trips_with_types(tmp_path, measured_session):
    _, rows = measured_session
    path = tmp_path / "raw.csv.gz"
    cli.write_raw(rows, path)
    again = cli.read_raw(path)
    assert len(again) == len(rows)
    for a, b in zip(rows, again):
        for key in ("block", "calls", "wall_s", "energy_total_j", "energy_net_j", "flops", "family", "phase"):
            assert (a[key] == b[key]) or (a[key] == pytest.approx(b[key]))


def test_contaminated_session_gets_no_decision(measured_session):
    cfg, rows = measured_session
    cfg = {**cfg, "quality": {"max_reference_cv": 10.0, "max_foreign_cores": -1.0}}
    metrics = analysis(cfg, rows, valid_report(SyntheticBackend()))
    assert metrics["hypothesis_verdict"] == "LIMITED_BY_INSTRUMENTATION"
    assert metrics["status"] == "INVALID_SESSION"
    assert metrics["verdict"] is None
    assert metrics["hypotheses"]["H2"]["decision"] == "NOT_EVALUATED"


def test_unstable_reference_gets_no_decision(measured_session):
    cfg, rows = measured_session
    cfg = {**cfg, "quality": {"max_reference_cv": 0.0, "max_foreign_cores": 1000.0}}
    assert analysis(cfg, rows, valid_report(SyntheticBackend()))["hypothesis_verdict"] == "LIMITED_BY_INSTRUMENTATION"


def test_smoke_run_never_gets_a_verdict(measured_session):
    cfg, rows = measured_session
    metrics = analysis(cfg, rows, valid_report(SyntheticBackend()), "smoke")
    assert metrics["hypothesis_verdict"] == "NOT_EVALUATED"
    assert metrics["status"] == "SMOKE_ONLY"


def test_rejected_sensor_means_no_energy_is_reported(measured_session):
    cfg, rows = measured_session
    report = InstrumentReport("measured_windows_emi_rapl_pkg", None, False, ["no load response"])
    metrics = analysis(cfg, rows, report)
    assert metrics["energy_source"] == NOT_MEASURED
    assert metrics["dispersion_D"] is None
    assert metrics["hypothesis_verdict"] == "NOT_EVALUATED"
    assert metrics["time_dispersion"] is not None


def test_unusable_net_energy_reports_no_energy_results(measured_session):
    cfg, rows = measured_session
    cfg = {**cfg, "quality": {"max_reference_cv": 10.0, "max_foreign_cores": 1000.0}}
    broken = [{**r, "energy_net_j": -1.0} if r["phase"] == "confirmatory" else r for r in rows]
    metrics = analysis(cfg, broken, valid_report(SyntheticBackend()))
    assert metrics["energy_source"] == NOT_MEASURED
    assert metrics["ledger_holdout_mape"] is None
    assert metrics["hypothesis_verdict"] == "LIMITED_BY_INSTRUMENTATION"
    validation.validate_metrics(metrics)


def test_validator_rejects_a_verdict_without_energy():
    bad = json.loads((HERE / "metrics.json").read_text(encoding="utf-8"))
    bad.update(status="COMPLETE", execution_mode="CPU_RESOURCE_PROFILING", hypothesis_verdict="SUPPORTED", energy_source=NOT_MEASURED)
    with pytest.raises(validation.IntegrityError):
        validation.validate_metrics(bad)


def test_validator_rejects_energy_results_without_a_source():
    bad = json.loads((HERE / "metrics.json").read_text(encoding="utf-8"))
    bad.update(dispersion_D=3.0, energy_source=NOT_MEASURED)
    with pytest.raises(validation.IntegrityError):
        validation.validate_metrics(bad)


def test_validator_rejects_a_modelled_value_as_measured():
    bad = json.loads((HERE / "metrics.json").read_text(encoding="utf-8"))
    bad.update(execution_mode="MEASURED_CPU_ENERGY", energy_source="model_estimated_ledger")
    with pytest.raises(validation.IntegrityError):
        validation.validate_metrics(bad)


def test_committed_metrics_validate():
    validation.validate_metrics(json.loads((HERE / "metrics.json").read_text(encoding="utf-8")))


@pytest.mark.parametrize("row", [{"energy_total_j": 1.0, "source_tag": NOT_MEASURED}, {"energy_total_j": 1.0, "source_tag": "proxy_time_tdp"},
                                 {"energy_total_j": None, "source_tag": "measured_windows_emi_rapl_pkg"}])
def test_raw_rows_need_matching_provenance(row):
    with pytest.raises(validation.IntegrityError):
        validation.validate_rows([row])


def test_no_sensor_measures_time_only():
    window = Meter(None).measure(lambda: time.sleep(0.01))
    assert window.energy_total_j is None and window.source_tag == NOT_MEASURED and window.wall_s > 0


def test_instrument_validation_without_a_sensor_is_invalid():
    report = validate_instrument(None, small_cfg()["instrument"])
    assert not report.valid and report.source_tag == NOT_MEASURED


def test_a_flat_sensor_fails_validation():
    class Flat(SyntheticBackend):
        def read_joules(self) -> float:
            return 25.0 * (time.perf_counter() - self.start)

    cfg = {**small_cfg()["instrument"], "probe_seconds": 0.1, "idle_window_seconds": 0.1, "load_seconds": 0.2}
    report = validate_instrument(Flat(), cfg)
    assert not report.valid and any("does not resolve work" in r for r in report.reasons)


def test_a_backward_counter_fails_the_window():
    class Backward(SyntheticBackend):
        value = 100.0

        def read_joules(self) -> float:
            self.value -= 1.0
            return self.value

    with pytest.raises(InvalidMeasurement):
        Meter(Backward()).measure(lambda: None)


def test_sampling_bias_table_shape():
    rows = sampling_bias(SyntheticBackend(), lambda: sum(range(10000)), 0.4, [20, 50])
    assert [r["interval_ms"] for r in rows] == [20.0, 50.0]


def test_cells_cover_both_budgets():
    cfg = small_cfg()
    budgets = {c.budget for c in panel_cells(cfg)}
    assert budgets == {cfg["budget_flops"], cfg["budget_flops"] * cfg["secondary_budget_ratio"]}


def test_design_and_workloads_are_reproducible():
    a, b = wl.build(wl.WorkloadSpec("W1_dense", 16), seed=7), wl.build(wl.WorkloadSpec("W1_dense", 16), seed=7)
    assert a.flops == b.flops and a.traffic == b.traffic
    cfg = small_cfg()
    assert [c.spec.key for c in panel_cells(cfg)] == [c.spec.key for c in panel_cells(cfg)]


def test_prereg_hash_ignores_line_endings(tmp_path):
    block = "# x\n<!-- FROZEN:BEGIN -->\nhello\n<!-- FROZEN:END -->\n"
    (tmp_path / "PREREGISTRATION.md").write_bytes(block.encode())
    (tmp_path / "config.yaml").write_bytes(b"a: 1\n")
    first = cli.prereg_hash(tmp_path)
    (tmp_path / "PREREGISTRATION.md").write_bytes(block.replace("\n", "\r\n").encode())
    assert cli.prereg_hash(tmp_path) == first
    (tmp_path / "config.yaml").write_bytes(b"a: 2\n")
    assert cli.prereg_hash(tmp_path) != first


def test_metrics_serialize_and_round_trip(measured_session):
    cfg, rows = measured_session
    metrics = analysis(cfg, rows, valid_report(SyntheticBackend()))
    assert json.loads(json.dumps(metrics, default=float))["experiment_id"] == "GAI-001"


def test_hardware_detection_survives_a_missing_battery_folder(monkeypatch):
    """Google Colab has no /sys/class/power_supply, and psutil raises instead of returning None."""
    import psutil

    from jouleledger import hardware

    def missing():
        raise FileNotFoundError(2, "No such file or directory", "/sys/class/power_supply")

    monkeypatch.setattr(psutil, "sensors_battery", missing)
    assert hardware.on_ac_power() is None
    assert hardware.detect_hardware().on_ac_power is None


def test_priority_level_is_reported():
    from jouleledger.hardware import raise_priority

    assert raise_priority("normal") == "normal"
    assert raise_priority(None) == "normal"


def test_prevent_sleep_restores_cleanly():
    from jouleledger.hardware import prevent_sleep

    with prevent_sleep() as active:
        assert isinstance(active, bool)


def test_code_has_no_gpu_dependency():
    paths = [p for p in sorted(PACKAGE.glob("*.py")) if p.name != "gpu.py"] + [REPO / "shared" / "energy_ledger.py"]
    assert validation.scan_gpu_usage(paths) == []


def test_gpu_scan_catches_a_violation(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("import pynvml\nimport torch\ntorch.cuda.is_available()\n")
    assert len(validation.scan_gpu_usage([bad])) == 2


def test_gpu_is_hidden_after_import():
    code = "import jouleledger, torch; assert torch.cuda.device_count() == 0"
    env = {k: v for k, v in os.environ.items() if k != "JOULELEDGER_DEVICE"}
    subprocess.run([sys.executable, "-c", code], check=True, cwd=REPO, timeout=120, env={**env, "PYTHONPATH": str(SOURCE)})


def test_requirements_are_exact_pins_without_gpu_packages():
    lines = [l for l in (HERE / "requirements.txt").read_text(encoding="utf-8").splitlines() if l and not l.startswith(("#", "--"))]
    assert all("==" in line for line in lines)
    assert not any(line.lower().startswith(("nvidia", "pynvml", "cupy")) for line in lines)


def test_notebook_runs_end_to_end_on_cpu_in_budget(tmp_path):
    cells = json.loads((HERE / "notebooks" / "experiment.ipynb").read_text(encoding="utf-8"))["cells"]
    script = tmp_path / "notebook.py"
    script.write_text("\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code"), encoding="utf-8")
    env = {**os.environ, "GAI_CONFIG": "config.small.yaml", "GAI_OUT": str(tmp_path / "out"), "PYTHONPATH": str(SOURCE), "PYTHONWARNINGS": "ignore"}
    started = time.perf_counter()
    subprocess.run([sys.executable, str(script)], cwd=HERE, env=env, check=True, timeout=BUDGET_SECONDS)
    assert time.perf_counter() - started < BUDGET_SECONDS

    out = tmp_path / "out"
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    validation.validate_metrics(metrics)
    assert metrics["status"] == "SMOKE_ONLY"
    assert metrics["hypothesis_verdict"] == "NOT_EVALUATED", "a smoke run must not pretend to test the hypothesis"
    assert (out / "paper" / "numbers.tex").exists()
    assert (out / "figures" / "raw_power.csv.gz").exists()
    assert metrics["provenance"]["raw_data"]["sha256"] == validation.sha256_file(out / "figures" / "raw_power.csv.gz")
    assert any(name.endswith(".svg") for name in metrics["figures"]["made"])
    assert any(name.endswith(".png") for name in metrics["figures"]["made"])
