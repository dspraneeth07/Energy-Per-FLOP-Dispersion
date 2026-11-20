"""GPU edition logic, tested with a stand-in for NVML. These tests never touch a real GPU."""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from jouleledger import cli, gpu, validation
from jouleledger.telemetry import MEASURED_TAGS, TelemetryError

HERE = Path(__file__).resolve().parents[1]
SOURCE = HERE / "src"


class FakeNvml:
    """Mimics the parts of pynvml the backends call."""

    def __init__(self, energy_mj: int = 5000, power_mw: int = 50000, supported: bool = True) -> None:
        self.energy_mj, self.power_mw, self.supported, self.shut = energy_mj, power_mw, supported, False

    def nvmlInit(self) -> None:
        pass

    def nvmlShutdown(self) -> None:
        self.shut = True

    def nvmlDeviceGetHandleByIndex(self, index: int) -> int:
        return index

    def nvmlDeviceGetTotalEnergyConsumption(self, handle: int) -> int:
        if not self.supported:
            raise RuntimeError("Not Supported")
        return self.energy_mj

    def nvmlDeviceGetPowerUsage(self, handle: int) -> int:
        return self.power_mw


def test_energy_counter_reads_joules_from_its_origin():
    nvml = FakeNvml()
    backend = gpu.NvmlEnergyBackend(nvml=nvml)
    assert backend.read_joules() == 0
    nvml.energy_mj += 2500
    assert backend.read_joules() == pytest.approx(2.5)
    assert backend.spec.source_tag in MEASURED_TAGS
    assert "GPU board" in backend.spec.boundary


def test_backward_counter_is_rejected():
    nvml = FakeNvml()
    backend = gpu.NvmlEnergyBackend(nvml=nvml)
    nvml.energy_mj -= 1
    with pytest.raises(TelemetryError):
        backend.read_joules()


def test_unsupported_counter_raises_a_telemetry_error():
    with pytest.raises(TelemetryError):
        gpu.NvmlEnergyBackend(nvml=FakeNvml(supported=False))


def test_power_fallback_integrates_constant_power():
    backend = gpu.NvmlPowerBackend(interval_s=0.005, nvml=FakeNvml(power_mw=100000))
    start = time.perf_counter()
    first = backend.read_joules()
    time.sleep(0.3)
    joules = backend.read_joules() - first
    elapsed = time.perf_counter() - start
    backend.close()
    assert joules == pytest.approx(100 * elapsed, rel=0.2)
    assert backend.spec.source_tag == "measured_nvml_power_integrated"


def test_an_implausible_counter_is_rejected_and_the_next_sensor_used():
    class Wild(gpu.NvmlEnergyBackend):
        def __init__(self):
            super().__init__(nvml=FakeNvml())
            self.start = time.perf_counter()

        def read_joules(self):
            return 800000.0 * (time.perf_counter() - self.start)  # watts no board can draw

    class Steady(gpu.NvmlPowerBackend):
        def __init__(self):
            super().__init__(interval_s=0.005, nvml=FakeNvml(power_mw=20000))

        def read_joules(self):
            busy = 40.0 * time.process_time()
            return super().read_joules() + busy

    # Windows process time ticks every 15.6 ms, so windows must be long enough for that jitter to stay small.
    settings = {"probe_seconds": 0.1, "idle_window_seconds": 0.4, "idle_windows": 3, "load_seconds": 0.6,
                "min_plausible_w": 0.1, "max_plausible_w": 1000.0, "min_load_response_w": 1.0}
    backend, report, rejected = cli.choose_backend([Wild, Steady], settings)
    assert rejected and rejected[0]["source_tag"] == "measured_nvml_gpu_board"
    assert backend is not None and report.source_tag == "measured_nvml_power_integrated"
    backend.close()


def test_activate_refuses_without_the_opt_in(monkeypatch):
    monkeypatch.delenv("JOULELEDGER_DEVICE", raising=False)
    with pytest.raises(gpu.GpuUnavailable):
        gpu.activate()


def test_gpu_tags_pass_the_measured_rules():
    assert {"measured_nvml_gpu_board", "measured_nvml_power_integrated"} <= MEASURED_TAGS
    assert "MEASURED_GPU_ENERGY" in validation.MEASURED_MODES


def test_gpu_code_stays_in_its_module():
    paths = [p for p in sorted((SOURCE / "jouleledger").glob("*.py")) if p.name != "gpu.py"]
    assert validation.scan_gpu_usage(paths) == []
    assert validation.scan_gpu_usage([SOURCE / "jouleledger" / "gpu.py"]) != []


def test_importing_the_package_does_not_load_the_gpu_module():
    code = "import sys, jouleledger.cli; assert 'jouleledger.gpu' not in sys.modules"
    env = {k: v for k, v in os.environ.items() if k != "JOULELEDGER_DEVICE"}
    subprocess.run([sys.executable, "-W", "ignore", "-c", code], check=True, timeout=120, env={**env, "PYTHONPATH": str(SOURCE)})


def test_the_opt_in_leaves_cuda_visibility_alone():
    code = "import os; os.environ.pop('CUDA_VISIBLE_DEVICES', None); import jouleledger; assert 'CUDA_VISIBLE_DEVICES' not in os.environ"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60, env={**os.environ, "JOULELEDGER_DEVICE": "cuda", "PYTHONPATH": str(SOURCE)})


def test_gpu_configs_keep_the_cpu_panel_and_thresholds():
    cpu = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    full = yaml.safe_load((HERE / "config.gpu.yaml").read_text(encoding="utf-8"))
    for key in ("families", "panel_families", "batches", "primary_batch", "budget_flops", "blocks", "h1", "seed"):
        assert full[key] == cpu[key], key
    assert full["device"] == "cuda"
    assert yaml.safe_load((HERE / "config.gpu.small.yaml").read_text(encoding="utf-8"))["device"] == "cuda"


def test_cpu_configs_never_select_a_gpu():
    for name in ("config.yaml", "config.small.yaml"):
        assert yaml.safe_load((HERE / name).read_text(encoding="utf-8")).get("device", "cpu") == "cpu"


def test_gpu_preregistration_has_its_own_hash():
    assert cli.prereg_hash(HERE, "PREREGISTRATION_GPU.md", "config.gpu.yaml") != cli.prereg_hash(HERE)
