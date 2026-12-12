"""Simulated attempt folders for the dry run of the GAI-001 replication analysis.

No sensor is read and no workload is timed. The design (conditions, FLOPs per pass, bytes per pass,
iteration counts, FLOP-match errors, block order) comes from the unchanged package, built from the
frozen ``config.yaml``; only the measured columns are synthetic. Each simulated attempt folder holds the
same files the real gate wrapper and package will write:

- ``figures/raw_power.csv.gz``  raw windows, written with the package's own ``write_raw``;
- ``metrics.json``               produced by the package's own ``cli.analyze`` on those rows;
- ``config.yaml``                the session copy, written as the package writes it (LF line endings);
- ``attempt_record.json``        written with the gate wrapper's ``make_attempt_record``.

Figures are not rendered (the analysis does not read them).

Planted effects
---------------
Net energy per pass of condition c is ``E_c = (alpha * F_c + beta * B_c) * k_f`` with family factor ``k_f``
(1 unless stated), where F is analytic FLOPs and B the shape-derived bytes per pass. ``alpha`` and ``beta``
are solved so that, among the five panel families at batch 64 and the main budget, max/min of energy per
FLOP equals the planted ``target_dispersion`` exactly. Wall time per pass is ``E_c / p_f`` with net power
``p_f`` per family. Block-level noise is antithetic: blocks (0, 1), (2, 3), ... receive multipliers
``1 + a*s`` and ``1 - a*s``, so every condition mean over the ten blocks equals the planted value exactly
while the block bootstrap still sees spread of half-width ``a``.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

import gate_wrapper as gw
import rep_common as rc
from jouleledger import cli
from jouleledger import flop_counter as fc
from jouleledger import validation
from jouleledger import workloads as wl
from jouleledger.measurement import InstrumentReport, panel_cells
from jouleledger.telemetry import NOT_MEASURED

MEASURED_TAG = "measured_windows_emi_rapl_pkg"
IDLE_W = 16.0
REFERENCE_J = 0.8  # gross energy per reference call, J
SENSOR = {"name": "windows_emi_simulated", "source_tag": MEASURED_TAG, "boundary": "CPU package (simulated, dry run only)",
          "unit": "joules", "resolution_j": 3.6e-9, "rollover": "64-bit", "access": "simulated", "notes": "dry run; not a sensor"}


@dataclass(frozen=True)
class AttemptPlan:
    """What one simulated attempt looks like.

    kind: ``complete`` (gate passed and the package ran), ``gate_timeout`` (the quiet gate never passed),
    or ``launch_refused`` (the package refused at launch and exited with code 1).
    """

    kind: str = "complete"
    target_dispersion: float = 10.0
    block_amplitude: float = 0.02
    family_power_w: dict[str, float] = field(default_factory=dict)
    family_factor: dict[str, float] = field(default_factory=dict)
    reference_cv: float = 0.03
    foreign_cores: float = 1.5
    sensor_valid: bool = True
    nonpositive_family: str | None = None
    flop_error_family: str | None = None
    seed: int = 1


@lru_cache(maxsize=None)
def _workload_shape(key: str, family: str, batch: int) -> tuple[int, int, int]:
    """(FLOPs per step, bytes per step, working set) from the package's workload builder."""
    work = wl.build(wl.WorkloadSpec(family, batch))
    return int(work.flops.total), int(work.traffic.bytes_moved), int(work.traffic.working_set)


def design_table(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Every confirmatory condition with its iterations, FLOPs, bytes and FLOP-match error, as the package computes them."""
    table = []
    for cell in panel_cells(cfg):
        per_step, bytes_step, working = _workload_shape(cell.spec.key, cell.spec.family, cell.spec.batch)
        iterations, error = fc.iterations_for_budget(cell.budget, per_step, cell.tolerance)
        table.append({"cell": cell, "family": cell.spec.family, "batch": cell.spec.batch, "budget_flops": cell.budget,
                      "flops": iterations * per_step, "bytes": bytes_step * iterations, "working_set": working,
                      "iterations": iterations, "flop_match_error": error})
    return table


def solve_coefficients(table: list[dict[str, Any]], cfg: dict[str, Any], target: float, minimum: float = 6.6e-11) -> tuple[float, float]:
    """alpha (J/FLOP) and beta (J/byte) giving panel max/min energy per FLOP equal to ``target`` at batch 64, main budget.

    Energy per FLOP is ``alpha + beta * r`` with r = B/F, so the extremes are the families with the
    smallest and largest r; the smallest value is set to ``minimum``.
    """
    ratios = [row["bytes"] / row["flops"] for row in table
              if row["family"] in cfg["panel_families"] and row["batch"] == cfg["primary_batch"] and row["budget_flops"] == cfg["budget_flops"]]
    low, high = min(ratios), max(ratios)
    if target < 1 or target >= high / low:
        raise ValueError(f"target dispersion must lie in [1, {high / low:.1f})")
    beta = minimum * (target - 1) / (high - low)
    return minimum - beta * low, beta


def _antithetic(blocks: int, amplitude: float, rng: np.random.Generator) -> np.ndarray:
    """Multipliers whose mean over the blocks is exactly 1: pairs 1 + a*s and 1 - a*s, s ~ U(0.5, 1.5)."""
    if blocks % 2:
        raise ValueError("antithetic multipliers need an even number of blocks")
    s = rng.uniform(0.5, 1.5, size=blocks // 2)
    return np.ravel(np.column_stack([1 + amplitude * s, 1 - amplitude * s]))


def _window_row(phase: str, block: int, order: int, family: str, wall: float, calls: int, energy_total: float | None,
                idle_w: float | None, foreign: float, tag: str, threads: int, design: dict[str, Any] | None = None,
                energy_net: float | None = None) -> dict[str, Any]:
    """One raw row with exactly the package's RAW_FIELDS, per-pass values as in measurement._row."""
    return {
        "phase": phase, "level": "", "block": block, "order": order, "family": family,
        "batch": design["batch"] if design else None, "precision": "fp32" if design else None, "scale": 1 if design else None,
        "budget_flops": design["budget_flops"] if design else None, "flops": design["flops"] if design else None,
        "flop_match_error": design["flop_match_error"] if design else None, "iterations": design["iterations"] if design else None,
        "bytes": design["bytes"] if design else None, "working_set": design["working_set"] if design else None,
        "calls": calls, "wall_s": wall, "cpu_s": wall * (threads if design else 0.05), "energy_total_j": energy_total,
        "energy_net_j": energy_net, "idle_w": idle_w, "foreign_cores": foreign, "peak_rss_bytes": 1.2e9, "threads": threads,
        "source_tag": tag,
    }


def simulate_rows(plan: AttemptPlan, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Raw rows of one simulated full session: idle, reference and confirmatory windows in the package's order."""
    rng = np.random.default_rng(plan.seed)
    measured = plan.sensor_valid
    tag = MEASURED_TAG if measured else NOT_MEASURED
    threads = int(cfg["threads"])
    table = design_table(cfg)
    alpha, beta = solve_coefficients(table, cfg, plan.target_dispersion)
    blocks = int(cfg["blocks"])
    noise = {id(row): _antithetic(blocks, plan.block_amplitude, rng) for row in table}
    rows: list[dict[str, Any]] = []

    def foreign() -> float:
        return float(plan.foreign_cores * (1 + 0.05 * rng.standard_normal()))

    def idle(phase: str, block: int) -> None:
        wall, calls = 0.0501, int(round(cfg["block_idle_seconds"] / 0.0501))
        rows.append(_window_row(phase, block, -1, "IDLE", wall, calls, IDLE_W * wall if measured else None,
                                IDLE_W if measured else None, foreign(), tag, threads))

    idle("idle_session_start", -1)
    order_rng = random.Random(cfg["seed"])
    for block in range(blocks):
        idle("idle_pre", block)
        for _ in range(int(cfg["reference_per_block"])):
            wall = 0.040 * (1 + 0.01 * rng.standard_normal())
            gross = REFERENCE_J * (1 + plan.reference_cv * rng.standard_normal())
            rows.append(_window_row("reference", block, -1, "REF", wall, int(cfg["reference_seconds"] / wall),
                                    gross if measured else None, IDLE_W if measured else None, foreign(), tag, threads))
        order = table[:]
        order_rng.shuffle(order)
        for index, design in enumerate(order):
            family = design["family"]
            power = plan.family_power_w.get(family, 4.0)
            mean_net = (alpha * design["flops"] + beta * design["bytes"]) * plan.family_factor.get(family, 1.0)
            wall = mean_net / power
            net = mean_net * float(noise[id(design)][block])
            if plan.nonpositive_family == family and design["batch"] == cfg["primary_batch"] and design["budget_flops"] == cfg["budget_flops"]:
                net = -abs(net)
            row_design = dict(design)
            if plan.flop_error_family == family and design["batch"] == cfg["primary_batch"] and design["budget_flops"] == cfg["budget_flops"]:
                row_design["flop_match_error"] = 0.05
            calls = max(int(np.ceil(cfg["min_window_seconds"] / wall)), 1)
            rows.append(_window_row("confirmatory", block, index, family, wall, calls, net + IDLE_W * wall if measured else None,
                                    IDLE_W if measured else None, foreign(), tag, threads, row_design, net if measured else None))
    idle("idle_post", blocks)
    idle("idle_session_end", blocks + 1)
    return rows


def instrument_report(plan: AttemptPlan) -> InstrumentReport:
    """The instrument report the package would carry: a valid EMI-like sensor, or the package's no-sensor report."""
    if not plan.sensor_valid:
        return InstrumentReport(NOT_MEASURED, None, False, ["no physical energy source is accessible"], timer_resolution_s=1e-7)
    return InstrumentReport(MEASURED_TAG, dict(SENSOR), True, [], 2e-6, 0.0084, 0.0160, IDLE_W, 0.72, IDLE_W + 5.6, 5.6, 0.05, 1e-7, plan.foreign_cores)


def _context(cfg_text: str, raw_sha: str, rows: int, number: int) -> dict[str, Any]:
    hardware = {"python_version": "simulated", "library_versions": {}, "cpu_model": "simulated (dry run)", "process_priority": "high"}
    return {"hardware": hardware, "environment_sha256": "simulated", "git": {}, "probes": [], "flop_validation": [], "unsupported": {},
            "provenance": {"run_id": f"dryrun-attempt-{number}", "started_utc": "simulated", "finished_utc": "simulated", "config": "config.yaml",
                           "config_sha256": rc.sha256_bytes(cfg_text.encode("utf-8")), "preregistration_sha256": "simulated",
                           "jouleledger_version": "simulated", "raw_data": {"path": "figures/raw_power.csv.gz", "sha256": raw_sha, "rows": rows}}}


def _gate(passed: bool) -> gw.GateResult:
    return gw.GateResult(passed, 130.0 if passed else 43200.0, 3.0 if passed else None, [], 1 if passed else -1,
                         None if passed else "the machine did not become quiet within 43200 s (simulated)")


def _environment(cfg_sha: str) -> gw.EnvironmentResult:
    return gw.EnvironmentResult(True, [], "3.14.6", "2.14.0+cu130", True, "simulated", [], cfg_sha, "simulated", "simulated")


def write_attempt(runs: Path, number: int, plan: AttemptPlan, experiment_dir: Path = rc.EXPERIMENT_DIR) -> Path:
    """Write one simulated attempt folder ``runs/attempt-<number>`` and return its path."""
    out = Path(runs) / f"attempt-{number}"
    out.mkdir(parents=True, exist_ok=False)
    cfg_text = cli.lf_text(Path(experiment_dir) / "config.yaml")
    cfg = rc.load_original_config(experiment_dir)
    started, finished = "simulated", "simulated"
    if plan.kind == "gate_timeout":
        record = gw.make_attempt_record(number, started, finished, _gate(False), _environment(rc.sha256_bytes(cfg_text.encode())), None, None,
                                        "quiet gate: the machine did not become quiet within 43200 s (simulated)")
        gw.write_record(out, record)
        return out
    (out / "config.yaml").write_text(cfg_text, encoding="utf-8", newline="\n")
    if plan.kind == "launch_refused":
        record = gw.make_attempt_record(number, started, finished, _gate(True), _environment(rc.sha256_bytes(cfg_text.encode())), 1, None,
                                        "package exited with code 1")
        gw.write_record(out, record)
        return out
    if plan.kind != "complete":
        raise ValueError(f"unknown attempt kind {plan.kind}")
    (out / "figures").mkdir()
    (out / "paper").mkdir()
    rows = simulate_rows(plan, cfg)
    validation.validate_rows(rows)
    raw = out / "figures" / "raw_power.csv.gz"
    cli.write_raw(rows, raw)
    metrics = cli.analyze(rows, cfg, instrument_report(plan), [], _context(cfg_text, validation.sha256_file(raw), len(rows), number))
    validation.validate_metrics(metrics)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float) + "\n", encoding="utf-8", newline="\n")
    record = gw.make_attempt_record(number, started, finished, _gate(True), _environment(rc.sha256_bytes(cfg_text.encode())), 0, metrics, None)
    gw.write_record(out, record)
    return out


def write_attempts(runs: Path, plans: list[AttemptPlan], experiment_dir: Path = rc.EXPERIMENT_DIR) -> list[Path]:
    """Write attempts 1..len(plans) in order."""
    return [write_attempt(runs, n, plan, experiment_dir) for n, plan in enumerate(plans, start=1)]
