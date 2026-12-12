"""Gate wrapper for one replication attempt of GAI-001 JouleLedger.

One call of this script is one attempt (decision D5). It

0. refuses to launch outside the public repository https://github.com/dspraneeth07/Energy-Per-FLOP-Dispersion
   (:func:`launch_location_problem`); such a refusal creates no attempt folder and is not an attempt;
1. refuses a fourth attempt, or any attempt after a valid one (:func:`next_attempt_allowed`);
2. checks the environment and the frozen inputs (:func:`check_environment`);
3. waits for a quiet machine, then cools down (:func:`wait_for_quiet`, the GAI-007 gate);
4. runs the unchanged package command ``python -m jouleledger.cli run --config config.yaml``;
5. writes ``attempt_record.json`` beside the package's own output.

Usage, from the root of the public repository::

    python replication/gate_wrapper.py --attempt 1 --expect-replication-sha256 <digest>

The wrapper never edits ``src``, ``config.yaml`` or ``results``. Every refusal from step 2 on is written to
the attempt record and counts towards the cap of three attempts; refusals at steps 0 and 1 happen before an
attempt exists.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import rep_common as rc

ATTEMPT_PATTERN = re.compile(r"^attempt-(\d+)$")
RECORD_NAME = "attempt_record.json"


class GateTimeout(RuntimeError):
    """The machine did not become quiet within the allowed wait."""


@dataclass
class GateResult:
    """Outcome of the quiet-machine gate."""

    passed: bool
    waited_seconds: float
    load_percent_at_start: float | None
    browsers_at_start: list[str]
    checks: int
    reason: str | None = None


@dataclass
class EnvironmentResult:
    """Outcome of the launch checks. ``passed`` is False when any problem is listed."""

    passed: bool
    problems: list[str]
    python: str
    torch: str | None
    on_ac_power: bool | None
    power_plan: str | None
    processes: list[str] = field(default_factory=list)
    config_sha256: str | None = None
    source_tree_sha256: str | None = None
    replication_tree_sha256: str | None = None
    layout: str | None = None


def running_browsers(process_names: Iterable[str], browsers: Iterable[str]) -> list[str]:
    """Sorted, de-duplicated names of browser processes found among ``process_names`` (case-insensitive)."""
    wanted = {b.lower() for b in browsers}
    return sorted({name.lower() for name in process_names if name and name.lower() in wanted})


def _process_names() -> list[str]:
    import psutil

    return [p.info.get("name") or "" for p in psutil.process_iter(["name"])]


def _cpu_percent(seconds: float) -> float:
    import psutil

    return float(psutil.cpu_percent(interval=seconds))


def wait_for_quiet(cpu_percent: float = 15.0, cooldown_s: float = 120.0, max_wait_s: float = 43200.0, poll_s: float = 20.0,
                   sample_s: float = 10.0, browsers: Iterable[str] = ("chrome.exe", "msedge.exe", "firefox.exe"), *,
                   list_processes: Callable[[], list[str]] = _process_names, sample_cpu: Callable[[float], float] = _cpu_percent,
                   sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                   log: Callable[[str], None] = print) -> GateResult:
    """The GAI-007 quiet-machine gate.

    Loop: list running browsers; sample system CPU use over ``sample_s`` seconds. If the load is below
    ``cpu_percent`` and no browser runs, sleep ``cooldown_s`` and return. Otherwise log, sleep ``poll_s``
    and try again. After ``max_wait_s`` seconds raise :class:`GateTimeout`. The callables are injectable
    so the logic can be tested without waiting.
    """
    names = tuple(browsers)
    start = clock()
    checks = 0
    while clock() - start < max_wait_s:
        found = running_browsers(list_processes(), names)
        load = sample_cpu(sample_s)
        checks += 1
        if load < cpu_percent and not found:
            sleep(cooldown_s)
            return GateResult(True, clock() - start, load, found, checks)
        log(f"waiting for a quiet machine: browsers={found} load={load:.0f}%")
        sleep(poll_s)
    raise GateTimeout(f"the machine did not become quiet within {max_wait_s:.0f} s after {checks} checks")


def _on_ac_power() -> bool | None:
    import psutil

    battery = psutil.sensors_battery()
    return None if battery is None else bool(battery.power_plugged)


def _power_plan() -> str | None:
    if sys.platform != "win32":
        return None
    try:
        out = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=30, check=False)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _torch_version() -> str | None:
    try:
        import torch

        return str(torch.__version__)
    except ImportError:
        return None


def environment_problems(rep_cfg: dict[str, Any], *, python: str, torch: str | None, on_ac_power: bool | None,
                         replication_tree_sha256: str | None, expected_replication_sha256: str | None,
                         frozen_problems: list[str]) -> list[str]:
    """Pure decision logic of the launch checks: every reason to refuse the attempt."""
    env = rep_cfg["environment"]
    problems = list(frozen_problems)
    if python != env["python"]:
        problems.append(f"Python {python} differs from the registered {env['python']}")
    if torch != env["torch"]:
        problems.append(f"torch {torch} differs from the registered {env['torch']}")
    if env.get("require_ac_power") and on_ac_power is False:
        problems.append("the machine is on battery power")
    if expected_replication_sha256 is None:
        problems.append("no registered replication-tree digest was given (--expect-replication-sha256)")
    elif replication_tree_sha256 != expected_replication_sha256:
        problems.append(f"replication tree digest {replication_tree_sha256} differs from the registered {expected_replication_sha256}")
    return problems


def check_environment(rep_cfg: dict[str, Any], expected_replication_sha256: str | None,
                      experiment_dir: Path = rc.EXPERIMENT_DIR) -> EnvironmentResult:
    """Launch checks of Section 7.1 item 2: interpreter, PyTorch build, AC power, frozen digests.

    The power plan and the names of running processes are recorded, not judged.
    """
    python = platform.python_version()
    torch = _torch_version()
    ac = _on_ac_power()
    tree, _ = rc.replication_tree_sha256(Path(experiment_dir) / "replication")
    frozen = rc.frozen_input_problems(rep_cfg, experiment_dir)
    problems = environment_problems(rep_cfg, python=python, torch=torch, on_ac_power=ac, replication_tree_sha256=tree,
                                    expected_replication_sha256=expected_replication_sha256, frozen_problems=frozen)
    return EnvironmentResult(not problems, problems, python, torch, ac, _power_plan(), sorted(set(_process_names())),
                             rc.sha256_file(Path(experiment_dir) / "config.yaml"), rc.tree_sha256(Path(experiment_dir) / "src")[0], tree,
                             rc.LAYOUT)


def launch_location_problem(layout: str = rc.LAYOUT) -> str | None:
    """None in the public repository; otherwise why no attempt may be launched here (``rep_common.layout_refusal``).

    This check runs before the attempt cap and before any attempt folder exists, so a refusal is not an attempt.
    """
    return rc.layout_refusal(layout)


def attempt_folders(runs: Path) -> dict[int, Path]:
    """Existing ``attempt-<n>`` folders under ``runs``, keyed by n."""
    found: dict[int, Path] = {}
    if Path(runs).is_dir():
        for child in Path(runs).iterdir():
            match = ATTEMPT_PATTERN.match(child.name)
            if child.is_dir() and match:
                found[int(match.group(1))] = child
    return dict(sorted(found.items()))


def read_record(folder: Path) -> dict[str, Any] | None:
    """The attempt record in ``folder``, or None if there is none."""
    path = Path(folder) / RECORD_NAME
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def next_attempt_allowed(runs: Path, cap: int = 3) -> tuple[bool, int, str]:
    """Attempt-cap logic. Returns (allowed, next attempt number, reason).

    Refuses when ``cap`` attempts already exist, when an earlier attempt was valid, when an earlier
    folder has no record (its outcome is unknown), or when attempt numbers are not 1..k without gaps.
    """
    existing = attempt_folders(runs)
    numbers = list(existing)
    if numbers != list(range(1, len(numbers) + 1)):
        return False, len(numbers) + 1, f"attempt folders are not numbered 1..k without gaps: {numbers}"
    for number, folder in existing.items():
        record = read_record(folder)
        if record is None:
            return False, len(numbers) + 1, f"attempt {number} has no {RECORD_NAME}; its outcome must be recorded first"
        if record.get("valid"):
            return False, len(numbers) + 1, f"attempt {number} was valid; no further attempt is started"
    if len(numbers) >= cap:
        return False, len(numbers) + 1, f"{cap} attempts already exist; the cap is reached"
    return True, len(numbers) + 1, "allowed"


def session_valid(metrics: dict[str, Any] | None) -> bool:
    """The package's own validity verdict for a finished full run (sensor, stability, foreign load)."""
    if not metrics or metrics.get("mode") != "full":
        return False
    return bool((metrics.get("session_quality") or {}).get("valid"))


def make_attempt_record(number: int, started_utc: str, finished_utc: str, gate: GateResult | None, environment: EnvironmentResult | None,
                        exit_code: int | None, metrics: dict[str, Any] | None, refusal_reason: str | None) -> dict[str, Any]:
    """The JSON record of one attempt. ``valid`` is True only if every gate of Section 7.1 passed."""
    quality = (metrics or {}).get("session_quality")
    valid = bool(gate and gate.passed and environment and environment.passed and exit_code == 0 and session_valid(metrics))
    reason = refusal_reason
    if not valid and reason is None:
        if quality is not None and not quality.get("valid"):
            reason = "validity gate: " + "; ".join(quality.get("reasons") or ["session quality invalid"])
        elif metrics is not None and metrics.get("mode") != "full":
            reason = f"not a confirmatory run (mode {metrics.get('mode')})"
        else:
            reason = "attempt did not finish with a valid session"
    return {
        "study": "GAI-001", "attempt": number, "started_utc": started_utc, "finished_utc": finished_utc,
        "gate": None if gate is None else asdict(gate), "environment": None if environment is None else asdict(environment),
        "exit_code": exit_code, "valid": valid, "refusal_reason": None if valid else reason,
        "session_quality": quality, "metrics_present": metrics is not None,
    }


def write_record(folder: Path, record: dict[str, Any]) -> Path:
    """Write ``attempt_record.json`` into ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / RECORD_NAME
    path.write_text(json.dumps(record, indent=2, default=float) + "\n", encoding="utf-8", newline="\n")
    return path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_attempt(number: int | None, expected_replication_sha256: str | None, rep_cfg: dict[str, Any] | None = None,
                experiment_dir: Path = rc.EXPERIMENT_DIR) -> dict[str, Any]:
    """Run one attempt end to end and return its record. Refusals are recorded, never retried here."""
    refusal = launch_location_problem()
    if refusal is not None:
        raise SystemExit(f"launch refused, no attempt counted: {refusal}")
    rep_cfg = rep_cfg or rc.load_replication_config()
    experiment_dir = Path(experiment_dir)
    runs = experiment_dir / rep_cfg["attempts"]["runs_folder"]
    allowed, expected_number, why = next_attempt_allowed(runs, rep_cfg["attempts"]["cap"])
    if not allowed:
        raise SystemExit(f"attempt refused before launch: {why}")
    if number is not None and number != expected_number:
        raise SystemExit(f"attempt number {number} given, but the next attempt is {expected_number}")
    out = runs / f"attempt-{expected_number}"
    out.mkdir(parents=True, exist_ok=False)
    started = _now()

    environment = check_environment(rep_cfg, expected_replication_sha256, experiment_dir)
    if not environment.passed:
        record = make_attempt_record(expected_number, started, _now(), None, environment, None, None,
                                     "launch check: " + "; ".join(environment.problems))
        write_record(out, record)
        return record

    g = rep_cfg["gate"]
    try:
        gate = wait_for_quiet(g["cpu_percent_below"], g["cooldown_seconds"], g["max_wait_seconds"], g["poll_seconds"], g["sample_seconds"], g["browsers"])
    except GateTimeout as error:
        gate = GateResult(False, float(g["max_wait_seconds"]), None, [], -1, str(error))
        record = make_attempt_record(expected_number, started, _now(), gate, environment, None, None, f"quiet gate: {error}")
        write_record(out, record)
        return record

    command = [sys.executable, "-m", "jouleledger.cli", "run", "--config", "config.yaml", "--out", str(out),
               "--wait-quiet-minutes", str(rep_cfg["attempts"]["package_wait_quiet_minutes"])]
    env = {**os.environ, "PYTHONPATH": str(experiment_dir / "src")}
    env.pop("JOULELEDGER_DEVICE", None)  # CPU only
    completed = subprocess.run(command, cwd=experiment_dir, env=env, check=False)
    metrics_path = out / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else None
    reason = None if completed.returncode == 0 else f"package exited with code {completed.returncode}"
    record = make_attempt_record(expected_number, started, _now(), gate, environment, completed.returncode, metrics, reason)
    write_record(out, record)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one gated replication attempt of GAI-001 JouleLedger.")
    parser.add_argument("--attempt", type=int, help="expected attempt number (checked against the folders that exist)")
    parser.add_argument("--expect-replication-sha256", help="replication-tree digest registered in the preregistration")
    args = parser.parse_args(argv)
    record = run_attempt(args.attempt, args.expect_replication_sha256)
    print(json.dumps({k: record[k] for k in ("attempt", "valid", "refusal_reason", "exit_code")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
