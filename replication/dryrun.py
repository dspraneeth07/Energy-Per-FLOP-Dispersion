"""Dry run of the GAI-001 replication analysis on simulated attempt folders.

Each scenario writes simulated attempts (``simulate_attempts.py``) into a temporary folder, runs the
replication analysis (``analyze_replication.py``) and the attempt-cap logic (``gate_wrapper.py``), and
compares what comes out with expectations fixed below, before any replication data exist. The report
``replication/dryrun/dryrun_report.json`` lists each scenario's expected and obtained values and PASS or
FAIL. It holds no timestamps or paths, so a rerun on the same software reproduces it byte for byte.

Usage, from the experiment folder::

    python replication/dryrun.py            # simulated scenarios only
    python replication/dryrun.py --smoke    # also the package smoke test (software only)

Why the expected labels hold
----------------------------
Net energy is planted as ``(alpha F + beta B) k_f`` and condition means over the ten blocks equal the
planted values exactly (antithetic block noise). Therefore the plug-in D_J equals the planted dispersion,
and any ledger model that contains the planted terms fits held-out families exactly (MAPE 0), while a
model that omits a planted term errs on every family. Two exact models give a difference of 0 with a
degenerate interval (EQUIVALENT WITHIN BOUNDS); an exact candidate against an incomplete baseline gives a
positive difference for every family, and the planted spreads make it exceed the 5-point SESOI.
H4 compares |ln ratio| with 2u: families planted 1.5 times apart (|ln| = 0.405) are resolved when u is
about 0.04; families with almost equal byte intensity (W1, W2, W3) are not.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy
import torch

import gate_wrapper as gw
import rep_common as rc
import analyze_replication as ar
import simulate_attempts as sa
from simulate_attempts import AttemptPlan

SUP, EQV, REF, INC, NID, INV = rc.SUPPORTED, rc.EQUIVALENT, rc.REFUTED, rc.INCONCLUSIVE, rc.NOT_IDENTIFIABLE, rc.INVALID

# Net power per family (W). Unequal powers keep runtime from being a linear function of FLOPs and bytes.
POWER = {"W1_dense": 3.0, "W2_conv": 5.0, "W3_recurrent": 4.0, "W4_embedding": 2.0, "W5_elementwise_sparse": 6.0, "A_attention": 4.5}
EQUAL_POWER = {name: 4.0 for name in POWER}
# Family factors 1.5 apart: planted D_J = 1.5**4 = 5.0625.
SEPARATED = {"W1_dense": 1.0, "W2_conv": 1.5, "W3_recurrent": 2.25, "W4_embedding": 3.375, "W5_elementwise_sparse": 5.0625, "A_attention": 1.0}


@dataclass(frozen=True)
class Scenario:
    """Simulated attempts and the outcome fixed in advance. ``labels`` lists only the scored hypotheses."""

    name: str
    description: str
    plans: tuple[AttemptPlan, ...]
    status: str
    selected: int | None
    labels: dict[str, str | None]
    next_attempt_allowed: bool
    violations: bool = False
    not_scored: tuple[str, ...] = field(default_factory=tuple)


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("supported_after_stability_refusal",
             "Attempt 1 refused by the stability gate (reference CV about 0.25); attempt 2 valid with planted D_J = 10.",
             (AttemptPlan(target_dispersion=10.0, reference_cv=0.25, family_power_w=POWER, seed=11),
              AttemptPlan(target_dispersion=10.0, block_amplitude=0.05, family_power_w=POWER, seed=12)),
             "DECIDED", 2, {"H1": SUP, "H2": SUP, "H3": SUP, "H4": SUP, "H5": SUP}, False),
    Scenario("equivalent", "Valid; equal energy per FLOP (planted D_J = 1), block noise +-2%.",
             (AttemptPlan(target_dispersion=1.0, block_amplitude=0.02, family_power_w=POWER, seed=21),),
             "DECIDED", 1, {"H1": EQV, "H2": EQV, "H3": EQV, "H4": SUP, "H5": SUP}, False),
    Scenario("refuted", "Valid; planted D_J = 1.3 with block noise +-60%, so the 95% upper bound lies between 1.5 and 3.",
             (AttemptPlan(target_dispersion=1.3, block_amplitude=0.6, family_power_w=POWER, seed=31),),
             "DECIDED", 1, {"H1": REF, "H2": SUP, "H3": SUP, "H4": SUP, "H5": SUP}, False),
    Scenario("inconclusive", "Valid; planted D_J = 2.2 (between the SESOI 1.5 and the claim 3).",
             (AttemptPlan(target_dispersion=2.2, block_amplitude=0.02, family_power_w=POWER, seed=41),),
             "DECIDED", 1, {"H1": INC, "H2": SUP, "H3": SUP, "H4": SUP, "H5": SUP}, False),
    Scenario("separated_families", "Valid; family factors 1.5 apart (planted D_J = 5.0625), equal net power.",
             (AttemptPlan(target_dispersion=1.0, block_amplitude=0.02, family_power_w=EQUAL_POWER, family_factor=SEPARATED, seed=51),),
             "DECIDED", 1, {"H1": SUP, "H3": EQV, "H4": REF, "H5": EQV}, False, not_scored=("H2",)),
    Scenario("not_identifiable", "Valid session, but W2 has negative mean net energy at batch 64, so D_J is undefined.",
             (AttemptPlan(target_dispersion=10.0, nonpositive_family="W2_conv", family_power_w=POWER, seed=61),),
             "DECIDED", 1, {"H1": NID, "H2": NID, "H3": NID, "H4": NID, "H5": NID}, False),
    Scenario("flop_mismatch", "Valid; planted D_J = 10, but W3 rows at batch 64 carry a 5% FLOP-match error (limit 2%).",
             (AttemptPlan(target_dispersion=10.0, block_amplitude=0.05, family_power_w=POWER, flop_error_family="W3_recurrent", seed=71),),
             "DECIDED", 1, {"H1": NID, "H2": SUP, "H3": SUP, "H4": SUP, "H5": SUP}, False),
    Scenario("all_three_refused", "Attempt 1 gate timeout; attempt 2 sensor refused; attempt 3 median foreign load 12 cores.",
             (AttemptPlan(kind="gate_timeout"),
              AttemptPlan(target_dispersion=10.0, sensor_valid=False, family_power_w=POWER, seed=82),
              AttemptPlan(target_dispersion=10.0, foreign_cores=12.0, family_power_w=POWER, seed=83)),
             "ALL_ATTEMPTS_REFUSED", None, {h: INV for h in rc.HYPOTHESES}, False),
    Scenario("awaiting_second_attempt", "Attempt 1 refused at launch by the package (exit code 1); no verdict yet.",
             (AttemptPlan(kind="launch_refused"),),
             "AWAITING_NEXT_ATTEMPT", None, {h: None for h in rc.HYPOTHESES}, True),
    Scenario("attempt_after_valid", "Attempt 1 valid (planted D_J = 10); attempt 2 run anyway: a protocol violation, ignored.",
             (AttemptPlan(target_dispersion=10.0, block_amplitude=0.05, family_power_w=POWER, seed=101),
              AttemptPlan(target_dispersion=1.0, block_amplitude=0.02, family_power_w=POWER, seed=102)),
             "DECIDED", 1, {"H1": SUP, "H2": SUP, "H3": SUP, "H4": SUP, "H5": SUP}, False, violations=True),
)


def _round(value: Any) -> Any:
    return round(value, 6) if isinstance(value, float) else value


def observed_numbers(report: dict[str, Any]) -> dict[str, Any]:
    """The estimates behind the labels of the selected attempt, rounded, for the report."""
    if report["selected_attempt"] is None:
        return {}
    chosen = report["attempts"][report["selected_attempt"] - 1]
    d = chosen.get("dispersion") or {}
    out: dict[str, Any] = {"D_J": [_round(d.get(k)) for k in ("estimate", "ci_low", "ci_high")] if d else None}
    for name, est in (chosen.get("secondary") or {}).items():
        out[name] = None if est is None else {"difference": _round(est["difference"]), "adjusted_interval": [_round(est["ci_low_adjusted"]), _round(est["ci_high_adjusted"])],
                                              "matches_package_95": est["matches_package_95"]}
    h4 = report.get("h4") or {}
    out["H4"] = {"u": _round(h4.get("u")), "pairs_within": len(h4.get("pairs_within") or [])}
    out["session_reference_cv"] = _round(chosen.get("session_reference_cv"))
    out["flop_matching_problems"] = len(chosen.get("flop_matching_problems") or [])
    return out


def run_scenario(scenario: Scenario, rep_cfg: dict[str, Any], orig_cfg: dict[str, Any]) -> dict[str, Any]:
    """Simulate, analyse, compare. Returns the scenario's report entry."""
    with tempfile.TemporaryDirectory(prefix="gai001_dryrun_") as tmp:
        runs = Path(tmp) / "runs"
        sa.write_attempts(runs, list(scenario.plans))
        report = ar.decide(ar.load_attempts(runs, rep_cfg), orig_cfg, rep_cfg)
        allowed, next_number, _ = gw.next_attempt_allowed(runs, rep_cfg["attempts"]["cap"])
    checks = {
        "status": (scenario.status, report["status"]),
        "selected_attempt": (scenario.selected, report["selected_attempt"]),
        "next_attempt_allowed": (scenario.next_attempt_allowed, allowed),
        "protocol_violation_reported": (scenario.violations, bool(report["protocol_violations"])),
    }
    for name, label in scenario.labels.items():
        checks[f"label {name}"] = (label, report["labels"][name])
    results = {key: {"expected": exp, "obtained": got, "result": "PASS" if exp == got else "FAIL"} for key, (exp, got) in checks.items()}
    return {
        "scenario": scenario.name, "description": scenario.description, "attempts_simulated": len(scenario.plans),
        "checks": results, "not_scored": {h: report["labels"][h] for h in scenario.not_scored},
        "attempt_validity": [{"attempt": a["attempt"], "valid": a["valid"], "problems": a["problems"]} for a in report["attempts"]],
        "observed": observed_numbers(report),
        "result": "PASS" if all(r["result"] == "PASS" for r in results.values()) else "FAIL",
    }


def smoke_check(experiment_dir: Path = rc.EXPERIMENT_DIR, timeout_s: float = 300.0) -> dict[str, Any]:
    """Run the unchanged package on config.small.yaml without energy sensors (software only) in replication/_smoke,
    pass its output through the analysis, confirm it is excluded as not confirmatory, then delete the folder."""
    smoke_root = experiment_dir / "replication" / "_smoke"
    out = smoke_root / "attempt-1"
    if smoke_root.exists():
        shutil.rmtree(smoke_root)
    command = [sys.executable, "-m", "jouleledger.cli", "run", "--config", "config.small.yaml", "--out", str(out), "--proxy-only"]
    env = {**os.environ, "PYTHONPATH": str(experiment_dir / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        completed = subprocess.run(command, cwd=experiment_dir, env=env, capture_output=True, text=True, timeout=timeout_s, check=False)
        exit_code = completed.returncode
        metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8")) if (out / "metrics.json").is_file() else None
        record = gw.make_attempt_record(1, "smoke", "smoke", gw.GateResult(True, 0.0, None, [], 0),
                                        gw.EnvironmentResult(True, [], platform.python_version(), None, None, None), exit_code, metrics, None)
        gw.write_record(out, record)
        rep_cfg = rc.load_replication_config()
        attempts = ar.load_attempts(smoke_root, rep_cfg)
        summary = ar.summarize_attempt(attempts[0], rc.load_original_config(experiment_dir), rep_cfg)
        excluded = any("not a confirmatory run (mode smoke)" in p for p in attempts[0].problems)
        checks = {"package_exit_code": {"expected": 0, "obtained": exit_code},
                  "metrics_status": {"expected": "SMOKE_ONLY", "obtained": (metrics or {}).get("status")},
                  "excluded_as_not_confirmatory": {"expected": True, "obtained": excluded},
                  "analysis_ran_on_package_output": {"expected": True, "obtained": summary.get("reached_blocks") is True}}
    finally:
        shutil.rmtree(smoke_root, ignore_errors=True)
    for item in checks.values():
        item["result"] = "PASS" if item["expected"] == item["obtained"] else "FAIL"
    return {"description": "package run on config.small.yaml with --proxy-only (no sensor read; software check only)",
            "checks": checks, "result": "PASS" if all(c["result"] == "PASS" for c in checks.values()) else "FAIL"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dry run of the GAI-001 replication analysis on simulated data.")
    parser.add_argument("--smoke", action="store_true", help="also run the package smoke test (software only, under 5 minutes)")
    parser.add_argument("--out", type=Path, default=rc.REPLICATION_DIR / "dryrun" / "dryrun_report.json")
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # package exploratory code on empty simulated subsets (all blocks over the load limit)
    rep_cfg = rc.load_replication_config()
    rc.check_frozen_inputs(rep_cfg)
    orig_cfg = rc.load_original_config()
    scenarios = [run_scenario(s, rep_cfg, orig_cfg) for s in SCENARIOS]

    report: dict[str, Any] = {
        "study": "GAI-001 JouleLedger replication", "kind": "dry run on simulated data; no measurement",
        "software": {"python": platform.python_version(), "numpy": numpy.__version__, "torch": str(torch.__version__)},
        "scenarios": scenarios, "scenarios_total": len(scenarios),
        "scenarios_passed": sum(s["result"] == "PASS" for s in scenarios),
    }
    if args.smoke:
        report["smoke_check"] = smoke_check()
    report["all_pass"] = report["scenarios_passed"] == len(scenarios) and report.get("smoke_check", {"result": "PASS"})["result"] == "PASS"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for s in scenarios:
        print(f"{s['result']}  {s['scenario']}")
    if "smoke_check" in report:
        print(f"{report['smoke_check']['result']}  smoke_check")
    print(f"{report['scenarios_passed']}/{len(scenarios)} scenarios PASS; all_pass={report['all_pass']}")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
