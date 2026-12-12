"""Replication analysis for GAI-001 JouleLedger: attempt selection, Bonferroni intervals, six-label verdicts.

Reads every ``attempt-<n>`` folder under the runs folder (written by ``gate_wrapper.py`` and the unchanged
package), decides which attempt is the confirmatory session, and assigns each hypothesis one of the six
labels in the fixed order of decision D7:

    INVALID EXPERIMENT, NOT IDENTIFIABLE, SUPPORTED, EQUIVALENT WITHIN BOUNDS, REFUTED, INCONCLUSIVE.

Estimates come from the package: ``D_J`` and its 95% block-bootstrap interval from ``metrics.json``; the
secondary MAPE differences are recomputed from the raw windows with the package's own dataset builder and
leave-one-family-out fit, repeating its family-bootstrap draw exactly, and the Bonferroni quantiles
(alpha/3 two-sided) are read from that same draw.

Usage, from the experiment folder::

    python replication/analyze_replication.py --folder replication/runs
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import gate_wrapper as gw
import rep_common as rc
from jouleledger import calibration as cal
from jouleledger import cli, validation
from jouleledger import statistics as st

SECONDARY_MODELS: dict[str, tuple[str, str]] = {
    "H2": ("flop_only", "flop_bytes_const"),
    "H3": ("flop_time", "full_ledger"),
    "H5": ("time_only", "full_ledger"),
}


@dataclass
class Attempt:
    """One attempt folder as read from disk, with every reason it cannot be the confirmatory session."""

    number: int
    folder: Path
    record: dict[str, Any] | None
    metrics: dict[str, Any] | None
    rows: list[dict[str, Any]] | None
    problems: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.problems


# ----------------------------------------------------------------------------------------------- loading

def attempt_problems(record: dict[str, Any] | None, metrics: dict[str, Any] | None, config_copy_sha: str | None,
                     raw_sha: str | None, frozen_config_sha: str) -> list[str]:
    """Every gate of Section 7.1 that refuses this attempt, plus integrity checks. Empty means valid.

    None of these reads D_J or a ledger result.
    """
    problems: list[str] = []
    if record is None:
        return ["no attempt record"]
    gate = record.get("gate") or {}
    if not gate.get("passed"):
        problems.append("quiet gate not passed" + (f": {gate.get('reason')}" if gate.get("reason") else ""))
    environment = record.get("environment") or {}
    if not environment.get("passed"):
        problems.append("launch checks failed: " + "; ".join(environment.get("problems") or ["no environment record"]))
    if record.get("exit_code") != 0:
        problems.append(f"package exit code {record.get('exit_code')}")
    if metrics is None:
        problems.append("no metrics.json")
        return problems
    if metrics.get("mode") != "full":
        problems.append(f"not a confirmatory run (mode {metrics.get('mode')})")
    if config_copy_sha != frozen_config_sha:
        problems.append(f"session config copy digest {config_copy_sha} differs from the registered {frozen_config_sha}")
    if (metrics.get("provenance") or {}).get("config_sha256") != frozen_config_sha:
        problems.append("metrics provenance records a different configuration digest")
    recorded_raw = ((metrics.get("provenance") or {}).get("raw_data") or {}).get("sha256")
    if raw_sha is None or raw_sha != recorded_raw:
        problems.append("raw window file missing or its digest differs from the one recorded at run time")
    quality = metrics.get("session_quality") or {}
    if not quality.get("valid"):
        problems += [f"validity gate: {r}" for r in quality.get("reasons") or ["session quality invalid"]]
    return problems


def load_attempts(runs: Path, rep_cfg: dict[str, Any]) -> list[Attempt]:
    """Read every attempt folder under ``runs`` in attempt order."""
    frozen = rc.expected_digests(rep_cfg)["config_yaml"]
    attempts = []
    for number, folder in gw.attempt_folders(runs).items():
        record = gw.read_record(folder)
        metrics_path = folder / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else None
        raw_path = folder / "figures" / "raw_power.csv.gz"
        rows = cli.read_raw(raw_path) if raw_path.is_file() else None
        raw_sha = validation.sha256_file(raw_path) if raw_path.is_file() else None
        copy = folder / "config.yaml"
        copy_sha = rc.sha256_file(copy) if copy.is_file() else None
        attempts.append(Attempt(number, folder, record, metrics, rows, attempt_problems(record, metrics, copy_sha, raw_sha, frozen)))
    return attempts


def select_attempt(attempts: Sequence[Attempt], cap: int = 3) -> tuple[Attempt | None, list[str]]:
    """The first valid attempt among attempts 1..cap, and every protocol violation seen.

    Attempts beyond the cap, attempts started after a valid one, and gaps in numbering are violations;
    they never become the confirmatory session.
    """
    violations: list[str] = []
    numbers = [a.number for a in attempts]
    if numbers != list(range(1, len(numbers) + 1)):
        violations.append(f"attempt numbers are not 1..k without gaps: {numbers}")
    selected: Attempt | None = None
    for attempt in attempts:
        if attempt.number > cap:
            violations.append(f"attempt {attempt.number} exceeds the cap of {cap}; ignored")
            continue
        if selected is not None:
            violations.append(f"attempt {attempt.number} was started after valid attempt {selected.number}; ignored")
            continue
        if attempt.valid:
            selected = attempt
    return selected, violations


def study_status(attempts: Sequence[Attempt], selected: Attempt | None, cap: int = 3) -> str:
    """DECIDED, ALL_ATTEMPTS_REFUSED (cap reached without a valid attempt) or AWAITING_NEXT_ATTEMPT."""
    if selected is not None:
        return "DECIDED"
    within = [a for a in attempts if a.number <= cap]
    return "ALL_ATTEMPTS_REFUSED" if len(within) >= cap else "AWAITING_NEXT_ATTEMPT"


# ----------------------------------------------------------------------------------------------- checks

def flop_matching_problems(rows: Sequence[dict[str, Any]], cfg: dict[str, Any]) -> list[str]:
    """Confirmatory rows whose FLOP-match error exceeds the tolerance of their budget (2% main, 10% secondary)."""
    main, secondary = float(cfg["budget_flops"]), float(cfg["budget_flops"]) * float(cfg["secondary_budget_ratio"])
    problems = []
    for row in rows:
        if row["phase"] != "confirmatory":
            continue
        budget = float(row["budget_flops"])
        tolerance = cfg["flop_tolerance"] if math.isclose(budget, main) else cfg["secondary_tolerance"] if math.isclose(budget, secondary) else None
        if tolerance is None:
            problems.append(f"block {row['block']} {row['family']}: unknown budget {budget}")
        elif row["flop_match_error"] is None or abs(float(row["flop_match_error"])) > tolerance:
            problems.append(f"block {row['block']} {row['family']} batch {row['batch']}: FLOP-match error {row['flop_match_error']} exceeds {tolerance}")
    return problems


def per_block_reference_cv(rows: Sequence[dict[str, Any]], measured: bool = True) -> dict[str, Any]:
    """Reference-kernel CV within each block (the GAI-007 way), the session-wide CV, and their drift ratio.

    The drift ratio is session-wide CV over the median per-block CV (Section 7.3). Descriptive only.
    """
    key = "energy_total_j" if measured else "wall_s"
    reference = [r for r in rows if r["phase"] == "reference" and r[key] is not None]
    blocks = sorted({int(r["block"]) for r in reference})
    per_block = {}
    for block in blocks:
        values = [float(r[key]) for r in reference if int(r["block"]) == block]
        per_block[str(block)] = st.coefficient_of_variation(values) if len(values) > 1 else None
    finite = [v for v in per_block.values() if v is not None]
    session = st.coefficient_of_variation([float(r[key]) for r in reference]) if len(reference) > 1 else None
    median = float(np.median(finite)) if finite else None
    ratio = session / median if session is not None and median not in (None, 0.0) else None
    return {"metric": key, "per_block_cv": per_block, "median_per_block_cv": median, "session_cv": session, "drift_ratio": ratio,
            "blocks_over_limit": sum(1 for v in finite if v > 0.10)}


# ----------------------------------------------------------------------------------------------- estimators

def fold_rank_deficient(data: cal.Dataset, terms: Sequence[str]) -> bool:
    """True if any leave-one-family-out training design has rank below the number of terms (not identifiable)."""
    for group in np.unique(data.groups):
        train = data.groups != group
        x = data.design(terms, train)
        scale = np.abs(x).max(axis=0)
        scale[scale == 0] = 1.0
        if np.linalg.matrix_rank((x / scale) / data.y[train][:, None]) < len(terms):
            return True
    return False


def bonferroni_difference(data: cal.Dataset, baseline: Sequence[str], candidate: Sequence[str], n_boot: int = 10000,
                          seed: int = 20261107, alpha: float = 0.05, m: int = 3) -> dict[str, Any]:
    """Baseline minus candidate held-out MAPE, with Bonferroni-adjusted and unadjusted family-bootstrap intervals.

    Repeats ``calibration.paired_mape_difference`` exactly (same leave-one-family-out predictions, same
    generator, same draw); the adjusted interval takes the alpha/(2m) and 1 - alpha/(2m) quantiles of the
    same bootstrap differences. With alpha 0.05 and m 3 these are 0.00833 and 0.99167 (98.33% interval).
    """
    base = np.abs(cal.leave_one_family_out(data, baseline) - data.y) / data.y * 100
    cand = np.abs(cal.leave_one_family_out(data, candidate) - data.y) / data.y * 100
    groups = np.unique(data.groups)
    per_group = {g: (base[data.groups == g].mean(), cand[data.groups == g].mean()) for g in groups}
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(groups), size=(n_boot, len(groups)))
    table = np.array([per_group[g] for g in groups])
    deltas = table[picks, 0].mean(axis=1) - table[picks, 1].mean(axis=1)
    level = alpha / m
    return {
        "baseline_mape": float(base.mean()), "candidate_mape": float(cand.mean()), "difference": float(base.mean() - cand.mean()),
        "ci_low": float(np.quantile(deltas, 0.025)), "ci_high": float(np.quantile(deltas, 0.975)),
        "ci_low_adjusted": float(np.quantile(deltas, level / 2)), "ci_high_adjusted": float(np.quantile(deltas, 1 - level / 2)),
        "adjusted_level": 1 - level, "families": int(len(groups)), "n_boot": int(n_boot), "seed": int(seed),
        "per_family_difference": {str(g): float(per_group[g][0] - per_group[g][1]) for g in groups},
    }


# ----------------------------------------------------------------------------------------------- labels

def _finite(*values: Any) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


def h1_label(dispersion: dict[str, Any] | None, valid: bool, flop_ok: bool = True, claim: float = 3.0, ci_floor: float = 2.0,
             null: float = 1.5) -> str:
    """H1 decision table of Section 8, applied in order (first condition that holds)."""
    if not valid:
        return rc.INVALID
    if dispersion is None or not flop_ok or not _finite(dispersion.get("estimate"), dispersion.get("ci_low"), dispersion.get("ci_high")):
        return rc.NOT_IDENTIFIABLE
    d, low, high = float(dispersion["estimate"]), float(dispersion["ci_low"]), float(dispersion["ci_high"])
    if d >= claim and low >= ci_floor:
        return rc.SUPPORTED
    if d < null and high < null:
        return rc.EQUIVALENT
    if d < null and high < claim:
        return rc.REFUTED
    return rc.INCONCLUSIVE


def secondary_label(estimate: dict[str, Any] | None, valid: bool, sesoi: float = 5.0) -> tuple[str, bool]:
    """H2/H3/H5 decision table of Section 8 on the 98.33% interval [L, U], in order.

    Returns the label and whether the SUPPORTED condition and the original refutation condition (U < SESOI)
    both held, which is reported as a conflict.
    """
    if not valid:
        return rc.INVALID, False
    if estimate is None or estimate.get("not_identifiable"):
        return rc.NOT_IDENTIFIABLE, False
    d, low, high = estimate.get("difference"), estimate.get("ci_low_adjusted"), estimate.get("ci_high_adjusted")
    if not _finite(d, low, high):
        return rc.NOT_IDENTIFIABLE, False
    conflict = d >= sesoi and low > 0 and high < sesoi
    if d >= sesoi and low > 0:
        return rc.SUPPORTED, conflict
    if -sesoi < low and high < sesoi:
        return rc.EQUIVALENT, False
    if high < sesoi:
        return rc.REFUTED, False
    return rc.INCONCLUSIVE, False


def h4_result(metrics: dict[str, Any] | None, valid: bool, expected_pairs: int = 10) -> dict[str, Any]:
    """H4: count family pairs with |ln(mean ratio)| < 2u, u = combined random + systematic (package budget)."""
    if not valid:
        return {"label": rc.INVALID}
    pairs = (metrics or {}).get("pairwise")
    budget = (metrics or {}).get("uncertainty") or {}
    u = None
    if _finite(budget.get("combined_random_relative"), budget.get("systematic_bound_relative")):
        u = float(budget["combined_random_relative"]) + float(budget["systematic_bound_relative"])
    if not pairs or len(pairs) != expected_pairs or u is None or not all(_finite(p.get("ratio_a_over_b")) and p["ratio_a_over_b"] > 0 for p in pairs):
        return {"label": rc.NOT_IDENTIFIABLE, "u": u, "pairs_total": len(pairs or [])}
    within = [f"{p['a']}/{p['b']}" for p in pairs if abs(math.log(p["ratio_a_over_b"])) < 2 * u]
    return {"label": rc.SUPPORTED if within else rc.REFUTED, "u": u, "pairs_total": len(pairs), "pairs_within": within}


# ----------------------------------------------------------------------------------------------- per attempt

def secondary_estimates(attempt: Attempt, orig_cfg: dict[str, Any], rep_cfg: dict[str, Any]) -> dict[str, Any]:
    """Bonferroni estimates for H2, H3 and H5, or None per hypothesis where the package produced none."""
    analysis = rep_cfg["analysis"]
    hypotheses = (attempt.metrics or {}).get("hypotheses") or {}
    data = None
    if attempt.rows is not None and attempt.metrics and attempt.metrics.get("dispersion") is not None:
        main = [r for r in attempt.rows if r["phase"] == "confirmatory"]
        data = cli.cell_dataset(main, "energy_net_j")
    result: dict[str, Any] = {}
    for name, (baseline, candidate) in SECONDARY_MODELS.items():
        package = (hypotheses.get(name) or {}).get("estimate")
        if data is None or package is None:
            result[name] = None
            continue
        families = len(np.unique(data.groups))
        b_terms, c_terms = cal.MODELS[baseline], cal.MODELS[candidate]
        estimate = bonferroni_difference(data, b_terms, c_terms, analysis["mape_bootstrap"], orig_cfg["seed"], analysis["alpha"],
                                         len(analysis["secondary_family"]))
        estimate["baseline"], estimate["candidate"] = baseline, candidate
        estimate["not_identifiable"] = families < len(orig_cfg["families"]) or fold_rank_deficient(data, b_terms) or fold_rank_deficient(data, c_terms)
        estimate["matches_package_95"] = all(math.isclose(estimate[k], package[k], rel_tol=1e-9, abs_tol=1e-9) for k in ("difference", "ci_low", "ci_high"))
        result[name] = estimate
    return result


def summarize_attempt(attempt: Attempt, orig_cfg: dict[str, Any], rep_cfg: dict[str, Any]) -> dict[str, Any]:
    """Every estimate of one attempt, valid or not (Section 7.3 item 3). Labels are not assigned here."""
    m = attempt.metrics or {}
    quality = m.get("session_quality") or {}
    measured = m.get("energy_source") not in (None, "NOT_MEASURED")
    summary: dict[str, Any] = {
        "attempt": attempt.number, "valid": attempt.valid, "problems": attempt.problems,
        "refusal_reason": (attempt.record or {}).get("refusal_reason"), "gate": (attempt.record or {}).get("gate"),
        "reached_blocks": attempt.rows is not None,
        "dispersion": m.get("dispersion"), "session_reference_cv": quality.get("reference_cv"),
        "median_foreign_cores": quality.get("median_foreign_cores"), "idle_series_w": quality.get("idle_series_w"),
    }
    if attempt.rows is not None:
        summary["reference_cv_by_block"] = per_block_reference_cv(attempt.rows, measured)
        summary["flop_matching_problems"] = flop_matching_problems(attempt.rows, orig_cfg)
        summary["secondary"] = secondary_estimates(attempt, orig_cfg, rep_cfg)
    return summary


def decide(attempts: Sequence[Attempt], orig_cfg: dict[str, Any], rep_cfg: dict[str, Any]) -> dict[str, Any]:
    """The replication verdict: selected attempt, status, one label per hypothesis, and every attempt's estimates."""
    cap = int(rep_cfg["attempts"]["cap"])
    selected, violations = select_attempt(attempts, cap)
    status = study_status(attempts, selected, cap)
    summaries = [summarize_attempt(a, orig_cfg, rep_cfg) for a in attempts]
    labels: dict[str, Any] = {h: None for h in rc.HYPOTHESES}
    conflicts: dict[str, bool] = {}
    h4: dict[str, Any] | None = None
    if status == "ALL_ATTEMPTS_REFUSED":
        labels = {h: rc.INVALID for h in rc.HYPOTHESES}
    elif selected is not None:
        chosen = next(s for a, s in zip(attempts, summaries) if a is selected)
        h1cfg = orig_cfg["h1"]
        labels["H1"] = h1_label(chosen["dispersion"], True, not chosen["flop_matching_problems"], h1cfg["claim"], h1cfg["ci_floor"], h1cfg["null"])
        for name in rc.SECONDARY:
            labels[name], conflicts[name] = secondary_label(chosen["secondary"][name], True, orig_cfg["minimum_effect_mape_points"])
        h4 = h4_result(selected.metrics, True, rep_cfg["analysis"]["h4_pairs"])
        labels["H4"] = h4["label"]
    return {"study": "GAI-001", "status": status, "selected_attempt": None if selected is None else selected.number,
            "labels": labels, "secondary_conflicts": conflicts, "h4": h4, "protocol_violations": violations,
            "attempts": summaries, "label_order": list(rc.LABEL_ORDER)}


def write_report(runs: Path, rep_cfg: dict[str, Any] | None = None, experiment_dir: Path = rc.EXPERIMENT_DIR) -> dict[str, Any]:
    """Write ``replication_verdicts.json`` and ``replication_attempts.csv`` (one line per attempt) into ``runs``."""
    rep_cfg = rep_cfg or rc.load_replication_config()
    rc.check_frozen_inputs(rep_cfg, experiment_dir)
    orig_cfg = rc.load_original_config(experiment_dir)
    report = decide(load_attempts(Path(runs), rep_cfg), orig_cfg, rep_cfg)
    Path(runs).mkdir(parents=True, exist_ok=True)
    (Path(runs) / "replication_verdicts.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8", newline="\n")
    with (Path(runs) / "replication_attempts.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["attempt", "valid", "refusal_reason", "D_J", "ci_low", "ci_high", "session_reference_cv", "median_per_block_cv",
                         "drift_ratio", "median_foreign_cores"])
        for s in report["attempts"]:
            d = s.get("dispersion") or {}
            cv = s.get("reference_cv_by_block") or {}
            writer.writerow([s["attempt"], s["valid"], s["refusal_reason"], d.get("estimate"), d.get("ci_low"), d.get("ci_high"),
                             s.get("session_reference_cv"), cv.get("median_per_block_cv"), cv.get("drift_ratio"), s.get("median_foreign_cores")])
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assign the replication verdicts of GAI-001 JouleLedger.")
    parser.add_argument("--folder", type=Path, default=rc.EXPERIMENT_DIR / "replication" / "runs")
    args = parser.parse_args(argv)
    report = write_report(args.folder)
    print(json.dumps({k: report[k] for k in ("status", "selected_attempt", "labels", "protocol_violations")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
