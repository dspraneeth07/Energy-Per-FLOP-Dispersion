"""Attempt-cap logic, attempt selection, validity reasons, the quiet gate and the launch checks."""
from pathlib import Path

import pytest

import analyze_replication as ar
import gate_wrapper as gw
import rep_common as rc

CFG_SHA = "c" * 64


def write(runs: Path, number: int, valid: bool | None) -> None:
    folder = runs / f"attempt-{number}"
    folder.mkdir(parents=True)
    if valid is not None:
        gw.write_record(folder, {"attempt": number, "valid": valid})


def test_first_attempt_is_allowed(tmp_path):
    assert gw.next_attempt_allowed(tmp_path / "runs") == (True, 1, "allowed")


def test_a_refused_attempt_allows_the_next(tmp_path):
    write(tmp_path, 1, False)
    assert gw.next_attempt_allowed(tmp_path)[:2] == (True, 2)


def test_no_attempt_after_a_valid_one(tmp_path):
    write(tmp_path, 1, False)
    write(tmp_path, 2, True)
    allowed, number, reason = gw.next_attempt_allowed(tmp_path)
    assert not allowed and number == 3 and "valid" in reason


def test_cap_of_three(tmp_path):
    for n in (1, 2, 3):
        write(tmp_path, n, False)
    allowed, number, reason = gw.next_attempt_allowed(tmp_path, cap=3)
    assert not allowed and number == 4 and "cap" in reason


def test_missing_record_blocks_the_next_attempt(tmp_path):
    write(tmp_path, 1, None)
    allowed, _, reason = gw.next_attempt_allowed(tmp_path)
    assert not allowed and "no attempt_record.json" in reason


def test_gap_in_numbering_blocks(tmp_path):
    write(tmp_path, 1, False)
    write(tmp_path, 3, False)
    assert not gw.next_attempt_allowed(tmp_path)[0]


def attempt(number, valid):
    return ar.Attempt(number, Path(f"attempt-{number}"), {}, {}, [], [] if valid else ["refused"])


def test_select_first_valid_and_report_later_attempts():
    selected, violations = ar.select_attempt([attempt(1, False), attempt(2, True), attempt(3, True)])
    assert selected.number == 2
    assert any("after valid attempt 2" in v for v in violations)


def test_attempts_beyond_the_cap_never_count():
    selected, violations = ar.select_attempt([attempt(1, False), attempt(2, False), attempt(3, False), attempt(4, True)], cap=3)
    assert selected is None and any("exceeds the cap" in v for v in violations)


@pytest.mark.parametrize("valid, count, status", [
    ([False, False, False], 3, "ALL_ATTEMPTS_REFUSED"), ([False], 1, "AWAITING_NEXT_ATTEMPT"), ([False, True], 2, "DECIDED"), ([], 0, "AWAITING_NEXT_ATTEMPT"),
])
def test_study_status(valid, count, status):
    attempts = [attempt(i + 1, v) for i, v in enumerate(valid)]
    selected, _ = ar.select_attempt(attempts)
    assert ar.study_status(attempts, selected) == status


def good_record():
    return {"gate": {"passed": True}, "environment": {"passed": True, "problems": []}, "exit_code": 0}


def good_metrics():
    return {"mode": "full", "session_quality": {"valid": True, "reasons": []},
            "provenance": {"config_sha256": CFG_SHA, "raw_data": {"sha256": "r" * 64}}}


def test_a_clean_attempt_has_no_problems():
    assert ar.attempt_problems(good_record(), good_metrics(), CFG_SHA, "r" * 64, CFG_SHA) == []


@pytest.mark.parametrize("change, expected", [
    (lambda r, m: r["gate"].update(passed=False), "quiet gate"),
    (lambda r, m: r["environment"].update(passed=False, problems=["torch 2.0 differs"]), "launch checks failed"),
    (lambda r, m: r.update(exit_code=1), "package exit code 1"),
    (lambda r, m: m.update(mode="smoke"), "not a confirmatory run"),
    (lambda r, m: m["session_quality"].update(valid=False, reasons=["reference-kernel CV 0.16 exceeds 0.1"]), "validity gate: reference-kernel CV"),
    (lambda r, m: m["provenance"].update(config_sha256="d" * 64), "different configuration digest"),
    (lambda r, m: m["provenance"]["raw_data"].update(sha256="x" * 64), "raw window file"),
])
def test_each_refusal_reason(change, expected):
    record, metrics = good_record(), good_metrics()
    change(record, metrics)
    problems = ar.attempt_problems(record, metrics, CFG_SHA, "r" * 64, CFG_SHA)
    assert any(expected in p for p in problems)


def test_a_changed_session_config_copy_is_refused():
    problems = ar.attempt_problems(good_record(), good_metrics(), "e" * 64, "r" * 64, CFG_SHA)
    assert any("session config copy" in p for p in problems)


def test_missing_metrics_and_record():
    assert ar.attempt_problems(None, None, None, None, CFG_SHA) == ["no attempt record"]
    assert "no metrics.json" in ar.attempt_problems(good_record(), None, None, None, CFG_SHA)


def env(passed=True):
    return gw.EnvironmentResult(passed, [] if passed else ["x"], "3.14.6", "2.14.0+cu130", True, None)


@pytest.mark.parametrize("metrics, exit_code, valid", [
    (good_metrics(), 0, True), ({**good_metrics(), "mode": "smoke"}, 0, False), (good_metrics(), 1, False),
    ({**good_metrics(), "session_quality": {"valid": False, "reasons": ["cv"]}}, 0, False), (None, 0, False),
])
def test_attempt_record_validity(metrics, exit_code, valid):
    record = gw.make_attempt_record(1, "s", "f", gw.GateResult(True, 130.0, 3.0, [], 1), env(), exit_code, metrics, None)
    assert record["valid"] is valid
    assert (record["refusal_reason"] is None) is valid


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


def test_quiet_gate_waits_for_browsers_to_close_then_cools_down():
    clock = FakeClock()
    processes = iter([["chrome.exe", "python.exe"], ["python.exe"]])
    loads = iter([5.0, 5.0])
    slept = []

    def sleep(s):
        slept.append(s)
        clock.sleep(s)

    result = gw.wait_for_quiet(list_processes=lambda: next(processes), sample_cpu=lambda s: next(loads), sleep=sleep, clock=clock, log=lambda m: None)
    assert result.passed and result.checks == 2 and slept == [20.0, 120.0]
    assert result.browsers_at_start == []


def test_quiet_gate_threshold_is_strict():
    clock = FakeClock()
    loads = iter([15.0, 14.9])
    result = gw.wait_for_quiet(list_processes=lambda: [], sample_cpu=lambda s: next(loads), sleep=clock.sleep, clock=clock, log=lambda m: None)
    assert result.checks == 2 and result.load_percent_at_start == 14.9


def test_quiet_gate_times_out():
    clock = FakeClock()
    with pytest.raises(gw.GateTimeout):
        gw.wait_for_quiet(max_wait_s=100.0, list_processes=lambda: ["MSEdge.exe"], sample_cpu=lambda s: 1.0, sleep=clock.sleep, clock=clock, log=lambda m: None)


def test_browser_names_are_case_insensitive():
    assert gw.running_browsers(["Chrome.exe", "msedge.exe", "msedge.exe", "code.exe"], ["chrome.exe", "msedge.exe"]) == ["chrome.exe", "msedge.exe"]


@pytest.mark.parametrize("kwargs, expected", [
    ({"python": "3.14.5"}, "Python 3.14.5"),
    ({"torch": "2.14.0"}, "torch 2.14.0 differs"),
    ({"on_ac_power": False}, "battery"),
    ({"expected_replication_sha256": None}, "no registered replication-tree digest"),
    ({"replication_tree_sha256": "b" * 64}, "replication tree digest"),
    ({"frozen_problems": ["config.yaml digest differs"]}, "config.yaml digest"),
])
def test_launch_check_refusals(kwargs, expected):
    rep_cfg = rc.load_replication_config()
    args = {"python": "3.14.6", "torch": "2.14.0+cu130", "on_ac_power": True, "replication_tree_sha256": "a" * 64,
            "expected_replication_sha256": "a" * 64, "frozen_problems": []}
    assert gw.environment_problems(rep_cfg, **args) == []
    args.update(kwargs)
    assert any(expected in p for p in gw.environment_problems(rep_cfg, **args))


def test_unknown_ac_state_is_not_a_refusal():
    rep_cfg = rc.load_replication_config()
    assert gw.environment_problems(rep_cfg, python="3.14.6", torch="2.14.0+cu130", on_ac_power=None, replication_tree_sha256="a",
                                   expected_replication_sha256="a", frozen_problems=[]) == []


@pytest.mark.parametrize("layout", ["monorepo", "unknown"])
def test_launch_is_refused_outside_the_public_repository(layout, tmp_path, monkeypatch):
    message = gw.launch_location_problem(layout)
    assert "run from the public repository" in message and rc.PUBLIC_REPOSITORY_URL in message
    monkeypatch.setattr(rc, "LAYOUT", layout)
    monkeypatch.setattr(gw, "launch_location_problem", lambda layout=layout: rc.layout_refusal(layout))
    with pytest.raises(SystemExit, match="no attempt counted"):
        gw.run_attempt(None, "a" * 64, experiment_dir=tmp_path)
    assert not (tmp_path / "replication").exists()  # no attempt folder: the refusal is not an attempt


def test_launch_location_in_this_layout():
    assert gw.launch_location_problem("public") is None
    if rc.LAYOUT == "public":
        assert gw.launch_location_problem() is None
    else:  # the author's working copy: a real attempt is refused
        assert "run from the public repository" in gw.launch_location_problem()
