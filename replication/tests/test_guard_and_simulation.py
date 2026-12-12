"""Config-diff guard, hashing recipe, and the simulator's fidelity to the package's raw-window format and design."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import rep_common as rc
import simulate_attempts as sa
from jouleledger import cli, validation
from jouleledger.measurement import run_confirmatory


def test_registered_digests_match_the_frozen_inputs():
    rep_cfg = rc.load_replication_config()
    assert rc.frozen_input_problems(rep_cfg) == []
    if rc.LAYOUT == "public":  # the canonical run location checks the registered public digests
        assert rc.expected_digests(rep_cfg) is rep_cfg["frozen_digests"]
    else:  # the working copy still matches the original study's digests
        assert rc.expected_digests(rep_cfg) is rep_cfg["original_working_copy_digests"]
    # The two layouts differ in the source tree only; config.yaml is the same file.
    assert rep_cfg["frozen_digests"]["config_yaml"] == rep_cfg["original_working_copy_digests"]["config_yaml"]


def test_layout_is_detected_from_the_files_present(tmp_path):
    pub = tmp_path / "pub"
    (pub / "shared").mkdir(parents=True)
    (pub / "shared" / "energy_ledger.py").write_text("")
    (pub / "src" / "jouleledger").mkdir(parents=True)
    assert rc.detect_layout(pub) == "public"
    mono = tmp_path / "mono"
    exp = mono / "experiments" / rc.STUDY_DIR_IN_MONOREPO
    (exp / "src" / "jouleledger").mkdir(parents=True)
    (mono / "shared").mkdir()
    (mono / "shared" / "energy_ledger.py").write_text("")
    assert rc.detect_layout(exp) == "monorepo"
    other = mono / "experiments" / "another-study"
    (other / "src" / "jouleledger").mkdir(parents=True)
    assert rc.detect_layout(other) == "unknown"
    assert rc.detect_layout(tmp_path / "empty") == "unknown"
    assert rc.LAYOUT in ("public", "monorepo")


@pytest.mark.parametrize("layout", ["monorepo", "unknown"])
def test_layout_refusal_outside_the_public_repository(layout):
    message = rc.layout_refusal(layout)
    assert "run from the public repository" in message and rc.PUBLIC_REPOSITORY_URL in message
    assert rc.layout_refusal("public") is None


def test_each_layout_checks_its_own_digests(tmp_path):
    rep_cfg = rc.load_replication_config()
    assert rc.expected_digests(rep_cfg, "public") is rep_cfg["frozen_digests"]
    assert rc.expected_digests(rep_cfg, "unknown") is rep_cfg["frozen_digests"]
    assert rc.expected_digests(rep_cfg, "monorepo") is rep_cfg["original_working_copy_digests"]
    other = "monorepo" if rc.LAYOUT == "public" else "public"
    problems = rc.frozen_input_problems(rep_cfg, rc.EXPERIMENT_DIR, other)
    assert len(problems) == 1 and "source tree digest" in problems[0]


def test_tree_digest_follows_the_recipe(tmp_path):
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "x.py").write_bytes(b"x = 1\n")
    (tmp_path / "a.txt").write_bytes(b"hello")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "junk.pyc").write_bytes(b"junk")
    h = hashlib.sha256()
    for rel, data in (("a.txt", b"hello"), ("b/x.py", b"x = 1\n")):
        h.update(rel.encode()); h.update(b"\0"); h.update(data); h.update(b"\0")
    assert rc.tree_sha256(tmp_path) == (h.hexdigest(), 2)


def _write_tree(root, eol):
    """A small tree of text files with line ending ``eol`` plus one binary file holding CR LF bytes."""
    (root / "pkg").mkdir(parents=True)
    for rel, lines in (("config.yaml", ["seed: 1", "blocks: 10"]), ("pkg/mod.py", ["x = 1", "", "def f():", "    return x"]),
                       ("notes.txt", ["one", "two"])):
        (root / rel).write_bytes(eol.join(lines).encode("utf-8") + eol.encode("utf-8"))
    (root / "pkg" / "blob.bin").write_bytes(BINARY)


BINARY = b"\x00\x01\r\n\x02\r\n\xff"


def test_digests_do_not_depend_on_line_endings(tmp_path):
    digests = []
    for name, eol in (("as_is", "\n"), ("crlf", "\r\n"), ("lf", "\n")):
        root = tmp_path / name
        _write_tree(root, eol)
        if name == "as_is":  # mixed endings, as a Windows working tree may hold
            (root / "notes.txt").write_bytes(b"one\r\ntwo\n")
        digests.append((rc.tree_sha256(root), rc.sha256_file(root / "config.yaml"), rc.replication_tree_sha256(root)))
    assert digests[0] == digests[1] == digests[2]
    assert digests[0][0][1] == 4


def test_binary_files_with_crlf_bytes_are_not_altered(tmp_path):
    assert rc.normalise_bytes(BINARY) == BINARY
    path = tmp_path / "blob.bin"
    path.write_bytes(BINARY)
    assert rc.sha256_file(path) == hashlib.sha256(BINARY).hexdigest()
    assert rc.sha256_file(path) != hashlib.sha256(BINARY.replace(b"\r\n", b"\n")).hexdigest()
    # Text is normalised; a NUL byte after the first 8,000 bytes still counts as text.
    late_nul = b"a\r\n" * 3000 + b"\0"
    assert rc.normalise_bytes(late_nul) == b"a\n" * 3000 + b"\0"
    assert rc.sha256_bytes(b"a\r\nb\r\n") == hashlib.sha256(b"a\nb\n").hexdigest()


def test_replication_tree_digest_skips_runs_and_smoke(tmp_path):
    (tmp_path / "keep.py").write_text("a")
    before = rc.replication_tree_sha256(tmp_path)
    for name in ("runs", "_smoke", ".pytest_cache"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "f").write_text("b")
    assert rc.replication_tree_sha256(tmp_path) == before


@pytest.fixture()
def experiment_copy(tmp_path):
    shutil.copyfile(rc.EXPERIMENT_DIR / "config.yaml", tmp_path / "config.yaml")
    shutil.copytree(rc.SOURCE_DIR, tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    return tmp_path


def test_guard_passes_on_an_exact_copy(experiment_copy):
    assert rc.frozen_input_problems(rc.load_replication_config(), experiment_copy) == []


def test_guard_refuses_an_edited_config(experiment_copy):
    path = experiment_copy / "config.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace("blocks: 10", "blocks: 12"), encoding="utf-8", newline="\n")
    problems = rc.frozen_input_problems(rc.load_replication_config(), experiment_copy)
    assert any("config.yaml digest" in p for p in problems) and any(p.startswith("blocks:") for p in problems)
    with pytest.raises(rc.GuardError):
        rc.check_frozen_inputs(rc.load_replication_config(), experiment_copy)


def test_guard_refuses_an_edited_source_file(experiment_copy):
    target = experiment_copy / "src" / "jouleledger" / "statistics.py"
    target.write_bytes(target.read_bytes() + b"\n")
    assert any("source tree digest" in p for p in rc.frozen_input_problems(rc.load_replication_config(), experiment_copy))


def test_mirror_differences_are_found_in_nested_keys():
    assert rc.mirror_differences({"h1": {"claim": 3.0, "null": 1.4}, "seed": 1}, {"h1": {"claim": 3.0, "null": 1.5}, "seed": 1}) == \
        ["h1.null: replication config has 1.4, config.yaml has 1.5"]
    assert rc.mirror_differences({"new_key": 1}, {}) == ["new_key: missing from config.yaml"]


@pytest.fixture(scope="module")
def cfg():
    return rc.load_original_config()


@pytest.fixture(scope="module")
def rows(cfg):
    return sa.simulate_rows(sa.AttemptPlan(target_dispersion=10.0, family_power_w={"W4_embedding": 2.0}, seed=5), cfg)


def test_rows_have_the_package_fields_and_pass_its_row_check(rows):
    assert all(list(r) == cli.RAW_FIELDS for r in rows)
    validation.validate_rows(rows)


def test_rows_round_trip_through_the_package_raw_format(rows, tmp_path):
    path = tmp_path / "raw_power.csv.gz"
    cli.write_raw(rows, path)
    back = cli.read_raw(path)
    assert len(back) == len(rows)
    for a, b in zip(rows, back):
        for key in ("block", "order", "family", "batch", "flops", "energy_net_j"):
            assert (a[key] == b[key]) or (a[key] is not None and b[key] is not None and np.isclose(float(a[key]), float(b[key])))


class RecordingSession:
    """Stands in for measurement.Session to capture the package's own block order without measuring."""

    def __init__(self):
        self.calls = []

    def record_idle(self, seconds, phase, block):
        self.calls.append((phase, block, -1, "IDLE"))

    def reference(self, seconds, block, kernel):
        self.calls.append(("reference", block, -1, "REF"))

    def run(self, cell, phase, block, order):
        self.calls.append((phase, block, order, f"{cell.spec.family}|{cell.spec.batch}|{cell.budget}"))


def test_simulated_order_equals_the_package_order(cfg, rows):
    session = RecordingSession()
    run_confirmatory(session, cfg, cfg["seed"])
    package = [c for c in session.calls if c[0] in ("confirmatory", "reference", "idle_pre", "idle_post")]
    simulated = [(r["phase"], r["block"], r["order"], r["family"] if r["phase"] != "confirmatory" else f"{r['family']}|{r['batch']}|{r['budget_flops']}")
                 for r in rows if r["phase"] in ("confirmatory", "reference", "idle_pre", "idle_post")]
    assert simulated == package


def test_planted_dispersion_is_recovered_exactly(cfg, rows):
    primary = [r for r in rows if r["phase"] == "confirmatory" and r["batch"] == cfg["primary_batch"] and r["budget_flops"] == cfg["budget_flops"]]
    table = cli.block_matrix(primary, "energy_per_flop", cfg["panel_families"])
    means = table.mean(axis=0)
    assert means.max() / means.min() == pytest.approx(10.0, rel=1e-9)


def test_antithetic_noise_has_exact_mean():
    m = sa._antithetic(10, 0.6, np.random.default_rng(0))
    assert m.mean() == pytest.approx(1.0, abs=1e-15) and m.min() > 0


def test_simulated_attempt_folder_has_the_real_layout(tmp_path):
    out = sa.write_attempt(tmp_path, 1, sa.AttemptPlan(target_dispersion=10.0, family_power_w={"W4_embedding": 2.0}))
    for name in ("attempt_record.json", "metrics.json", "config.yaml", "figures/raw_power.csv.gz"):
        assert (out / name).is_file()
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["provenance"]["raw_data"]["sha256"] == validation.sha256_file(out / "figures" / "raw_power.csv.gz")
    assert rc.sha256_file(out / "config.yaml") == rc.expected_digests(rc.load_replication_config())["config_yaml"]
    assert json.loads((out / "attempt_record.json").read_text(encoding="utf-8"))["valid"] is True


def test_verify_command_reports_no_mismatch(capsys):
    assert rc.main(["--verify"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["layout"] == rc.LAYOUT and out["mismatches"] == []
    assert (out["launch_refusal"] is None) == (rc.LAYOUT == "public")
