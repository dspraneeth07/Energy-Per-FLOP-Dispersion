"""Shared constants and helpers for the GAI-001 JouleLedger replication.

Nothing in this module measures anything. It holds the six outcome labels, the hashing recipe of the
replication preregistration (Section 11), the loading of the replication configuration, the detection of
the layout the code runs in, and the guard that refuses to go on when the frozen original configuration
or source tree has changed.

Run from the experiment root (the root of the public repository)::

    python replication/rep_common.py            # print the digests of this layout and of the replication tree
    python replication/rep_common.py --verify   # run the guard; exit 1 on any mismatch

The original package ``jouleledger`` (under ``src``) and ``config.yaml`` are used unchanged.

Two layouts are recognised from the files present, never from a folder name:

``public``
    The public repository https://github.com/dspraneeth07/Energy-Per-FLOP-Dispersion, the canonical run
    location. The repository root is the experiment root: ``src/jouleledger`` and ``shared/`` sit directly
    below it. The guard checks the digests under ``frozen_digests`` in ``config.replication.yaml``.
``monorepo``
    The author's working copy, where the experiment folder sits two levels below the repository root and
    ``shared/`` is at that root. The guard checks the original working copy's digests under
    ``original_working_copy_digests``, so the tests and the dry run still verify that copy, but
    :func:`layout_refusal` makes the gate wrapper refuse a real attempt there.

Any other arrangement is ``unknown``; the guard then checks the public digests and the gate wrapper refuses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import yaml

REPLICATION_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = REPLICATION_DIR.parent
SOURCE_DIR = EXPERIMENT_DIR / "src"
# The unchanged package is imported from ``src`` in both layouts, as the original tests do with PYTHONPATH=src.
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))
REPLICATION_CONFIG = REPLICATION_DIR / "config.replication.yaml"
PUBLIC_REPOSITORY_URL = "https://github.com/dspraneeth07/Energy-Per-FLOP-Dispersion"
STUDY_DIR_IN_MONOREPO = "Atlas-AGIL-I-GAI-001-joule-ledger"


def detect_layout(experiment_dir: Path) -> str:
    """``public``, ``monorepo`` or ``unknown``, from where ``shared/energy_ledger.py`` and ``jouleledger`` are found."""
    root = Path(experiment_dir)
    if not (root / "src" / "jouleledger").is_dir():
        return "unknown"
    if (root / "shared" / "energy_ledger.py").is_file():
        return "public"
    repo = root.parents[1] if len(root.parents) > 1 else root
    if (repo / "shared" / "energy_ledger.py").is_file() and (repo / "experiments" / STUDY_DIR_IN_MONOREPO).resolve() == root.resolve():
        return "monorepo"
    return "unknown"


LAYOUT = detect_layout(EXPERIMENT_DIR)


def layout_refusal(layout: str = LAYOUT) -> str | None:
    """None in the public repository; otherwise the reason a real attempt is refused."""
    if layout == "public":
        return None
    return (f"layout '{layout}': run from the public repository {PUBLIC_REPOSITORY_URL} "
            "(a real attempt is launched only from its root)")

# The six outcome labels, in the order in which they are assigned (decision D7 of the preregistration).
INVALID = "INVALID EXPERIMENT"
NOT_IDENTIFIABLE = "NOT IDENTIFIABLE"
SUPPORTED = "SUPPORTED"
EQUIVALENT = "EQUIVALENT WITHIN BOUNDS"
REFUTED = "REFUTED"
INCONCLUSIVE = "INCONCLUSIVE"
LABEL_ORDER: tuple[str, ...] = (INVALID, NOT_IDENTIFIABLE, SUPPORTED, EQUIVALENT, REFUTED, INCONCLUSIVE)

HYPOTHESES: tuple[str, ...] = ("H1", "H2", "H3", "H4", "H5")
SECONDARY: tuple[str, ...] = ("H2", "H3", "H5")

# Paths never included in the replication tree digest: caches, the temporary smoke folder, and the
# attempt outputs that the replication itself will write after freezing.
TREE_EXCLUDED_PARTS = frozenset({"__pycache__", ".pytest_cache", "_smoke", "runs"})


# A file whose first BINARY_SNIFF_BYTES bytes hold no NUL byte is text; its CR LF pairs become LF before hashing.
BINARY_SNIFF_BYTES = 8000


def normalise_bytes(data: bytes) -> bytes:
    """The bytes that are hashed: text has every CR LF replaced by LF, binary data is returned unchanged.

    Text files are hashed with CR LF normalised to LF, as the original package's own freeze check does,
    so digests verify identically on every platform.
    """
    if b"\0" in data[:BINARY_SNIFF_BYTES]:
        return data
    return data.replace(b"\r\n", b"\n")


def sha256_bytes(data: bytes) -> str:
    """SHA-256 hex digest of the normalised bytes (see :func:`normalise_bytes`)."""
    return hashlib.sha256(normalise_bytes(data)).hexdigest()


def sha256_file(path: Path) -> str:
    """SHA-256 of a file's normalised bytes (text CR LF read as LF; binary unchanged)."""
    return sha256_bytes(Path(path).read_bytes())


def tree_files(root: Path, excluded_parts: Iterable[str] = ("__pycache__",)) -> list[Path]:
    """Every file under ``root``, recursively, sorted by POSIX relative path, skipping excluded components."""
    root = Path(root)
    excluded = frozenset(excluded_parts)
    files = [p for p in root.rglob("*") if p.is_file() and not excluded.intersection(p.relative_to(root).parts)]
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def tree_sha256(root: Path, excluded_parts: Iterable[str] = ("__pycache__",)) -> tuple[str, int]:
    """The preregistration's tree digest and the number of files hashed.

    For each file in sorted POSIX relative-path order, one SHA-256 is fed the UTF-8 relative path, a zero
    byte, the file's normalised bytes (:func:`normalise_bytes`) and a zero byte.
    """
    root = Path(root)
    digest = hashlib.sha256()
    files = tree_files(root, excluded_parts)
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(normalise_bytes(path.read_bytes()))
        digest.update(b"\0")
    return digest.hexdigest(), len(files)


def replication_tree_sha256(root: Path = REPLICATION_DIR) -> tuple[str, int]:
    """Digest of the replication folder, excluding caches, ``_smoke`` and ``runs``."""
    return tree_sha256(root, TREE_EXCLUDED_PARTS)


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML mapping."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a mapping")
    return data


def load_replication_config(path: Path = REPLICATION_CONFIG) -> dict[str, Any]:
    """The replication settings (gates, attempt cap, frozen digests, analysis constants)."""
    return load_yaml(path)


def load_original_config(experiment_dir: Path = EXPERIMENT_DIR) -> dict[str, Any]:
    """The original, frozen ``config.yaml``, read unchanged."""
    return load_yaml(Path(experiment_dir) / "config.yaml")


class GuardError(RuntimeError):
    """A frozen input differs from its registered value."""


def mirror_differences(mirrors: dict[str, Any], original: dict[str, Any], prefix: str = "") -> list[str]:
    """Keys whose value in the replication config differs from the frozen ``config.yaml``.

    The replication config repeats ("mirrors") the original values it relies on, so a reader can see
    them in one place. Any difference means somebody edited one side; the guard then refuses.
    """
    problems: list[str] = []
    for key, value in mirrors.items():
        name = f"{prefix}{key}"
        if key not in original:
            problems.append(f"{name}: missing from config.yaml")
        elif isinstance(value, dict) and isinstance(original[key], dict):
            problems += mirror_differences(value, original[key], name + ".")
        elif value != original[key]:
            problems.append(f"{name}: replication config has {value!r}, config.yaml has {original[key]!r}")
    return problems


def expected_digests(rep_cfg: dict[str, Any], layout: str = LAYOUT) -> dict[str, str]:
    """The digests the guard checks in ``layout``: the original working copy's in the ``monorepo`` layout,
    otherwise the public repository's registered ``frozen_digests``."""
    return rep_cfg["original_working_copy_digests"] if layout == "monorepo" else rep_cfg["frozen_digests"]


def frozen_input_problems(rep_cfg: dict[str, Any], experiment_dir: Path = EXPERIMENT_DIR, layout: str = LAYOUT) -> list[str]:
    """Config-diff guard: compares config.yaml and the source tree with the digests of ``layout``
    (:func:`expected_digests`), and the mirrored analysis constants with config.yaml. An empty list means
    every check passed."""
    experiment_dir = Path(experiment_dir)
    frozen = expected_digests(rep_cfg, layout)
    problems: list[str] = []
    config_digest = sha256_file(experiment_dir / "config.yaml")
    if config_digest != frozen["config_yaml"]:
        problems.append(f"config.yaml digest {config_digest} differs from the registered {frozen['config_yaml']}")
    source_digest, count = tree_sha256(experiment_dir / "src")
    if source_digest != frozen["source_tree"]:
        problems.append(f"source tree digest {source_digest} ({count} files) differs from the registered {frozen['source_tree']}")
    original = load_original_config(experiment_dir)
    problems += mirror_differences(rep_cfg["analysis"]["mirrors"], original)
    return problems


def check_frozen_inputs(rep_cfg: dict[str, Any], experiment_dir: Path = EXPERIMENT_DIR) -> None:
    """Raise :class:`GuardError` when any frozen input differs."""
    problems = frozen_input_problems(rep_cfg, experiment_dir)
    if problems:
        raise GuardError("; ".join(problems))


def main(argv: list[str] | None = None) -> int:
    """Print the digests of this layout, or with ``--verify`` run the guard and report its problems."""
    parser = argparse.ArgumentParser(prog="replication/rep_common.py")
    parser.add_argument("--verify", action="store_true", help="run the guard on config.yaml, src and the mirrored constants")
    args = parser.parse_args(argv)
    rep_cfg = load_replication_config()
    if args.verify:
        problems = frozen_input_problems(rep_cfg)
        print(json.dumps({"layout": LAYOUT, "launch_refusal": layout_refusal(), "mismatches": problems}, indent=1))
        return 1 if problems else 0
    source, count = tree_sha256(EXPERIMENT_DIR / "src")
    tree, files = replication_tree_sha256()
    print(json.dumps({"layout": LAYOUT, "config.yaml": sha256_file(EXPERIMENT_DIR / "config.yaml"),
                      f"src/ ({count} files)": source, f"replication/ (tree, {files} files)": tree}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
