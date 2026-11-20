"""Recompute the preregistration hash: SHA-256 of the frozen block of the preregistration, a separator, and
the configuration it was frozen with (line endings normalised to LF). It must equal the value in metadata.yaml.

    python verify_preregistration.py
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAIRS = [
    ("PREREGISTRATION.md", "config.yaml", "62e6d47662bec2dcfb41d21caf9b381a9111bfc1891c7f2720a710cfddf05927"),
    ("PREREGISTRATION_GPU.md", "config.gpu.yaml", "5f83b7bf47184006df71d30101f4d9608eb22a1e89319b99ce80ec4ff1c43168"),
]


def lf(path):
    return (ROOT / path).read_text(encoding="utf-8").replace("\r\n", "\n")


def digest(prereg, config):
    block = lf(prereg).split("<!-- FROZEN:BEGIN -->")[1].split("<!-- FROZEN:END -->")[0]
    return hashlib.sha256((block + "\n---\n" + lf(config)).encode("utf-8")).hexdigest()


ok = True
for prereg, config, recorded in PAIRS:
    h = digest(prereg, config)
    print(f"{prereg} + {config}: {h} {'matches' if h == recorded else 'DOES NOT MATCH'}")
    ok = ok and h == recorded
sys.exit(0 if ok else 1)
