"""Make the unchanged package (src) and the replication scripts importable, as the original tests do with PYTHONPATH=src."""
import sys
import warnings
from pathlib import Path

REPLICATION = Path(__file__).resolve().parents[1]
EXPERIMENT = REPLICATION.parent
for path in (EXPERIMENT / "src", REPLICATION):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")
