"""Paths and global constants.

Resolution order for each path: env var > Kaggle auto-detection > local repo layout.
"""
import os
from pathlib import Path

ON_KAGGLE = Path("/kaggle/input").exists()


if ON_KAGGLE:
    # files are located by name under this root (ber.io.find_data_file), so any
    # dataset slug / folder layout works
    _default_data = Path("/kaggle/input")
    _default_art = Path("/kaggle/working/artifacts")
    _default_out = Path("/kaggle/working/output")
else:
    REPO_ROOT = Path(__file__).resolve().parents[4]
    _default_data = REPO_ROOT / "student_resource" / "dataset"
    _default_art = REPO_ROOT / "artifacts"
    _default_out = REPO_ROOT / "output"

DATA_DIR = Path(os.environ.get("BER_DATA_DIR", _default_data))
ARTIFACTS_DIR = Path(os.environ.get("BER_ARTIFACTS_DIR", _default_art))
OUTPUT_DIR = Path(os.environ.get("BER_OUTPUT_DIR", _default_out))

SOURCES = ("source1", "source2", "source3")
POOL_SOURCES = ("S2", "S3")

BETA = 0.5
SEED = 42
N_FOLDS = 5

for _d in (ARTIFACTS_DIR, OUTPUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
