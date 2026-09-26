"""Tiny helper to author notebooks as python lists of cells (kept in repo for regeneration)."""
import nbformat as nbf


def build(path, cells):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out = []
    for kind, src in cells:
        src = src.strip("\n")
        out.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    nb.cells = out
    nbf.write(nb, path)


# Works both locally (repo layout) and on Kaggle (code + data attached as datasets).
SETUP = r'''
import sys, os, time
from pathlib import Path
if Path("/kaggle/input").exists():
    !pip install -q "polars>=1.30" anyascii sparse_dot_topn rapidfuzz
    # the first cell (inserted by tools/kaggle_run.py) writes the package here
    SRC = Path("/kaggle/working/ber_src")
else:
    SRC = Path.cwd().parent / "code" / "business_entity_resolution" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
pl.Config.set_fmt_str_lengths(90); pl.Config.set_tbl_rows(40); pl.Config.set_tbl_width_chars(220)
def sample(df, n, seed=0):
    """df.sample that never asks for more rows than exist."""
    return df.sample(min(n, df.height), seed=seed)
from ber.config import DATA_DIR, ARTIFACTS_DIR, OUTPUT_DIR, ON_KAGGLE
print("code:", SRC, "| data:", DATA_DIR, "| artifacts:", ARTIFACTS_DIR, "| kaggle:", ON_KAGGLE)
'''
