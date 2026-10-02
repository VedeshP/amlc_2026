"""Push a local notebook to Kaggle (with our code embedded), run it, pull its outputs back.

    python tools/kaggle_run.py notebooks/03_blocking.ipynb --no-wait     # push & start run
    python tools/kaggle_run.py notebooks/04_matching.ipynb --no-wait --sources 03_blocking
    python tools/kaggle_run.py --status 03_blocking
    python tools/kaggle_run.py --fetch 03_blocking                        # -> kaggle_runs/03_blocking/
    python tools/kaggle_run.py notebooks/01_eda.ipynb --cpu               # push, wait, fetch
    python tools/kaggle_run.py notebooks/12_train.ipynb --no-wait --sources alice:10_candidates_train
                                                   # attach a teammate's notebook output (shared with you)

No code dataset is needed: at push time the whole `ber` package
(code/business_entity_resolution/src/ber/*.py) is written into an extra first cell of the
uploaded copy, and that cell recreates the package under /kaggle/working/ber_src. The local
.ipynb is never modified. The only dataset attached is the competition data named in
tools/kaggle_config.json (created manually on kaggle.com).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "tools" / "kaggle_config.json").read_text())
# a second account: BER_KAGGLE_USER=<name> + KAGGLE_CONFIG_DIR=<folder with its kaggle.json>
USER = os.environ.get("BER_KAGGLE_USER", CFG["user"])
# repo layout: <root>/code/business_entity_resolution/src/ber ; submission-zip layout: <src>/tools + <src>/ber
PKG = ROOT if (ROOT / "ber").is_dir() else ROOT / "code" / "business_entity_resolution" / "src"
BUILD = ROOT / "kaggle_build"
RUNS = ROOT / "kaggle_runs"


def sh(*args, check=True):
    print("$", " ".join(args), flush=True)
    # UTF-8 mode: the kaggle CLI writes logs/notebooks with the default encoding, which on
    # Windows (cp1252) fails on Devanagari/Tamil text in our outputs
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    out = (r.stdout or "") + (r.stderr or "")
    print(out.strip(), flush=True)
    if check and r.returncode != 0:
        sys.exit(r.returncode)
    return out


def slug(name):
    return "amlc-" + name.replace("_", "-").lower()


def code_cell() -> str:
    files = {str(p.relative_to(PKG)).replace("\\", "/"): p.read_text(encoding="utf-8")
             for p in sorted(PKG.rglob("*.py")) if "__pycache__" not in p.parts}
    return (
        "# [auto-inserted by tools/kaggle_run.py] recreates the `ber` package from\n"
        "# code/business_entity_resolution/src - collapse this cell\n"
        "import pathlib\n"
        f"_BER_FILES = {files!r}\n"
        "_root = pathlib.Path('/kaggle/working/ber_src')\n"
        "for _rel, _txt in _BER_FILES.items():\n"
        "    _p = _root / _rel\n"
        "    _p.parent.mkdir(parents=True, exist_ok=True)\n"
        "    _p.write_text(_txt, encoding='utf-8')\n"
        "print('ber package written:', len(_BER_FILES), 'files')\n"
    )


def source_ref(s: str) -> str:
    """'10_candidates_train' -> '<you>/amlc-10-candidates-train';
    'teammate:10_candidates_train' -> 'teammate/amlc-10-candidates-train' (their notebook, shared with you)."""
    owner, _, name = s.rpartition(":")
    return f"{owner or USER}/{slug(name)}"


def build(nb_path: Path, gpu=True, internet=True, sources=()) -> Path:
    name = nb_path.stem
    d = BUILD / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    nb = nbformat.read(nb_path, as_version=4)
    nb.cells.insert(0, nbformat.v4.new_code_cell(code_cell()))
    nbformat.write(nb, d / nb_path.name)
    meta = {
        "id": f"{USER}/{slug(name)}", "title": slug(name), "code_file": nb_path.name,
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": gpu, "enable_internet": internet,
        "dataset_sources": [CFG["data_dataset"]], "competition_sources": [],
        "kernel_sources": [source_ref(s) for s in sources],
    }
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return d


def push(nb_path: Path, gpu=True, sources=()):
    d = build(nb_path, gpu=gpu, sources=sources)
    sh("kaggle", "kernels", "push", "-p", str(d))
    return nb_path.stem


def status(name):
    return sh("kaggle", "kernels", "status", f"{USER}/{slug(name)}", check=False)


def wait(name, poll=60):
    while True:
        s = status(name).lower()
        if "complete" in s or "error" in s or "cancel" in s:
            return s
        time.sleep(poll)


def fetch(name):
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    sh("kaggle", "kernels", "output", f"{USER}/{slug(name)}", "-p", str(out), "-o", check=False)
    print("outputs ->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook", nargs="?")
    ap.add_argument("--cpu", action="store_true", help="run without GPU")
    ap.add_argument("--no-wait", action="store_true", help="push and return immediately")
    ap.add_argument("--sources", nargs="*", default=[],
                    help="earlier notebooks whose /kaggle/working output to attach, e.g. 03_blocking "
                         "or owner:03_blocking for a teammate's notebook")
    ap.add_argument("--build-only", action="store_true", help="write kaggle_build/<name>/ but do not push")
    ap.add_argument("--status")
    ap.add_argument("--fetch")
    a = ap.parse_args()
    if a.status:
        status(a.status); sys.exit()
    if a.fetch:
        fetch(a.fetch); sys.exit()
    if not a.notebook:
        ap.error("notebook path required")
    nb = Path(a.notebook)
    if a.build_only:
        print("built", build(nb, gpu=not a.cpu, sources=a.sources)); sys.exit()
    name = push(nb, gpu=not a.cpu, sources=a.sources)
    if not a.no_wait:
        print(wait(name))
        fetch(name)
