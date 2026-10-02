"""Assemble the final submission archive exactly as the organisers' README specifies.

    <team_name>_submission.zip
    ├── output/matching_results.tsv, output/candidate_pairs.tsv
    ├── code/business_entity_resolution/{src/, README.md, requirements.txt}
    └── Documentation_template.md

    python tools/make_submission_zip.py --team "Jo Aapki Iccha" \
        --matching matching_results_v5.tsv --candidates candidate_pairs.tsv
"""
import argparse
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code" / "business_entity_resolution"


def code_files():
    """(source path, path inside the zip) for everything under code/business_entity_resolution/."""
    base = "code/business_entity_resolution"
    yield CODE / "README.md", f"{base}/README.md"
    yield CODE / "requirements.txt", f"{base}/requirements.txt"
    for p in sorted((CODE / "src" / "ber").glob("*.py")):
        yield p, f"{base}/src/ber/{p.name}"
    nb = ROOT / "notebooks"
    for p in sorted(nb.glob("*.ipynb")) + sorted(nb.glob("make_*.py")) + [nb / "_nbbuild.py"]:
        yield p, f"{base}/src/notebooks/{p.name}"
    for name in ("kaggle_run.py", "kaggle_config.json"):
        yield ROOT / "tools" / name, f"{base}/src/tools/{name}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", required=True)
    ap.add_argument("--matching", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--doc", default=str(ROOT / "Documentation_template.md"))
    ap.add_argument("--out-dir", default=str(ROOT))
    a = ap.parse_args()

    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", a.team.strip()).strip("_")
    out = Path(a.out_dir) / f"{safe}_submission.zip"
    entries = [(Path(a.matching), "output/matching_results.tsv"),
               (Path(a.candidates), "output/candidate_pairs.tsv"),
               *code_files(),
               (Path(a.doc), "Documentation_template.md")]
    missing = [str(s) for s, _ in entries if not s.exists()]
    if missing:
        raise SystemExit(f"missing files: {missing}")
    if "[Your Team Name]" in Path(a.doc).read_text(encoding="utf-8"):
        raise SystemExit("Documentation_template.md still has the team-name placeholder")

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for src, arc in entries:
            z.write(src, arc)
            print(f"  + {arc}")
    with zipfile.ZipFile(out) as z:
        bad = z.testzip()
        n = len(z.namelist())
    print(f"\n{out}  ({out.stat().st_size / 1e6:.0f} MB, {n} files, CRC check: {'OK' if bad is None else 'FAILED on ' + bad})")


if __name__ == "__main__":
    main()
