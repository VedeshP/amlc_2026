"""Build the v4 notebooks (15/17/19 on notebook 18's candidates) from the v3 generators.

Only file names change: candidates_*_v4 (from 18), matching_v4 / blend_v4 / stage2_v4 output folders.
17 v4 also averages every attached cross-encoder (folders named ce_*), so a second model trained
on another account plugs in by attaching its notebook.
"""
import re
from pathlib import Path

from _nbbuild import build

HERE = Path(__file__).parent


def cells_from(generator: str, subs: list) -> list:
    src = (HERE / generator).read_text(encoding="utf-8")
    for a, b in subs:
        assert a in src, (generator, a)
        src = src.replace(a, b)
    ns = {}
    exec(compile(src.replace('build("', 'pass  # build("'), generator, "exec"), {"__name__": "v4", "build": build}, ns)
    return ns["cells"]


# 15 -> 15 v4
build("15_gbdt_v4.ipynb", cells_from("make_15_gbdt_v3.py", [
    ("# 15 · GBDT v3", "# 15 v4 · GBDT on candidates v4 (notebook 18)"),
    ("Attach `10_candidates_train` and `11_candidates_test` (no new blocking).",
     "Attach `18_blocking_addon` and `10_candidates_train` (sample ids)."),
    ('find_artifact(f"candidates_{r}.parquet")', 'find_artifact(f"candidates_{r}_v4.parquet")'),
    ('assert all(paths.values()), "attach 10_candidates_train and 11_candidates_test"',
     'assert all(paths.values()), "attach 18_blocking_addon"'),
    ("TRAIN_S1_FRAC = 1.0", "TRAIN_S1_FRAC = 0.75"),
    ('"matching_v3"', '"matching_v4"'), ('"features_v3"', '"features_v4"'),
    ('MODEL_FILE = "xgb_v3.json"', 'MODEL_FILE = "xgb_v4.json"'), ('"decision_v3.json"', '"decision_v4.json"'),
    ('"pred_valid_v3.parquet"', '"pred_valid_v4.parquet"'), ('"pred_test_v3.parquet"', '"pred_test_v4.parquet"'),
]))

# 17 -> 17 v4 (+ average of all attached cross-encoders)
build("17_blend_v4.ipynb", cells_from("make_17_blend_submit.py", [
    ("# 17 · Cross-encoder", "# 17 v4 · Cross-encoder(s)"),
    ("Attach `15_gbdt_v3`, `16_crossenc_train`, `10_candidates_train`, `11_candidates_test`.",
     "Attach `15_gbdt_v4`, `16_crossenc_train` (+ any second cross-encoder notebook), `18_blocking_addon`, `10_candidates_train`."),
    ('"blend_v3"', '"blend_v4"'),
    ('find_artifact(n) for n in ("pred_valid_v3.parquet", "pred_test_v3.parquet")',
     'find_artifact(n) for n in ("pred_valid_v4.parquet", "pred_test_v4.parquet")'),
    ('ce_dir = next((c.parent for c in find_artifacts("config.json") if c.parent.name == "ce_xlmr"), None)',
     'ce_dirs = sorted({c.parent for c in find_artifacts("config.json") if c.parent.name.startswith("ce_")})\n'
     'ce_dir = ce_dirs[0] if ce_dirs else None'),
    ('assert pv and pt and ce_dir, "attach 15_gbdt_v3 and 16_crossenc_train"\nloaded = CE.load_model(str(ce_dir))',
     'assert pv and pt and ce_dir, "attach 15_gbdt_v4 and 16_crossenc_train"\n'
     'models = [CE.load_model(str(d)) for d in ce_dirs]\nprint("cross-encoders:", ce_dirs)'),
    ('ce_all = [CE.predict(band, loaded)]\nband = band.with_columns',
     'ce_all = [CE.predict(band, m) for m in models]\nband = band.with_columns'),
    ('ce_all = [CE.predict(band, loaded)]\nce = np.mean',
     'ce_all = [CE.predict(band, m) for m in models]\nce = np.mean'),
    ('find_artifact("candidates_test.parquet")', 'find_artifact("candidates_test_v4.parquet")'),
]))

# 19 -> 19 v4
build("19_stage2_v4.ipynb", cells_from("make_19_stage2.py", [
    ("# 19 · Stage 2", "# 19 v4 · Stage 2"),
    ("Attach `15_gbdt_v3`, `16_crossenc_train`, `17_blend_submit`, `10_candidates_train`, `11_candidates_test`.",
     "Attach `15_gbdt_v4`, `16_crossenc_train` (+ second cross-encoder), `17_blend_v4`, `18_blocking_addon`, `10_candidates_train`."),
    ('"stage2_v3"', '"stage2_v4"'),
    ('ce_dir = next((c.parent for c in find_artifacts("config.json") if c.parent.name == "ce_xlmr"), None)',
     'ce_dirs = sorted({c.parent for c in find_artifacts("config.json") if c.parent.name.startswith("ce_")})\nce_dir = ce_dirs[0]'),
    ('ce = CE.predict(band, CE.load_model(str(ce_dir)))',
     'ce = np.mean([CE.predict(band, CE.load_model(str(d))) for d in ce_dirs], axis=0)'),
    ('find_artifact("pred_valid_v3.parquet")', 'find_artifact("pred_valid_v4.parquet")'),
    ('find_artifact("pred_test_v3.parquet")', 'find_artifact("pred_test_v4.parquet")'),
    ('find_artifact("candidates_test.parquet")', 'find_artifact("candidates_test_v4.parquet")'),
]))
print("built 15_gbdt_v4, 17_blend_v4, 19_stage2_v4")
