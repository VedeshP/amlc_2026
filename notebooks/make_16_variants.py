"""Extra cross-encoders for the blend (run on a second Kaggle account). 17/19 v4 average every
attached model folder whose name starts with 'ce_'."""
from _nbbuild import build
import make_16_crossenc_train as base


def variant(title, subs):
    cells = []
    for kind, src in base.cells:
        for a, b in subs:
            src = src.replace(a, b)
        cells.append((kind, src))
    cells[0] = ("md", title + "\n\n" + cells[0][1])
    return cells


build("16b_crossenc_large.ipynb", variant("**Variant 16b: xlm-roberta-large (MIT, 560M), smaller sample, 2.5 h budget.**", [
    ('MODEL_NAME = "FacebookAI/xlm-roberta-base"', 'MODEL_NAME = "FacebookAI/xlm-roberta-large"'),
    ("N_S1_TRAIN = 120_000", "N_S1_TRAIN = 45_000"),
    ("EPOCHS, BATCH, LR, MAX_LEN = 1, 64, 3e-5, 96", "EPOCHS, BATCH, LR, MAX_LEN = 1, 32, 1.5e-5, 96"),
    ("TIME_BUDGET_H = 3.0", "TIME_BUDGET_H = 2.5"),
    ("SEED = 1", "SEED = 11"),
    ('OUT = ARTIFACTS_DIR / "ce_xlmr"', 'OUT = ARTIFACTS_DIR / "ce_xlmr_large"'),
]))
build("16c_crossenc_base2.ipynb", variant("**Variant 16c: xlm-roberta-base on a different 150k-S1 sample.**", [
    ("N_S1_TRAIN = 120_000", "N_S1_TRAIN = 150_000"),
    ("SEED = 1", "SEED = 23"),
    ("TIME_BUDGET_H = 3.0", "TIME_BUDGET_H = 2.5"),
    ('OUT = ARTIFACTS_DIR / "ce_xlmr"', 'OUT = ARTIFACTS_DIR / "ce_xlmr_b2"'),
]))
print("built 16b, 16c")
