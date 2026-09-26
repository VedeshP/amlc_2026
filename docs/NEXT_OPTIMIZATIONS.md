# Next optimizations

Backlog of improvements to implement. Each item: why, what, how we'll know it worked.

---

> **Status (2026-09-26):** items 1 and 2 are implemented in pipeline v2 (`docs/PIPELINE_v2.md`):
> rule baseline = notebook 14 + `ber/rules.py`; normalisation quirks fixed in `ber/normalize.py` v2.
> Still open: full-scale numbers from the Kaggle runs.

## 1. Rule-based baseline (notebook 14, `ber/rules.py`)

**Why.** It gives a floor the ML model must clearly beat, measures how much the model adds, and
documents the "why ML" argument for `Documentation_template.md`.

**Evidence so far (tiny train sample: 3,000 S1, ~40k pool, 10,305 true pairs).**
Share of true pairs that are exactly equal after normalisation:

| column | exact-equal on true pairs |
|---|---|
| `name_core` | 54.9% |
| `name_skel` | 59.1% |
| `addr_norm` | 24.0% |
| `name_skel` AND `addr_norm` | 13.5% |

Exact-match rules scored with `metrics.macro_fbeta`:

| rule: match if equal on (same country) | precision | recall | macro F0.5 |
|---|---|---|---|
| `name_skel` + `addr_norm` | 100% | 13.5% | 0.281 |
| `addr_norm` | 99.9% | 24.0% | 0.406 |
| `name_skel` | 85.8% | 59.1% | 0.748 |

The `name_skel`-only number is inflated. The tiny pool has only 40k records; the full pool has
~10M, where ~40% of names repeat, so its precision will drop sharply at full scale.

**What to build.**
1. Exact rules on full train (valid fold): the three rules above, plus `addr_num` + `name_skel`.
2. Fuzzy rules over the blocking candidates, for example:
   `addr_norm token_set >= T1 and addr_num equal`, or `name_core ratio >= T2 and pool address empty`.
   Grid-search T1/T2 on one fold and score on another.
3. Report all rules next to the XGBoost + expected-F result in one table (same fold, same metric).

**Done when.** The table exists for the full valid fold and is in the methodology document.

---

## 2. Normalisation quirks found while reading `normalize.py`

- [done] Dotted abbreviations are collapsed only in names (`l.l.c. -> llc`), not addresses:
  `C.I.T. Colony -> c i t cly`, while `CIT Colony -> cit cly`. Apply the same rule in `addr_exprs`.
- [done] The stale comment at the end of `addr_exprs` says state/street replacement happens there; it
  happens in `normalize_frame` via `_replace_phrases`.
- State/street maps apply to any token (`Washington Ave -> wa ave`, `North -> n`). Both sides are
  treated the same, so usually harmless; check in error analysis whether it creates look-alikes.
- [done, new] `null`/`none`/`nan` placeholder tokens in addresses; Indian city aliases
  (`calcutta`/`kolkata`, `bengaluru`/`bangalore` …); domain-style names get `name_nosp_*` features.
- `name_skel` drops all digits (`7 eleven` = `11 eleven`); other name features keep them.

Measure each change with `blocking_report` (pair recall / oracle F0.5) before keeping it.
