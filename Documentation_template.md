# ML Challenge 2026: Business Entity Resolution Solution Template

**Team Name:** Jo Aapki Iccha  
**Team Members:** Harshal Sharma, Vedesh Pandya, Anuj Sharma, Jayneel Mahival  
**Submission Date:** 2026-10-02

---

## 1. Executive Summary

A multi-stage entity-resolution pipeline: rule-based normalisation, a bank of TF-IDF nearest-neighbour blockers
run on GPU (including blockers restricted to small pool slices such as empty-address or native-script records), an
XGBoost pair classifier with ~130 similarity, frequency and "decoy" features, two fine-tuned multilingual
cross-encoders (xlm-roberta-base, MIT) that re-read the uncertain ~3% of pairs as raw text, and a LightGBM stacker
that combines both. Decisions enforce "each Source 2/3 record belongs to at most one Source 1 entity" and use
source-specific thresholds tuned for macro F0.5 on a validation set re-weighted to the test country mix. A final
"rescue" step adds India matches found by an extra short-address blocker and confirmed by the cross-encoder.
Validation macro F0.5: **0.9852** (0.9843 re-weighted to the test country mix); leaderboard **0.9805**.

---

## 2. Methodology

### 2.1 Problem Analysis

Findings from the training data (2.2M S1, 10.3M S2+S3 records) that shaped the solution:

| Finding | Consequence |
|---|---|
| 10¹³ possible pairs; country agrees on 100% of true pairs | blocking inside (country, source) |
| mean 3.5 matches per S1, 5.6% singletons; a perfect top-1 matcher scores only 0.696 | predict several matches per S1; an empty list must be possible |
| every S2/S3 record belongs to **at most one** S1 | exclusive assignment in the decision step |
| names come from a small vocabulary (~40% repeat) | the address is the main identity signal; name frequency matters |
| **26% of pool records belong to no S1: decoys** = copies of a business with one edit (legal suffix added/changed, house number changed, a word added) | features that keep the legal form and measure house-number distance instead of discarding them |
| true matches carry typos, abbreviations, reordering, transliteration into Indic scripts, truncated addresses, and even full renames to invented words at the same address | multilingual cross-encoder; "invented word" feature |
| **97.8% of empty-address India pool records belong to some S1**; when several S1s share the name, the legal form often identifies the owner | name + legal-form uniqueness features |
| pairs whose normalised name and address are both identical are true 99.98% of the time | strong exact-match features |
| no leakage: matched records have random IDs and row positions (correlation ≈ 0.0001) | – |
| test adds France (15% of test, unseen): pool addresses name the département ("Gironde"), S1 the region ("Nouvelle-Aquitaine"); "N°"/"No" only in the pool | France-specific normalisation, no country feature in the model |

### 2.2 Solution Strategy

**Approach Type:** Blocking + GBDT classifier + transformer cross-encoders + stacking (hybrid)  
**Core Innovation:** (1) targeted blockers on small pool slices (empty-address, native-script, short-address
records) that recover matches a full-pool top-k misses at a fraction of the cost; (2) "decoy-aware" features
derived from the data's generating patterns (legal-form agreement, name/address frequency over the whole split,
invented-word renames, house-number distance); (3) cross-encoders applied only to the uncertain band and stacked
with the pair features, so the model learns when to trust the text model.

---

## 3. Candidate Generation (Blocking)

- **Normalisation** (`ber/normalize.py`): offline transliteration (anyascii), lowercasing, removal of noise ids /
  phone numbers / web suffixes, dotted and single-letter abbreviations merged (`C.I.T.` → `cit`), legal suffixes
  removed into `name_core`, a consonant skeleton `name_skel` (robust to transliteration vowels), street words /
  US and Indian states / Indian city aliases canonicalised, placeholder tokens (`null`) dropped, French
  département/region names mapped to one code.
- **Blocking keys used** (TF-IDF cosine, exact top-k on GPU per country and pool source):

  | Blocker | Text | Pool slice | Top-k |
  |---|---|---|---|
  | `nameaddr_char` | name_core + address, char 3-grams | all | 10 |
  | `addr_word` | address words | all | 5 |
  | `name_char` | name_core char 3-grams | all | 3 |
  | `noaddr_name_char` / `noaddr_name_skel` | name / skeleton | empty-address records | 3 / 3 |
  | `native_skeladdr` | skeleton + address | native-script names | 3 |
  | `native_skelnum` | skeleton + address numbers | native-script names | 5 |

- **Rescue blocker (India):** TF-IDF name + address among pool records with short addresses (≤ 8 words), top 5;
  its new pairs are scored only by the cross-encoder (see §4).
- **Candidate pairs generated:** 86,044,441 for the test set (82,282,265 from the main blockers + 3,762,176 from the
  rescue blocker; ~49.7 per S1), in `output/candidate_pairs.tsv`.
- **How you ensured true matches were not lost:** every blocker was measured on a labelled validation sample
  (pair recall and the "oracle" F0.5 of a perfect matcher restricted to the candidates); budgets were chosen by a
  greedy recall-per-candidate search, and targeted blockers were added where the missed pairs concentrated
  (empty pool addresses in the US, native-script names and truncated addresses in India). Validation pair recall
  0.9804, blocking ceiling (oracle F0.5) 0.9935 (US 0.9972, India 0.9881).

---

## 4. Matching Model

**Features used** (~130, `ber/features.py`):
- Name features: rapidfuzz ratio / partial / token-set / token-sort / WRatio / Jaro-Winkler / Levenshtein on the
  normalised name, `name_core` and the skeleton; token overlap (Jaccard, containment); names compared without
  spaces (domain-style names).
- Address features: the same string scores on the normalised address; token and number overlap; first house number
  equal; ZIP / PIN equal; house-number absolute and relative difference, edit distance, prefix containment.
- Other: legal-form agreement (same / conflict / added); frequency over the whole split of the name, skeleton,
  name + legal form and address among S1 and pool records; share of pool-name words never used in any S1 name
  (invented-word renames); empty / native-script flags; blocker scores and ranks; per-S1 group statistics (max, gap
  to max, rank) of key similarities. Country is deliberately **not** a feature (France is unseen).

**Model type:**
1. XGBoost (hist, GPU; features streamed from disk into a `QuantileDMatrix`), trained on a stratified sample of
   training S1s (folds 1–4), early-stopped on fold 0.
2. Two cross-encoders fine-tuned from `xlm-roberta-base` (MIT, 278M) on hard candidate pairs, reading
   `name ; address` of both records (one variant lists the address numbers explicitly and was trained with extra
   weight on India). Applied to pairs with XGBoost probability in [0.01, 0.99] (~3% of pairs, ~95% of its errors).
3. LightGBM stacker on that band: XGBoost probability + both cross-encoder scores + the pair features, 5-fold by S1.

**Threshold selection method:** each S2/S3 record is kept only by its most probable S1 (exclusive assignment); then
source-specific thresholds (S2 0.75, S3 0.80) chosen by grid search maximising macro F0.5 on validation, with
countries re-weighted to the test mix. Threshold, S2/S3-specific and gate/add-on rules were all compared.
Rescued India pairs (found only by the short-address blocker) are added when the cross-encoder score is ≥ 0.98 and
their pool record is not matched to any S1 yet; the 0.98 cut-off was chosen on validation.

---

## 5. Results & Error Analysis

- **F_0.5 Score (macro), validation (100k fold-0 S1s, stratified):** **0.9852** for the final pipeline (0.9843
  re-weighted to the test country mix). Before the India rescue step: 0.9845 (re-weighted 0.9834; US 0.9875,
  India 0.9800; singletons 0.9921).

  | Stage | Validation F0.5 |
  |---|---|
  | best exact rule (name skeleton + address numbers), full pool | 0.558 |
  | XGBoost v2 (string features) | 0.9663 |
  | + decoy / frequency features (v3) | 0.9772 |
  | + one cross-encoder, logistic blend | 0.9814 |
  | + targeted blockers, France normalisation, two cross-encoders (v4) | 0.9833 |
  | + stacking + S2/S3 thresholds | 0.9845 |
  | + India rescue blocker scored by the cross-encoder (final) | **0.9852** |

  Leaderboard: 0.959 (v2) → 0.976 (v3 + cross-encoder) → 0.9796 (v4 + stacking) → **0.9805** (+ rescue). The
  leaderboard sits ~0.4 below the validation score re-weighted to the test mix; since US and India validate well,
  this gap is attributed to France (test only, no labels), which we estimate at ~0.95.

- **Common false positives (wrong merges):** decoys that differ from a business only by an added legal suffix at
  an identical address, and records of a second S1 at the same address with a near-identical name.
- **Common false negatives (missed matches):** pool records with an empty address whose name is shared by several
  S1s; renames to an invented word; India records with native-script names and addresses cut down to house number
  and city. Remaining validation errors: 760 false positives, 7,568 missed pairs inside the candidates, 6,766 true
  pairs outside the candidates.

---

## 6. Conclusion

Rule-based normalisation and similarity features plateau around 0.966; the largest gains came from studying how the
data was generated (decoys, name frequency, legal form) and from a multilingual cross-encoder that reads the
uncertain pairs as text. Most of the remaining error is recall: India's truncated, native-script addresses both
escape blocking and remain hard to match.

---

## Appendix

### A. Code Artefacts

`code/business_entity_resolution/src/ber/`: `normalize`, `data`, `validation`, `metrics`, `blocking`, `features`,
`model`, `crossenc`, `decision`, `rules`, `stage2`, `io`, `config`. The driver notebooks (and the `make_*.py`
scripts that generate them) are in `code/business_entity_resolution/src/notebooks/`; exact run instructions and
dependencies are in `code/business_entity_resolution/README.md` and `requirements.txt`. The pipeline runs as
notebooks (Kaggle, T4 x2) in this order:

| Step | Notebook | Output |
|---|---|---|
| 1 | `10_candidates_train` | train / validation candidates (blocking) |
| 2 | `11_candidates_test` | test candidates |
| 3 | `18_blocking_addon` | targeted blockers + France re-blocking (candidates v4, `candidate_pairs.tsv`) |
| 4 | `15_gbdt_v4` | XGBoost model and test probabilities |
| 5 | `16c_crossenc_base2`, `16d_crossenc_v2` (from `16_crossenc_train`) | cross-encoders |
| 6 | `17_blend_v4` | cross-encoder scores on the uncertain band |
| 7 | `20_stack` | stacker, decision rule, final test probabilities |
| 8 | `22a_rescue_score` | India rescue candidates scored by the cross-encoder |
| 9 | `23_france_variants` | final `matching_results.tsv` (+ India rescue) and `candidate_pairs.tsv` |

### B. Additional Results

Exact-match rule baselines on the same validation S1s, over the full pool: name skeleton + address numbers 0.558,
name_core 0.445, address 0.410, name skeleton 0.384, name skeleton + address 0.293. Name-only rules collapse at full
scale because names repeat across businesses.

No external data, APIs or geocoding were used. Pretrained weights: `xlm-roberta-base` (MIT). All other resources
are code in this repository and anyascii's built-in transliteration table.
