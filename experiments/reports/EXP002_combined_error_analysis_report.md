# EXP002 — Combined Validation Error Audit

**Project:** Telugu–English code-mixed sentiment classification  
**Audit ID:** EXP002_ERROR_AUDIT_20261220_194903_UTC  
**Prepared:** 21 December 2026  
**Reviewer:** R1  
**Validation errors available:** 601  
**Audited examples:** 60 (30 random + 30 high-confidence)

## 1. Purpose

This exploratory audit examines two samples of incorrect validation predictions from the TF-IDF + Logistic Regression baseline. The purpose is to identify recurring error patterns and decide which phenomena deserve more controlled experiments. It is not intended to estimate the exact prevalence of each error type across all 601 errors.

## 2. Sampling and source files

- **Random sample:** 30 examples from the validation errors.
- **High-confidence sample:** 30 high-confidence incorrect predictions.
- The two files contain **0 exact sentence overlaps**.
- The random sample confidence range was 0.369–0.629 (mean 0.495).
- The high-confidence sample confidence range was 0.759–0.951 (mean 0.829).

Input files:
- `EXP002_ERROR_AUDIT_20261220_194903_UTC_random_errors_fixed-v2.csv`
- `EXP002_ERROR_AUDIT_20261220_194903_UTC_high_confidence_fixed-v2(1).csv`

## 3. Error-category counts

| Error category | Random (n=30) | High-confidence (n=30) | Combined (n=60) |
|---|---:|---:|---:|
| `transliteration_spelling` | 2 | 0 | 2 |
| `code_mixing` | 6 | 3 | 9 |
| `sarcasm_irony` | 4 | 2 | 6 |
| `context_dependent` | 4 | 14 | 18 |
| `ambiguous_sentiment` | 4 | 10 | 14 |
| `negation` | 8 | 1 | 9 |
| `other_unclear` | 2 | 0 | 2 |
| **Total** | **30** | **30** | **60** |

### Interpretation

- In the random sample, `negation` (8/30) and `code_mixing` (6/30) were the most frequently assigned categories.
- In the high-confidence sample, `context_dependent` (14/30) and `ambiguous_sentiment` (10/30) were the most frequently assigned categories.
- Across both samples, context dependence (18/60) and ambiguous sentiment (14/60) were the most frequently assigned categories.
- Only 2 of the 60 examples were assigned `transliteration_spelling`. This audit therefore does **not** support claiming that transliteration is the dominant source of baseline errors.

These are counts of the reviewer's assigned primary categories, not independently verified causal explanations. Categories may overlap conceptually even though only one primary category was recorded per example.

## 4. Possible dataset-label issue assessment

| Assessment | Random (n=30) | High-confidence (n=30) | Combined (n=60) |
|---|---:|---:|---:|
| `yes` | 5 | 18 | 23 |
| `uncertain` | 6 | 9 | 15 |
| `no` | 19 | 3 | 22 |
| **Total** | **30** | **30** | **60** |

`yes` means the reviewer suspects a possible label issue; it does not mean the label has been proven incorrect. `uncertain` means the available sentence alone was insufficient for a confident decision. No original dataset labels were changed during this audit.

The high-confidence sample contains 18 `yes` assessments, compared with 5 in the random sample. This difference is exploratory and may reflect the sampling strategy and subjective review decisions. It should not be interpreted as a statistically established relationship.

## 5. Reviewer and annotation process

Both supplied final CSVs identify `R1` as reviewer, and all 60 rows contain a reviewer ID, category, review note, and possible-label-issue assessment. The user confirmed personally checking every line.

If AI tools were used to propose initial categories or draft notes, the methods section should disclose that assistance and state that the reviewer checked the final annotations. The final reviewer field alone does not document the full annotation workflow.

## 6. Data-quality checks

- Random sample rows: {quality['random_rows']}
- High-confidence sample rows: {quality['high_confidence_rows']}
- Combined rows: {quality['combined_rows']}
- All rows in both files are marked as incorrect predictions: **{quality['random_all_incorrect'] and quality['high_confidence_all_incorrect']}**
- Missing values in the four audit fields (`error_category`, `review_notes`, `reviewer`, `possible_label_issue`): **0** in both files.
- Exact sentence overlap between samples: **{quality['exact_sentence_overlap']}**.

The combined CSV retains the original fields and adds a `sample` column (`random` or `high_confidence`). The source CSVs are not modified.

## 7. Limitations

1. This is a small exploratory audit of 60 out of 601 validation errors.
2. The random sample is small and cannot provide precise population-level estimates.
3. The high-confidence sample is deliberately selected by model confidence and is not directly comparable to a random sample for prevalence claims.
4. The audit uses one reviewer. There is no inter-annotator agreement measurement or independent adjudication.
5. The categories describe the reviewer's interpretation of likely error patterns; they do not prove model causality.
6. Possible label issues are suspicions, not confirmed annotation errors. Confirmation would require independent review under the original annotation guidelines and, where relevant, additional context.
7. The dataset does not provide author/source IDs in the current workflow, so source-level independence cannot be guaranteed.

## 8. Research implications and next steps

1. Preserve this audit as exploratory evidence; do not present the category proportions as definitive findings.
2. Investigate context dependence and ambiguous sentiment as potential sources of error.
3. Investigate negation and code-mixing with controlled examples and clearly defined tests.
4. Keep transliteration robustness as a hypothesis to test, not as an established cause: only two audited examples were assigned that category.
5. Before any final test-set evaluation, freeze the model and experimental protocol. The held-out test set remains untouched.
6. If studying label quality, create a separate adjudication protocol and obtain an independent Telugu-English reviewer if possible.

## 9. Relationship to EXP001 baseline

The preceding validation baseline was TF-IDF + Logistic Regression:
- Accuracy: 0.7963
- Macro-F1: 0.7717
- Weighted-F1: 0.7946
- Incorrect validation predictions: 601

These baseline metrics are context for this audit; the audit does not change or re-evaluate those metrics.

---

**Status:** EXP002 exploratory error audit compiled from the two supplied reviewed CSV files. This report is a research working document, not a publication-ready claim of causal findings.
