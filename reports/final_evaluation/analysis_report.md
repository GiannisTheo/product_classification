# Product Category Prediction — Analytical Report

## 1. Executive Summary

This project predicts one of ten product category codes from product name,
description, features, and brand. Product text is converted to normalized semantic
embeddings by the pretrained `sentence-transformers/all-MiniLM-L6-v2` model, used
strictly as a frozen CPU feature extractor. An unweighted multiclass Logistic
Regression classifier (`C=10`) was selected by validation Macro F1.

On the untouched 15,168-product test set, the model achieved **0.976991 accuracy**,
**0.977176 Macro F1**, and **0.976845 Weighted F1**. Its main weakness is the
gender-coded apparel boundary between categories 5 and 1049, which accounts for
304 errors (87.11% of all test errors).

Production uncertainty is handled with a validation-selected abstention rule. A
prediction is automatically assigned only when its top probability is at least
0.81 and its top-two margin is at least 0.76. Applied unchanged to test, this
automates **93.37%** of products at **99.10% accepted-prediction accuracy** and
routes **6.63%** to manual review.

## 2. Problem Definition

The objective is to automate category-code assignment for new e-commerce product
listings while diagnosing model behavior and reducing the risk of confidently
wrong assignments. The supplied taxonomy contains numeric codes but no category
names or definitions. Accordingly, predictions retain the original codes and
diagnosis is based on observed listing content, confusion boundaries, and data
quality rather than inferred category names.

The deliverable includes the reproducible modeling pipeline, validation and test
metrics, model diagnosis, three evidence-based systematic failure modes, concrete
interventions, and a safeguard-aware FastAPI design.

## 3. Dataset and Data Quality

The raw CSV contains 107,841 rows and five columns: `product_name`,
`product_description`, `features`, `brand`, and target `category`. There are ten
integer category codes and no missing targets.

Important quality findings from `data_analysis/analysis.json` are:

- `product_description` is missing or empty for 35,785 raw rows (33.18%).
- `features` is missing or empty for 3,164 rows (2.93%), `brand` for 668
  (0.62%), and `product_name` for two rows.
- Category support is severely imbalanced. Before cleaning, category 5 has 70,062
  records and category 7 has 269, a 260:1 ratio.
- There are 6,638 exact duplicate rows beyond the first occurrence in each group.
- Ten normalized product-content groups contain conflicting category labels, all
  involving categories 5 and 1049.

After cleaning, the dataset contains 101,125 unique products. Category 5 contains
65,991 rows (65.26%); category 7 still contains 269, for a 245:1 ratio. No rare
category is removed. Missing optional text is represented as an empty string, so
the final CSV has no null values while faithfully preserving field absence.

## 4. Data Cleaning

Cleaning is conservative and separates product-identity normalization from model
input preparation:

1. Target values are verified as finite, integer-valued category IDs.
2. Missing optional text becomes an empty string; leading/trailing whitespace is
   stripped and repeated whitespace is collapsed. Case and punctuation remain.
3. A normalized product key is built from all four predictor fields using strip,
   whitespace collapse, and lowercasing. Category is explicitly excluded.
4. 6,638 exact duplicate rows are removed, while original multiplicity is retained
   for conflict voting.
5. Of ten conflicting product groups, six have a strict category majority and
   keep that category; four ties are removed as genuinely ambiguous. This removes
   14 post-deduplication rows during conflict resolution.
6. A final 64 duplicate product records are removed, producing one row per
   normalized product key.

The row reconciliation is exact: 107,841 raw rows minus 6,638 exact duplicates,
14 conflict-resolution rows, and 64 remaining duplicates equals 101,125. There
were no missing-target removals.

## 5. Modeling Methodology

Each product is represented as structured natural text:

```text
[PRODUCT_NAME] ...
[BRAND] ...
[DESCRIPTION] ...
[FEATURES] ...
```

No stemming, lemmatization, stop-word removal, lowercasing, or TF-IDF processing
is applied to this model text. Preserving natural language is appropriate for a
pretrained sentence encoder, and field markers retain source context.

`all-MiniLM-L6-v2` produces a normalized 384-dimensional vector for every product.
The recorded model revision is
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. All 22,713,216 parameters are frozen,
the model stays in evaluation mode, and encoding runs on CPU. The Transformer is
never fine-tuned; saved embeddings are reused by all classifier candidates.

This architecture leverages pretrained semantic knowledge while keeping training,
model comparison, and deployment inexpensive and deterministic. It also provides
a lightweight classifier with native probabilities. Its main trade-off is that a
frozen encoder cannot learn taxonomy-specific semantics as strongly as a
fine-tuned Transformer.

## 6. Evaluation Methodology

The seed-42 deterministic split is approximately 70/15/15:

| Split | Rows | Purpose |
|---|---:|---|
| Train | 70,789 | Fit classifier candidates |
| Validation | 15,168 | Select model; then assess calibration and select policy |
| Test | 15,168 | One final evaluation after all decisions are frozen |

The per-category allocation closely preserves the full distribution. No category
required train-only rare-class handling in this dataset.

Leakage checks in `data/processed/preparation_report.json` confirm zero overlap for
both normalized product-content keys and exact `model_text` across train versus
validation, train versus test, and validation versus test. The label mapping is a
reversible enumeration of sorted original category IDs.

The flow of information is explicit:

```text
train      → classifier fitting
validation → model selection
validation → disjoint 7,584-row calibration and threshold-selection subsets
test       → final evaluation only
```

Although validation first supports model selection, its two disjoint halves
separate calibration fitting from threshold selection. Test CSV, embeddings, and
labels are loaded only after calibration and decision-policy artifacts have been
saved. Test results never alter the classifier, calibration decision, confidence
threshold, margin threshold, label mapping, or encoder.

## 7. Model Selection

Eight standard CPU scikit-learn candidates were fitted on train only: Logistic
Regression for `C ∈ {0.1, 1, 10}` with unweighted and balanced class weights, plus
unweighted and balanced LinearSVC at `C=1`. Macro F1 is primary because it gives
equal influence to minority and dominant categories; accuracy and Weighted F1 are
secondary.

| Candidate | Weighting | Validation Macro F1 | Accuracy | Weighted F1 |
|---|---|---:|---:|---:|
| Logistic Regression, C=10 | None | **0.978504** | **0.977980** | **0.977866** |
| LinearSVC, C=1 | None | 0.977573 | 0.975870 | 0.975696 |
| LinearSVC, C=1 | Balanced | 0.977164 | 0.976398 | 0.976346 |
| Logistic Regression, C=1 | None | 0.975452 | 0.975145 | 0.974969 |
| Logistic Regression, C=10 | Balanced | 0.975340 | 0.971321 | 0.971567 |

The selected artifact is L2 Logistic Regression with `C=10`, `lbfgs`, no class
weight, maximum 2,000 iterations, tolerance 0.0001, and seed 42. It has the best
validation Macro F1 and exposes native probabilities needed for calibration and
abstention. Balanced weighting improved recall for some categories but reduced the
primary aggregate score and overall accuracy.

## 8. Final Test Results

| Metric | Test result |
|---|---:|
| Accuracy | 0.976991 |
| Macro precision | 0.982256 |
| Macro recall | 0.972723 |
| Macro F1 | **0.977176** |
| Weighted precision | 0.976861 |
| Weighted recall | 0.976991 |
| Weighted F1 | 0.976845 |

Accuracy and Weighted F1 show strong overall performance but are influenced by
category 5, which makes up roughly 65% of the data. Macro F1 is nearly identical,
indicating broadly good category performance, but it should not obscure the weak
category-specific results described next.

## 9. Per-Category Performance

| Category | Train support | Test support | Precision | Recall | F1 | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2,083 | 446 | 0.9887 | 0.9798 | 0.9842 | 9 |
| 1 | 1,248 | 267 | 0.9813 | 0.9813 | 0.9813 | 5 |
| 3 | 233 | 50 | 0.9804 | 1.0000 | 0.9901 | 0 |
| 5 | 46,194 | 9,899 | 0.9791 | 0.9892 | 0.9841 | 107 |
| 7 | 188 | 40 | 0.9722 | 0.8750 | **0.9211** | 5 |
| 9 | 493 | 106 | 1.0000 | 0.9906 | 0.9953 | 1 |
| 1049 | 13,298 | 2,849 | 0.9593 | 0.9259 | **0.9423** | 211 |
| 1053 | 668 | 143 | 0.9930 | 0.9930 | 0.9930 | 1 |
| 1313 | 6,168 | 1,321 | 0.9894 | 0.9924 | 0.9909 | 10 |
| 1842 | 216 | 47 | 0.9792 | 1.0000 | 0.9895 | 0 |

Category 1049 contributes most errors and category 7 has the weakest F1, though
only 40 test examples make its estimate less precise. Training support alone is
not a broad explanation: Spearman correlation between training support and test F1
is -0.103, and Pearson correlation using log support is 0.011. With ten categories,
these are descriptive rather than causal statistics.

![Training support versus F1](figures/training_support_vs_test_f1.png)

## 10. Error Analysis

The largest directed confusions are 1049→5 (201), 5→1049 (103), 1049→1313 (8),
and 1313→1049 (8). The 5/1049 boundary alone accounts for most mistakes.

![Normalized confusion matrix](figures/test_confusion_matrix_normalized.png)

### 10.1 Failure Mode 1 — Gender-coded apparel boundary, categories 5 and 1049

**Observation.** The model systematically crosses the category 5/1049 boundary on
apparel listings with gendered, unisex, mixed, or inconsistent cues.

**Evidence.** There are 201 errors from 1049 to 5 and 103 in the reverse direction:
304 errors, or 87.11% of all test errors, at mean confidence 0.7945. For correct
predictions, 8,337/9,792 category-5 listings contain male cues and 2,429/2,638
category-1049 listings contain female cues. Yet error examples include explicit
cross-gender language and unisex/couple products. Representative listings include
`Punisher by Free Authority Men's Printed Regular Fit T-Shirt`, `FLEXIMAA Men's
Slim Fit T-Shirt`, and `Vfashion Women's T-Shirt`.

**Diagnosis.** Gender terminology appears to define much of the observed boundary,
but the taxonomy is not supplied and some product labels conflict with explicit
text. Unisex and couple products are inherently difficult to force into a binary
boundary, while likely label noise teaches strong but inconsistent associations.

**Proposed intervention.** Audit gender-inconsistent labels specifically for
categories 5 and 1049; collect verified contrastive examples containing overlapping
apparel terms; and add a structured target-gender attribute with explicit
male/female/unisex/mixed values.

### 10.2 Failure Mode 2 — Very short and very long/noisy listings

**Observation.** Listings at both text-length extremes fail about twice as often as
middle-length listings.

**Evidence.** Of 493 listings under 100 content characters, 19 are wrong (3.85%).
Of 2,962 listings with at least 1,000 characters, 115 are wrong (3.88%). Together
these extremes contain 134 errors among 3,455 products, versus a 1.84% error rate
for middle-length listings—a 2.11× ratio. Examples include the sparse `OFF LIMITS
Women Basic Rn L Tee` and long listings dominated by size charts, HTML, and
marketing copy.

**Diagnosis.** Sparse records lack discriminating context. Long records contain
repeated boilerplate and may lose informative tail content because MiniLM has a
fixed 256-token maximum sequence length. Field order helps but cannot recover
missing attributes or guarantee that noisy descriptions fit.

**Proposed intervention.** Require concise category-bearing attributes for sparse
listings. For long listings, remove HTML and repeated merchant boilerplate and
place verified structured attributes—product type, audience, material, and intended
use—before free-form descriptions.

### 10.3 Failure Mode 3 — Residual high-confidence errors evade the safeguard

**Observation.** Some wrong predictions pass both global probability and margin
gates.

**Evidence.** There are 127 incorrect automatic assignments, 36.39% of all model
errors, with mean confidence 0.9582 and maximum confidence 0.999763. The leading
pairs are 1049→5 (82), 5→1049 (31), and 1049→1313 (6). These are not merely
borderline uncertainty cases.

**Diagnosis.** Confidence measures what the fitted model believes, not whether the
taxonomy or label is correct. Strong lexical cues, label inconsistency, and an
ambiguous category boundary can therefore produce a confidently wrong result.

**Proposed intervention.** Label-audit the highest-confidence errors; require
structured attributes or narrowly scoped pair-specific review rules for recurring
risky boundaries; and monitor accepted errors by category pair in production.

## 11. Model Interpretability and Diagnosis

Individual dimensions of a dense pretrained embedding are not human-readable
features, so assigning semantic meaning to single coefficients would be
misleading. Diagnosis instead uses evidence appropriate for this architecture:

- normalized and directed confusion matrices;
- per-category precision, recall, F1, support, and error counts;
- representative products at recurring category boundaries;
- explicit gender-cue, field-availability, text-length, and brand slices;
- probability distributions for correct versus incorrect predictions; and
- inspection of high-confidence mistakes and manual-review examples.

These diagnostics reveal that the core limitation is a specific category boundary
and listing quality—not a uniform failure on every minority category. Brand and
support relationships remain descriptive; they do not establish causal effects.

![Confidence distributions](figures/confidence_correct_vs_incorrect.png)

## 12. Probability Calibration

Validation was split into disjoint 7,584-row calibration and threshold-selection
subsets. A scalar temperature of 0.975605 was fitted on the calibration subset and
evaluated on the threshold-selection subset.

| Held-out validation metric | Native | Temperature candidate |
|---|---:|---:|
| Expected calibration error | 0.008689 | 0.007516 |
| Multiclass Brier score | 0.034554 | 0.034419 |
| Negative log loss | 0.073867 | 0.073579 |

The predefined policy required evidence of meaningful miscalibration and a
meaningful improvement. Native ECE was already below 0.02, and the ECE reduction
of 0.00117 did not reach 0.002. Temperature scaling was therefore **not applied**;
the deployed temperature is 1.0 and confidence comes from native
`predict_proba`. Test data was not involved in this decision.

![Validation reliability](figures/validation_reliability.png)

## 13. Production Safeguard

The validation-selected decision rule is:

```text
top probability ≥ 0.81 AND top-two margin ≥ 0.76
          ├─ yes → AUTO_ACCEPT and assign category
          └─ no  → MANUAL_REVIEW; return suggestion but no assignment
```

The probability-only threshold was the lowest validation threshold reaching 99%
accepted accuracy while retaining at least 80% coverage. The 0.76 margin was added
because it improved validation accepted accuracy by at least 0.2 percentage points
with no more than five percentage points of coverage loss. Both were frozen before
test access.

| Operating result | Validation selection half | Untouched test |
|---|---:|---:|
| Coverage | 93.02% | 93.37% |
| Manual review | 6.98% | 6.63% |
| Accepted accuracy | 99.29% | 99.10% |
| Incorrect automatic assignments | 50 | 127 |

On test, 14,162 products are automatically categorized and 1,006 are reviewed.
The reviewed slice has 77.93% raw model accuracy, confirming that the rule
concentrates risk, although it cannot catch the high-confidence failures above.

## 14. Confidence-versus-Coverage Trade-off

The safeguard optimizes more than ordinary classification accuracy because a wrong
automatic assignment directly affects search, discovery, and user experience.

```text
higher threshold → higher accepted reliability → more manual review
lower threshold  → more automation             → more accepted errors
```

At the probability-only threshold of 0.81, validation coverage was 95.53% with
99.03% accepted accuracy and 70 automatic errors. Adding the margin gate reduced
validation automatic errors to 50 and increased accepted accuracy to 99.29%, while
coverage fell to 93.02%. This is the explicit cost of the chosen risk reduction.

![Threshold versus coverage](figures/threshold_vs_coverage.png)

![Threshold versus accepted accuracy](figures/threshold_vs_accepted_accuracy.png)

## 15. Production Architecture

```text
POST /predict
      ↓
Pydantic request validation
      ↓
shared build_product_text
      ↓
revision-pinned frozen MiniLM encoder on CPU
      ↓
saved Logistic Regression classifier
      ↓
saved calibration decision (native probabilities)
      ↓
shared confidence/margin decision policy
      ↓
AUTO_ACCEPT / MANUAL_REVIEW response
```

FastAPI lifespan startup loads and validates expensive artifacts once. Contract
checks cover class order, inverse label maps, embedding model and revision,
dimension, normalization, classifier parameters, calibration, thresholds, and CPU
execution. `POST /predict/batch` shares the same path and encodes bounded batches
of at most 64 products while preserving order. `/health`, `/model-info`, `/docs`,
and the OpenAPI schema provide readiness and interface visibility without exposing
local paths.

Train-serving consistency is automated on deterministic validation examples: raw
fields reproduce stored `model_text`, online embeddings match stored offline
vectors within floating-point tolerance, and classifier probabilities, confidence,
margin, top-k order, category mapping, and decisions agree.

## 16. Limitations

- Only category codes were supplied; absent taxonomy definitions limit semantic
  interpretation and make label-quality judgments provisional.
- The support distribution is severe, and category-level estimates for 40–50 test
  products have substantial uncertainty.
- This is one deterministic train/validation/test split. Validation first supports
  model selection and is then reused through disjoint calibration/policy halves.
- The frozen encoder is not adapted to the taxonomy, truncates long text at 256
  tokens, and incurs CPU embedding latency.
- Scalar calibration cannot correct category-specific calibration differences.
- Manual-review capacity and category-specific business costs were not provided,
  so the operating target is an evidence-based technical choice rather than a full
  economic optimization.
- Confidence and margin abstention reduce but cannot eliminate high-confidence
  mistakes.

## 17. Recommended Next Steps

1. Audit labels and collect verified contrastive listings at the 5/1049 boundary,
   especially unisex, couple, and conflicting-gender products.
2. Add reliable structured audience, product-type, material, and intended-use
   attributes; require them for sparse listings.
3. Strip repeated HTML and merchant boilerplate and place discriminating structured
   content first for long listings.
4. Use reviewed abstentions as future labeled data, while preserving a new held-out
   validation/test protocol for any iteration.
5. Monitor coverage, accepted error rate, review volume, calibration, and risky
   category pairs after deployment. Revisit thresholds only with new validation
   evidence.
6. Consider taxonomy-aware Transformer fine-tuning only if targeted data and the
   added operational complexity are justified; it is not part of this submission.

All final metrics, predictions, examples, tables, and figures remain under this
directory. No classifier, calibration choice, threshold, margin, or representation
was changed after inspecting the final test results.
