# Model Evaluation and Error Analysis

## 1. Evaluation Setup

The final artifact is `LogisticRegression` with parameters `{'C': 10.0, 'class_weight': None, 'solver': 'lbfgs', 'penalty': 'l2', 'max_iter': 2000, 'tol': 0.0001, 'random_state': 42}`. It consumes 384-dimensional frozen `sentence-transformers/all-MiniLM-L6-v2` embeddings for 10 categories. The classifier was loaded from disk and reproduced every stored validation prediction.

Validation was deterministically stratified into 7,584 calibration rows and 7,584 threshold-selection rows. Temperature fitting used only the first subset. The calibration decision and production policy used validation only and were saved before the test arrays were loaded. The untouched test set contains 15,168 products.

## 2. Final Test Performance

- Accuracy: 0.976991
- Macro precision: 0.982256
- Macro recall: 0.972723
- Macro F1: 0.977176
- Weighted precision: 0.976861
- Weighted recall: 0.976991
- Weighted F1: 0.976845

Macro F1 remains central because each category contributes equally despite the strongly imbalanced support distribution.

## 3. Per-Category Performance

| Category | Train support | Test support | Precision | Recall | F1 | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2,083 | 446 | 0.9887 | 0.9798 | 0.9842 | 9 |
| 1 | 1,248 | 267 | 0.9813 | 0.9813 | 0.9813 | 5 |
| 3 | 233 | 50 | 0.9804 | 1.0000 | 0.9901 | 0 |
| 5 | 46,194 | 9,899 | 0.9791 | 0.9892 | 0.9841 | 107 |
| 7 | 188 | 40 | 0.9722 | 0.8750 | 0.9211 | 5 |
| 9 | 493 | 106 | 1.0000 | 0.9906 | 0.9953 | 1 |
| 1049 | 13,298 | 2,849 | 0.9593 | 0.9259 | 0.9423 | 211 |
| 1053 | 668 | 143 | 0.9930 | 0.9930 | 0.9930 | 1 |
| 1313 | 6,168 | 1,321 | 0.9894 | 0.9924 | 0.9909 | 10 |
| 1842 | 216 | 47 | 0.9792 | 1.0000 | 0.9895 | 0 |

The Spearman association between training support and test F1 is -0.1030; the Pearson association using log10 training support is 0.0106. With ten categories these are descriptive diagnostics, not causal evidence.

## 4. Probability Calibration

On the held-out threshold-selection half of validation, raw probabilities have ECE 0.008689, multiclass Brier error 0.034554, and NLL 0.073867. Candidate temperature scaling gives ECE 0.007516, Brier error 0.034419, and NLL 0.073579.

**Decision:** `none_native_predict_proba`. Native probabilities were retained because held-out validation ECE was below 0.02; the model was not meaningfully miscalibrated. The fitted candidate temperature was 0.975605; the deployed temperature is 1.000000.

![Validation reliability](figures/validation_reliability.png)

## 5. Production Safeguard

The fixed rule automatically assigns a category only when top probability is at least **0.81** and the top-two margin is at least **0.76**. Otherwise it returns `MANUAL_REVIEW`. The lowest qualifying validation margin improved accepted accuracy by at least 0.2 percentage points with no more than 5 percentage points of coverage loss.

Validation selected this operating point at 93.02% coverage and 99.29% accepted accuracy. Applied unchanged to test, it achieved:

- Coverage: 93.37% (14,162 products)
- Manual-review rate: 6.63% (1,006 products)
- Accepted-prediction accuracy: 99.10%
- Incorrect automatic assignments: 127
- Rejected-prediction accuracy: 77.93%

Rejected predictions are expected to be harder: comparing their accuracy with accepted accuracy tests whether confidence successfully concentrates risk in the manual-review queue.

## 6. Confidence-Coverage Trade-off

Raising the threshold reduces incorrect automatic assignments but sends more products to review; lowering it increases automation but accepts more error risk. The probability-only point is the lowest validation threshold reaching the empirically chosen 99% accepted-accuracy operating target while keeping at least 80% coverage. At 0.81 it produced 95.53% coverage, 99.03% accepted accuracy, and 70 automatic errors on the threshold-selection subset. Adding the validation-supported 0.76 margin reduced that to 50 errors and raised accepted accuracy to 99.29%, at 93.02% coverage. Both choices were fixed before test access.

![Threshold and coverage](figures/threshold_vs_coverage.png)

![Threshold and accepted accuracy](figures/threshold_vs_accepted_accuracy.png)

## 7. Error Analysis

The most frequent directed confusion pairs were:

- Category 1049 → 5: 201 errors (57.59% of errors), mean confidence 0.8040.
- Category 5 → 1049: 103 errors (29.51% of errors), mean confidence 0.7759.
- Category 1049 → 1313: 8 errors (2.29% of errors), mean confidence 0.8719.
- Category 1313 → 1049: 8 errors (2.29% of errors), mean confidence 0.7715.
- Category 0 → 5: 4 errors (1.15% of errors), mean confidence 0.5169.

### Failure Mode 1: Gender-coded apparel boundary confusion between categories 5 and 1049

**Evidence.** 304 affected test errors, 87.11% of all test errors, mean confidence 0.7945. The two directions account for 304 errors. Correct predictions show different dominant gender cues (category 5: male cues in 8337/9792 correct predictions (85.1%); category 1049: female cues in 2429/2638 correct predictions (92.1%)), yet the errors contain cross-gender, unisex, and apparently inconsistent labels. Representative products: `Punisher by Free Authority Men's Printed Regular Fit T-Shirt (MK1FMT1378A_Black Jaspe_Large)`; `FLEXIMAA Men's Slim Fit T-Shirt (prwbluesmile-xxl_Turquoise Blue_XX-Large)`; `Vfashion Women's T-Shirt`.

**Likely cause.** The observed category boundary is strongly associated with gender cues, but unisex/couple listings and listings whose label conflicts with an explicit gender cue make the boundary partly ambiguous and likely noisy.

**Proposed improvement.** Audit gender-inconsistent labels and collect verified contrastive examples specifically at the 5 vs 1049 boundary; add a structured target-gender attribute with an explicit unisex/mixed option.

### Failure Mode 2: Very short and very long/noisy listings have elevated error risk

**Evidence.** 134 affected test errors, error-rate ratio vs comparison group 2.11x. Short listings: 493 products, 19 errors, 3.85% error rate. Long listings: 2962 products, 115 errors, 3.88% error rate, versus 1.84% for middle-length listings. Representative products: `OFF LIMITS Women Basic Rn L Tee`; `adidas Originals Festivo Tee Black SM`; `Adima Unisex Cotton Couple Raglan T-shirt (Black and Grey ; Small)`; `Lavany Flannel Sleepwear Women Thicken Warm Plush Kimono Bathrobe Lace-up Pajamas Gray`.

**Likely cause.** Very short listings lack category-bearing context, while very long listings often contain boilerplate/noise and may lose tail content at the encoder's fixed maximum sequence length.

**Proposed improvement.** Require concise category-bearing fields for sparse listings; strip HTML and repeated marketing boilerplate from long listings, and put structured discriminating attributes before free-form text.

### Failure Mode 3: Residual high-confidence errors evade the global safeguard

**Evidence.** 127 affected test errors, 36.39% of all test errors, mean confidence 0.9582. These errors passed both the probability and margin gates, so a global uncertainty rule cannot identify them from confidence alone. Representative products: `Punisher by Free Authority Men's Printed Regular Fit T-Shirt (MK1FMT1378A_Black Jaspe_Large)`; `FLEXIMAA Men's Slim Fit T-Shirt (prwbluesmile-xxl_Turquoise Blue_XX-Large)`; `Vfashion Women's T-Shirt`.

**Likely cause.** A global confidence threshold cannot detect every taxonomy ambiguity, label inconsistency, or strong but misleading lexical cue.

**Proposed improvement.** Audit the highest-confidence errors and introduce targeted category-pair review rules or required structured attributes for recurring risky boundaries; monitor this error slice after deployment.

![Normalized confusion matrix](figures/test_confusion_matrix_normalized.png)

## 8. High-Confidence Errors

There are 127 incorrect predictions in the saved high-confidence slice; the maximum wrong-prediction confidence is 0.999763. These matter because confidence abstention cannot catch a confidently wrong decision. The recurring pairs and representative listings in `high_confidence_errors.csv` should be label-audited and monitored rather than used to retune this test evaluation.

![Confidence distributions](figures/confidence_correct_vs_incorrect.png)

## 9. Recommendations

1. Collect verified contrastive listings at the specific category boundary identified in Failure Mode 1 and add discriminating structured product attributes.
2. Apply the targeted content-quality or weak-category intervention identified in Failure Mode 2 rather than indiscriminate data collection.
3. Audit high-confidence errors for inconsistent labels and add narrowly scoped category-pair review rules where the same failure recurs.
4. Monitor coverage, accepted error rate, review volume, and calibration after deployment; revisit the threshold only with new validation data, never from this test set.

![Training support and F1](figures/training_support_vs_test_f1.png)

## 10. Limitations

This is one fixed train/validation/test split, and the calibration-policy decisions reuse separate halves of the same validation split after that split had already supported model selection. Temperature scaling is scalar and cannot repair class-specific calibration. Category IDs have no supplied human-readable taxonomy names, so semantic diagnoses rely on listing evidence and category-code boundaries. Confidence cannot eliminate high-confidence errors, and manual-review capacity and the real business cost of different mistakes were not provided. No model, hyperparameter, calibration choice, confidence threshold, or margin threshold was changed after test evaluation.
