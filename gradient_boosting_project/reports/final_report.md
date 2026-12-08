# Home Credit Default Risk: Final Report

Predicting loan default with gradient boosting on Kaggle's Home Credit data (307,511 applications, 7 tables, 8.1% defaults). The metric is ROC AUC.

## Summary

| Model | CV AUC (5-fold) | Holdout AUC | Kaggle public | Kaggle private |
|---|---|---|---|---|
| Logistic regression | 0.7800 | 0.7832 | 0.7864 | 0.7785 |
| LightGBM, tuned | 0.7930 | 0.7967 | 0.7945 | 0.7937 |
| **Blend** (LightGBM + XGBoost + CatBoost) | **0.7937** | **0.7976** | **0.7947** | **0.7945** |

- **Three independent estimates agree within 0.006** and rank the models the same way:
  - 5-fold CV;
  - a 20% holdout used exactly once;
  - Kaggle's hidden test set, which comes from a shifted population.
- **Features beat algorithms.**
  - From an application-only logistic regression (0.747), engineered features added **+0.033** AUC.
  - Switching to boosted trees added +0.009, tuning +0.004 and blending +0.001.
- **The model ranks risk well, but a lender still has to choose a cut-off.**
  - At the best-F1 cut-off it flags 12% of applicants and catches 45% of defaults at 3.7x the base default rate.

## Validation design

- **Holdout:** 20% stratified holdout (61,503 rows), split once with a fixed seed and saved to `data/holdout_ids.csv`.
  - It was untouched until the final evaluation and scored once.
- **5-fold stratified CV** on the remaining 246,008 rows (dev). It drove every choice: features, hyperparameters, model selection and the decision threshold.
- **Early stopping without peeking:** the tree count is picked on 10% of each *training* fold. The validation fold is never seen during fitting.
- **Kaggle late submission** as a third check on a test set from a different population.

## Approach

1. **EDA and cleaning.**
   - `DAYS_EMPLOYED = 365243` is a placeholder for 18% of applicants (pensioners). It is replaced with NaN plus a flag.
   - The same placeholder appears in `previous_application`.
2. **Features (498 in total):**
   - 17 ratios from the application: credit/income, credit/annuity (loan term), external-score mean/min/max/product, and others.
   - Aggregates of the 6 secondary tables: bureau history, previous applications, instalment payments, POS loans and credit cards.
     - Full history plus recent windows (last year, last 6 months) and status subsets (active/closed, approved/refused).
   - Each block was added one at a time and kept only if CV improved.
3. **Models compared on the same folds:**
   - logistic regression;
   - random forest;
   - LightGBM, XGBoost and CatBoost (each with the same 500-tree budget, then with early stopping).
4. **Tuning:** an Optuna TPE search over 7 LightGBM parameters (23 trials, each a full 5-fold CV).
   - The final model uses a lower learning rate (0.02) with the tree count from early stopping.
5. **Blend:** equal-weight average of the three boosted models' ranks. No weights are fitted, so it cannot overfit the folds.

## Method and theory

### Gradient boosting decision trees

- **The model is a sum of small trees on the log-odds scale:** $F(x) = F_0 + \eta \sum_m f_m(x)$, with $p = \sigma(F)$.
- **Each new tree corrects the current errors.**
  - It is fit to the gradient of binary log loss: $g_i = p_i - y_i$, with curvature $h_i = p_i(1-p_i)$.
  - Leaf values take a Newton step, $w^* = -G/(H+\lambda)$, where $G$ and $H$ sum $g_i$ and $h_i$ over the leaf.
  - A split is kept only if its gain beats $\gamma$:
    $$\tfrac{1}{2}\left[\tfrac{G_L^2}{H_L+\lambda} + \tfrac{G_R^2}{H_R+\lambda} - \tfrac{G^2}{H+\lambda}\right] - \gamma$$
- **The learning rate $\eta$ shrinks each step.** Smaller steps need more trees but average out single-tree noise (final model: 0.02 with 3,600 trees).
- **Boosting vs random forest.**
  - Boosting cuts *bias* with shallow trees grown in sequence. Random forest cuts *variance* by averaging deep independent trees.
  - With many weak signals, bias matters more, which is why random forest ranked last.
- **Why trees suit this data:**
  - each split learns where missing values go;
  - only the order of values matters, so no scaling is needed;
  - paths of splits capture interactions automatically.
- **Library differences:**
  - LightGBM grows leaf-wise on histograms;
  - XGBoost grows level-wise;
  - CatBoost grows symmetric trees and encodes categories with ordered target statistics.

### Regularization

| Setting | What it limits | Default | Chosen |
|---|---|---|---|
| learning rate ($\eta$) | step per tree | 0.1 | 0.02 (final) |
| trees, by early stopping | total fitting | 100 | 3,608 |
| `num_leaves` | tree size / interaction depth | 31 | 8 |
| `min_child_samples` | smallest leaf | 20 | 700 |
| `min_split_gain` ($\gamma$) | weakest allowed split | 0 | 0.55 |
| `reg_lambda` / `reg_alpha` | leaf values (L2 / L1) | 0 / 0 | 0.036 / 0.12 |
| `colsample_bytree` | features per tree | 1.0 | 0.28 |
| `subsample` | rows per tree | 1.0 | 0.83 |

- **Optuna chose strong limits on tree structure and weak penalties on leaf values.**
  - With 498 weak features, the overfitting risk is splitting on noise, not extreme leaf values.
- **The result:** +0.0044 CV AUC over the fixed settings with the same early stopping, in all 5 folds.
- Logistic regression uses an L2 penalty with $C = 1$; a range of 0.01 to 1 changed AUC by less than 0.0005.

## Things to look at: the guide's seven questions

The project guide asks seven questions. Short answers first, then the evidence for each.

| # | Question | Short answer |
|---|---|---|
| 1 | Which features are most predictive? | The external credit scores (`EXT_MEAN` leads by 2x). Then loan term, annuity, bureau debt ratio and remaining POS instalments. |
| 2 | Does adding secondary tables improve AUC? | Yes, +0.025 CV AUC. Every table improves all 5 folds; repayment history matters most. |
| 3 | How does LightGBM compare with logistic regression? | Better on every split: +0.013 CV, +0.0135 holdout, +0.015 Kaggle private. Still a smaller gain than feature engineering. |
| 4 | Are some variables leaking information? | No leakage found. 17 future-dated bureau rows were clipped; two shifted enquiry columns were dropped. |
| 5 | How does class imbalance affect threshold choice? | The 0.5 cut-off catches 6% of defaults. The right cut-off is near the 8% base rate (0.17 for best F1), set by business costs. Re-weighting the defaults barely moves AUC (±0.0007) but inflates probabilities 2-4x. |
| 6 | Is the model stable across validation folds? | Yes: fold std 0.0012. The same fold is hardest for 9 of 10 models, and model rankings hold fold by fold. |
| 7 | What types of customers are most often misclassified? | Missed defaults look safe (older, longer employed, good scores, many pensioners). False alarms look like real defaulters. |

### 1. Which features are most predictive?

![SHAP summary](../outputs/shap_summary.png)

- **External credit scores dominate.**
  - `EXT_MEAN` (mean of the three bureau scores) has twice the mean |SHAP| of any other feature.
  - `EXT_MIN` and `EXT_MAX` follow. A low score means high risk.
- **Next come loan structure and current debt:**
  - `CREDIT_TERM` (credit / annuity);
  - `AMT_ANNUITY`;
  - the bureau debt-to-credit ratio;
  - instalments still to pay on POS loans.
- **Demographics:** age, employment length, education and organization type.
- **Gain vs SHAP:** gain importance agrees on the top features but ranks `ORGANIZATION_TYPE` higher, because gain favours features with many categories.

### 2. Does adding secondary tables improve AUC?

![Feature steps](../outputs/feature_steps_cv_auc.png)

- **Yes: +0.025 CV AUC** on top of the application ratios (0.7639 → 0.7893), with a fixed, untuned LightGBM so only the features change.

| Block added | CV AUC | Gain |
|---|---|---|
| application table | 0.7567 | |
| + ratio features | 0.7639 | +0.007 |
| + bureau | 0.7741 | +0.010 |
| + previous applications | 0.7802 | +0.006 |
| + instalment payments | 0.7866 | +0.006 |
| + POS loans | 0.7876 | +0.001 |
| + credit cards | 0.7893 | +0.002 |

- **Every block improved all 5 folds.**
- **Records of how people repaid earlier loans beat anything they state on the application.**
  - In the final model the secondary tables hold 42% of total gain.
  - POS and card balances add least: they overlap with instalment history, and only 28% of applicants have a card.

### 3. How does LightGBM compare with logistic regression?

- **Yes, consistently, but by less than feature engineering:**
  - +0.007 on the application table only;
  - +0.013 on all 498 features (CV, every fold);
  - +0.0135 on the holdout;
  - **+0.015 on the Kaggle private leaderboard**.
- **The gap grows with more features and under population shift.**
  - Trees capture non-linear effects that the linear model misses.
  - Example: `AMT_CREDIT` has near-zero correlation with default but scores 0.59 AUC alone in a tree.
- **Among boosting libraries the differences are small.**
  - At the same budget, LightGBM, XGBoost and CatBoost are within 0.003 of each other.
  - Random forest is clearly weaker (0.768).
- **Optuna preferred small, heavily regularized trees** (8 leaves, at least 700 rows per leaf). This suits a noisy target where no single feature correlates beyond |0.17|.

### 4. Are some variables leaking information?

- **No leakage found.** Three checks:
  - **Single-feature AUC:** each column alone in a small LightGBM.
    - The best is `EXT_SOURCE_3` at 0.66 and the scores decline smoothly. A leaked column would stand out far above the rest.
    - The ID scores 0.50.
  - **Future dates:** every secondary-table event should be dated on or before the application.
    - Only 17 of 1.7M bureau rows are not (`DAYS_CREDIT_UPDATE`); they were clipped to 0.
  - **Content:** every application column is recorded at application time. None describes the loan's outcome.
- **Not leakage, but a shift.** Adversarial validation separates dev from test with AUC 0.86.
  - Revolving loans drop from 9.5% to 0.9%, and loans are shorter.
  - Credit-bureau enquiries move between the monthly and quarterly counters.
  - The two shifted enquiry columns added nothing in CV and were dropped.
  - The Kaggle score fell only 0.003 below holdout, so the model generalizes across the shift.

### 5. How does class imbalance affect threshold choice?

![Threshold trade-off](../outputs/threshold_tradeoff.png)

- **With 8% defaults, predicted probabilities are mostly small, so the default 0.5 cut-off is useless.** It flags 0.8% of applicants and catches 6% of defaults.
- **Cut-offs were chosen on dev out-of-fold predictions, then applied to the holdout unchanged:**

| Cut-off | Flagged | Recall | Precision | Good customers flagged |
|---|---|---|---|---|
| 0.5 | 0.8% | 5.9% | 57.7% | 0.4% |
| best F1 (0.171) | 12.2% | **44.7%** | 29.5% | 9.4% |
| top 10% of scores (0.194) | 10.1% | 39.7% | 31.8% | 7.5% |

- **AUC does not depend on the threshold; the business decision does.**
  - F1 treats a missed default and a wrongly declined customer as equally bad.
  - In lending a missed default usually costs much more (lost principal vs lost margin), which pushes the cut-off lower.
  - With misclassification costs `c_fp` and `c_fn`, flag when the probability exceeds `c_fp / (c_fp + c_fn)`.
  - This rule needs well-calibrated probabilities. The experiment below shows the unweighted model has them.
- **Should training re-weight the defaults?** Tested with `src/imbalance.py`: the same fixed LightGBM and folds, only `scale_pos_weight` changes.

| Weight on each default | CV AUC | Folds better than 1x | Brier score | Mean predicted (actual 0.081) |
|---|---|---|---|---|
| 1x (none) | 0.7894 | - | 0.066 | 0.079 |
| 3.4x (square root of class ratio) | 0.7901 | 4 of 5 | 0.081 | 0.182 |
| 11.4x ("balanced") | 0.7887 | 1 of 5 | 0.157 | 0.342 |

![Calibration](../outputs/imbalance_calibration.png)

- **Ranking barely moves** (±0.0007 AUC, about half the fold std), because weighting mostly stretches the scores without reordering applicants.
- **Probabilities break.** The unweighted model is close to calibrated; balanced weights predict 34% default on average, 4x the truth.
- **So imbalance is handled by the metric (AUC) and the cut-off, not by re-weighting.**
  - The final models are unweighted.
  - Their probabilities can be used directly as PDs for expected-loss pricing.

### 6. Is the model stable across validation folds?

![Final models](../outputs/final_models_cv_auc.png)

- **Yes.**
  - Fold standard deviation is 0.0008-0.0022 for every model (0.0012 for tuned LightGBM).
  - The gaps between model families (0.003-0.013) are larger than that.
- **The same fold is the hardest for 9 of 10 models.** The variation comes from the data in each fold, not model randomness, so models were compared fold by fold.
  - Tuned LightGBM beats the untuned version in all 5 folds (+0.002 to +0.004).
  - LightGBM beats logistic regression in all 5 folds (+0.007 to +0.012).
  - The blend beats tuned LightGBM in 4 of 5 folds, but by at most 0.0015. Its gain is consistent but small.
- **Holdout AUC sits slightly above every fold score.** This is expected, since the final model is refit on 25% more data than a CV fold.

### 7. What types of customers are most often misclassified?

![Confusion matrix](../outputs/confusion_matrix.png)

- Holdout, best-F1 cut-off, median values per outcome group:

| | Caught defaults (TP) | Missed defaults (FN) | False alarms (FP) | Correct passes (TN) |
|---|---|---|---|---|
| Applicants | 2,218 | 2,747 | 5,302 | 51,236 |
| External score (mean) | 0.30 | 0.48 | 0.32 | 0.55 |
| Age | 37 | 42 | 37 | 44 |
| Years employed | 2.7 | 4.1 | 2.9 | 4.9 |
| Ever paid an instalment late | 64% | 54% | 62% | 48% |

- **Missed defaults look like good customers.**
  - They are older, have longer employment and better external scores.
  - Pensioners make up 17% of missed defaults but 7% of caught ones.
  - Their defaults are likely driven by events the data does not record, such as job loss or illness.
- **False alarms look like real defaulters.**
  - They have low scores, are young, have short employment and often a late payment.
  - These are risky profiles that happened to repay; the features cannot separate them.
- **Applicants without bureau history are over-flagged:** 20% of flagged vs 13% of passed. Missing history pushes the score up.
- **Implication:** the remaining errors need new information (current income, recent shocks), not a better algorithm.

## Limitations and next steps

- **Protected attributes:** `CODE_GENDER` is the third most important feature by SHAP, and family status is in the top 10.
  - Many jurisdictions forbid such inputs in credit decisions.
  - A production model would drop them and test the remaining features for proxies (e.g. occupation, organization type).
- **Calibration:** checked on dev out-of-fold predictions for the fixed LightGBM (close to the diagonal), but not for the tuned model or the blend.
  - The blend outputs ranks, not probabilities, so expected-loss use would rely on tuned LightGBM, ideally with a holdout calibration check.
- **The holdout is random, not time-based.** It measures same-population performance. The Kaggle test set covers the shifted case, but only as a single number.
- **Tuning budget:** the Optuna search ran 23 trials in 100 minutes and plateaued. A wider search or feature selection on the 498 features may add a little more.
- **The blend's gain (+0.001) is consistent but small.** Whether it is worth three models depends on serving cost.

## Reproducing

- Every number above comes from `notebooks/home_credit_analysis.ipynb`, run top to bottom from a clean kernel (about 3 hours on an Apple M4 CPU; no GPU needed).
- Fixed seeds; a re-run reproduced every CV AUC exactly.
- Code lives in `src/`; tests in `tests/` (`pytest tests`).
- Submission files: `python src/submit.py`.
