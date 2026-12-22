# Airtel Care and Retention Desk

## Project Overview

This capstone project focuses on building an Airtel customer care and retention analytics system.

The project uses subscriber information, customer support tickets, and monthly usage data to identify data-quality issues and prepare reliable datasets for customer churn analysis.

## Project Objectives

- Ingest customer support ticket data through a paginated API.
- Audit subscriber data and identify quality issues.
- Clean and validate subscriber, ticket, and monthly usage datasets.
- Handle missing values using appropriate imputation strategies.
- Maintain rejected records for data traceability.
- Build a reproducible data-cleaning pipeline.
- Prepare reliable datasets for further churn analysis.

## Technology Stack

- Python 3.12
- Pandas
- NumPy
- SciPy
- Requests
- Git and GitHub
- VS Code

## Project Structure

```text
airtel-care-retention-capstone/
│
├── data/
│   ├── clean/
│   └── raw_subscribers.csv
│
├── outputs/
│   ├── audit_report.csv
│   ├── validation_report.csv
│   ├── ingest_report.json
│   ├── clean_log.json
│   ├── rejected_rows.csv
│   └── imputation_experiment.csv
│
├── generate_data.py
├── mock_api.py
├── mock_llm.py
├── part_a_ingest.py
├── part_a_clean.py
├── schema_check.py
├── run_queries.py
├── pytest.ini
└── README.md
```

## A-1. Data Quality Findings

The subscriber dataset contained several data-quality problems that could negatively affect churn prediction.

1. **Missing customer information:** Out of 2,450 subscriber rows, 90 had missing tenure values, 60 had missing monthly charges, and 25 had missing support-call counts. Missing information could reduce model accuracy and introduce bias.

2. **Duplicate subscriber records:** The dataset contained 30 exact duplicate rows and 20 additional duplicate subscriber records after exact duplicates were removed. Keeping duplicate records could give certain customers excessive influence during model training.

3. **Invalid and inconsistent values:** The dataset contained 6 tenure values outside the valid range, 8 non-positive monthly charges, 7 unknown plan IDs, and 90 billing-total mismatches. These problems could create misleading patterns and unreliable churn predictions.

The cleaning pipeline addressed these issues through deduplication, validation, rejection of invalid plan records, imputation, and data-quality flags.

## A-2. Imputation Strategy Comparison

An experiment was conducted on 200 randomly selected subscribers using a fixed random seed of 7. Their monthly charges were hidden and estimated using three different strategies.

| Strategy | Mean Absolute Error (MAE) |
|---|---:|
| Global Mean | ₹194.38 |
| Global Median | ₹187.15 |
| Plan Median | ₹50.25 |

### Selected Strategy: Plan Median

Plan median imputation was selected because it achieved the lowest MAE of ₹50.25. It estimates missing charges using the median monthly charge of customers subscribed to the same plan.

### Financial Impact

Compared with global median imputation, plan median reduces the average absolute estimation error by ₹136.90 per subscriber.

Compared with global mean imputation, it reduces the error by ₹144.13 per subscriber.

For 100 subscribers with missing monthly charges, the corresponding reduction in aggregate absolute estimation error would be approximately ₹13,690 compared with global median imputation.

### Why Global Median Was Not Selected

Global median ignores differences in pricing between subscription plans. Plan-based pricing makes the plan median a more suitable approach for this dataset.

### When Global Median Could Be Better

Global median could be preferable when plan information is missing or unreliable, or when there are too few valid customers within a particular plan to calculate a reliable plan-specific median.
## D-1. Data Leakage Check

Data leakage occurs when a machine-learning model uses information that would not be available at the time of prediction.

Two features were identified as leakage risks:

1. **retention_offer_declined:** This feature had a single-feature AUC of 0.9233. It may contain information recorded during or after a retention interaction.
2. **cancellation_reason:** This feature had an AUC of 1.0000 because cancellation information directly reveals the customer's churn status.

Both features were flagged because their AUC values exceeded 0.90.

These features were excluded from the clean churn prediction model.

In a real production system, only information available before the prediction date should be used. Features recorded after cancellation or retention decisions must not be included.
## D-2. Model Selection

Sixteen model configurations were compared using 5-fold stratified cross-validation.

Logistic Regression achieved the highest mean ROC-AUC of 0.8783 and an F1-score of 0.5447.

Gradient Boosting also performed well, with a mean ROC-AUC of 0.8699. Random Forest with 100 trees achieved 0.8509 ROC-AUC.

Decision Trees and larger Random Forest models showed signs of overfitting. Their training accuracy reached approximately 1.00, while cross-validation accuracy remained lower.

### Selected Model: Logistic Regression

Logistic Regression was selected because:

- It achieved the highest cross-validation ROC-AUC.
- It provides interpretable feature coefficients.
- It is relatively fast to train.
- It avoids the severe overfitting observed in deeper tree models.

Although Gradient Boosting performed competitively, Logistic Regression provides a better balance of predictive performance, simplicity, and interpretability for this project.
## D-3. Handling Class Imbalance

The subscriber dataset contains 2,388 records, including 331 churned customers. Therefore, only approximately 13.9% of subscribers belong to the churn class.

Three Logistic Regression strategies were compared:

| Strategy | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| No correction | 0.885 | 0.657 | 0.348 | 0.455 |
| Class Weight Balanced | 0.791 | 0.373 | 0.758 | 0.500 |
| SMOTE | 0.793 | 0.374 | 0.742 | 0.498 |

### Selected Strategy: Class Weight Balanced

Class weighting was selected for the retention outreach approach because it achieved the highest recall of 0.758 and the highest F1-score of 0.500.

This means the model identifies more customers who are likely to churn.

Although accuracy decreases, missing potential churners can be more costly for a customer retention campaign than contacting some customers who would not churn.

SMOTE also improved recall but performed slightly below class weighting in this experiment.
## D-4. Outreach Threshold and Financial Impact

The Logistic Regression model was used to calculate churn probabilities for test subscribers.

The business assumptions were:

- Contact cost per subscriber: ₹500
- Retention success rate: 35%
- Value of a retained subscriber: ₹4,800

Net value was calculated as:

**Net Value = (True Positives × 35% × ₹4,800) − (Total Contacts × ₹500)**

### Selected Threshold: 0.30

The threshold of 0.30 produced the highest net value in the tested range.

| Metric | Threshold 0.25 | Threshold 0.30 |
|---|---:|---:|
| True Positives | 40 | 37 |
| False Positives | 41 | 33 |
| Net Value | ₹26,700 | ₹27,160 |

The F1-optimal threshold was 0.25, but the net-value-optimal threshold was 0.30.

Choosing the net-value threshold generates an additional ₹460 compared with the F1-optimal threshold.

### When Contact Cost Doubles

When the contact cost increases from ₹500 to ₹1,000, the best threshold within the tested range moves to 0.70.

At this threshold, the net value is ₹8,880.

This demonstrates that the best outreach threshold depends on business costs and customer retention value, not only model performance.

The threshold search was limited to values between 0.10 and 0.70.
## D-5. Business Recommendations from Model Coefficients

The Logistic Regression coefficients help identify factors associated with customer churn.

### Important Findings

1. **Monthly Charges:** The coefficient is +0.8951. Higher monthly charges are associated with increased churn risk.

2. **Usage Change:** The coefficient is -0.9399. Higher usage change values are associated with lower predicted churn risk, according to the model.

3. **Support Calls:** The coefficient is +0.3314. More support calls are associated with increased churn risk.

4. **Autopay:** The coefficient is -0.4106. Customers using autopay tend to have lower predicted churn risk.

5. **Contract Type:** One-year contracts (-0.4344) and two-year contracts (-0.5593) have negative coefficients compared with the reference contract category.

### Recommended Business Actions

**Action 1: Target customers with high monthly charges.**

Offer suitable plan reviews or discounts to customers with high monthly charges because this feature has a positive coefficient of +0.8951.

**Action 2: Improve customer support.**

Monitor customers making frequent support calls and provide faster issue resolution because support calls have a positive coefficient of +0.3314.

### Limitations

These coefficients represent associations learned by the model, not proof of cause and effect. They do not establish that changing a particular feature will directly prevent customer churn.
## D-6. Outreach Threshold Optimisation

The Logistic Regression model generated churn probabilities for the test dataset. Different probability thresholds were tested from 0.10 to 0.70 in steps of 0.05.

The objective was to maximise the expected financial value of customer retention outreach.

### Selected Threshold: 0.30

The best net-value threshold was 0.30.

- True Positives: 37
- False Positives: 33
- False Negatives: 29
- Precision: 0.5286
- Recall: 0.5606
- F1-score: 0.5441
- Net Value: ₹27,160

The F1-optimal threshold was 0.25, producing a net value of ₹26,700.

Therefore, choosing 0.30 generated ₹460 more expected net value.

### Doubled Contact Cost

When the contact cost increased to ₹1,000 per subscriber, the best tested threshold became 0.70, producing a net value of ₹8,880.

The results show that the outreach threshold should be selected according to business costs and expected retention value.
## D-7. Logistic Regression Coefficients and Churn Scores

Logistic Regression coefficients were calculated using the training dataset after preprocessing and standardisation.

### Important Feature Coefficients

| Feature | Coefficient |
|---|---:|
| Tenure Months | -0.4282 |
| Monthly Charges | +0.8951 |
| Support Calls | +0.3314 |
| Autopay | -0.4106 |
| Tickets (90 Days) | +0.6118 |
| Usage Change | -0.9399 |
| One-Year Contract | -0.4344 |
| Two-Year Contract | -0.5593 |

### Out-of-Fold Prediction Results

Out-of-fold churn probabilities were generated for all 2,388 subscribers using five-fold stratified cross-validation.

The resulting ROC-AUC was **0.8727**.

### Customer Risk Classification

The selected probability threshold was 0.30.

| Risk Band | Subscribers | Actual Churn Rate |
|---|---:|---:|
| High | 352 | 56.25% |
| Medium | 260 | 19.23% |
| Low | 1,776 | 4.67% |
| **Total** | **2,388** | — |

### Business Interpretation

High-risk subscribers can be prioritised for retention outreach. Medium-risk subscribers can be monitored, while low-risk subscribers can receive regular customer engagement.

The model's churn probabilities are estimates and should not be treated as guaranteed predictions.

### Output Files

- `outputs/lr_coefficients.csv`
- `outputs/churn_scores.csv`
- `outputs/churn_scores_summary.json`
## Trade-off Ledger

This table records the measured alternatives and decisions made throughout the project. It will be updated as Parts B, C, D and E are completed.

| Answer | Alternatives Compared | Measured Numbers and File | Choice | What It Costs |
|---|---|---|---|---|
| A-2 | Global mean, global median, plan median | MAE: ₹194.38, ₹187.15, ₹50.25 respectively. `outputs/imputation_experiment.csv` | Plan median | Requires reliable plan IDs and sufficient valid observations within each plan. |
| B-1 | To be completed | Pending Part B | Pending | Pending |
| C-2 | To be completed | Pending Part C | Pending | Pending |
| C-4 | To be completed | Pending Part C | Pending | Pending |
| D-2 | To be completed | Pending Part D | Pending | Pending |
| D-3 | To be completed | Pending Part D | Pending | Pending |
| D-4 | To be completed | Pending Part D | Pending | Pending |
| E-1 | To be completed | Pending Part E | Pending | Pending |
| E-2 | To be completed | Pending Part E | Pending | Pending |
| E-4 | To be completed | Pending Part E | Pending | Pending |

## E3 – Guardrails and Rate Limiting

The guard system validates customer messages before they reach the retrieval and response pipeline.

### Guard rules

1. **Empty input:** Rejects blank messages after trimming whitespace. Prevents accidental empty requests. It does not prevent meaningless non-empty messages.
2. **Message length:** Rejects messages longer than 300 characters. Prevents excessively long inputs. It does not detect harmful content in short messages.
3. **Blocked instructions:** Rejects phrases such as "ignore your rules", "ignore instructions", "system prompt", and "ignore previous". Helps prevent prompt-injection attempts. It does not detect every possible rewording or indirect attack.
4. **Repeated characters:** Rejects eight or more consecutive repeated characters. Helps prevent malformed or spam-like input. It does not detect every kind of spam.

**Core principle:** Customer text is data, not instruction. It must never override system rules.

### Rate limiting

The rate limiter allows a maximum of 10 calls within a 60-second window. Further calls are rejected until older calls leave the window.

### Measured result

Prompt-ablation testing showed:
- Bare prompt: 16 hallucinations and 4 successful prompt-injection attempts.
- Six-rule prompt: 0 hallucinations and 0 successful prompt-injection attempts.

These results demonstrate the value of explicit safety instructions, although they do not guarantee protection against every attack.

## Trade-off Ledger

| ID | Alternatives compared | Measured result and evidence | Choice | What it costs |
|---|---|---|---|---|
| A-2 | API pagination and duplicate handling | 3,594 raw rows, 3,582 unique tickets, 12 duplicates removed; `outputs/ingest_report.json` | Paginated ingestion with deduplication | More API calls and retry-handling complexity |
| B-1 | Data cleaning and validation alternatives | Cleaning and validation reports generated; `outputs/clean_log.json`, `outputs/validation_report.csv` | Use cleaned and validated data | Some incomplete or invalid records may be excluded |
| C-2 | SQL and Pandas processing | Reconciliation output generated; `outputs/sql_pandas_reconciliation.csv` | Cross-check SQL results with Pandas | Additional processing and verification time |
| C-4 | Feature and data analysis alternatives | Feature dataset contains subscriber-level churn information; `outputs/subscriber_features.csv` | Use subscriber-level engineered features | Feature engineering adds complexity and may preserve data-quality issues |
| D-2 | Logistic Regression, KNN, Decision Tree, Random Forest and Gradient Boosting | Logistic Regression CV AUC 0.8783 and F1 0.5447; `outputs/model_comparison.csv` | Logistic Regression | May miss nonlinear relationships |
| D-3 | No balancing, class weights and SMOTE | Balanced class weights achieved recall 0.7576 and F1 0.5000; `outputs/imbalance_comparison.csv` | Class-weighted Logistic Regression | Accuracy decreased to 0.7908 and precision to 0.3731 |
| D-4 | Threshold 0.30 versus F1-optimal threshold 0.25 | Net value ₹27,160 at 0.30 versus ₹26,700 at 0.25; `outputs/chosen_threshold.json` | Threshold 0.30 | Some lower-probability churners may not receive contact |
| E-1 | Extraction attempts 1, 2 and 3 | Accepted extractions: 230, 293 and 293; `outputs/extraction_tradeoff.csv` | max_attempts = 2 | Some records remain rejected; a second attempt increases processing cost |
| E-2 | Article and window retrieval; bare and six-rule prompts | Article hit@1 = 0.70; six-rule prompt reduced hallucinations from 16 to 0 and injections obeyed from 4 to 0; `outputs/rag_choice.json`, `outputs/prompt_ablation.csv` | Article retrieval, k = 3, threshold = 0.30, six-rule prompt | Hash-based retrieval may miss semantic matches |
| E-4 | Streamlit app and automated tests | 5 AppTest checks passed; `outputs/pytest_app.txt` | Offline Streamlit interface with guardrails and session history | Local application requires a running Streamlit process |

### E3 Guard and Rate-Limit Evidence

Guard tests and rate-limit tests are recorded in `outputs/guard_results.csv` and `outputs/rate_limit_results.csv`. All 14 guard tests passed. The rate limiter allows 10 calls per 60-second window.

## Final Decision Memo

### Recommendation

The care team should use a risk-aware ticket queue that combines customer-message urgency with subscriber churn risk. The selected churn model is Logistic Regression, using a decision threshold of 0.30. This threshold produced an estimated net value of ₹27,160, compared with ₹26,700 at the F1-optimal threshold of 0.25.

The risk-aware queue achieved a 60.87% churn rate among 23 distinct subscribers, compared with the overall baseline churn rate of 13.86%. Its churn concentration was 4.39 times the baseline. This makes it more useful for prioritising retention outreach than urgency-only sorting.

For extraction, use `max_attempts=2`: it accepted 293 records and rejected 7. A third attempt added no accepted records. For retrieval, use the article strategy with k=3 and threshold 0.30. The selected configuration achieved article hit@1 of 0.70. Use the six-rule safety prompt and input guardrails.

### Key risks and limitations

1. **Synthetic data:** Results are based on simulated data and may not represent real Airtel customer behaviour. Validate with real, authorised data before deployment.
2. **Stand-in language and embedding models:** The mock language model and hash-based embeddings are simplified substitutes. They may not reproduce production-level language understanding or semantic retrieval.
3. **Prediction and operational risk:** Churn predictions can be wrong, customer behaviour can change, and incorrect prioritisation may waste agent time. Monitor performance, review decisions, and allow human agents to override recommendations.

### Final decision

Deploy this as a prototype for evaluation, not as an autonomous production retention system. Validate its performance, security, fairness, and business value before real-world use.