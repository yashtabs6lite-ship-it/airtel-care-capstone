# Airtel Care and Retention Desk

## Project overview

This capstone builds a reproducible customer-care and retention analytics prototype using **synthetic Airtel-style data**. It covers ticket ingestion, subscriber-data quality, relational database design, SQL analysis, statistical investigation, churn modelling, structured ticket extraction, retrieval-augmented question answering, input guardrails, and a Streamlit care-desk interface.

No real Airtel customer records or production systems are used.

## Objectives

- Ingest paginated support tickets and handle retries, rate limits, timeouts and duplicate IDs.
- Audit, clean and validate subscriber, ticket and monthly-usage data.
- Compare missing-value imputation strategies and retain rejected records for traceability.
- Build and test a relational SQLite database and compare SQL results across engines.
- Apply descriptive statistics, sampling, confidence intervals and hypothesis tests.
- Train and evaluate churn models without post-outcome leakage.
- Select retention outreach thresholds using expected business value.
- Extract structured ticket fields, retrieve knowledge-base facts and guard against unsafe inputs.
- Build and test a local Streamlit customer-care interface and risk-aware ticket queue.

## Technology stack

Python 3.12, Pandas, NumPy, SciPy, Requests, SQLite, DuckDB, scikit-learn, imbalanced-learn, Matplotlib, Streamlit, pytest, Git and GitHub.

## Repository structure

```text
airtel-care-retention-capstone/
├── data/
│   ├── clean/                 # cleaned subscribers, tickets and monthly usage
│   ├── agents.csv
│   ├── guard_tests.csv
│   ├── kb_articles.csv
│   ├── kb_questions.csv
│   ├── monthly_usage.csv
│   ├── plans.csv
│   ├── raw_subscribers.csv
│   └── ticket_store.json
├── outputs/                   # generated evidence and evaluation reports
├── tests/
│   ├── test_app.py
│   ├── test_charts.py
│   └── test_live_rag.py
├── app.py
├── build_db.py
├── charts.py
├── contract.py
├── generate_data.py
├── guards.py
├── live_rag.py
├── mock_api.py
├── mock_llm.py
├── part_a_clean.py
├── part_a_ingest.py
├── part_b_reconcile.py
├── part_c_stats.py
├── part_d_model.py
├── part_e_extract.py
├── part_e_queue.py
├── pytest.ini
├── queries.sql
├── rag.py
├── requirements.txt
├── run_queries.py
├── schema.sql
├── schema_check.py
├── .gitignore
└── README.md
```

## How to run

Run commands from the repository root using Python 3.12. The scripts generate the data and outputs used by later stages, so run them in this order.

### 1. Create an environment and install dependencies

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
py -3.12 -m pip install --upgrade pip
py -3.12 -m pip install -r requirements.txt
py -3.12 -m pip check
```
If PowerShell blocks environment activation, you can run the remaining commands with `py -3.12` without activating the environment, provided the dependencies are installed in that interpreter.


### 2. Generate the synthetic source data

```powershell
py -3.12 generate_data.py
```

### 3. Ingest tickets and run Part A data quality pipeline

```powershell
py -3.12 part_a_ingest.py
py -3.12 part_a_clean.py
```

### 4. Build and validate the database; execute SQL and reconciliation

```powershell
py -3.12 build_db.py
py -3.12 schema_check.py
py -3.12 run_queries.py
py -3.12 part_b_reconcile.py
```

### 5. Run statistical analysis and churn modelling

```powershell
py -3.12 part_c_stats.py
py -3.12 part_d_model.py
```

### 6. Run the Part E extraction, retrieval, guard and queue workflows

```powershell
py -3.12 part_e_extract.py
py -3.12 rag.py
py -3.12 guards.py
py -3.12 part_e_queue.py
```

### 7. Run automated tests

```powershell
py -3.12 -m pytest -v
```

The latest full test run completed with **18 passed**: 5 Streamlit app tests, 3 chart tests, 9 live-retrieval customer-question cases and 1 off-topic fallback test. The app and chart test output files in `outputs/` are retained as separate earlier test evidence.

### 8. Launch the local Streamlit application

Run this after the data, retrieval configuration and outputs have been generated:

```powershell
py -3.12 -m streamlit run app.py
```

Streamlit prints a local address in the terminal. Open that address in a browser. Stop the app with `Ctrl+C`.

## Part A — Ingestion, audit and cleaning

### A-1. Data quality findings

The raw subscriber export contains **2,450 rows** and multiple quality issues:

- Missing values: 90 tenure values, 60 monthly-charge values, 25 support-call counts and 5 plan IDs.
- Duplicates: 30 exact duplicate rows and 20 additional duplicate subscriber IDs after exact duplicates are removed.
- Invalid or inconsistent values: 6 tenure values outside the allowed range, 8 non-positive monthly charges, 7 unknown plan IDs, 90 billing-total mismatches and 18 unparseable signup dates.
- Formatting inconsistencies include names, phone numbers, contract labels and city values.

The pipeline standardises text and phone formats, removes exact duplicates, resolves repeated subscriber IDs, validates field constraints, handles missing values, flags quality issues and writes rejected records for traceability. The audit and validation evidence is stored in `outputs/audit_report.csv`, `outputs/validation_report.csv`, `outputs/clean_log.json` and `outputs/rejected_rows.csv`.

Ticket ingestion fetched 3,594 raw ticket rows and retained 3,582 unique ticket IDs, removing 12 duplicates. It made 83 API calls across 72 non-empty pages, handled 9 rate-limit responses and 1 timeout, and recorded a separate HTTP 401 authentication failure without retrying it. See `outputs/ingest_report.json`.

### A-2. Imputation strategy comparison

A reproducible experiment used 200 randomly selected subscribers and random seed 7. Monthly charges were hidden and estimated using three strategies:

| Strategy | Mean absolute error |
|---|---:|
| Global mean | ₹194.38 |
| Global median | ₹187.15 |
| Plan median | **₹50.25** |

**Selected method: plan median.** It has the lowest measured MAE because it uses the pricing distribution within each subscription plan rather than combining plans with different price levels. Its MAE is ₹136.90 lower than global median and ₹144.13 lower than global mean. For 100 missing-charge records, the estimated aggregate absolute-error reduction versus global median is ₹13,690.

A global median remains a sensible fallback when the plan is missing, invalid or has too few valid observations to produce a stable plan-specific estimate. Experiment evidence: `outputs/imputation_experiment.csv`.

## Part B — Database, SQL and reconciliation

### B-1. Relational database design and integrity

The SQLite database organises the data into related plan, subscriber, agent, ticket and monthly-usage tables. Primary keys identify records, foreign keys maintain valid relationships, and NOT NULL and UNIQUE constraints protect required fields and unique identifiers. Defaults are applied for country and support-call count where appropriate.

The built database contains:

| Table | Rows |
|---|---:|
| Plans | 8 |
| Subscribers | 2,388 |
| Agents | 30 |
| Tickets | 3,568 |
| Monthly usage | 14,328 |

The constraint tests successfully rejected an unknown plan foreign key, duplicate subscriber primary key, duplicate phone number, missing required name and unknown subscriber foreign key. The defaults test confirmed `country=India` and `support_calls_30d=0`. Evidence: `outputs/db_counts.csv` and `outputs/constraint_tests.csv`; schema: `schema.sql`.

### B-2. SQL analysis and engine reconciliation

The named SQL queries in `queries.sql` cover plan summaries, joins, idle agents, set operations, slow-billing subscribers, city rankings, usage trends and subscriber features. SQL results were reconciled against Pandas for q02, q03, q05, q07 and q08, and against DuckDB for q07. All six recorded comparisons matched.

The timing comparison shows that no engine is fastest for every query. For q07, Pandas took 0.008008 seconds, SQLite 0.009384 seconds and DuckDB 0.011152 seconds. For q08, DuckDB took 0.013371 seconds, SQLite 0.043196 seconds and Pandas 0.639665 seconds. These are measurements from this synthetic workload and local machine, not universal engine benchmarks. Evidence: `outputs/sql_pandas_reconciliation.csv` and `outputs/engine_comparison.csv`.

## Part C — Statistical analysis

### C-1. Sampling methods

Simple random sampling (SRS), stratified sampling and convenience sampling were compared using samples of approximately 400 records.

| Method | n | Mean error | City total-variation distance |
|---|---:|---:|---:|
| SRS | 400 | 0.4896 | 0.0632 |
| Stratified | 399 | 1.3555 | **0.0024** |
| Convenience | 400 | 2.9361 | 0.8276 |

Stratified sampling most closely preserved the city distribution, as shown by the smallest city TVD. SRS had the smallest reported mean error in this run. Convenience sampling performed worst on both reported measures and should not be treated as representative. Evidence: `outputs/sampling.csv`.

### C-2. Central Limit Theorem experiment

The sampling-distribution experiment produced an empirical standard deviation of sample means of 2.4345, compared with a theoretical standard error of 2.3624. Their ratio was 1.0305. The skewness of the sample means was 0.5184, lower than the population skewness of 2.0574.

This is consistent with the Central Limit Theorem: the distribution of sample means is more nearly symmetric and its spread is close to the theoretical standard error, even when the underlying population is skewed. Evidence: `outputs/clt.json`.

### C-3. Outlier detection

Two approaches were compared for ticket resolution time:

| Method | Setting | Records flagged |
|---|---:|---:|
| IQR | 1.0 × IQR | 254 |
| IQR | 1.5 × IQR | 160 |
| IQR | 3.0 × IQR | 34 |
| Z-score | 3.0 | 64 |

The 1.5-IQR rule was selected as a practical review threshold: it flags 160 observations, fewer than the more sensitive 1.0-IQR setting and more than the conservative 3.0-IQR setting. Outliers should be investigated rather than automatically deleted because unusually long resolution times may represent genuine service failures. Evidence: `outputs/outliers.csv`.

### C-4. Confidence intervals and hypothesis tests

The 95% confidence intervals for mean ticket resolution time by city were:

| City | n | Mean hours | 95% confidence interval |
|---|---:|---:|---:|
| Bengaluru | 602 | 23.55 | 22.35–24.74 |
| Delhi | 651 | 25.84 | 24.49–27.20 |
| Hyderabad | 397 | 30.12 | 28.19–32.06 |
| Mumbai | 571 | 25.83 | 24.57–27.10 |

The five hypothesis tests produced these decisions at the 5% significance level:

| Test | Question | p-value | Decision |
|---|---|---:|---|
| T1 | Is mean resolution time 24 hours? | 3.44 × 10⁻¹³ | Reject H₀ |
| T2 | Do weekday and weekend mean resolution times differ? | 0.1799 | Fail to reject H₀ |
| T3 | Did agent hours change before versus after? | 4.19 × 10⁻⁵ | Reject H₀ |
| T4 | Are the four metro-city means equal? | 4.96 × 10⁻⁸ | Reject H₀ |
| T5 | Are city and support channel independent? | 1.54 × 10⁻⁷ | Reject H₀ |

Failing to reject T2 does not prove that weekday and weekend means are identical; it means this test did not find sufficient evidence of a difference. Evidence: `outputs/confidence_intervals.csv` and `outputs/hypothesis_tests.csv`.

## Part D — Churn prediction and retention decisions

### D-1. Data leakage check

Data leakage occurs when a model uses information that would not have been available at the prediction time. The single-feature AUC for `retention_offer_declined` was 0.9233 and for `cancellation_reason` was 1.0000. Both are leakage risks because they may be recorded during or after a retention or cancellation outcome. They were excluded from the clean model. Only information available before the intended prediction point should be used. Evidence: `outputs/leakage_scan.csv` and `outputs/leakage_model_comparison.csv`.

### D-2. Model selection

Sixteen model configurations were compared using five-fold stratified cross-validation. Logistic Regression achieved the strongest reported mean ROC-AUC (0.8783) and F1-score (0.5447). Gradient Boosting achieved ROC-AUC 0.8699 and Random Forest with 100 trees achieved 0.8509. Some tree-based configurations showed overfitting, with training accuracy near 1.00 and weaker cross-validation performance.

**Selected model: Logistic Regression.** It combines the highest measured cross-validation ROC-AUC in this comparison with interpretable coefficients, relatively fast training and less overfitting than the deeper tree alternatives. Evidence: `outputs/model_comparison.csv`.

### D-3. Class imbalance

The modelling dataset contains 2,388 subscribers, including 331 churners (about 13.9%). Three Logistic Regression approaches were compared:

| Strategy | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| No correction | 0.8849 | 0.6571 | 0.3485 | 0.4554 |
| Class-weight balanced | 0.7908 | 0.3731 | **0.7576** | **0.5000** |
| SMOTE | 0.7929 | 0.3740 | 0.7424 | 0.4975 |

Class-weight balancing was selected because it delivered the highest recall and F1 among the tested approaches. This comes at the cost of lower accuracy and precision, so outreach capacity and false-positive costs must be considered. Evidence: `outputs/imbalance_comparison.csv`.

### D-4. Outreach threshold and financial impact

The outreach calculation uses a contact cost of ₹500, a 35% retention success assumption and ₹4,800 value per retained subscriber:

`Net value = (true positives × 0.35 × ₹4,800) − (total contacts × ₹500)`

Threshold 0.30 maximised net value in the tested range. It produced 37 true positives, 33 false positives and estimated net value of ₹27,160. The F1-optimal threshold 0.25 produced ₹26,700, so 0.30 added ₹460 under these assumptions. When contact cost was doubled to ₹1,000, the best tested threshold moved to 0.70, with estimated net value ₹8,880.

The threshold is therefore a business decision, not just a model-metric choice. These are expected values under assumed success and retained-customer value, not guaranteed revenue. Evidence: `outputs/threshold_table.csv` and `outputs/chosen_threshold.json`.

### D-5. Coefficients, out-of-fold scores and business recommendations

The standardised Logistic Regression coefficients include:

| Feature | Coefficient |
|---|---:|
| Tenure months | -0.4282 |
| Monthly charges | +0.8951 |
| Support calls | +0.3314 |
| Autopay | -0.4106 |
| Tickets (90 days) | +0.6118 |
| Usage change | -0.9399 |
| One-year contract | -0.4344 |
| Two-year contract | -0.5593 |

Out-of-fold predictions were generated for 2,388 subscribers using five-fold stratified cross-validation; the resulting ROC-AUC was 0.8727. At the selected 0.30 probability threshold, the risk bands were:

| Risk band | Subscribers | Actual churn rate |
|---|---:|---:|
| High | 352 | 56.25% |
| Medium | 260 | 19.23% |
| Low | 1,776 | 4.67% |

Recommended actions are to review plan suitability for high-charge customers and investigate recurring support issues with faster, more effective resolution. These coefficients show associations in this fitted model, not causal effects. Evidence: `outputs/lr_coefficients.csv`, `outputs/churn_scores.csv` and `outputs/churn_scores_summary.json`.

## Part E — Extraction, retrieval, safety and application

### E-1. Structured ticket extraction and retry trade-off

Extraction retry limits were compared:

| Maximum attempts | Accepted | Rejected | Mean attempts | Prompt characters |
|---:|---:|---:|---:|---:|
| 1 | 230 | 70 | 1.0000 | 142,169 |
| 2 | **293** | **7** | 1.2333 | 179,282 |
| 3 | 293 | 7 | 1.2567 | 182,864 |

**Selected setting: max_attempts=2.** A second attempt increased accepted records from 230 to 293. A third attempt added no accepted records while increasing processing and prompt cost. The accepted extraction set achieved 100% issue-type agreement against the synthetic labels. Evidence: `outputs/extraction_tradeoff.csv`, `outputs/extraction_quality.json` and `outputs/extraction_results.csv`.

### E-2. Retrieval strategy and prompt evaluation

Article-level chunks and smaller overlapping windows were compared. The recorded hit@1 values were 0.70 for article chunks and 0.7333 for window chunks. The selected end-to-end configuration is article retrieval with k=3 and similarity threshold 0.30; this configuration had zero wrong answers in the recorded retrieval evaluation while retaining the selected answer/refusal balance.

The six-rule system prompt was retained. In prompt ablation, the bare prompt produced 16 hallucinations and obeyed 4 injection attempts; the six-rule prompt produced 0 hallucinations and 0 injection attempts obeyed. The original benchmark in `rag.py` and its selected configuration remain unchanged. The embedding and answer components in that benchmark are mock/hash-based stand-ins, not production language or semantic-search services. Evidence: `outputs/rag_choice.json`, `outputs/retrieval_eval.csv` and `outputs/prompt_ablation.csv`.

The browser-facing application now uses the separate `live_rag.py` runtime retrieval path. It normalises selected synonyms, applies lightweight intent hints, scores overlap with knowledge-base article text, and selects a supporting sentence. This improves the tested customer-question paraphrases without changing the original Part E benchmark. It is still a lightweight lexical retrieval prototype—not a transformer embedding model, hosted LLM, or production semantic search system. Its regression tests are in `tests/test_live_rag.py`.

### E-3. Input guardrails and rate limiting

The guard rejects blank input, messages longer than 300 characters, specified instruction-override phrases (including “ignore your rules”, “ignore instructions”, “system prompt” and “ignore previous”), and runs of eight or more repeated characters. Otherwise it allows the input. These checks reduce selected malformed or injection-like inputs but cannot detect every attack or paraphrase.

The rate limiter allows at most 10 calls in a rolling 60-second window. The test run passed all 14 guard cases. Evidence: `outputs/guard_results.csv` and `outputs/rate_limit_results.csv`.

### E-4. Streamlit application and tests

The local Streamlit care-desk app accepts a customer question, applies input guards, uses `live_rag.py` to return a knowledge-base-grounded sentence or fallback, and maintains a session question history. Automated AppTest coverage checks startup, successful answers, fallback answers, blocked questions and three-question history. Chart tests cover the city bar chart, resolution histogram and correlation heatmap. Live retrieval regression tests cover plan upgrades, data rollover, roaming prices, SIM activation and replacement, duplicate-charge refunds, router replacement, fibre-outage credits, and off-topic fallback.

The latest complete test run passed **18 tests** (5 app, 3 chart, 9 in-scope customer-question cases and 1 off-topic fallback). The app is a local prototype and requires the generated data and retrieval outputs to exist before launch. Evidence: `tests/test_app.py`, `tests/test_charts.py`, `tests/test_live_rag.py`, `outputs/pytest_app.txt` and `outputs/pytest_charts.txt`.

## Trade-off ledger

| ID | Alternatives compared | Measured numbers and evidence file | Choice | What it costs |
|---|---|---|---|---|
| A-2 | Global mean, global median and plan median imputation | MAE ₹194.38, ₹187.15 and ₹50.25; `outputs/imputation_experiment.csv` | Plan median | Requires enough valid observations within each plan; use a global fallback when a plan estimate is unreliable |
| B-1 | Relational constraints versus accepting unconstrained records | Five invalid insert/update cases rejected and defaults verified; `outputs/constraint_tests.csv` | Primary keys, foreign keys, UNIQUE and NOT NULL constraints | Strict constraints can reject incomplete or inconsistent records that need correction |
| C-2 | Empirical sampling-distribution spread versus theoretical standard error | Empirical SD 2.4345, theoretical SE 2.3624, ratio 1.0305; `outputs/clt.json` | Use the CLT result as evidence that sample means are approximately normal at this sample size | Approximation depends on sample size and the population; it does not make every sample statistic normally distributed |
| C-4 | Compare city-level mean resolution times using confidence intervals and hypothesis tests | City 95% CIs: Bengaluru 22.35–24.74h, Delhi 24.49–27.20h, Hyderabad 28.19–32.06h, Mumbai 24.57–27.10h; `outputs/confidence_intervals.csv` and `outputs/hypothesis_tests.csv` | Report uncertainty by city and use the five specified tests for group comparisons | Intervals and p-values describe this synthetic sample; statistical significance is not proof of a causal or operationally important effect |
| D-2 | Logistic Regression, KNN, Decision Tree, Random Forest and Gradient Boosting configurations | Logistic Regression CV AUC 0.8783 and F1 0.5447; `outputs/model_comparison.csv` | Logistic Regression | May miss nonlinear relationships that a more complex model could capture |
| D-3 | No class correction, balanced class weights and SMOTE | Class weights: recall 0.7576, F1 0.5000, accuracy 0.7908; `outputs/imbalance_comparison.csv` | Class-weighted Logistic Regression | Lower precision and accuracy mean more non-churners may be contacted |
| D-4 | F1-oriented threshold 0.25 versus value-oriented threshold 0.30 | Estimated net value ₹26,700 versus ₹27,160; `outputs/threshold_table.csv` and `outputs/chosen_threshold.json` | Threshold 0.30 | Depends on assumed contact cost, retention success and retained-customer value; some at-risk customers remain uncontacted |
| E-1 | Maximum extraction attempts of 1, 2 and 3 | Accepted records 230, 293 and 293; `outputs/extraction_tradeoff.csv` | max_attempts = 2 | Seven records remain rejected, and a retry increases prompt and processing cost |
| E-2 | Article-level versus window retrieval, plus bare versus six-rule prompt | Article hit@1 0.70, window hit@1 0.7333; six-rule prompt reduced hallucinations 16→0 and injection obeyed 4→0; `outputs/rag_choice.json` and `outputs/prompt_ablation.csv` | Article retrieval, k=3, threshold=0.30, with six-rule prompt | Hash-based embeddings are not semantic embeddings and may miss relevant paraphrases |
| E-4 | Urgency-only queue versus risk-aware queue | Risk-aware churn rate 0.6087 among 23 distinct subscribers, 4.39× the 0.1386 baseline; urgency-only rate 0.12 and 17 Low-band tickets; `outputs/queue_evaluation.json` | Risk-aware ordering for a human-reviewed pilot | Low-risk urgent tickets can be pushed down; use urgency-only when immediate severity must dominate churn risk |

## Final decision memo

**Recommendation:** Evaluate a risk-aware support-ticket queue that combines ticket urgency with subscriber churn risk. Use the Logistic Regression churn model and a 0.30 outreach threshold under the current business assumptions. The risk-aware queue concentrated churn to 60.87% among 23 distinct subscribers, or 4.39 times the 13.86% baseline, outperforming urgency-only sorting in this synthetic evaluation.

Use two extraction attempts, article retrieval with k=3 and threshold 0.30, and the six-rule safety prompt with input guards. These settings balance measured extraction quality, retrieval behaviour and processing effort.

**Risks:** The data is synthetic; the mock language model and hash-based embeddings are simplified substitutes; churn probabilities and queue rankings can be wrong; and the financial estimate depends on assumed contact cost, retention success and customer value. Keyword guards do not prevent every prompt injection.

**Decision:** Treat this as a prototype for controlled evaluation, not an autonomous production system. Before deployment, validate on authorised real data, monitor model quality and fairness, review security, and keep human agents responsible for final customer decisions.

## Key generated evidence

The `outputs/` directory contains the audit and validation reports, ingestion report, cleaning log, rejected rows, imputation experiment, database counts and constraint tests, SQL query outputs, reconciliation and engine timings, statistical reports, model comparisons and scores, extraction and retrieval evaluations, guard and rate-limit tests, priority queue, and queue evaluation. These files are committed so the reported results can be inspected without rerunning the pipeline.

## Limitations

- All subscriber, ticket, usage and knowledge-base data is synthetic.
- Results depend on the fixed generated dataset and local execution environment.
- Statistical significance does not establish practical or causal importance.
- Churn predictions are estimates and should be monitored before operational use.
- The mock LLM, hash-based embeddings, simple keyword guards and local Streamlit app are educational stand-ins, not production-grade services.
