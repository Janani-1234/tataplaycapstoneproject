# Tata Play Subscriber Retention & Support Copilot

## Overview

This repository implements the **Tata Play Subscriber Retention & Support Copilot**, an end-to-end internal AI tool built over 14 days across four connected Parts:

- **Part A** — Data Foundation: Audit, clean, store (SQLite), and query the raw subscriber and recharge exports.
- **Part B** — Churn Prediction: Leakage-free modeling pipeline, cost-based threshold tuning, and model serialization.
- **Part C** — Segments, Spend Model, and Revenue at Risk: K-Means segmentation, Ridge/Lasso spend regression, and priority ranking.
- **Part D** — Support Copilot: Resilient LLM client, ticket classification, structured extraction, RAG policy assistant, and AI-generated retention briefs.

All data is **synthetic and fictional**. All LLM calls use the supplied offline `mock_llm.py` (no API key or internet required for inference). The embedding model used is Chroma's built-in `ONNXMiniLM_L6_V2` (same `all-MiniLM-L6-v2` weights, runs via ONNX Runtime, one-time download of ~80 MB, no PyTorch required). All monetary values are in **Indian Rupees (INR)**.

---

## Reproduce

Run these commands in order from the repository root to fully reproduce all outputs:

```bash
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate raw synthetic data (must match reference output)
python generate_data.py
# Expected last line: generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5

# 4. Part A — audit, clean, SQLite, SQL queries
python part_a.py

# 5. Part B — churn modelling (leakage, preprocessing, tuning, threshold, test evaluation)
python part_b.py

# 6. Part C — segmentation, spend model, revenue at risk
python part_c.py

# 7. Part D tasks 1–3 — LLM client, classification, structured extraction
python part_d.py

# 8. Part D tasks 4–5 — RAG policy assistant and retention copilot
python run_d4_d5.py
```

> **Note:** `run_d4_d5.py` requires internet access on first run only to download the ONNX embedding model (~80 MB). After that it runs fully offline.

---

## Part A — Data Foundation

### A2: Audit of Raw Tables

**subscribers.csv** (2,415 rows × 17 columns):

| Column | Blank / Missing | Notes |
|---|---|---|
| subscriber_id | 0 (0%) | |
| city | 0 | 22 distinct raw spellings |
| plan_id | 0 | |
| tenure_months | 0 | |
| age | 99 (4.10%) | 6 additional values outside 10–100 |
| payment_mode | 116 (4.80%) | |
| auto_renew | 0 | 6 distinct raw spellings (Y, yes, No, N, no, Yes) |
| add_on_count | 0 | |
| monthly_recharge_inr | 0 | |
| hours_watched_per_week | 0 | |
| hd_hours_per_week | 0 | |
| sports_hours_per_week | 0 | |
| channels_watched | 0 | |
| support_calls_90d | 0 | |
| closure_request_logged | 0 | |
| next_cycle_recharge_inr | 516 (21.37%) | |
| churned | 0 | |

- **15 exact duplicate rows** (2,415 − 15 = 2,400 distinct)
- **2,400 distinct subscriber_id** values
- **99 blank age** entries; **6 age values outside 10–100** (e.g., -1, 0, 150, 999)
- **116 blank payment_mode** entries
- **22 distinct raw city spellings**
- **6 distinct raw auto_renew spellings**
- **516 blank next_cycle_recharge_inr** entries

**recharges.csv** (13,055 rows × 6 columns):

- **60 exact duplicate rows** (13,055 − 60 = 12,995 distinct recharge_id)
- **366 non-numeric amount_inr** values (e.g., "INR 498")
- **6 distinct raw status spellings** (success, SUCCESS, Success, failed, FAILED, pending)
- **10 recharge rows whose subscriber_id does not exist** in subscribers.csv

### A3: Clean Subscribers

Rules applied (in order):
1. Remove 15 exact duplicate rows → **2,400 rows remain**
2. Standardise `city`: trim whitespace, lowercase, map alternatives → exactly 7 cities:
   - Bangalore → Bengaluru, Bombay → Mumbai, Madras → Chennai, Calcutta → Kolkata, New Delhi → Delhi, Hyd → Hyderabad
3. Standardise `auto_renew`: Y/yes → Yes, N/n → No
4. Set `age` to missing (NaN) for any value outside [10, 100]
5. Replace blank `payment_mode` with NaN
6. Replace blank `next_cycle_recharge_inr` with NaN (imputation belongs in Part B)

**Reference results (exact match):**

| City | Count |
|---|---|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

- auto_renew: No 1,355 / Yes 1,045
- 104 missing `age`, 114 missing `payment_mode` after cleaning
- **514 churned subscribers (21.42%)**
- **No missing values were filled in Part A** — imputation is intentionally deferred to Part B so no test row can influence the learned statistics.

### A4: Clean Recharges

Rules applied:
1. Remove 60 exact duplicate rows
2. Remove 10 rows whose subscriber_id does not appear in the cleaned subscribers table → **12,985 rows remain**
3. Lowercase `status` → success / failed / pending
4. Convert `amount_inr` to numeric; where conversion fails (e.g., "INR 498"), replace with the subscriber's `monthly_recharge_inr` → **364 amounts rebuilt**
5. Parse `recharge_date` as a date string (YYYY-MM-DD)

**Reference results (exact match):**
- status: success 11,442 / failed 1,422 / pending 121
- 364 amounts rebuilt
- Total successful recharge amount: **INR 6,457,573**

### A5: Store and Query

Tables `subscribers`, `recharges`, `plans` stored in `data/tataplay.db` via `DataFrame.to_sql`. All queries use only **successful** recharges unless stated.

**Q1 — Revenue by plan (INNER JOIN):**

| plan_name | SUM amount_inr | AVG amount_inr | COUNT DISTINCT subscriber_id |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Confirmed with pandas `groupby` — values match exactly.

**Q2 — Subscribers who never successfully recharged (LEFT JOIN):**
- **76 subscribers** have no successful recharge
- Of those, **68 have tenure_months = 0**
- An `INNER JOIN` would silently drop these 76 subscribers because it only keeps rows with a matching recharge; with no matching success row, the subscriber disappears entirely from the result set. A `LEFT JOIN` with `WHERE recharge_id IS NULL` correctly surfaces them.

**Q3 — Ranking within a city (window functions):**

Subscribers with `RANK() = 1` per city: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4.

Kolkata first four rows:
| subscriber_id | total_spend | RANK | DENSE_RANK | ROW_NUMBER |
|---|---|---|---|---|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "the top spender per city" I would use **`DENSE_RANK() = 1`** (or equivalently `RANK() = 1`). `ROW_NUMBER()` would give exactly one row per city regardless of ties, potentially omitting equally-ranked subscribers. `RANK()` with `= 1` works correctly here but `DENSE_RANK()` is more semantically precise since it communicates that tied subscribers share the same rank position.

**Q4 — Running total for TP00010:**

| recharge_id | recharge_date | amount_inr | running_total |
|---|---|---|---|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

5 rows; running total ends at **2,490** (exact match).

---

## Part B — Churn Prediction

### B1: Problem Framing

| Question | Answer |
|---|---|
| What decision does the prediction drive? | Whether to extend a retention offer to a subscriber before they cancel |
| Who acts and what do they do differently? | Retention desk proactively contacts high-risk subscribers and offers a discount or free add-on |
| Exact target column | `churned` (1 = churned in April 2026, 0 = stayed) |
| Is the target a number, category, or absent? | Binary category |
| What does a wrong prediction cost? | False Negative (missed churner): **INR 1,200** lost revenue; False Positive (needless offer): **INR 300** |

Class balance: **514 churners out of 2,400 (21.42%)**.

### B2: Modelling Table, Split, and Leakage

Three recharge features computed as of 2026-03-31:
- `n_success_6m` — number of successful recharges (0 for subscribers with no rows)
- `n_failed_6m` — number of failed recharges
- `recency_days` — days since last successful recharge (**missing for 76 subscribers**)

**12 numeric features:** tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m, recency_days

**4 categorical features:** city, plan_id, payment_mode, auto_renew

**3-way stratified split (random_state=42):**

| Set | Rows | Churners |
|---|---|---|
| Train | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

**Target leakage columns:** `closure_request_logged` and `next_cycle_recharge_inr`.
- `closure_request_logged` is not known at prediction time — it is logged while a subscriber is in the process of leaving.
- `next_cycle_recharge_inr` is only known after the cycle ends (i.e., after the churn event).

Leakage experiment (RandomForestClassifier n_estimators=100, random_state=42):

| | Validation Accuracy | Churn F1 |
|---|---|---|
| With leakage columns | 0.983 | 0.961 |
| Without leakage columns | 0.823 | 0.514 |

The leaky score (F1 0.961) is not shippable: the model is essentially predicting from the outcome itself. When deployed, closure_request_logged would not yet exist and next_cycle_recharge_inr would be unknown, so predictions would be meaningless. The gap — from 0.961 to 0.514 — reveals that virtually all predictive signal came from the two leaked columns, not genuine behavioral patterns.

### B3: Preprocessing Pipeline

One `ColumnTransformer` fitted **on training rows only**:
- Numeric columns: `SimpleImputer(strategy="median")` → `StandardScaler`
- Categorical columns: `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`

- **31 output columns** after encoding
- **Learned median age: 38.0** (imputed into 104 blank training age values)
- **Learned mean tenure (train scaler): 22.65** vs full-data mean 22.46 — they differ because the scaler is fit only on the 1,440 training rows; the full-data mean includes all 2,400 subscribers which shifts the average slightly.
- Confirmed: **no missing values remain** after the transform.

### B4: Baselines and Overfitting

| Model | Validation Accuracy | Churn F1 |
|---|---|---|
| Majority-class baseline (always "stays") | 0.785 | 0.000 |
| Logistic Regression (max_iter=1000) | 0.833 | 0.560 |
| Unrestricted Decision Tree | — (train 1.000) | 0.459 |
| Default Random Forest (n_estimators=100) | — (train 1.000) | 0.514 |

**Decision Tree max_depth sweep:**

| Depth | Train Accuracy | Val Churn F1 |
|---|---|---|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | **0.545** |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

The widening gap between training accuracy (rising from 0.815 to 0.957) and validation F1 (peaking at depth 6 then falling) shows the tree overfitting: a greedy tree splits on training noise and memorises the training labels rather than learning generalisable patterns, so it fails to predict unseen churners reliably.

### B5: Hyperparameter Tuning with Cross-Validation

5-fold `StratifiedKFold(shuffle=True, random_state=42)` with `GridSearchCV(scoring="f1")` on training rows only.

**Logistic Regression** — C ∈ {0.01, 0.1, 1, 10, 100}:
- Best C = **100**, Mean CV F1 = **0.507** (std 0.035)
- Every C ≥ 0.1 is within 0.01 of the best score.

**Random Forest** — n_estimators ∈ {50, 100, 150}, max_depth ∈ {3, 4, 5, 6, 8}, max_features ∈ {3, 4, 5}:
- **45 combinations × 5 folds = 225 model fits**
- Best params: max_depth=8, max_features=5, n_estimators=100
- Mean CV F1 = **0.439** (std 0.061)

Logistic Regression is more consistent across folds (std 0.035 vs 0.061). Lower variance means its performance is more predictable on unseen data — critical when the model is deployed operationally and fold-to-fold swings would lead to unreliable alert thresholds.

### B6: Cost-Optimal Threshold and Test Evaluation

Cost function: `1,200 × FN + 300 × FP`

**Random Forest best validation threshold: 0.30**, cost INR 53,100
**Logistic Regression best validation threshold: 0.20**, cost INR 56,400

**Test set evaluation (selected with validation threshold, evaluated once):**

| Model | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost | % of No-Action |
|---|---|---|---|---|---|---|---|---|---|
| **Random Forest (thresh 0.30)** | 310 | 67 | 29 | 74 | 0.525 | **0.718** | **0.607** | INR 54,900 | **44.4%** |
| Logistic Regression (thresh 0.20) | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | INR 51,000 | 41.3% |

No-action cost = INR 123,600; Offer-everybody cost = INR 113,100.

**Selected model: Tuned Random Forest (threshold 0.30)** — chosen using validation cost (INR 53,100 < 56,400). On the test set it achieves Recall 0.718, F1 0.607, and cost 44.4% of no-action — all three bars are met (≤60%, Recall ≥0.55, F1 ≥0.50).

The threshold was chosen from the validation cost curve only; the test set was used exactly once at the end. No imputer, scaler, encoder, or threshold search saw test rows. The order: fit preprocessing on train → tune on train via CV → pick threshold on validation → evaluate on test.

### B7: Feature Importance and Persistence

Top 5 Random Forest features (by impurity importance):

| Feature | Importance |
|---|---|
| support_calls_90d | 0.196 |
| recency_days | 0.091 |
| tenure_months | 0.082 |
| n_success_6m | 0.079 |
| hd_hours_per_week | 0.067 |

Logistic Regression coefficient signs for key features:
- `support_calls_90d`: +1.075 (more calls → higher churn risk — frustrated customers)
- `tenure_months`: −0.511 (longer tenure → lower churn — loyalty effect)
- `n_failed_6m`: +0.211 (more payment failures → higher churn risk)
- `recency_days`: +0.273 (longer since last recharge → higher churn risk)

Model saved to `outputs/churn_model.joblib`. Reload verified: `joblib.load` and `predict_proba` reproduce identical test predictions.
`outputs/test_scores.csv` written with **480 rows** (subscriber_id, churn_probability, churned).

---

## Part C — Segments, Spend Model and Revenue at Risk

### C1: K-Means Clustering

Clustering features (all 2,400 subscribers): `tenure_months`, `hours_watched_per_week`, `monthly_recharge_inr` — standardised with `StandardScaler`.

| K | Inertia | Silhouette |
|---|---|---|
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| 4 | 2193.9 | 0.340 |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

**Chosen K = 4**: The elbow in inertia is clearest between K=2 and K=4. K=8 always has lower inertia than K=2 because adding more clusters always reduces within-cluster variance — but K=8 produces tiny, uninterpretable groups. K=2 has the highest silhouette here (0.420), meaning its two clusters are the most internally cohesive, but two segments are too coarse for actionable business targeting. K=4 balances a clear elbow, acceptable silhouette (0.340), and four interpretable business segments.

### C2: Cluster Profiles and Assignment

| Segment | Size | Mean Tenure (mo) | Mean Hours/wk | Mean Spend (INR) | Churn Rate | Recommended Action |
|---|---|---|---|---|---|---|
| **Premium** | 480 | 34.2 | 33.6 | 942 | 10.6% | VIP concierge support & priority device upgrades |
| **Family** | 543 | 34.2 | 22.2 | 560 | 13.4% | Multi-screen discounts & entertainment bundle incentives |
| **Budget** | 593 | 23.6 | 7.1 | 301 | 22.4% | Value-pack cross-sells & low-cost add-on trials |
| **At-Risk** | 784 | 6.3 | 14.9 | 514 | 32.8% | Proactive outreach & discounted renewal retention offers |

**New subscriber (tenure 4 mo, 15 h/wk, INR 520) assigned by hand:**
Scaled vector: [−1.206, −0.323, −0.143]. Euclidean distances:
- At-Risk centroid: **0.153** ← nearest
- Budget centroid: 1.708
- Family centroid: 2.094
- Premium centroid: 3.117

Hand assignment → **At-Risk**. `kmeans.predict` agrees: **True**.

Segments saved to `outputs/segments.csv` (2,400 rows: subscriber_id, segment_id, segment_name).

### C3: Collinearity and Spend Model

Correlation matrix for viewing metrics:

| | hours_watched | hd_hours | sports_hours | channels_watched |
|---|---|---|---|---|
| hours_watched_per_week | 1.000 | **0.979** | **0.947** | **0.938** |
| hd_hours_per_week | 0.979 | 1.000 | **0.927** | **0.921** |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs with |r| > 0.9: hours–HD (0.979), hours–sports (0.947), hours–channels (0.938), HD–sports (0.927), HD–channels (0.921).

**Spend model** on 1,886 non-churned subscribers, 7 features, split 80/20 (train 1,508, test 378):

| Model | Best alpha | CV R² | Test R² | MAE | RMSE |
|---|---|---|---|---|---|
| Linear Regression | — | — | 0.993 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.994 | 0.993 | 20.16 | 24.70 |
| **Lasso** | 0.1 | 0.994 | 0.993 | 20.11 | 24.65 |

**Lasso zero coefficients (alpha=0.1):** `tenure_months`, `hours_watched_per_week`, `channels_watched` — all three are highly correlated with the remaining features. Lasso removes redundant correlated features because including both a correlated pair adds noise without improving predictions; it prefers a sparse model that retains the most informative representative from each collinear group.

**Stability experiment (5 × 80% subsamples, `hours_watched_per_week` coefficient):**

| Model | Coefficients | Pop. std (ddof=0) |
|---|---|---|
| Linear Regression | [−5.73, −1.71, −4.84, −7.74, −4.73] | **1.945** |
| Ridge (alpha=30) | [13.26, 15.55, 13.58, 13.02, 13.79] | **0.896** |

Ridge's coefficient is roughly twice as stable (std ~0.90 vs ~1.95). When features are highly correlated, OLS solutions are ill-conditioned — small changes in the training sample cause large swings in individual coefficients. Ridge's L2 penalty shrinks all coefficients toward zero, stabilising them. This means you cannot trust the sign or magnitude of an individual OLS coefficient in this setting, but Ridge's coefficient gives a reliable signal.

### C4: Revenue at Risk

For all 480 test subscribers, predicted next-cycle recharge with the best Ridge pipeline and computed:

> `revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr`

Top 15 by revenue at risk saved to `outputs/retention_priority.csv`:
- **12 of 15 (80%) actually churned** — well above the ≥9 bar.
- This list is built from test-set subscribers whose actual outcome is already known, so it illustrates the method; it is not a forward-looking evaluation.

---

## Part D — Support Copilot

### D1: LLM Client (`llm_client.py`)

`call_llm(messages, temperature=0.0, max_tokens=300)` wraps `mock_llm.post`:
- Builds `Authorization: Bearer mock-api-key` and `Content-Type: application/json` headers
- Payload: `{"model": "openai/gpt-4o-mini", "messages": ..., "temperature": ..., "max_tokens": ...}`
- Retries on **HTTP 429 only**, up to 3 retries, waiting `BASE_DELAY × 2ⁿ` seconds (n=0,1,2; BASE_DELAY=0.05)
- Raises `PermissionError` for 401, `FileNotFoundError` for 404, `ValueError` for 400
- Notes when `finish_reason == "length"` (truncation occurred)
- When `LLM_MODE=live` env var is set, switches to `requests.post` with `OPENROUTER_API_KEY` from environment (key never committed to code)

**Verification results:**

| Test | Result |
|---|---|
| (a) No auth header | 401 ✓ |
| (a) Wrong URL | 404 ✓ |
| (b) max_tokens=3 | finish_reason = "length" ✓ |
| (c) Without history: "What is my name?" | "I do not know your name." ✓ |
| (c) With prior turn "My name is Asha." | "Your name is Asha." ✓ |
| (d) 30 calls recover 3 rate-limited responses using 33 total mock_llm.post calls | ✓ |

### D2: Prompt Design and Few-Shot Ticket Classification

Classifier built with `ChatPromptTemplate | call_llm_function | StrOutputParser`. Tested on **146 readable tickets** (4 `...` tickets dropped):

| Prompt | Valid Labels | Accuracy | Recovered 429s |
|---|---|---|---|
| Weak ("TICKET CLASSIFIER. Classify the ticket.") | 0/146 (0%) | 0% | 18 |
| Strong Zero-Shot | 146/146 (100%) | 84.25% | 18 |
| **Few-Shot (13 examples)** | 146/146 (100%) | **97.26%** | 18 |

Results saved to `outputs/ticket_classification.csv`.

**Four tickets few-shot still gets wrong** (all mention two intents):
- T0041: "My last recharge went through fine, now I want to move to the Premium plan." → predicted *billing* (mentions recharge), true *plan_change*
- T0094: "I want to cancel my subscription because the picture keeps freezing." → predicted *signal*, true *cancellation*
- T0110 / T0136: "I do not want to cancel, but there is no signal since last night." → predicted *cancellation*, true *signal*

All four failures mention two intents simultaneously. The model latches onto the more-keyword-rich topic. Chain-of-thought prompting would be worth the extra token cost in a real deployment where classification errors are costly — it would let the model reason step-by-step ("what is the subscriber's *primary* request?") before emitting a label. Here it is not needed: 97.26% accuracy already meets the bar and 18 rate-limited calls are recovered automatically per run.

### D3: Validated Structured Extraction with Retry

**Pydantic model `TicketRecord`** — subscriber_id (Optional[str]), category (Literal of 5 values), urgency (int, 1–5), wants_refund (bool).

Validation demonstrations:
1. Input `urgency="3"` → parsed as integer `3` (Pydantic coerces)
2. Input `urgency=9` → `ValidationError` on field `urgency` (type `greater_than_equal`)
3. Input `category="refund"` → `ValidationError` on field `category`

Pipeline: `PydanticOutputParser` with `get_format_instructions()` injected via `partial`. On parse failure, appends `VALIDATION ERROR: <err>` user message up to 2 retries. Unreadable `...` tickets flagged as `manual_review` without crashing.

**All 150 tickets processed in file order after `mock_llm.reset()`:**

| Outcome | Count |
|---|---|
| Valid on 1st attempt | 118 |
| Valid after 1 retry | 28 |
| Manual review (4 `...` tickets) | 4 |
| First-attempt failures total | 32 |
| — Invalid JSON (chatty prose / unreadable) | 16 |
| — Schema violations: urgency=7 | 6 |
| — Schema violations: category "Billing Issue" | 10 |
| Recovered 429s | 23 |
| `wants_refund = True` in valid records | 31 |
| `subscriber_id = null` in valid records | 75 |

Results saved to `outputs/ticket_extractions.jsonl` (one JSON line per ticket).

### D4: Retrieval-Augmented Policy Assistant

**4(a) Chunking** (`size=400, overlap=60`; step = 340 chars):
- cancellation_policy.txt: 2 chunks
- plan_change_policy.txt: 3 chunks
- recharge_and_refund_policy.txt: 3 chunks
- retention_offers_policy.txt: 3 chunks
- technical_support_policy.txt: 2 chunks
- **Total: 13 chunks** (exact match)

**4(b) Embedding and store:** In-memory `chromadb.Client()`, collection with `metadata={"hnsw:space": "cosine"}` (similarity = 1 − distance), `ONNXMiniLM_L6_V2` embedding function (same `all-MiniLM-L6-v2` weights via ONNX Runtime; used instead of SentenceTransformer because PyTorch is not available; stated in README per instructions).

**4(c) Retrieval evaluation** (16 questions from `policy_eval.csv`):

| Metric | Result |
|---|---|
| Top-3 file hits (12 answerable) | **12/12** |
| Top-1 file hits (12 answerable) | **12/12** |
| Top-1 similarity range (answerable) | 0.334 – 0.637 (mean 0.514) |
| Top-1 similarity (4 unanswerable) | 0.069, −0.047, 0.295, 0.304 |
| Keyword baseline top-1 correct | 8/12 |

Meaning-based search beats keyword matching (12/12 vs 8/12) because semantic embeddings capture paraphrases and synonyms ("top-up" = "recharge", "long-term" = "tenure") that exact keyword counts miss. The unanswerable question that comes closest to being answerable is the student-discount query (top-1 similarity 0.304) — it mentions "discount" which shares vocabulary with the retention-offers policy.

**4(d) Calibration and grounding:**
- Rejection threshold: **0.32** (midpoint of lowest answerable similarity 0.334 and highest unanswerable 0.304; window is ~0.03 — a different embedding build could flip a borderline question)
- **Grounded answers containing expected fact: 12/12** (every answerable question answered correctly)
- **Unanswerable questions receiving fallback: 4/4**
- With ungrounded prompt: every question receives a confident invented answer ("3 working days", "INR 500") regardless of factual accuracy

Results saved to `outputs/rag_eval.csv`.

**4(e) Chunk size experiment (size=200, overlap=30 → 25 chunks):**

| Chunk size | Expected fact in top-3 | Grounded answers correct |
|---|---|---|
| 400/60 (13 chunks) | 12/12 | 12/12 |
| **200/30 (25 chunks)** | **11/12** | **8/12** |

Smaller chunks lose information because a single policy sentence that spans two ideas may be split at an awkward boundary, leaving half the answer in one chunk and the other half in a separate chunk that may not be retrieved. The 400-character chunk is large enough to contain a complete policy rule in context, while the 200-character chunk risks cutting mid-sentence and leaving the critical numeric fact (e.g., "within 5 working days") in a chunk that scores lower than the question-matching fragment.

### D5: Retention Copilot (`copilot.py`)

`build_brief(subscriber_id)`:
1. Reads `tenure_months` and `n_failed_6m` from SQLite (SQL query on `recharges` table, counting failed status rows as of 2026-03-31)
2. Builds full 16-feature vector using the shared `features.py` function (same as Part B)
3. Re-scores churn probability with `outputs/churn_model.joblib` — asserts agreement with `test_scores.csv` to 4 decimal places
4. Derives risk band: **High ≥ 0.40, Medium ≥ 0.20, Low < 0.20**
5. Reads segment name from `outputs/segments.csv`
6. Retrieves top-3 policy chunks with query `"retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {failed_recharges_6m} failed recharges"`
7. Calls model with `RETENTION BRIEF` system message; validates JSON reply with `RetentionBrief` Pydantic model
8. Consistency checks: returned `subscriber_id` and `risk_band` must match inputs; `policy_source` must be a real policy file name

**All 15 retention briefs generated and validated:**

| Risk Band | Count |
|---|---|
| High | 14 |
| Medium | 1 |

| Recommended Action | Count |
|---|---|
| Offer a free add-on pack for 2 months | 6 |
| Offer an auto-renew setup call and a 7 day grace extension | 4 |
| Offer a loyalty discount of 15 percent on the next three recharges | 4 |
| No retention offer applies; keep monitoring the account | 1 |

**Policy rule verified in text (`retention_offers_policy.txt`):**
- High risk + ≥3 failed recharges → auto-renew setup call and 7-day grace extension
- High risk + tenure ≥12 months (and < 3 failures) → loyalty discount of 15%
- High risk + tenure < 12 months (and < 3 failures) → free add-on pack for 2 months
- Medium / Low risk → no offer

Every brief carries `policy_source = retention_offers_policy.txt`. Results saved to `outputs/retention_briefs.jsonl`.

---

## Limitations and Next Steps

1. **Synthetic data**: All subscribers, recharges, and tickets are generated by a fixed random seed. The churn logit formula, cluster archetypes, and policy documents are designed rather than learned from real Tata Play operations. Models trained on synthetic data may not generalise to real user behaviour.

2. **Single observation window**: The dataset covers only October 2025–March 2026 (6 months). Seasonal patterns (cricket season, festivals, school holidays) and long-term trends cannot be captured.

3. **Deterministic mock LLM**: `mock_llm.py` uses rule-based keyword matching rather than a real language model. Classification, extraction, and brief generation results are therefore deterministic and do not reflect the variance, reasoning quality, or failure modes of a production LLM.

4. **Test-set-based priority list**: `retention_priority.csv` is derived from the Part B test set where actual churn outcomes are already known. In production, the model would score active subscribers whose April 2026 outcome has not yet occurred.

5. **Thin retrieval threshold margin**: The similarity window between the lowest answerable question (0.334) and the highest unanswerable question (0.304) is only ~0.03. A different embedding model build, library version, or chunk boundary could shift a borderline question across the threshold. A larger policy corpus would likely create a wider gap.
