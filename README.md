# Fraud Detection on Azure: IEEE-CIS

An end-to-end card-fraud project built the way a fraud team would build it: infer who the card holder is, engineer behavior features without leaking the future, score every transaction, read the model with a 20-bin scorecard, explain it with Shapley values, and serve it from an Azure ML endpoint.

**Stack:** Azure Databricks (Spark, Delta Lake, Unity Catalog) · XGBoost · MLflow · Azure Machine Learning (managed online endpoint) · SHAP (XGBoost `pred_contribs`) · Python

---

## Results at a glance

All numbers below come from the **held-out test slice**: the latest 15% of transactions in time, never used for training or tuning.

| Metric (test slice) | Result | Context |
|---|---|---|
| Fraud rate | 3.5% | What a random score would achieve as PR-AUC |
| **PR-AUC** | **0.50** | **14x the 3.5% baseline** |
| **KS** | **65.5** | Separation between fraud and non-fraud scores |
| **Fraud caught in the riskiest 10% of transactions** | **70%** | Bins 1-2 of 20 |
| **Fraud caught in the riskiest 20% of transactions** | **82%** | Bins 1-4 of 20 |
| Fraud caught in the riskiest 20% of uids | 88% | Entity-level roll-up (see below) |

In plain terms: if an analyst reviews only the riskiest one in five transactions, they see about four out of every five frauds.

---

## The 20-bin scorecard

Fraud teams judge a model by a simple question: *if I only review the riskiest slice, how much fraud do I catch?* The scorecard answers it. Transactions are sorted by score and cut into 20 equal bins of 5%. Bin 1 is the riskiest.

![Transaction-level scorecard on the test slice](docs/scorecard_test_transactions.png)

**How to read it**
- **Left:** fraud rate in each bin. The riskiest 5% of transactions is **40% fraud**, an **11.5x lift** over the 3.5% average. By bin 10 the fraud rate is below the average.
- **Middle:** cumulative gains. Reviewing the riskiest 10% catches **70%** of all fraud, and the riskiest 20% catches **82%**. The dashed line is what random review would achieve.
- **Right:** KS separation. The cumulative fraud curve (blue) pulls away from the cumulative non-fraud curve (orange). The largest gap is **65.5 points**.

### Scores per entity (uid)

The dataset has no customer ID, so the project infers an entity, the **uid**, from card, address and card-start-day fields, then rolls each uid's transaction scores up to its highest score (`max_score`).

![Entity-level scorecard on the test slice](docs/scorecard_test_uids.png)

On the test slice, 3.1% of uids contain fraud. The riskiest 5% of uids is **42% fraud (13.5x lift)**, the riskiest 10% catches **78%** of fraudulent uids, the riskiest 20% catches **88%**, and KS is **71.2**.

### Full 20-bin tables

Every bin, with the number of rows, frauds, score range, fraud rate, lift and cumulative share of fraud caught. GitHub shows each CSV as a sortable table.

| Slice | Level | Table |
|---|---|---|
| Test (final, evaluated once) | Transactions | [`test_bins_transactions.csv`](docs/test_bins_transactions.csv) |
| Test (final, evaluated once) | uids | [`test_bins_uids.csv`](docs/test_bins_uids.csv) |
| Validation (used for early stopping) | Transactions | [`valid_bins_transactions.csv`](docs/valid_bins_transactions.csv) |
| Validation (used for early stopping) | uids | [`valid_bins_uids.csv`](docs/valid_bins_uids.csv) |

The validation tables guided training, so they look slightly better than the test tables (for example, the riskiest 20% of validation transactions catch 86% of fraud versus 82% on test). The test tables are the honest numbers.

Column guide: `n` rows in the bin, `frauds` frauds in the bin, `fraud_rate` = frauds / n, `lift` = fraud rate divided by the overall rate, `cum_pct_pop` and `cum_pct_frauds` = cumulative share of rows and of all fraud (riskiest bin first), `ks` = gap between cumulative fraud and cumulative non-fraud.

---

## Why the model decides what it decides: Shapley values

A risk score is only useful if a business user can see *why* it is high. The project uses **Shapley values**, computed with XGBoost's built-in `pred_contribs`. For every transaction they split the model's score into a contribution from each feature: how much that feature pushed the score **up** (toward fraud) or **down**. The contributions add up exactly to the model's raw score, and the code checks this.

Forty-plus individual columns are too many for a business reader, so features are grouped into **families** (Counts, Time gaps, Card & address, Email, Amount, and so on).

![Shapley importance by feature family and by individual feature](docs/shap_importance.png)

**What drives scores overall**
- **Counts (C)** and **Time gaps (D)** lead by a wide margin. In this dataset the C columns count how many cards, addresses or devices are linked to a payment card, and the D columns are time intervals such as days since an earlier transaction.
- **Card & address** and **Email** come next.
- The behavior features built in this project (**Card-holder history**) contribute meaningfully but rank below the dataset's own count and timing columns.
- **Device & identity** ranks lowest here, partly because identity data exists for only a subset of transactions.

### Explaining one transaction

For the riskiest transaction in the test slice (score 1.00), the same method shows which families pushed the score up (orange) and which pulled it down (blue):

![Shapley explanation of the riskiest test transaction](docs/shap_top_transaction.png)

The score is driven overwhelmingly by the **Counts (C)** family, followed by **Time gaps (D)** and **Card & address**. The transaction amount, time of day and match flags pushed slightly the other way, but not nearly enough to offset the rest.

For the riskiest uids, the project turns this into plain-language **reason codes in English and Japanese**, for example "Unusual counts of linked cards, addresses or devices", saved in the `reason_codes_test` table.

**How to read Shapley values responsibly**
- Units are **log-odds**, the model's internal scale, not percentage points. Positive means "more likely fraud".
- They explain **the model**, not the world. A reason code says what the model reacted to, not what caused the fraud.
- Correlated features share credit, especially the C and D columns. That is why feature **families** are the dependable view and single features are a detail view.

---

## How it was built

1. **Load and join.** The transaction and identity files are joined on `TransactionID` (590,540 rows, about 3.5% fraud) and stored as Delta tables in Unity Catalog.
2. **Split by time, not at random.** The earliest 70% of time trains the model, the next 15% validates it, and the latest 15% is the test slice, evaluated once at the end. This mirrors production, where the model always predicts the future.
3. **Infer the entity.** The uid combines `card1`, `card2`, `card3`, `card5`, `addr1`, `addr2` and an estimated card start day (transaction day minus `D1`).
4. **Engineer leakage-safe features.** Velocity and behavior features per uid (earlier transaction count, count in the last 24 hours, amount compared with the uid's history, seconds since the previous transaction). Every window ends **before** the current row, so the model never sees the future.
5. **Train XGBoost** with early stopping on the validation slice. Categories are learned from the training slice only; unseen values become missing, as they would in production.
6. **Evaluate.** PR-AUC against the fraud-rate baseline, ROC-AUC, KS, and the 20-bin gains table.
7. **Roll up to uids.** Each uid gets `max_score`, `mean_score`, `last_score` and a transaction count.
8. **Explain.** Shapley values by feature family, and reason codes for the riskiest uids.
9. **Deploy.** The model is registered in Azure ML and served from a managed online endpoint.

---

## Deployment on Azure ML

- **Model:** XGBoost trees plus a small metadata file (feature order and category levels), registered as `fraud-xgb-v1`.
- **Environment:** a custom Docker image with a conda file (`azureml/conda.yml`), including the AzureML inference server and a pinned XGBoost version.
- **Scoring script:** `azureml/score.py` loads the model once at startup and scores JSON rows sent to the endpoint.
- **Endpoint:** a managed online endpoint with key authentication, tested through the studio and from Databricks over REST.
- **Parity check:** 265 transactions from 150 random validation uids were scored by both the endpoint and the local model. The maximum absolute difference was **0**, at the transaction level and for the uid-level `max_score`.

The endpoint was deleted after testing to avoid idle compute cost. It can be recreated from the registered model, `score.py` and `conda.yml`.

```json
POST <endpoint-url>/score
{"data": [{"TransactionAmt": 59.0, "ProductCD": "W", "...": "..."}]}

{"scores": [0.0005]}
```

---

## Repository layout

```
.
├── Fraud_Detection_Project.ipynb    01 · load, join, time-based split
├── 02_features_model_scores.ipynb   02 · uid, features, XGBoost, scorecard, uid scores
├── 03_test_scorecard_shap.ipynb     03 · test evaluation, scorecard charts, Shapley values
├── azureml/
│   ├── score.py                     Azure ML scoring script
│   └── conda.yml                    Environment definition
└── docs/                            Charts used in this README
```

## Reproducing it

1. Download the **IEEE-CIS Fraud Detection** data from Kaggle (`train_transaction.csv` and `train_identity.csv`). The data is not included in this repository.
2. In Azure Databricks, upload the CSVs to a Unity Catalog volume and run notebooks 01, 02 and 03 in order.
3. To deploy, register the model files in Azure ML, create the environment from `azureml/conda.yml`, and create a managed online endpoint with `azureml/score.py`.

Secrets are never stored in this repository: endpoint keys are entered at run time and the endpoint used for testing has been deleted.

---

## Limitations and honest notes

- **The uid is a heuristic.** It can split one real card holder into several uids or occasionally merge different ones. Treat it as an inferred entity, not a verified person.
- **The uid score is retrospective.** It rolls up all of a uid's transactions in a time slice. A live system would score each transaction as it arrives.
- **The endpoint expects precomputed history features.** In production, a feature pipeline would compute the `uid_*` features before calling the endpoint.
- **Time is relative.** `TransactionDT` is a seconds offset, not a calendar date, so the "hour" feature is a relative hour.
- **One dataset, one model.** This is a learning and portfolio project on public data, not a claim about performance on any lender's portfolio.

## Author

**Eugene Ohba** · Data Scientist · [GitHub](https://github.com/Eugenefut19)
