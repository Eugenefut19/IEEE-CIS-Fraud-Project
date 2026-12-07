# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Fraud features, a first model, and a risk score per entity
# MAGIC
# MAGIC ## The story so far
# MAGIC In notebook 01 we loaded the public **IEEE-CIS Fraud Detection** data (about 590,000 card transactions, roughly 3.5% of them fraud), joined the transaction and identity files, and split the data **by time** instead of at random.
# MAGIC
# MAGIC ## What this notebook does
# MAGIC 1. Builds a **uid**: our best guess at "who is this card holder", because the dataset has no customer ID.
# MAGIC 2. Adds **behavior features** (how this uid has acted *before* the current transaction) without leaking the future.
# MAGIC 3. Trains one simple **XGBoost** model on the earliest 70% of time.
# MAGIC 4. Reads the result with a **20-bin scorecard**, the way a fraud team would.
# MAGIC 5. Rolls transaction scores up into one **risk score per uid**.
# MAGIC 6. Saves the model files that the Azure ML endpoint serves.
# MAGIC
# MAGIC **Rule of this notebook:** the test slice is never touched here. It is evaluated once, at the end, in notebook 03.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Setup
# MAGIC
# MAGIC ### Where the data lives
# MAGIC Everything is stored in Unity Catalog as `eohba.fraud.*` tables. The raw joined data is the `bronze_transactions` table from notebook 01. Tables are named *bronze* (raw) and *silver* (cleaned, with features), so the flow is easy to follow.

# COMMAND ----------

from pyspark.sql import functions as F, Window

CATALOG, SCHEMA, VOLUME = "eohba", "fraud", "fraud_data"
tbl = lambda name: f"{CATALOG}.{SCHEMA}.{name}"

raw = spark.table(tbl("bronze_transactions"))
print(raw.count(), "rows in bronze_transactions")   # expect 590,540

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Build the uid and the features
# MAGIC
# MAGIC ### What is a uid, and why do we need one?
# MAGIC Fraud is rarely about one transaction. It is about a **card or account behaving strangely over time**. But the dataset has no customer ID, and `TransactionID` is unique per transaction, so it cannot group anything.
# MAGIC
# MAGIC So we infer an entity. We combine the card and address fields (`card1`, `card2`, `card3`, `card5`, `addr1`, `addr2`) with an estimated **card start day** (the transaction day minus `D1`, the number of days since the card's first activity, as discussed in the Kaggle community). Rows that share all of these are treated as the same card holder.
# MAGIC
# MAGIC **Caveat:** this is a heuristic. It can split one real person into several uids, or occasionally merge different people. We treat it as an *inferred entity*, not a verified person.
# MAGIC
# MAGIC ### Leakage-safe history features
# MAGIC The `uid_*` features describe what this uid did **before** the current transaction: how many earlier transactions, how many in the last 24 hours, how this amount compares with its usual amount, and how long since the previous one.
# MAGIC
# MAGIC The window ends at row `-1`, so the current transaction is excluded. At real scoring time you only know the past, so the model must train on features built the same way. Using the current or future rows would be **data leakage**, and the results would look great and then fail in production.

# COMMAND ----------

card_cols = ["card1", "card2", "card3", "card5", "addr1", "addr2"]

w_all  = Window.partitionBy("uid").orderBy("TransactionDT")
w_prev = w_all.rowsBetween(Window.unboundedPreceding, -1)   # earlier rows only
w_24h  = w_all.rangeBetween(-86400, -1)                      # earlier rows within the last 24h

silver = (raw
    .withColumn("day", F.floor(F.col("TransactionDT") / 86400))
    .withColumn("card_start_day", F.col("day") - F.col("D1"))
    .withColumn("uid", F.concat_ws("_",
        *[F.coalesce(F.col(c).cast("string"), F.lit("NA")) for c in card_cols],
        F.coalesce(F.col("card_start_day").cast("string"), F.lit("NA"))))
    # simple transaction-level features
    .withColumn("log_amt", F.log1p("TransactionAmt"))
    .withColumn("amt_decimal", F.col("TransactionAmt") - F.floor("TransactionAmt"))
    .withColumn("hour", F.floor(F.col("TransactionDT") / 3600) % 24)   # relative hour (start time unknown)
    .withColumn("has_identity", F.col("id_01").isNotNull().cast("int"))
    .withColumn("email_match", F.when(F.col("P_emaildomain").isNull() | F.col("R_emaildomain").isNull(),
                                      F.lit(None).cast("int"))
                                .otherwise((F.col("P_emaildomain") == F.col("R_emaildomain")).cast("int")))
    # uid history features (past only)
    .withColumn("uid_prior_cnt", F.count("*").over(w_prev))
    .withColumn("uid_cnt_24h", F.count("*").over(w_24h))
    .withColumn("uid_amt_ratio", F.col("TransactionAmt") / F.avg("TransactionAmt").over(w_prev))
    .withColumn("uid_secs_since_prev", F.col("TransactionDT") - F.lag("TransactionDT").over(w_all)))

silver.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(tbl("silver_base"))
print("saved silver_base")

# COMMAND ----------

# MAGIC %md
# MAGIC ### The new features, in plain words
# MAGIC | Feature | What it captures |
# MAGIC |---|---|
# MAGIC | `log_amt` | Amount on a log scale, so very large amounts do not dominate |
# MAGIC | `amt_decimal` | The cents part. Many fraud tests use odd or round amounts |
# MAGIC | `hour` | Relative hour of day (the real start date is unknown) |
# MAGIC | `has_identity` | Whether device and identity data exists for the transaction |
# MAGIC | `email_match` | Whether purchaser and recipient email domains match |
# MAGIC | `uid_prior_cnt`, `uid_cnt_24h` | How active this uid has been before, and in the last day (velocity) |
# MAGIC | `uid_amt_ratio` | This amount divided by the uid's average earlier amount |
# MAGIC | `uid_secs_since_prev` | Seconds since this uid's previous transaction |

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Split by time
# MAGIC
# MAGIC ### Why not a random split?
# MAGIC A random split lets the model peek at the future: a card's later transactions could end up in training while earlier ones sit in validation. Real fraud systems always predict forward in time, so we cut the data by `TransactionDT`:
# MAGIC
# MAGIC | Slice | Share of time | Used for |
# MAGIC |---|---|---|
# MAGIC | train | earliest 70% | learning the model |
# MAGIC | valid | next 15% | early stopping and checking progress |
# MAGIC | test | latest 15% | one final honest evaluation (notebook 03) |
# MAGIC
# MAGIC `TransactionDT` is a seconds offset, not a calendar date, so we cut at the 70% and 85% quantiles. Same cut as notebook 01, now on the table that has the uid and features.

# COMMAND ----------

sb = spark.table(tbl("silver_base"))
q70, q85 = sb.approxQuantile("TransactionDT", [0.70, 0.85], 0.001)

splits = {
    "silver_train": sb.filter(F.col("TransactionDT") <= q70),
    "silver_valid": sb.filter((F.col("TransactionDT") > q70) & (F.col("TransactionDT") <= q85)),
    "silver_test":  sb.filter(F.col("TransactionDT") > q85),
}
for name, part in splits.items():
    part.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(tbl(name))
    print(name, part.count(), round(part.agg(F.avg("isFraud")).first()[0], 4))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Prepare the columns for the model
# MAGIC
# MAGIC ### Moving from Spark to pandas
# MAGIC Spark is the right tool for building features over 590K rows. XGBoost training on this size runs well in pandas, so we pull only train and valid across.
# MAGIC
# MAGIC ### Categories learned from train only
# MAGIC Text columns such as `ProductCD` or email domains are turned into categories using the **training slice only**. A category that first appears later becomes "missing", exactly as it would for a brand-new value in production. The same rule is applied by the Azure scoring script, which is why endpoint scores can match the notebook exactly.

# COMMAND ----------

import json, os
import numpy as np
import pandas as pd

num_raw = (["TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "addr2", "dist1", "dist2"]
           + [f"C{i}" for i in range(1, 15)] + [f"D{i}" for i in range(1, 16)])
eng = ["log_amt", "amt_decimal", "hour", "has_identity", "email_match",
       "uid_prior_cnt", "uid_cnt_24h", "uid_amt_ratio", "uid_secs_since_prev"]
cat_cols = (["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"]
            + [f"M{i}" for i in range(1, 10)] + ["DeviceType"])
features = num_raw + eng + cat_cols

def load(name):
    return (spark.table(tbl(name))
            .select("TransactionID", "uid", "TransactionDT", "isFraud", *features)
            .toPandas())

train, valid = load("silver_train"), load("silver_valid")
print(train.shape, valid.shape)

cats = {c: sorted(train[c].dropna().astype(str).unique().tolist()) for c in cat_cols}

def prep(df):
    X = df[features].copy()
    for c in num_raw + eng:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    for c in cat_cols:
        s = X[c].astype("string")
        s = s.where(s.isin(cats[c]), None)          # unseen or missing -> missing
        X[c] = pd.Categorical(s, categories=cats[c])
    return X

Xtr, ytr = prep(train), train["isFraud"].astype(int)
Xva, yva = prep(valid), valid["isFraud"].astype(int)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Train one simple XGBoost model
# MAGIC
# MAGIC ### Why XGBoost
# MAGIC Gradient-boosted trees handle missing values, mixed numeric and categorical columns, and interactions between features (for example, "large amount **and** brand-new card") without much preparation. It is the standard strong baseline for tabular fraud data.
# MAGIC
# MAGIC ### Early stopping
# MAGIC The model keeps adding trees while it improves on the **validation** slice. When it stops improving for 50 rounds, training stops and the best round is kept. That protects against overfitting to the training period.
# MAGIC
# MAGIC ### How to read the metrics
# MAGIC Only about 3.5% of transactions are fraud, so plain accuracy is misleading (always saying "not fraud" is 96.5% accurate). We use:
# MAGIC - **PR-AUC**: precision versus recall. A random model scores about the fraud rate, so anything far above that is real signal.
# MAGIC - **ROC-AUC**: how well fraud is ranked above non-fraud (0.5 = random, 1.0 = perfect).

# COMMAND ----------

import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

model = xgb.XGBClassifier(
    n_estimators=2000, learning_rate=0.1, max_depth=6, min_child_weight=5,
    subsample=0.8, colsample_bytree=0.8,
    tree_method="hist", enable_categorical=True,
    eval_metric="aucpr", early_stopping_rounds=50,
    n_jobs=-1, random_state=42)
model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=50)

p_va = model.predict_proba(Xva)[:, 1]
print("best iteration:", model.best_iteration)
print("valid fraud rate (what a random score would get as PR-AUC):", round(yva.mean(), 4))
print("valid PR-AUC:", round(average_precision_score(yva, p_va), 4))
print("valid ROC-AUC:", round(roc_auc_score(yva, p_va), 4))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. The 20-bin scorecard
# MAGIC
# MAGIC ### The fraud-team way to read a model
# MAGIC A fraud analyst does not ask "what is the AUC?" first. They ask: **"If I only review the riskiest slice of transactions, how much fraud do I catch?"**
# MAGIC
# MAGIC We sort transactions from highest to lowest score and cut them into **20 equal bins of 5%**. Bin 1 is the riskiest 5%. For each bin the table shows:
# MAGIC - `fraud_rate`: share of the bin that is fraud
# MAGIC - `lift`: fraud rate divided by the overall fraud rate (10x means ten times the average)
# MAGIC - `cum_pct_frauds`: share of **all** fraud caught so far (the cumulative fraud distribution)
# MAGIC - `ks`: the gap between cumulative fraud and cumulative non-fraud. The largest gap is the **KS statistic**, a classic measure of separation
# MAGIC
# MAGIC This is validation data. The same table on the test slice is in notebook 03.

# COMMAND ----------

def gains_table(y, score, bins=20):
    d = (pd.DataFrame({"y": np.asarray(y), "score": np.asarray(score)})
           .sort_values("score", ascending=False).reset_index(drop=True))
    d["bin"] = pd.qcut(d.index, bins, labels=range(1, bins + 1))      # bin 1 = riskiest 5%
    g = d.groupby("bin", observed=True).agg(
        n=("y", "size"), frauds=("y", "sum"),
        min_score=("score", "min"), max_score=("score", "max"))
    g["fraud_rate"] = g.frauds / g.n
    g["lift"] = g.fraud_rate / d.y.mean()
    g["cum_pct_pop"] = g.n.cumsum() / g.n.sum()
    g["cum_pct_frauds"] = g.frauds.cumsum() / g.frauds.sum()
    good = g.n - g.frauds
    g["cum_pct_nonfrauds"] = good.cumsum() / good.sum()
    g["ks"] = (g.cum_pct_frauds - g.cum_pct_nonfrauds).abs()
    return g

gt = gains_table(yva, p_va)
display(gt.round(4))
print("KS:", round(gt.ks.max(), 4))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. A risk score for every uid
# MAGIC
# MAGIC ### From transactions to entities
# MAGIC The model scores **transactions**. A business often wants to know **which card holder looks risky**. So each uid gets a roll-up of its transaction scores:
# MAGIC
# MAGIC | Column | Meaning |
# MAGIC |---|---|
# MAGIC | `max_score` | The riskiest thing this uid did (our main uid score) |
# MAGIC | `mean_score` | Typical risk across its transactions |
# MAGIC | `last_score` | Risk of its most recent transaction |
# MAGIC | `n_txn` | How many transactions it has |
# MAGIC | `any_fraud` | Label: 1 if any of its transactions was fraud |
# MAGIC
# MAGIC **Important caveat:** this roll-up is **retrospective** (it looks at all of a uid's transactions in the slice). It shows which entities look risky after the fact. A live system would score each transaction as it arrives.

# COMMAND ----------

def uid_scores(df, score):
    d = df[["uid", "TransactionDT", "isFraud"]].copy()
    d["score"] = np.asarray(score)
    g = (d.sort_values("TransactionDT").groupby("uid")
           .agg(n_txn=("score", "size"), max_score=("score", "max"),
                mean_score=("score", "mean"), last_score=("score", "last"),
                any_fraud=("isFraud", "max"))
           .reset_index())
    return g

uv = uid_scores(valid, p_va)
print("uids in valid:", len(uv), "| share with any fraud:", round(uv.any_fraud.mean(), 4))
print("uid-level PR-AUC (max_score):", round(average_precision_score(uv.any_fraud, uv.max_score), 4))
print("uid-level ROC-AUC (max_score):", round(roc_auc_score(uv.any_fraud, uv.max_score), 4))
gt_uid = gains_table(uv.any_fraud, uv.max_score)
display(gt_uid.round(4))
print("uid-level KS:", round(gt_uid.ks.max(), 4))

spark.createDataFrame(uv).write.format("delta").mode("overwrite").option("overwriteSchema", "true") \
     .saveAsTable(tbl("uid_scores_valid"))
display(uv.sort_values("max_score", ascending=False).head(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Save the model for Azure ML
# MAGIC
# MAGIC ### What gets saved
# MAGIC Two small files in the Unity Catalog volume:
# MAGIC - `model.json`: the trained XGBoost trees
# MAGIC - `model_meta.json`: the feature order, which columns are categorical, the category lists learned from train, and the best iteration
# MAGIC
# MAGIC The Azure ML scoring script (`score.py`) needs exactly these to rebuild the same inputs and the same predictions.
# MAGIC
# MAGIC ### Experiment tracking and a safety switch
# MAGIC The run's parameters and validation metrics are logged to **MLflow**. Saving the model files is controlled by `SAVE_MODEL_FILES`, which is **off** by default so that re-running the notebook never overwrites the model that was deployed and checked. Turn it on only if you intend to retrain and redeploy.

# COMMAND ----------

import mlflow

# MLflow: log into a user experiment (a fresh one works even if an old notebook's experiment was deleted)
try:
    user = spark.sql("select current_user()").first()[0]
    mlflow.set_experiment(f"/Users/{user}/fraud_xgb")
    with mlflow.start_run(run_name="xgb_simple_v1"):
        mlflow.log_params({"model": "xgboost", "n_features": len(features),
                           "best_iteration": int(model.best_iteration),
                           "split": "time 70/15/15"})
        mlflow.log_metric("valid_pr_auc", float(average_precision_score(yva, p_va)))
        mlflow.log_metric("valid_roc_auc", float(roc_auc_score(yva, p_va)))
        mlflow.log_metric("valid_ks", float(gt.ks.max()))
    print("MLflow run logged")
except Exception as e:
    print("MLflow logging skipped:", str(e)[:200])

# Saving model files: OFF by default so you don't overwrite the model you deployed to Azure.
# Set to True only if you intend to retrain and redeploy.
SAVE_MODEL_FILES = False

model_dir = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/models/xgb_fraud_v1"
if SAVE_MODEL_FILES:
    os.makedirs(model_dir, exist_ok=True)
    model.get_booster().save_model(f"{model_dir}/model.json")
    with open(f"{model_dir}/model_meta.json", "w") as f:
        json.dump({"features": features, "num_cols": num_raw + eng, "cat_cols": cat_cols,
                   "categories": cats, "best_iteration": int(model.best_iteration)}, f)
print(os.listdir(model_dir))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary and what comes next
# MAGIC
# MAGIC **What we built:** an inferred entity (uid), leakage-safe behavior features, a time-split XGBoost model, a 20-bin scorecard, and a risk score per uid, all saved as Delta tables.
# MAGIC
# MAGIC **What to remember when reading the numbers**
# MAGIC - The uid is a heuristic, not a verified person.
# MAGIC - The uid score is a retrospective roll-up of transaction scores.
# MAGIC - Validation numbers here guided training. The honest numbers are on the untouched test slice.
# MAGIC
# MAGIC **Next:** notebook 03 scores the test slice once, draws the scorecard charts, and explains scores with Shapley values. The Azure ML deployment files (`score.py`, `conda.yml`) live in the `azureml/` folder of the repository.
