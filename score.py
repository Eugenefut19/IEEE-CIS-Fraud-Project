"""Scoring script for the Azure ML endpoint.

Input  (JSON):  {"data": [ {"TransactionAmt": 59.0, "card1": 13926, ...}, ... ]}
                Missing features are fine (treated as null). Send one dict per transaction.
Output (JSON):  {"scores": [0.0123, ...]}   fraud probability per row, same order as the input.

The endpoint scores TRANSACTIONS from a row of features. The uid history features
(uid_prior_cnt, uid_cnt_24h, ...) must be supplied by whatever calls the endpoint,
the way a real system gets them from a feature pipeline. Rolling scores up to the uid
is done by the caller (see the Databricks parity-test cell).
"""
import json
import os

import numpy as np
import pandas as pd
import xgboost as xgb

booster = None
meta = None


def _find(name):
    """Azure ML mounts the registered model under AZUREML_MODEL_DIR; the files may sit in a subfolder."""
    root = os.environ.get("AZUREML_MODEL_DIR", ".")
    for folder, _, files in os.walk(root):
        if name in files:
            return os.path.join(folder, name)
    raise FileNotFoundError(f"{name} not found under {root}")


def init():
    global booster, meta
    booster = xgb.Booster()
    booster.load_model(_find("model.json"))
    with open(_find("model_meta.json")) as f:
        meta = json.load(f)


def _prepare(rows):
    df = pd.DataFrame(rows).reindex(columns=meta["features"])
    for c in meta["num_cols"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in meta["cat_cols"]:
        s = df[c].astype("string")
        s = s.where(s.isin(meta["categories"][c]), None)   # unseen or missing -> missing
        df[c] = pd.Categorical(s, categories=meta["categories"][c])
    return df


def run(raw_data):
    rows = json.loads(raw_data)["data"]
    df = _prepare(rows)
    dm = xgb.DMatrix(df, enable_categorical=True)
    # Use only the trees up to the early-stopping point, exactly like model.predict did in Databricks.
    scores = booster.predict(dm, iteration_range=(0, meta["best_iteration"] + 1))
    return {"scores": [float(x) for x in np.asarray(scores)]}
