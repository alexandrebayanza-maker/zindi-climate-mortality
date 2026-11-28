# ===== FINAL EXPERIMENT CELL (exp08) =====
# Needs (one time, in a separate cell):  %pip install lightgbm catboost xgboost
# Then restart the notebook and run this cell. It works by itself.

EXPERIMENT_NAME = "final_no_zone"
BLEND = "balanced"   # "standard"  = CatBoost + XGBoost + ExtraTrees
                     # "balanced"  = tuned LightGBM + CatBoost + XGBoost + ExtraTrees  (recommended)
                     # "tuned"     = tuned LightGBM only
USE_OUTSIDE_CLIMATE = True   # uses outside_climate_features.csv if the file exists

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.ensemble import ExtraTreesClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from xgboost import XGBClassifier

# 1. Load and glue the files
tr = pd.read_csv("Train.csv")
te = pd.read_csv("Test.csv")
cf = pd.read_csv("climate_features.csv").drop(columns=["deathdate"])
tr = tr.merge(cf, on="ID", how="left")
te = te.merge(cf, on="ID", how="left")
if USE_OUTSIDE_CLIMATE and os.path.exists("outside_climate_features.csv"):
    ext = pd.read_csv("outside_climate_features.csv")
    tr = tr.merge(ext, on="ID", how="left")
    te = te.merge(ext, on="ID", how="left")
    print("Using outside climate clues:", [c for c in ext.columns if c != "ID"])
else:
    print("Not using outside climate clues")

# 2. Make clues
def add_clues(df):
    df = df.copy()
    date = pd.to_datetime(df["deathdate"])
    df["day_of_year"] = date.dt.dayofyear
    df["year"] = date.dt.year
    df["temperature_range"] = df["max_temperature"] - df["min_temperature"]
    df["is_under_5"] = (df["age"] <= 5).astype(int)
    df["is_baby"] = (df["age"] < 1).astype(int)
    df["is_old"] = (df["age"] >= 60).astype(int)
    df["rainy_season"] = date.dt.month.isin([3, 4, 5, 9, 10, 11]).astype(int)
    df["adult_woman"] = ((df["gender"] == "Female") & (df["age"].between(16, 59))).astype(int)
    # text to numbers (all models below need numbers)
    df["gender"] = (df["gender"] == "Male").astype(int)
    df["zone"] = (df["zone"] == "Rural").astype(int)
    # remove: place tags, a column that is always 0, and the raw date
    return df.drop(columns=["deathdate", "slope", "elevation", "hot_days_30d"])

tr, te = add_clues(tr), add_clues(te)
y = tr["is_climate_sensitive"]
villages = tr["location"]
drop = ["is_climate_sensitive", "ID", "location", "latitude", "longitude"]
X = tr.drop(columns=drop)
X_te = te.drop(columns=[c for c in drop if c in te.columns])
KEEP = ["age", "gender", "is_under_5", "is_baby", "is_old", "adult_woman", "year"]
X, X_te = X[KEEP], X_te[KEEP]
print("Number of clues:", X.shape[1])

# 3. The models (settings for tuned LightGBM were found with Optuna, then fixed here)
TUNED_LGBM = dict(n_estimators=200, learning_rate=0.0056, num_leaves=8, min_child_samples=26,
                  subsample=0.61, subsample_freq=1, colsample_bytree=0.93,
                  reg_lambda=0.14, reg_alpha=0.0089, verbose=-1)
MODELS = {
    "tuned_lgbm": lambda s: LGBMClassifier(**TUNED_LGBM, random_state=s),
    "catboost":   lambda s: CatBoostClassifier(iterations=500, depth=4, learning_rate=0.03,
                                               l2_leaf_reg=5, random_seed=s, verbose=0),
    "xgboost":    lambda s: XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.03,
                                          subsample=0.8, colsample_bytree=0.8,
                                          min_child_weight=5, random_state=s, verbosity=0),
    "extratrees": lambda s: ExtraTreesClassifier(n_estimators=500, min_samples_leaf=10,
                                                 max_features=0.7, random_state=s, n_jobs=-1),
}
TEAMS = {"standard": ["catboost", "xgboost", "extratrees"],
         "balanced": ["tuned_lgbm", "catboost", "xgboost", "extratrees"],
         "tuned":    ["tuned_lgbm"]}[BLEND]
SEEDS = [0, 1, 2]

def predict_blend(X_learn, y_learn, X_new):
    team_chances = []
    for name in TEAMS:
        seed_chances = [MODELS[name](s).fit(X_learn, y_learn).predict_proba(X_new)[:, 1] for s in SEEDS]
        team_chances.append(np.mean(seed_chances, axis=0))
    return np.mean(team_chances, axis=0)   # every team votes equally

# 4. Fair check: 5 tests, each one hides different villages
scores, yes_rates = [], []
for i, (a, b) in enumerate(GroupKFold(n_splits=5).split(X, y, villages), 1):
    p = predict_blend(X.iloc[a], y.iloc[a], X.iloc[b])
    f1 = f1_score(y.iloc[b], (p >= 0.5).astype(int))
    auc = roc_auc_score(y.iloc[b], p)
    scores.append(0.6 * f1 + 0.4 * auc)
    yes_rates.append((p >= 0.5).mean())
    print(f"Test {i}: F1 {f1:.3f}  AUC {auc:.3f}  Final {scores[-1]:.3f}")
print(f"AVERAGE FINAL SCORE: {np.mean(scores):.3f}   <-- compare this number")
print(f"Model says 'yes' for {np.mean(yes_rates):.0%} of deaths (real rate in Train: {y.mean():.0%})")

# 5. Train on everything and save the submission
p = predict_blend(X, y, X_te)
pd.DataFrame({"ID": te["ID"], "TargetF1": (p >= 0.5).astype(int), "TargetRAUC": p}) \
  .to_csv(f"{EXPERIMENT_NAME}.csv", index=False)
print(f"Saved {EXPERIMENT_NAME}.csv, ready to upload to Zindi")