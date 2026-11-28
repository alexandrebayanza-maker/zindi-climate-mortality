# ===== TEAM COMBINED MODEL: Ngolo's team model + teammate Model 2 + teammate Model 4 =====
# One cell, nothing to run before. Needs Train.csv, Test.csv, climate_features.csv in the folder.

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

# ===== Part 2: teammate models (Model 2 and Model 4) =====
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

# --- Model 2 (teammate): CatBoost with ALL clues, climate included (zone kept, place columns removed) ---
place = ["is_climate_sensitive", "ID", "location", "latitude", "longitude"]
X2, X2_te = tr.drop(columns=place), te.drop(columns=[c for c in place if c in te.columns])
def model2(Xa, ya, Xb):
    return np.mean([CatBoostClassifier(iterations=500, depth=4, learning_rate=0.03, l2_leaf_reg=5,
                                       random_seed=s, verbose=0).fit(Xa, ya).predict_proba(Xb)[:, 1]
                    for s in SEEDS], axis=0)

# --- Model 4 (teammate): one logistic model per age group, with its own smooth year curve ---
def age_group(a):
    a = np.asarray(a)
    return np.select([a < 1, a <= 5, a < 16, a < 60], [0, 1, 2, 3], default=4)
def make_design(df, spl, a_mu, a_sd):
    yc = ((df["year"].values - 2015) / 5.0)[:, None]
    male = df["gender"].values[:, None].astype(float)
    age_s = ((df["age"].values - a_mu) / a_sd)[:, None]
    return np.hstack([spl.transform(df[["year"]].values.astype(float)), male, male * yc, age_s])
def model4(Xa, ya, Xb):
    ya = np.asarray(ya); ga, gb = age_group(Xa["age"].values), age_group(Xb["age"].values)
    out = np.zeros(len(Xb))
    for g in range(5):
        ml, mn = (ga == g), (gb == g)
        if mn.sum() == 0:
            continue
        yg = ya[ml]
        if ml.sum() < 20 or len(np.unique(yg)) < 2:
            out[mn] = yg.mean() if ml.sum() else 0.5
            continue
        Xg = Xa[ml]
        spl = SplineTransformer(n_knots=5 if ml.sum() > 300 else 4, degree=2,
                                extrapolation="constant").fit(Xg[["year"]].values.astype(float))
        a_mu, a_sd = Xg["age"].mean(), Xg["age"].std() + 1e-6
        lr = LogisticRegression(C=0.5 if ml.sum() > 300 else 0.1, max_iter=2000) \
            .fit(make_design(Xg, spl, a_mu, a_sd), yg)
        out[mn] = lr.predict_proba(make_design(Xb[mn], spl, a_mu, a_sd))[:, 1]
    return out

# ===== Part 3: combine (ours 60% + Model 2 20% + Model 4 20%) =====
W_OURS, W_M2, W_M4 = 0.6, 0.2, 0.2
def combined(idx_a, idx_b=None):
    """idx_b=None means: train on all training rows and predict the test set."""
    if idx_b is None:
        p1 = predict_blend(X, y, X_te); p2 = model2(X2, y, X2_te); p4 = model4(X, y, X_te)
    else:
        p1 = predict_blend(X.iloc[idx_a], y.iloc[idx_a], X.iloc[idx_b])
        p2 = model2(X2.iloc[idx_a], y.iloc[idx_a], X2.iloc[idx_b])
        p4 = model4(X.iloc[idx_a], y.iloc[idx_a], X.iloc[idx_b])
    return W_OURS * p1 + W_M2 * p2 + W_M4 * p4

RUN_CHECK = False   # True = also print the 5-test village score (slower)
if RUN_CHECK:
    scores = []
    for i, (a, b) in enumerate(GroupKFold(n_splits=5).split(X, y, villages), 1):
        p = combined(a, b)
        f1 = f1_score(y.iloc[b], (p >= 0.5).astype(int)); auc = roc_auc_score(y.iloc[b], p)
        scores.append(0.6 * f1 + 0.4 * auc)
        print(f"Test {i}: F1 {f1:.3f}  AUC {auc:.3f}  Final {scores[-1]:.3f}")
    print(f"AVERAGE FINAL SCORE: {np.mean(scores):.3f}")

EXPERIMENT_NAME = "team_combined_60_20_20"
p = combined(None)
pd.DataFrame({"ID": te["ID"], "TargetF1": (p >= 0.5).astype(int), "TargetRAUC": p}).to_csv(f"{EXPERIMENT_NAME}.csv", index=False)
print(f"Saved {EXPERIMENT_NAME}.csv   (says yes for {np.mean(p >= 0.5):.0%} of test deaths)")
