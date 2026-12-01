import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold

STATS = ["PTS", "REB", "AST", "FG3M", "STL", "BLK", "TOV", "PRA", "PR", "PA", "RA"]
BASE = ["PTS", "REB", "AST", "FG3M", "STL", "BLK", "TOV"]
TEST_SEASON = "2025-26"

df = pd.read_csv("data/processed/features.csv", parse_dates=["GAME_DATE"]).copy()

# Feature groups, so we can measure what each one adds
OLD = [c for c in df.columns if "_avg" in c] + [
    "GAMES_PLAYED", "HOME", "REST_DAYS", "BACK_TO_BACK"]
ABSENCES = ["MISSING_PTS", "MISSING_MIN", "MISSING_PLAYERS"]
DEFENCE = [f"OPP_{s}_VS_ROLE" for s in BASE]
PACE = ["TEAM_PACE10", "OPP_PACE10", "EXP_PACE", "EXP_TEAM_PTS", "EXP_TOTAL"]
FEATURES = OLD + ABSENCES + DEFENCE + PACE

# Honest test: train ONLY on seasons before the test season, test on the test season.
# (2026-27 is newer than the test season, so it's left out of this check.)
train = df[df["SEASON"] < TEST_SEASON].copy()
test = df[df["SEASON"] == TEST_SEASON].copy()
params = dict(n_estimators=400, learning_rate=0.03, num_leaves=31,
              min_child_samples=50, verbose=-1)


# ---------- Stage 1: the minutes model ----------
def fit_minutes(data):
    return lgb.LGBMRegressor(**params).fit(data[FEATURES], data["MIN"])


def out_of_fold_minutes(data):
    # Each season's minutes are predicted by a model that never saw that season.
    # This stops the stat models from trusting "perfect" minutes that they
    # won't have on a real game day.
    pred = pd.Series(np.nan, index=data.index)
    folds = GroupKFold(n_splits=min(5, data["SEASON"].nunique()))
    for fit_rows, pred_rows in folds.split(data, groups=data["SEASON"]):
        m = fit_minutes(data.iloc[fit_rows])
        pred.iloc[pred_rows] = m.predict(data.iloc[pred_rows][FEATURES])
    return pred


def add_minutes(train, test):
    train, test = train.copy(), test.copy()
    train["PRED_MIN"] = out_of_fold_minutes(train)
    test["PRED_MIN"] = fit_minutes(train).predict(test[FEATURES])
    return train, test


if __name__ == "__main__":
    # Stage 1 check: how good is the minutes model on the test season?
    train, test = add_minutes(train, test)
    print(f"Minutes MAE: model {mean_absolute_error(test['MIN'], test['PRED_MIN']):.2f}"
          f" vs last-10 average {mean_absolute_error(test['MIN'], test['MIN_avg10']):.2f}\n")

    # Final minutes model on everything, plus honest PRED_MIN for every row
    df = df.copy()
    df["PRED_MIN"] = out_of_fold_minutes(df)
    joblib.dump({"model": fit_minutes(df), "features": FEATURES}, "models/MIN.pkl")

    # ---------- Stage 2: each stat, with predicted minutes as an extra feature ----------
    STAT_FEATURES = FEATURES + ["PRED_MIN"]
    results = []
    for stat in STATS:
        print(f"Training {stat}...")
        m = lgb.LGBMRegressor(**params).fit(train[STAT_FEATURES], train[stat])
        test_pred = m.predict(test[STAT_FEATURES])

        # Final model: retrain on everything, including 2026-27
        final = lgb.LGBMRegressor(**params).fit(df[STAT_FEATURES], df[stat])

        joblib.dump({
            "model": final,
            "features": STAT_FEATURES,
            "test_pred": test_pred,              # what the model predicted
            "test_actual": test[stat].values,    # what really happened
        }, f"models/{stat}.pkl")

        results.append({
            "stat": stat,
            "baseline_MAE": round(mean_absolute_error(test[stat], test[f"{stat}_avg10"]), 2),
            "model_MAE": round(mean_absolute_error(test[stat], test_pred), 2),
        })

    print("\n", pd.DataFrame(results).to_string(index=False))
    