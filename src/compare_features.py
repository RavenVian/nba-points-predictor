# Adds the new feature groups one at a time and shows the test MAE after each.
# Lower is better. This only measures, it doesn't save any models.
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error
from train_all import STATS, OLD, ABSENCES, DEFENCE, PACE, train, test, params, add_minutes

train, test = add_minutes(train, test)   # adds PRED_MIN (stage 1)

STEPS = {
    "old": OLD,
    "+absences": OLD + ABSENCES,
    "+defence": OLD + ABSENCES + DEFENCE,
    "+pace": OLD + ABSENCES + DEFENCE + PACE,
    "+minutes": OLD + ABSENCES + DEFENCE + PACE + ["PRED_MIN"],
}

rows = []
for stat in STATS:
    print(f"Comparing {stat}...")
    row = {"stat": stat,
           "baseline": mean_absolute_error(test[stat], test[f"{stat}_avg10"])}
    for name, feats in STEPS.items():
        m = lgb.LGBMRegressor(**params).fit(train[feats], train[stat])
        row[name] = mean_absolute_error(test[stat], m.predict(test[feats]))
    rows.append(row)

table = pd.DataFrame(rows).set_index("stat").round(3)
print("\nTest MAE (lower is better):\n")
print(table.to_string())
print("\nStats where minutes helped (vs +pace):",
      int((table["+minutes"] < table["+pace"]).sum()), "of", len(table))
