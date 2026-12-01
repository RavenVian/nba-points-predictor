import argparse
from functools import lru_cache
import joblib
import numpy as np
import pandas as pd

BASE = ["PTS", "REB", "AST", "FG3M", "STL", "BLK", "TOV"]


@lru_cache(maxsize=None)
def load_model(name):
    # Load each saved model once, then reuse it (much faster when predicting many players)
    return joblib.load(f"models/{name}.pkl")


def load_history():
    df = pd.read_csv("data/processed/player_games_clean.csv", parse_dates=["GAME_DATE"])
    df["PRA"] = df["PTS"] + df["REB"] + df["AST"]
    df["PR"] = df["PTS"] + df["REB"]
    df["PA"] = df["PTS"] + df["AST"]
    df["RA"] = df["REB"] + df["AST"]
    return df.sort_values(["PLAYER_ID", "GAME_DATE"])


def team_form(team):
    # Saved by build_features.py: each team's last-10-game scoring, defence and pace
    form = pd.read_csv("data/processed/team_form.csv", index_col="TEAM_ABBREVIATION")
    if team not in form.index:
        raise ValueError(f"Unknown team '{team}'. Use a code like BOS, LAL, MIA.")
    return form.loc[team]


def opponent_defence(opp):
    # Kept so older code (e.g. app.py) that calls it still works
    return team_form(opp)["ALLOWED10"]


def player_role(p):
    # Same rule as build_features.py, using all of the player's games so far
    reb36 = 36 * p["REB"].sum() / p["MIN"].sum()
    ast36 = 36 * p["AST"].sum() / p["MIN"].sum()
    if reb36 >= 9.5:
        return "BIG"
    if ast36 >= 5.5:
        return "GUARD"
    return "WING"


def role_defence(opponent, role):
    d = pd.read_csv("data/processed/opp_role_defence.csv", index_col=["OPPONENT", "ROLE"])
    if (opponent, role) not in d.index:
        return {f"OPP_{s}_VS_ROLE": np.nan for s in BASE}   # LightGBM handles blanks
    return d.loc[(opponent, role)].to_dict()


def feature_group(f):
    # Puts the ~90 model inputs into a few groups a human can read
    if f == "PRED_MIN" or f.startswith("MIN_"):
        return "Minutes"
    if f.startswith("MISSING_"):
        return "Teammates out"
    if f.startswith("OPP_"):
        return "Opponent defence"
    if "PACE" in f or f.startswith("EXP_"):
        return "Pace and game total"
    if f in ("HOME", "REST_DAYS", "BACK_TO_BACK"):
        return "Home and rest"
    if f.startswith(("FGA_", "FTA_", "FG3A_")):
        return "Shot volume"
    if f == "GAMES_PLAYED":
        return "Games played this season"
    return "Recent form"


def explain(model, X):
    # SHAP values: how much each input pushed THIS prediction up or down.
    # LightGBM computes them itself (pred_contrib=True), no extra library needed.
    contrib = model.predict(X, pred_contrib=True)[0]
    start = contrib[-1]                    # the model's average prediction
    parts = pd.Series(contrib[:-1], index=X.columns)
    why = parts.groupby(feature_group).sum()
    return start, why.reindex(why.abs().sort_values(ascending=False).index)


def find_player(hist, name):
    p = hist[hist["PLAYER_NAME"].str.lower() == name.lower()]
    if p.empty:
        p = hist[hist["PLAYER_NAME"].str.contains(name, case=False)]
    if p.empty:
        raise ValueError(f"No player matching '{name}'")
    if p["PLAYER_ID"].nunique() > 1:
        raise ValueError(f"Several players match: {sorted(p['PLAYER_NAME'].unique())}")
    return p


def missing_teammates(hist, team, out_names):
    # Mirrors build_features.py: only counts rotation players (15+ min over last 10)
    # who have played for this team in its last 10 games.
    team_games = hist[hist["TEAM_ABBREVIATION"] == team].drop_duplicates("GAME_ID")
    recent_ids = set(team_games.sort_values("GAME_DATE")["GAME_ID"].tail(10))
    pts = mins = count = 0
    for name in out_names:
        q = find_player(hist, name)
        if q["GAME_ID"].iloc[-1] not in recent_ids or q["TEAM_ABBREVIATION"].iloc[-1] != team:
            print(f"(ignoring {q['PLAYER_NAME'].iloc[-1]}: hasn't played for {team} in its last 10 games)")
            continue
        lvl_min = q["MIN"].tail(10).mean()
        if lvl_min >= 15:
            pts += q["PTS"].tail(10).mean()
            mins += lvl_min
            count += 1
    return {"MISSING_PTS": pts, "MISSING_MIN": mins, "MISSING_PLAYERS": count}


def build_row(p, opponent, home, rest_days, features, extras=None):
    extras = extras or {}
    this_season = p[p["SEASON"] == p["SEASON"].iloc[-1]]
    row = {}
    for f in features:
        if f in extras:
            row[f] = extras[f]
        elif f.endswith("_season_avg"):
            row[f] = this_season[f.replace("_season_avg", "")].mean()
        elif "_avg" in f:
            col, w = f.rsplit("_avg", 1)
            row[f] = p[col].tail(int(w)).mean()
    row["GAMES_PLAYED"] = len(this_season)
    row["HOME"] = int(home)
    row["REST_DAYS"] = min(rest_days, 7)
    row["BACK_TO_BACK"] = int(rest_days == 1)
    return pd.DataFrame([row])[features]


def predict(player, stat, line, opponent, home, rest_days=2, out=None, hist=None):
    bundle = load_model(stat)
    if hist is None:
        hist = load_history()
    p = find_player(hist, player)
    opponent = opponent.upper()
    team = p["TEAM_ABBREVIATION"].iloc[-1]

    # The new pre-game features
    own, opp = team_form(team), team_form(opponent)
    extras = {
        "OPP_PTS_ALLOWED_avg10": opp["ALLOWED10"],
        "TEAM_PACE10": own["PACE10"],
        "OPP_PACE10": opp["PACE10"],
        "EXP_PACE": (own["PACE10"] + opp["PACE10"]) / 2,
        "EXP_TEAM_PTS": (own["SCORED10"] + opp["ALLOWED10"]) / 2,
    }
    extras["EXP_TOTAL"] = extras["EXP_TEAM_PTS"] + (opp["SCORED10"] + own["ALLOWED10"]) / 2
    extras.update(role_defence(opponent, player_role(p)))
    extras.update(missing_teammates(hist, team, out or []))

    # Stage 1: predict minutes first, then feed them to the stat model
    pred_min = None
    if "PRED_MIN" in bundle["features"]:
        mb = load_model("MIN")
        X_min = build_row(p, opponent, home, rest_days, mb["features"], extras)
        pred_min = float(mb["model"].predict(X_min)[0])
        extras["PRED_MIN"] = pred_min

    X = build_row(p, opponent, home, rest_days, bundle["features"], extras)
    pred = float(bundle["model"].predict(X)[0])
    start, why = explain(bundle["model"], X)

    # How wrong was the model in the 1,500 test games with the most similar predictions?
    tp, ta = bundle["test_pred"], bundle["test_actual"]
    nearest = np.argsort(np.abs(tp - pred))[:1500]
    outcomes = np.clip(pred + (ta[nearest] - tp[nearest]), 0, None)

    return {
        "player": p["PLAYER_NAME"].iloc[-1],
        "last_game": p["GAME_DATE"].iloc[-1].date(),
        "expected": pred,
        "minutes": pred_min,
        "start": start,      # average prediction before looking at this player
        "why": why,          # how much each group of inputs moved it
        "prob_over": (outcomes > line).mean(),
        "low": np.percentile(outcomes, 10),
        "high": np.percentile(outcomes, 90),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("player")
    ap.add_argument("stat", help="PTS REB AST FG3M STL BLK TOV PRA PR PA RA")
    ap.add_argument("line", type=float)
    ap.add_argument("opponent", help="team code, e.g. MIA")
    ap.add_argument("--home", action="store_true")
    ap.add_argument("--rest", type=int, default=2)
    ap.add_argument("--out", default="", help='injured teammates, e.g. "Jaylen Brown, Derrick White"')
    a = ap.parse_args()

    out = [n.strip() for n in a.out.split(",") if n.strip()]
    r = predict(a.player, a.stat.upper(), a.line, a.opponent, a.home, a.rest, out)
    print(f"\n{r['player']} vs {a.opponent.upper()} ({'home' if a.home else 'away'}), {a.stat.upper()}")
    if out:
        print(f"Teammates out:   {', '.join(out)}")
    if r["minutes"] is not None:
        print(f"Expected minutes: {r['minutes']:.1f}")
    print(f"Expected:        {r['expected']:.1f}")
    print(f"P(over {a.line}):  {r['prob_over']:.0%}")
    print(f"80% range:       {r['low']:.0f} to {r['high']:.0f}")
    print(f"(based on games up to {r['last_game']})")

    print(f"\nWhy? Starts from the average prediction of {r['start']:.1f}, then:")
    for name, value in r["why"].items():
        print(f"  {name:<26}{value:+.1f}")
    print(f"  {'= prediction':<26}{r['expected']:.1f}")
