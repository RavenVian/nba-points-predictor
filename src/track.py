# Live prediction tracking.
#   python src/track.py log     -> predict upcoming games BEFORE they start, save to tracking/predictions.csv
#   python src/track.py score   -> fill in what really happened and show how the model did
import math
import os
import sys
import numpy as np
import pandas as pd
from predict import predict, load_history
from schedule import upcoming_games

TRACK_FILE = "tracking/predictions.csv"
TRACK_STATS = ["PTS", "REB", "AST", "PRA"]
MIN_MINUTES = 20          # only track real rotation players


def team_status(hist, team):
    """Who'll probably play for this team, and which regulars look injured."""
    t = hist[hist["TEAM_ABBREVIATION"] == team]
    game_ids = t.drop_duplicates("GAME_ID").sort_values("GAME_DATE")["GAME_ID"]
    last3, last10 = set(game_ids.tail(3)), set(game_ids.tail(10))
    latest_game = game_ids.iloc[-1]

    players, out = [], []
    for name, p in t.groupby("PLAYER_NAME"):
        p = p.sort_values("GAME_DATE")
        mins = p["MIN"].tail(10).mean()
        on_team_now = hist.loc[hist["PLAYER_NAME"] == name, "TEAM_ABBREVIATION"].iloc[-1] == team
        if not on_team_now:
            continue
        if p["GAME_ID"].iloc[-1] in last3 and mins >= MIN_MINUTES:
            players.append(name)
        # Same rule as training: played recently but missed the latest game = probably out
        if p["GAME_ID"].iloc[-1] in last10 and latest_game not in set(p["GAME_ID"]) and mins >= 15:
            out.append(name)
    return [p for p in players if p not in out], out


def log():
    hist = load_history()
    hist = hist[hist["SEASON"] == hist["SEASON"].max()]
    now = pd.Timestamp.now(tz="UTC")
    games = upcoming_games(days=2)
    games = games[games["TIME_UTC"] > now]           # only games that haven't started

    rows = []
    for g in games.itertuples():
        print(f"{g.AWAY} @ {g.HOME}")
        for team, opp, home in [(g.HOME, g.AWAY, True), (g.AWAY, g.HOME, False)]:
            players, out = team_status(hist, team)
            for name in players:
                p = hist[hist["PLAYER_NAME"] == name]
                rest = int(min(max((g.DATE_US - p["GAME_DATE"].max()).days, 1), 7))
                for stat in TRACK_STATS:
                    avg10 = p[stat].tail(10).mean()
                    line = math.floor(avg10) + 0.5      # a line near their recent average
                    r = predict(name, stat, line, opp, home, rest, out, hist=hist)
                    rows.append({
                        "LOGGED_AT_UTC": now.strftime("%Y-%m-%d %H:%M"),
                        "GAME_ID": int(g.GAME_ID), "GAME_DATE": g.DATE_US.date(),
                        "PLAYER_ID": p["PLAYER_ID"].iloc[-1], "PLAYER": name,
                        "TEAM": team, "OPP": opp, "HOME": int(home), "OUT": "; ".join(out),
                        "STAT": stat, "LINE": line, "AVG10": round(avg10, 2),
                        "EXPECTED": round(r["expected"], 2), "PROB_OVER": round(r["prob_over"], 3),
                        "LOW": round(r["low"], 1), "HIGH": round(r["high"], 1), "ACTUAL": np.nan,
                    })

    new = pd.DataFrame(rows)
    if os.path.exists(TRACK_FILE):
        old = pd.read_csv(TRACK_FILE)
        new = pd.concat([old, new], ignore_index=True)
    # Keep the FIRST prediction for each player/game/stat (never overwrite an old guess)
    new = new.drop_duplicates(["GAME_ID", "PLAYER_ID", "STAT"], keep="first")
    os.makedirs("tracking", exist_ok=True)
    new.to_csv(TRACK_FILE, index=False)
    print(f"\nLogged {len(rows):,} predictions for {len(games)} games. File now has {len(new):,} rows.")


def score():
    if not os.path.exists(TRACK_FILE):
        print("Nothing logged yet. Run: python src/track.py log")
        return
    t = pd.read_csv(TRACK_FILE)

    # Real results come from the raw game logs that update.py refreshes
    raw = pd.read_csv("data/raw/player_games.csv")
    raw["PRA"] = raw["PTS"] + raw["REB"] + raw["AST"]
    raw["GAME_ID"] = raw["GAME_ID"].astype(int)
    actual = raw.melt(id_vars=["GAME_ID", "PLAYER_ID"], value_vars=["PTS", "REB", "AST", "PRA"],
                      var_name="STAT", value_name="RESULT")
    t = t.merge(actual, on=["GAME_ID", "PLAYER_ID", "STAT"], how="left")
    t["ACTUAL"] = t["ACTUAL"].fillna(t["RESULT"])
    t = t.drop(columns="RESULT")
    t.to_csv(TRACK_FILE, index=False)

    done = t.dropna(subset=["ACTUAL"]).copy()
    print(f"{len(done):,} of {len(t):,} predictions have results "
          f"({done['GAME_ID'].nunique()} games). The rest are upcoming or the player sat out.\n")
    if done.empty:
        return

    done["model_err"] = (done["ACTUAL"] - done["EXPECTED"]).abs()
    done["avg10_err"] = (done["ACTUAL"] - done["AVG10"]).abs()
    done["went_over"] = done["ACTUAL"] > done["LINE"]
    table = done.groupby("STAT").agg(
        predictions=("ACTUAL", "size"),
        model_MAE=("model_err", "mean"),
        last10_MAE=("avg10_err", "mean"),
        said_over=("PROB_OVER", "mean"),
        went_over=("went_over", "mean"),
    ).round(3)
    print("Live results (predictions made BEFORE each game):\n")
    print(table.to_string())

    done["bucket"] = pd.cut(done["PROB_OVER"], [0, 0.2, 0.4, 0.6, 0.8, 1.0], include_lowest=True)
    cal = done.groupby("bucket", observed=True).agg(
        games=("went_over", "size"), said=("PROB_OVER", "mean"), happened=("went_over", "mean")
    ).round(3)
    print("\nWhen the model said X% over, how often did it happen?\n")
    print(cal.to_string())


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "log":
        log()
    elif what == "score":
        score()
    else:
        print("Use: python src/track.py log   or   python src/track.py score")
