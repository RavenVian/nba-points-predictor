import numpy as np
import pandas as pd

STATS = ["PTS", "REB", "AST", "FG3M", "STL", "BLK", "TOV", "PRA", "PR", "PA", "RA"]
BASE = ["PTS", "REB", "AST", "FG3M", "STL", "BLK", "TOV"]
USAGE = ["MIN", "FGA", "FTA", "FG3A"]
WINDOWS = [3, 5, 10]

df = pd.read_csv("data/processed/player_games_clean.csv", parse_dates=["GAME_DATE"])
df = df.sort_values(["PLAYER_ID", "GAME_DATE"]).reset_index(drop=True)

# Combo stats
df["PRA"] = df["PTS"] + df["REB"] + df["AST"]
df["PR"] = df["PTS"] + df["REB"]
df["PA"] = df["PTS"] + df["AST"]
df["RA"] = df["REB"] + df["AST"]

# Rest days: first game of a season = fully rested, cap at 7
first_of_season = df["SEASON"] != df.groupby("PLAYER_ID")["SEASON"].shift()
df.loc[first_of_season, "REST_DAYS"] = 7
df["REST_DAYS"] = df["REST_DAYS"].fillna(7).clip(upper=7)

# Rolling and season averages, using PAST games only (shift(1))
new = {}
player = df["PLAYER_ID"]
season_keys = [df["PLAYER_ID"], df["SEASON"]]
for col in STATS + USAGE:
    past = df.groupby("PLAYER_ID")[col].shift(1)
    for w in WINDOWS:
        new[f"{col}_avg{w}"] = past.groupby(player).transform(
            lambda s: s.rolling(w, min_periods=1).mean())
    past_in_season = df.groupby(["PLAYER_ID", "SEASON"])[col].shift(1)
    new[f"{col}_season_avg"] = past_in_season.groupby(season_keys).transform(
        lambda s: s.expanding().mean())
df = pd.concat([df, pd.DataFrame(new)], axis=1)
df["GAMES_PLAYED"] = df.groupby(["PLAYER_ID", "SEASON"]).cumcount()


# ---------- NEW 1: Teammate absences ----------
# A player's "level" = their average over their last 10 games, INCLUDING this one.
# (That's fine: we only ever use it for LATER games.)
for col in ["PTS", "MIN"]:
    df[f"LVL_{col}"] = df.groupby("PLAYER_ID")[col].transform(
        lambda s: s.rolling(10, min_periods=1).mean())

# Number each team's games within a season: 0, 1, 2, ...
games = (df[["SEASON", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE"]]
         .drop_duplicates(["TEAM_ABBREVIATION", "GAME_ID"])
         .sort_values("GAME_DATE"))
games["G"] = games.groupby(["SEASON", "TEAM_ABBREVIATION"]).cumcount()
df = df.merge(games[["TEAM_ABBREVIATION", "GAME_ID", "G"]],
              on=["TEAM_ABBREVIATION", "GAME_ID"], how="left")

# Everyone who played for a team in its last 10 games is "expected" in the next one.
# Copy each appearance forward to the team's next 10 games, keep the latest copy.
keys = ["SEASON", "TEAM_ABBREVIATION", "PLAYER_ID"]
seen = df[keys + ["G", "LVL_PTS", "LVL_MIN"]]
expected = pd.concat([seen.assign(TARGET_G=seen["G"] + k) for k in range(1, 11)])
expected = (expected.sort_values("G")
            .drop_duplicates(keys + ["TARGET_G"], keep="last"))

# Who actually played in that game?
played = df[keys + ["G"]].rename(columns={"G": "TARGET_G"}).assign(PLAYED=1)
expected = expected.merge(played, on=keys + ["TARGET_G"], how="left")

# Missing = expected but didn't play, and was a real rotation player (15+ min)
missing = expected[expected["PLAYED"].isna() & (expected["LVL_MIN"] >= 15)]
miss = (missing.groupby(["SEASON", "TEAM_ABBREVIATION", "TARGET_G"])
        .agg(MISSING_PTS=("LVL_PTS", "sum"),
             MISSING_MIN=("LVL_MIN", "sum"),
             MISSING_PLAYERS=("PLAYER_ID", "count"))
        .reset_index().rename(columns={"TARGET_G": "G"}))
df = df.merge(miss, on=["SEASON", "TEAM_ABBREVIATION", "G"], how="left")
for c in ["MISSING_PTS", "MISSING_MIN", "MISSING_PLAYERS"]:
    df[c] = df[c].fillna(0)
df = df.drop(columns=["LVL_PTS", "LVL_MIN", "G"])
df = df.sort_values(["PLAYER_ID", "GAME_DATE"]).reset_index(drop=True)


# ---------- NEW 2: Pace and expected game total ----------
t = pd.read_csv("data/raw/team_games.csv", parse_dates=["GAME_DATE"])
t["POSS"] = t["FGA"] + 0.44 * t["FTA"] - t["OREB"] + t["TOV"]   # standard possessions estimate
other = t[["GAME_ID", "TEAM_ABBREVIATION", "PTS", "POSS"]].rename(columns={
    "TEAM_ABBREVIATION": "OTHER_TEAM", "PTS": "PTS_ALLOWED", "POSS": "OTHER_POSS"})
t = t.merge(other, on="GAME_ID")
t = t[t["TEAM_ABBREVIATION"] != t["OTHER_TEAM"]].sort_values(["TEAM_ABBREVIATION", "GAME_DATE"])
t["PACE"] = (t["POSS"] + t["OTHER_POSS"]) / 2


def last10(col):
    # average over the team's previous 10 games (shift(1) = not this game)
    return t.groupby("TEAM_ABBREVIATION")[col].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean())


t["SCORED10"] = last10("PTS")
t["ALLOWED10"] = last10("PTS_ALLOWED")
t["PACE10"] = last10("PACE")
form = t[["GAME_ID", "TEAM_ABBREVIATION", "SCORED10", "ALLOWED10", "PACE10"]]
own = form.rename(columns={"SCORED10": "TEAM_PTS10", "ALLOWED10": "TEAM_ALLOWED10",
                           "PACE10": "TEAM_PACE10"})
opp = form.rename(columns={"TEAM_ABBREVIATION": "OPPONENT", "SCORED10": "OPP_PTS10",
                           "ALLOWED10": "OPP_PTS_ALLOWED_avg10", "PACE10": "OPP_PACE10"})
df = df.merge(own, on=["GAME_ID", "TEAM_ABBREVIATION"], how="left")
df = df.merge(opp, on=["GAME_ID", "OPPONENT"], how="left")
df["EXP_PACE"] = (df["TEAM_PACE10"] + df["OPP_PACE10"]) / 2
df["EXP_TEAM_PTS"] = (df["TEAM_PTS10"] + df["OPP_PTS_ALLOWED_avg10"]) / 2
df["EXP_TOTAL"] = df["EXP_TEAM_PTS"] + (df["OPP_PTS10"] + df["TEAM_ALLOWED10"]) / 2

# Each team's CURRENT form (last 10 games incl. the latest), used by predict.py
tail = t.groupby("TEAM_ABBREVIATION").tail(10)
tail.groupby("TEAM_ABBREVIATION")[["PTS", "PTS_ALLOWED", "PACE"]].mean().rename(
    columns={"PTS": "SCORED10", "PTS_ALLOWED": "ALLOWED10", "PACE": "PACE10"}
).to_csv("data/processed/team_form.csv")


# ---------- NEW 3: Opponent defence by stat and role ----------
# The game logs have no positions, so we give each player a ROLE from their
# past per-36-minute rebounds and assists (past games only, no peeking).
past_sum = df.groupby("PLAYER_ID")[["REB", "AST", "MIN"]].cumsum() - df[["REB", "AST", "MIN"]]
reb36 = 36 * past_sum["REB"] / past_sum["MIN"]
ast36 = 36 * past_sum["AST"] / past_sum["MIN"]
df["ROLE"] = np.select([reb36 >= 9.5, ast36 >= 5.5], ["BIG", "GUARD"], default="WING")

# How much more (or less) than their own usual did players of this role get vs this opponent?
diff_cols = []
for s in BASE:
    df[f"DIFF_{s}"] = df[s] - df[f"{s}_avg10"]
    diff_cols.append(f"DIFF_{s}")
g = (df.groupby(["OPPONENT", "ROLE", "GAME_ID", "GAME_DATE"])[diff_cols].mean()
     .reset_index().sort_values("GAME_DATE"))
role_cols = [f"OPP_{s}_VS_ROLE" for s in BASE]
for s in BASE:
    g[f"OPP_{s}_VS_ROLE"] = g.groupby(["OPPONENT", "ROLE"])[f"DIFF_{s}"].transform(
        lambda x: x.shift(1).rolling(20, min_periods=5).mean())
df = df.merge(g[["OPPONENT", "ROLE", "GAME_ID"] + role_cols],
              on=["OPPONENT", "ROLE", "GAME_ID"], how="left")

# Each opponent's CURRENT numbers per role (last 20 games), used by predict.py
latest = g.groupby(["OPPONENT", "ROLE"]).tail(20).groupby(["OPPONENT", "ROLE"])[diff_cols].mean()
latest.columns = role_cols
latest.to_csv("data/processed/opp_role_defence.csv")
df = df.drop(columns=diff_cols)


# Drop each player's very first game (no history)
df = df.dropna(subset=["PTS_avg3"])
df = df.sort_values(["PLAYER_ID", "GAME_DATE"]).reset_index(drop=True)

df.to_csv("data/processed/features.csv", index=False)
print(f"Saved {len(df):,} rows with {df.shape[1]} columns")
print("Role counts:", df["ROLE"].value_counts().to_dict())
print("Average teammate points missing per game:", round(df["MISSING_PTS"].mean(), 1))
