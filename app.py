import math
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from src.predict import predict, load_history
import os

st.set_page_config(page_title="NBA Stat Predictor", page_icon="🏀")
st.title("🏀 NBA Player Stat Predictor")
st.caption("Predicts a player's next-game stat and the chance of going over a line.")

STATS = {"Points": "PTS", "Rebounds": "REB", "Assists": "AST", "3-Pointers Made": "FG3M",
         "Steals": "STL", "Blocks": "BLK", "Turnovers": "TOV", "Pts+Reb+Ast": "PRA",
         "Pts+Reb": "PR", "Pts+Ast": "PA", "Reb+Ast": "RA"}
LOCAL_TZ = "Australia/Melbourne"


@st.cache_data
def get_history():
    return load_history()


@st.cache_data(ttl=600)
def get_games():
    # Saved by update.py (src/schedule.py), so the app works online without calling the NBA site
    games = pd.read_csv("data/processed/schedule.csv", parse_dates=["DATE_US"])
    games["TIME_UTC"] = pd.to_datetime(games["TIME_UTC"], utc=True)
    now = pd.Timestamp.now(tz="UTC")
    return games[games["TIME_UTC"] > now - pd.Timedelta(hours=3)].reset_index(drop=True)


hist = get_history()
latest = hist[hist["SEASON"] == hist["SEASON"].max()]
# Each player's current team = the team of their most recent game this season
current = latest.sort_values("GAME_DATE").groupby("PLAYER_NAME").tail(1)
teams = sorted(hist["OPPONENT"].unique())


def roster(team):
    return sorted(current.loc[current["TEAM_ABBREVIATION"] == team, "PLAYER_NAME"])


# ---------- 1. Pick a game (or set one up by hand) ----------
try:
    games = get_games()
except Exception:
    games = pd.DataFrame()
    st.info("No saved schedule found, so using a custom matchup. Run python src/update.py to save one.")

modes = ["Upcoming game", "Custom matchup"] if len(games) else ["Custom matchup"]
mode = st.radio("Mode", modes, horizontal=True)

if mode == "Upcoming game":
    labels = [
        f"{t:%a %d %b, %I:%M %p} · {r.AWAY} @ {r.HOME}"
        for t, r in zip(games["TIME_UTC"].dt.tz_convert(LOCAL_TZ), games.itertuples())
    ]
    g = games.iloc[st.selectbox("Game (Melbourne time)", range(len(games)),
                                format_func=lambda i: labels[i])]
    names = roster(g["AWAY"]) + roster(g["HOME"])
    player = st.selectbox("Player", names)
    team = current.loc[current["PLAYER_NAME"] == player, "TEAM_ABBREVIATION"].iloc[0]
    home = team == g["HOME"]
    opponent = g["AWAY"] if home else g["HOME"]
    last_game = hist.loc[hist["PLAYER_NAME"] == player, "GAME_DATE"].max()
    rest = int(min(max((g["DATE_US"] - last_game).days, 1), 7))
    st.caption(f"{player} plays for {team}, {'home' if home else 'away'} vs {opponent}, "
               f"{rest} day(s) of rest.")
else:
    players = sorted(latest["PLAYER_NAME"].unique())
    col1, col2 = st.columns(2)
    player = col1.selectbox("Player", players,
                            index=players.index("Jayson Tatum") if "Jayson Tatum" in players else 0)
    opponent = col2.selectbox("Opponent", teams)
    home = col1.radio("Venue", ["Home", "Away"], horizontal=True) == "Home"
    rest = col2.slider("Days of rest", 1, 7, 2)
    team = current.loc[current["PLAYER_NAME"] == player, "TEAM_ABBREVIATION"].iloc[0]

# ---------- 2. Injured teammates ----------
teammates = [p for p in roster(team) if p != player]
out = st.multiselect("Teammates out tonight (optional)", teammates)

# ---------- 3. Stat and line ----------
recent = hist[hist["PLAYER_NAME"] == player].tail(15)
col1, col2 = st.columns(2)
stat_label = col1.selectbox("Stat", list(STATS))
stat = STATS[stat_label]
default_line = math.floor(recent[stat].tail(10).mean()) + 0.5   # near their recent average
line = col2.number_input("Line (over)", min_value=0.0, value=float(default_line), step=1.0)

if st.button("Predict", type="primary"):
    r = predict(player, stat, line, opponent, home, rest, out)

    a, b, c, d = st.columns(4)
    a.metric("Expected", f"{r['expected']:.1f}")
    b.metric(f"Chance over {line}", f"{r['prob_over']:.0%}")
    c.metric("80% range", f"{r['low']:.0f} – {r['high']:.0f}")
    if r.get("minutes") is not None:
        d.metric("Expected minutes", f"{r['minutes']:.0f}")
    st.caption(f"Based on games up to {r['last_game']}.")

    # Why this number? (SHAP values from the model, grouped)
    st.subheader("Why this prediction?")
    why = r["why"][::-1]   # biggest at the top of the chart
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(why) + 1))
    ax.barh(why.index, why.values, color=["#54A24B" if v > 0 else "#E45756" for v in why.values])
    ax.axvline(0, color="grey", linewidth=0.8)
    for i, v in enumerate(why.values):
        ax.text(v, i, f" {v:+.1f} ", va="center", ha="left" if v > 0 else "right", fontsize=8)
    ax.set_xlabel(f"Change to {stat_label.lower()}")
    ax.margins(x=0.25)
    st.pyplot(fig)
    st.caption(f"The model starts from its average prediction ({r['start']:.1f}). "
               f"Green bars pushed this prediction up, red bars pushed it down, "
               f"and together they add up to {r['expected']:.1f}.")

    st.subheader("Recent games")
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(range(len(recent)), recent[stat], color="#4C78A8")
    ax.axhline(line, color="#E45756", linestyle="--", label=f"Line {line}")
    ax.set_xticks(range(len(recent)))
    ax.set_xticklabels(recent["GAME_DATE"].dt.strftime("%d %b"), rotation=45, fontsize=7)
    ax.set_title(f"{player}: {stat_label}, last {len(recent)} games")
    ax.legend()
    st.pyplot(fig)


# ---------- Live track record ----------
st.divider()
st.subheader("📈 Live track record")
st.caption("Predictions saved BEFORE each game (by src/track.py), then checked against what happened.")
if os.path.exists("tracking/predictions.csv"):
    t = pd.read_csv("tracking/predictions.csv").dropna(subset=["ACTUAL"])
    if t.empty:
        st.write("No finished games yet. Check back after the next update.")
    else:
        t["Model error"] = (t["ACTUAL"] - t["EXPECTED"]).abs()
        t["Last-10 avg error"] = (t["ACTUAL"] - t["AVG10"]).abs()
        t["Went over"] = t["ACTUAL"] > t["LINE"]
        summary = t.groupby("STAT").agg(
            Predictions=("ACTUAL", "size"),
            **{"Model error": ("Model error", "mean"),
               "Last-10 avg error": ("Last-10 avg error", "mean"),
               "Said over (avg)": ("PROB_OVER", "mean"),
               "Actually over": ("Went over", "mean")},
        )
        a, b, c = st.columns(3)
        a.metric("Predictions checked", f"{len(t):,}")
        b.metric("Games", t["GAME_ID"].nunique())
        beat = (summary["Model error"] < summary["Last-10 avg error"]).sum()
        c.metric("Stats beating last-10 avg", f"{beat} of {len(summary)}")
        st.dataframe(summary.style.format({
            "Model error": "{:.2f}", "Last-10 avg error": "{:.2f}",
            "Said over (avg)": "{:.0%}", "Actually over": "{:.0%}"}))
else:
    st.write("No tracking file yet.")
