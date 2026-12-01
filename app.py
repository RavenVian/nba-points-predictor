import math
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from src.predict import predict, load_history
from src.schedule import upcoming_games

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


@st.cache_data(ttl=3600)   # re-download the schedule at most once an hour
def get_games():
    return upcoming_games(days=7)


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
    st.info("Couldn't download the schedule, so switching to a custom matchup.")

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

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(range(len(recent)), recent[stat], color="#4C78A8")
    ax.axhline(line, color="#E45756", linestyle="--", label=f"Line {line}")
    ax.set_xticks(range(len(recent)))
    ax.set_xticklabels(recent["GAME_DATE"].dt.strftime("%d %b"), rotation=45, fontsize=7)
    ax.set_title(f"{player}: {stat_label}, last {len(recent)} games")
    ax.legend()
    st.pyplot(fig)
