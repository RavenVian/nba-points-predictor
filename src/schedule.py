import re
import time
import pandas as pd
from nba_api.stats.endpoints import scoreboardv2
from nba_api.stats.static import teams

# Team ID -> code like "BOS" (built into nba_api, no download needed)
CODES = {t["id"]: t["abbreviation"] for t in teams.get_teams()}
US_TZ = "America/New_York"


def tip_off_utc(date, status):
    # status looks like "7:30 pm ET" before a game starts; otherwise guess 7 pm ET
    m = re.match(r"\s*(\d{1,2}):(\d{2})\s*([ap]m)", str(status), re.I)
    hour, minute = (19, 0) if not m else (int(m[1]) % 12 + (12 if m[3].lower() == "pm" else 0), int(m[2]))
    return pd.Timestamp(date).replace(hour=hour, minute=minute).tz_localize(US_TZ).tz_convert("UTC")


def upcoming_games(days=7):
    """Games from today (US time) for the next `days` days, using the same NBA stats site as fetch_data.py."""
    today = pd.Timestamp.now(tz=US_TZ).normalize().tz_localize(None)
    rows = []
    for i in range(days):
        date = today + pd.Timedelta(days=i)
        header = scoreboardv2.ScoreboardV2(game_date=date.strftime("%Y-%m-%d"), timeout=60).game_header.get_data_frame()
        for g in header.itertuples():
            rows.append({
                "GAME_ID": g.GAME_ID,
                "TIME_UTC": tip_off_utc(date, g.GAME_STATUS_TEXT),
                "DATE_US": date,
                "HOME": CODES.get(g.HOME_TEAM_ID),
                "AWAY": CODES.get(g.VISITOR_TEAM_ID),
            })
        time.sleep(0.6)   # be polite to the NBA's servers
    df = pd.DataFrame(rows, columns=["GAME_ID", "TIME_UTC", "DATE_US", "HOME", "AWAY"])
    df = df.dropna().drop_duplicates("GAME_ID")
    now = pd.Timestamp.now(tz="UTC")
    return df[df["TIME_UTC"] > now - pd.Timedelta(hours=3)].sort_values("TIME_UTC").reset_index(drop=True)


SCHEDULE_FILE = "data/processed/schedule.csv"

if __name__ == "__main__":
    games = upcoming_games()
    games.to_csv(SCHEDULE_FILE, index=False)   # the app reads this file (also works online)
    local = games["TIME_UTC"].dt.tz_convert("Australia/Melbourne")
    for t, r in zip(local, games.itertuples()):
        print(f"{t:%a %d %b %I:%M %p}  {r.AWAY} @ {r.HOME}")
    print(f"\n{len(games)} games in the next 7 days")
