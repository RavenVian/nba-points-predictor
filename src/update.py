import subprocess
import sys
import time
import pandas as pd
from nba_api.stats.endpoints import leaguegamelog

CURRENT = "2026-27"

for kind, path in [("P", "data/raw/player_games.csv"), ("T", "data/raw/team_games.csv")]:
    print(f"Refreshing {CURRENT} ({kind})...")
    new = leaguegamelog.LeagueGameLog(
        season=CURRENT, player_or_team_abbreviation=kind,
        season_type_all_star="Regular Season", timeout=60,
    ).get_data_frames()[0]
    new["SEASON"] = CURRENT
    old = pd.read_csv(path)
    old = old[old["SEASON"] != CURRENT]          # drop stale current-season rows
    pd.concat([old, new], ignore_index=True).to_csv(path, index=False)
    print(f"  {len(new):,} rows this season")
    time.sleep(1.5)

for script in ["clean_data.py", "build_features.py", "train_all.py", "schedule.py"]:
    print(f"\nRunning {script}...")
    subprocess.run([sys.executable, f"src/{script}"], check=True)

# Live tracking: score yesterday's predictions, then log the next games BEFORE they start
for step in ["score", "log"]:
    print(f"\nTracking: {step}...")
    subprocess.run([sys.executable, "src/track.py", step], check=True)

print("\n✅ Update complete")