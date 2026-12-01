# NBA Player Stat Predictor

Predicts an NBA player's next-game points, rebounds, assists, threes, steals, blocks, turnovers and combos (PRA, PR, PA, RA). It also gives the chance of going over a given line and explains each prediction.

**[▶ Try the live app](https://nba-points-predictor-vltedqtuk7fnslqctqojqj.streamlit.app/)** · Built with Python, pandas, LightGBM and Streamlit.

---

## Results

Tested on the full **2025-26 season**, which the model never saw during training (trained on 2020-21 to 2024-25 only).
"Baseline" = the player's average over their last 10 games, the obvious thing anyone would guess.

|  Stat | Baseline MAE | Model MAE | Improvement |
|-------|--------------|-----------|-------------|
| Points | 4.80 | **4.63** | 3.5% |
| Rebounds | 1.98 | **1.92** | 3.0% |
| Assists | 1.42 | **1.39** | 2.1% |
| 3-pointers made | 0.94 | **0.92** | 2.1% |
| Steals | 0.77 | **0.75** | 2.6% |
| Blocks | **0.53** | 0.54 | worse |
| Turnovers | 0.95 | **0.91** | 4.2% |
| Pts+Reb+Ast | 6.27 | **5.98** | 4.6% |

The model beats the baseline on 10 of 11 stats. Blocks are the exception: they're rare and random enough that the last-10 average is as good as anything.

**Probabilities are calibrated.** When the model says "60% chance of going over", it happens about 60% of the time (checked in `src/calibration.py`).

**Live track record:** every day, predictions are saved to [`tracking/predictions.csv`](tracking/predictions.csv) *before* games start, then scored afterwards. The app shows the running results.

## What actually helped (ablation)

Each feature group was added one at a time and the error re-measured (`src/compare_features.py`). Points MAE:

| Features | Points MAE |
|---|---|
| Last-10 average (baseline) | 4.801 |
| Rolling averages, rest, home/away | 4.690 |
| + teammate absences | **4.636** ← biggest gain |
| + opponent defence by role | 4.628 |
| + pace and expected game total | 4.631 (no gain) |
| + two-stage minutes model | 4.627 |

Takeaways:
- **Who's missing matters most.** When a rotation teammate sits out, their shots and minutes go to someone else.
- **Pace barely mattered** once player form was known. That's a useful negative result.
- **The minutes model is accurate on its own** (MAE 4.55 min vs 4.95 for the last-10 average), but adds little on top, because the stat models already see the same inputs. It's kept because "expected minutes" makes predictions easier to explain.

## How it works

```
fetch_data.py / update.py   nba_api game logs, 2020-21 to today (daily refresh)
        ↓
clean_data.py               dates, home/away, opponent, rest days, drop <5 min cameos
        ↓
build_features.py           everything below uses PAST games only (no leakage)
        ↓
train_all.py                stage 1: minutes model → stage 2: one LightGBM model per stat
        ↓
predict.py / app.py         prediction + probability + SHAP explanation
        ↓
track.py                    logs predictions before games, scores them after
```

**Features** (all computed from games *before* the one being predicted):
- **Form:** 3, 5 and 10-game rolling averages and season average of every stat, minutes and shot attempts
- **Schedule:** rest days, back-to-backs, home/away
- **Teammate absences:** points and minutes missing from rotation players who've played recently but sit this game out
- **Opponent defence by role:** players get a role (guard, wing, big) from their per-36 rebounds and assists, because the game logs have no positions. Then: how much above or below their usual does each role do against this opponent?
- **Pace and game total:** possessions per game for both teams, plus an expected total from recent scoring and points allowed
- **Predicted minutes:** from a separate stage-1 model. It uses out-of-fold predictions during training, so the stat models never see "perfect" minutes.

**Probability of going over a line:** take the 1,500 test games where the model made the most similar prediction, and see how far off it was in each. That spread of real misses becomes the range of likely outcomes.

**Explanations:** each prediction is broken into SHAP values (LightGBM's built-in `pred_contrib`), grouped into readable categories like "Recent form" and "Teammates out".

## Decisions I'd defend in an interview

- **Time-based split, not random.** Random splits leak the future into training. The test season comes strictly after the training seasons.
- **Everything is shifted.** Every rolling average uses `shift(1)`, so a game's own stats never feed its own prediction.
- **Live tracking.** A backtest can be tuned until it looks good. Predictions saved before tip-off can't be.
- **Reporting what didn't work:** pace and blocks.

## Run it yourself

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/fetch_data.py        # first time only, takes a few minutes
python src/update.py            # refresh this season, rebuild, retrain, track
streamlit run app.py
```

CLI example:
```bash
python src/predict.py "Jayson Tatum" PTS 27.5 MIA --home --out "Jaylen Brown"
```

## Limitations and next steps

- Injuries are guessed from who missed the latest game. Real injury reports would be better.
- No playoff games, and trades take ~10 games to settle in the absence features.
- Next: compare against real sportsbook lines, and add opponent defence from play-by-play data.
