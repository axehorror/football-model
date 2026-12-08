# Football prediction model

Dixon–Coles-style Poisson goals model, 11 leagues (Championship added Dec 2026), goals blended 50/50 with xG
(real xG for 2026/27; shot-based estimate before that until Understat data is added
as `data/understat/<code>.csv` with columns date,home,away,hxg,axg).

- `model.py [codes]` – walk-forward backtest (weekly refits, past data only) → `output/summary.csv`
- `forecast.py [YYYY-MM-DD]` – forecasts for upcoming fixtures → `output/forecasts.csv`, `output/ratings.csv`
- `refresh.sh` – download latest data and rerun both

Data: football-data.co.uk. Not a betting system: no league is profitable in backtest.

## Daily tracker

- `daily.sh` – everything in one go: fresh data, model, forecasts, dashboard files, and the tracker
- `tracker.py` – saves each forecast before kick-off in `output/history/predictions.csv` (first forecast per game is kept)
  and grades past games against results in `output/dashboard/tracker.json`

## Team news (Premier League)

`fpl.py` reads the official Fantasy Premier League data each day: who is injured, suspended or doubtful (with chance of playing), each player's season xG + xA and minutes, and recent form. For each team it works out the share of attack (xG + xA) and of goalkeeper/defender minutes that is missing, and turns that into multipliers on the team's expected goals scored and conceded (capped at ±25%). `forecast.py` applies them to Premier League games in the next 10 days and also keeps the forecast before team news (`base_*` columns), so the tracker can measure whether the news helps. The sizes are set by judgement: FPL gives no injury history, so this part cannot be backtested yet. Daily snapshots are saved in `data/fpl/` to build that history.
