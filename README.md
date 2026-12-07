# Football prediction model

Dixon–Coles-style Poisson goals model, 10 leagues, goals blended 50/50 with xG
(real xG for 2026/27; shot-based estimate before that until Understat data is added
as `data/understat/<code>.csv` with columns date,home,away,hxg,axg).

- `model.py [codes]` – walk-forward backtest (weekly refits, past data only) → `output/summary.csv`
- `forecast.py [YYYY-MM-DD]` – forecasts for upcoming fixtures → `output/forecasts.csv`, `output/ratings.csv`
- `refresh.sh` – download latest data and rerun both

Data: football-data.co.uk. Not a betting system: no league is profitable in backtest.
