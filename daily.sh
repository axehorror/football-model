#!/usr/bin/env bash
# Daily update: latest results + fixtures, rerun model, log new forecasts, grade old ones.
set -euo pipefail
cd "$(dirname "$0")"
python3 fpl.py > /dev/null        # Premier League injuries, suspensions, form (FPL)
./refresh.sh | grep "^kept old" || true          # downloads data, runs model.py + forecast.py
python3 forecast.py "$(date -u -d '10 days ago' +%F)" forecasts_recent > /dev/null  # played games still awaiting results
python3 build_dashboard.py > /dev/null
python3 pl_dashboard.py > /dev/null
python3 tracker.py                # logs forecasts to output/history/predictions.csv, writes tracker.json
python3 season.py > /dev/null         # this season: top 30 clubs betting simulation and red cards
python3 season_tb.py > /dev/null      # this season: top 5 v bottom 5 by league, tracked bets
./refresh_tb.sh                       # this season's results for every league, for the top 5 v bottom 5 page
python3 fixtures_open.py | grep -v "^openfootball fixtures" || true  # next days' fixtures before football-data lists them
python3 topbottom_page.py > /dev/null   # first pass: lists played games with no result yet (data/tb_waiting.json, tb_unreported.json)
python3 results_free.py || true   # TheSportsDB: results football-data has not posted yet, and postponements
# python3 results_api.py   # OFF: API-Football does not allow the cloud's shared IPs; to run from the user's own computer
python3 topbottom_page.py | grep -E "^(==|TOTAL|upcoming:|waiting for result|LATE|games without)" || true # top 5 v bottom 5 page: every league, game by game
python3 export_excel.py               # output/top_v_bottom_bets.xlsx: every bet by the match-day table, daily and monthly P&L, frozen bet list
