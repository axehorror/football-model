#!/usr/bin/env bash
# Re-download this season's results + upcoming fixtures, rerun backtest and forecasts.
set -euo pipefail
cd "$(dirname "$0")/data/raw"
for l in E0 E1 SP1 I1 D1 F1 N1 P1 B1 SC0; do curl -sfL -o ${l}_2627.csv https://www.football-data.co.uk/mmz4281/2627/$l.csv; done
curl -sfL -o BRA.csv https://www.football-data.co.uk/new/BRA.csv
curl -sfL -o fixtures.csv https://www.football-data.co.uk/fixtures.csv
cd ../..
python3 model.py && python3 forecast.py
