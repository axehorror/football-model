#!/usr/bin/env bash
# Re-download this season's results + upcoming fixtures, rerun backtest and forecasts.
set -euo pipefail
cd "$(dirname "$0")/data/raw"
# football-data.co.uk drops connections now and then: retry, and keep the old file if it still fails.
get() { curl -sfL --retry 5 --retry-delay 5 --retry-all-errors --max-time 180 -o "$1.tmp" "https://football-data.co.uk/$2" && mv "$1.tmp" "$1" || { rm -f "$1.tmp"; echo "kept old $1"; }; }
for l in E0 E1 SP1 I1 D1 F1 N1 P1 B1 SC0; do get ${l}_2627.csv mmz4281/2627/$l.csv; done
get BRA.csv new/BRA.csv
get fixtures.csv fixtures.csv
cd ../..
python3 model.py && python3 forecast.py
