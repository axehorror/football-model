#!/usr/bin/env bash
# Daily update: latest results + fixtures, rerun model, log new forecasts, grade old ones.
set -euo pipefail
cd "$(dirname "$0")"
./refresh.sh > /dev/null          # downloads data, runs model.py + forecast.py
python3 build_dashboard.py > /dev/null
python3 pl_dashboard.py > /dev/null
python3 tracker.py                # logs forecasts to output/history/predictions.csv, writes tracker.json
