#!/usr/bin/env bash
# This season's results for every league football-data.co.uk covers, for the top 5 v bottom 5 page.
# A league that fails to download keeps yesterday's file.
cd "$(dirname "$0")/data/raw/tb"
for l in E0 E1 E2 E3 EC SC0 SC1 SC2 SC3 D1 D2 I1 I2 SP1 SP2 F1 F2 N1 B1 P1 T1 G1; do
  curl -sfL --retry 5 --retry-delay 5 --retry-all-errors --max-time 180 -o $l.tmp https://football-data.co.uk/mmz4281/2627/$l.csv && mv $l.tmp $l.csv || { rm -f $l.tmp; echo "kept old $l"; }
done
for c in AUT SWZ DNK POL ROU; do
  curl -sfL --retry 5 --retry-delay 5 --retry-all-errors --max-time 180 -o $c.tmp https://football-data.co.uk/new/$c.csv && mv $c.tmp $c.csv || { rm -f $c.tmp; echo "kept old $c"; }
done
# upcoming games and odds of the extra leagues (the main leagues' are in ../fixtures.csv)
cd .. && { curl -sfL --retry 5 --retry-delay 5 --retry-all-errors --max-time 180 -o new_league_fixtures.tmp https://football-data.co.uk/new_league_fixtures.csv && mv new_league_fixtures.tmp new_league_fixtures.csv || { rm -f new_league_fixtures.tmp; echo "kept old new_league_fixtures"; }; }
