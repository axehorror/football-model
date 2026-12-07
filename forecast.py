"""Forecast upcoming fixtures (data/raw/fixtures.csv) with the model fit on all results to date."""
import os, sys
import numpy as np, pandas as pd
import model as m

today = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else pd.Timestamp.today().normalize()
fx = pd.read_csv(os.path.join(m.RAW, "fixtures.csv"), encoding="latin-1")
fx.columns = [c.lstrip("﻿ï»¿") for c in fx.columns]
fx["date"] = m._parse_dates(fx["Date"])
fx = fx[(fx.date >= today) & fx.Div.isin(m.LEAGUES)]

data = {c: m.load_understat(m.load_league(c)) for c in m.LEAGUES}
coef = m.fit_xg_from_shots(pd.concat(data.values()))
rows, ratings = [], []
for code, block in fx.groupby("Div"):
    df = m.add_xg_target(data[code], coef)
    played = df[df.hg.notna()]
    season = played.season.iat[-1]
    train = played[played.date >= today - pd.Timedelta(days=m.WINDOW)]
    params = m.fit(train, today, m.prior_centers_for(df, today, season))
    for r in block.itertuples():
        p = m.predict(params, r.HomeTeam, r.AwayTeam)
        o = np.array([r.AvgH, r.AvgD, r.AvgA], float)
        imp = (1 / o) / (1 / o).sum() if np.isfinite(o).all() else [np.nan] * 3
        rows.append({"league": m.LEAGUES[code], "date": r.date.date(), "time": r.Time, "home": r.HomeTeam,
                     "away": r.AwayTeam, "xg_home": round(p["lh"], 2), "xg_away": round(p["la"], 2),
                     "p_home": round(p["ph"], 3), "p_draw": round(p["pd"], 3), "p_away": round(p["pa"], 3),
                     "mkt_home": round(imp[0], 3), "mkt_draw": round(imp[1], 3), "mkt_away": round(imp[2], 3),
                     "over25": round(p["over25"], 3), "btts": round(p["btts"], 3), "likely_score": p["top_score"]})
    cur = set(df[df.season == season].home)
    for t in cur:
        ratings.append({"league": m.LEAGUES[code], "team": t, "attack": round(params["att"][t], 3),
                        "defence": round(params["def"][t], 3),
                        "strength": round(params["att"][t] - params["def"][t], 3)})

os.makedirs(m.OUT, exist_ok=True)
out = pd.DataFrame(rows).sort_values(["date", "league", "time"])
out.to_csv(os.path.join(m.OUT, "forecasts.csv"), index=False)
pd.DataFrame(ratings).sort_values(["league", "strength"], ascending=[True, False]).to_csv(
    os.path.join(m.OUT, "ratings.csv"), index=False)
print(out.to_string(index=False))
