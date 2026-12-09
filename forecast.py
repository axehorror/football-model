"""Forecast upcoming fixtures (data/raw/fixtures.csv) with the model fit on all results to date."""
import os, sys
import numpy as np, pandas as pd
import model as m

today = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else pd.Timestamp.today().normalize()
# optional 2nd arg: output name (e.g. forecasts_recent) — used for recent games still awaiting results
NAME = sys.argv[2] if len(sys.argv) > 2 else "forecasts"
fx = pd.read_csv(os.path.join(m.RAW, "fixtures.csv"), encoding="latin-1")
fx.columns = [c.lstrip("﻿ï»¿") for c in fx.columns]
fx["date"] = m._parse_dates(fx["Date"])
fx = fx.rename(columns={"Avg>2.5": "AvgO", "Avg<2.5": "AvgU"})  # over/under 2.5 goals odds
fx = fx[(fx.date >= today) & fx.Div.isin(m.LEAGUES)]
fpl_path = os.path.join(m.OUT, "fpl_fixtures.csv")
if NAME == "forecasts" and os.path.exists(fpl_path):  # Premier League games FPL lists before football-data does (no odds yet)
    f = pd.read_csv(fpl_path, parse_dates=["date"])
    f = f[(f.date >= today) & (f.date <= today + pd.Timedelta(days=10))]
    have = set(zip(fx.date[fx.Div == "E0"], fx.HomeTeam[fx.Div == "E0"]))
    f = f[[(d, h) not in have for d, h in zip(f.date, f.home)]]
    fx = pd.concat([fx, pd.DataFrame({"Div": "E0", "date": f.date, "Time": f.time, "HomeTeam": f.home, "AwayTeam": f.away,
                                      "AvgH": np.nan, "AvgD": np.nan, "AvgA": np.nan, "AvgO": np.nan, "AvgU": np.nan})], ignore_index=True)
if NAME != "forecasts":  # only games whose result is not in the data yet
    fx = fx[fx.date < pd.Timestamp.today().normalize()]

# Premier League team news (fpl.py): multipliers on each side's scoring rate for the coming games
news_path = os.path.join(m.OUT, "team_news.csv")
news = pd.read_csv(news_path).set_index("team") if NAME == "forecasts" and os.path.exists(news_path) else None


def with_news(p, home, away):
    """Scale the model's expected goals by team news, then redo the score probabilities."""
    a = lambda t, c: float(news[c].get(t, 1.0))
    lh = p["lh"] * a(home, "attack_mult") * a(away, "concede_mult")
    la = p["la"] * a(away, "attack_mult") * a(home, "concede_mult")
    M = m.score_matrix(lh, la)
    i, j = np.unravel_index(M.argmax(), M.shape)
    n = M.shape[0]
    return dict(lh=lh, la=la, ph=np.tril(M, -1).sum(), pd=np.trace(M), pa=np.triu(M, 1).sum(),
                over25=1 - M[np.add.outer(range(n), range(n)) <= 2].sum(), btts=M[1:, 1:].sum(), top_score=f"{i}-{j}")


data = {c: m.load_understat(m.load_league(c)) for c in m.LEAGUES}
coef = m.fit_xg_from_shots(pd.concat(data.values()))
rows, ratings = [], []
for code, block in fx.groupby("Div"):
    df = m.add_xg_target(data[code], coef)
    played = df[df.hg.notna()]
    season = played.season.iat[-1]
    # recent games: fit only on results before the first of them, as a pre-match forecast would
    fit_at = today if NAME == "forecasts" else block.date.min()
    train = played[(played.date < fit_at) & (played.date >= fit_at - pd.Timedelta(days=m.WINDOW))]
    params = m.fit(train, fit_at, m.prior_centers_for(df, fit_at, season))
    for r in block.itertuples():
        p = base = m.predict(params, r.HomeTeam, r.AwayTeam)
        adj = code == "E0" and news is not None and (r.date - today).days <= 10
        if adj:
            p = with_news(base, r.HomeTeam, r.AwayTeam)
        o = np.array([r.AvgH, r.AvgD, r.AvgA], float)
        imp = (1 / o) / (1 / o).sum() if np.isfinite(o).all() else [np.nan] * 3
        ou = np.array([getattr(r, "AvgO", np.nan), getattr(r, "AvgU", np.nan)], float)
        mkt_over = (1 / ou[0]) / (1 / ou).sum() if np.isfinite(ou).all() else np.nan
        rows.append({"league": m.LEAGUES[code], "date": r.date.date(), "time": r.Time, "home": r.HomeTeam,
                     "away": r.AwayTeam, "xg_home": round(p["lh"], 2), "xg_away": round(p["la"], 2),
                     "p_home": round(p["ph"], 3), "p_draw": round(p["pd"], 3), "p_away": round(p["pa"], 3),
                     "mkt_home": round(imp[0], 3), "mkt_draw": round(imp[1], 3), "mkt_away": round(imp[2], 3),
                     "over25": round(p["over25"], 3), "mkt_over25": round(mkt_over, 3),
                     "odds_home": o[0], "odds_draw": o[1], "odds_away": o[2], "odds_over": ou[0], "odds_under": ou[1], "btts": round(p["btts"], 3), "likely_score": p["top_score"],
                     "base_home": round(base["ph"], 3), "base_draw": round(base["pd"], 3), "base_away": round(base["pa"], 3),
                     "team_news": bool(adj)})
    cur = set(df[df.season == season].home)
    for t in cur:
        ratings.append({"league": m.LEAGUES[code], "team": t, "attack": round(params["att"][t], 3),
                        "defence": round(params["def"][t], 3),
                        "strength": round(params["att"][t] - params["def"][t], 3)})

os.makedirs(m.OUT, exist_ok=True)
cols = ["league", "date", "time", "home", "away", "xg_home", "xg_away", "p_home", "p_draw", "p_away", "mkt_home", "mkt_draw",
        "mkt_away", "over25", "mkt_over25", "odds_home", "odds_draw", "odds_away", "odds_over", "odds_under", "btts", "likely_score", "base_home", "base_draw", "base_away", "team_news"]
out = pd.DataFrame(rows, columns=cols).sort_values(["date", "league", "time"])  # may be empty: no games awaiting results
out.to_csv(os.path.join(m.OUT, f"{NAME}.csv"), index=False)
if NAME == "forecasts":
    pd.DataFrame(ratings).sort_values(["league", "strength"], ascending=[True, False]).to_csv(
        os.path.join(m.OUT, "ratings.csv"), index=False)
print(out.to_string(index=False))
