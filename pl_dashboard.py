"""Premier League dashboard files: backtest from 2017/18, xG blends, calibration, betting, ratings.

Writes {rows, meta} JSON to output/dashboard/, each carrying the code that produced it.
Also rewraps league_summary.json / league_fixtures.json (from build_dashboard.py) the same way.
"""
import json, os, sys
import numpy as np, pandas as pd
import model as m

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(m.OUT, "dashboard"); os.makedirs(OUTD, exist_ok=True)
today = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else pd.Timestamp.today().normalize()
CODE = [{"label": n, "value": open(os.path.join(HERE, n)).read(), "type": "code", "lang": "python"}
        for n in ("model.py", "pl_dashboard.py")]


def clean(v):  # NaN is not valid JSON: write null
    if isinstance(v, dict): return {k: clean(x) for k, x in v.items()}
    if isinstance(v, list): return [clean(x) for x in v]
    return None if isinstance(v, float) and v != v else v


def write(name, rows, inputs, extra_code=()):
    rows = clean(rows)
    meta = [{"label": "Input", "value": inputs}] + CODE + [
        {"label": n, "value": open(os.path.join(HERE, n)).read(), "type": "code", "lang": "python"} for n in extra_code]
    json.dump({"rows": rows, "meta": meta}, open(os.path.join(OUTD, f"{name}.json"), "w"), indent=1, default=float)
    print(name, len(rows), "rows")


def season_label(s):
    return f"20{s[:2]}/{s[2:]}"


all_data = {c: m.load_league(c) for c in m.LEAGUES}
coef = m.fit_xg_from_shots(pd.concat(all_data.values()))
pl = m.add_xg_target(m.load_understat(all_data["E0"]), coef)

runs = {}
for w in (0, 0.25, 0.5, 0.75, 1):
    m.XG_W = w
    runs[w] = m.evaluate(m.backtest_league(m.add_xg_target(pl.copy(), coef), "1718"))
m.XG_W = 0.5
bt = runs[0.5].dropna(subset=["rps_mkt"]).copy()
period = f"{bt.date.min():%d %b %Y} to {bt.date.max():%d %b %Y}"
inp = f"football-data.co.uk Premier League results, shots, xG (2026/27) and average closing odds, 2014/15 to 2026/27; walk-forward test {period}"

# overall scores
P = bt[["ph", "pd", "pa"]].values
O = bt[["oh", "od", "oa"]].values
MK = (1 / O) / (1 / O).sum(1, keepdims=True)
y = bt.res.values
Y = np.eye(3)[y]
base_by_row = []
for r in bt.itertuples():  # base rates from the 3 years before each match
    h = pl[(pl.date < r.date) & (pl.date >= r.date - pd.Timedelta(days=m.WINDOW)) & pl.hg.notna()]
    base_by_row.append(np.bincount(np.select([h.hg > h.ag, h.hg == h.ag], [0, 1], 2), minlength=3) / len(h))
B = np.array(base_by_row)


def scores(p):
    return {"rps": float(np.mean([m.rps(pp, o) for pp, o in zip(p, y)])),
            "log_loss": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean()),
            "brier": float(((p - Y) ** 2).sum(1).mean()), "accuracy": float((p.argmax(1) == y).mean())}


names = [("Dixon-Coles model", "model", P), ("Closing betting market", "market", MK), ("Base rates only", "base_rate", B)]
write("metrics", [{"forecaster": n, "key": k, **{a: round(v, 4) for a, v in scores(p).items()}, "matches": int(len(y))}
                  for n, k, p in names], inp)

seasons = []
for s, idx in bt.groupby("season").groups.items():
    ii = bt.index.get_indexer(idx)
    r = lambda p: round(float(np.mean([m.rps(p[i], y[i]) for i in ii])), 4)
    seasons.append({"season": season_label(s), "model_rps": r(P), "market_rps": r(MK), "base_rate_rps": r(B), "n": int(len(ii))})
write("seasons", seasons, inp)

p_all, o_all = P.ravel(), Y.ravel()
which = np.clip((p_all * 10).astype(int), 0, 9)
write("calibration", [{"bin": f"{b / 10:.1f}-{(b + 1) / 10:.1f}", "predicted": round(float(p_all[which == b].mean()), 4),
                       "observed": round(float(o_all[which == b].mean()), 4), "n": int((which == b).sum())}
                      for b in range(10) if (which == b).sum() >= 20], inp)

bets = []
ret = (O - 1) * Y - (1 - Y)
for thr in (1.00, 1.05, 1.10, 1.20):
    mask = P * O > thr
    n = int(mask.sum()); pr = float(ret[mask].sum())
    bets.append({"rule": f"Model edge over {round((thr - 1) * 100)}%", "bets": n, "profit_units": round(pr, 1), "roi": round(pr / n, 4)})
bets.append({"rule": "Back every outcome", "bets": int(O.size), "profit_units": round(float(ret.sum()), 1), "roi": round(float(ret.mean()), 4)})
write("betting", bets, inp)

versions = []
for w, d in runs.items():
    d = d.dropna(subset=["rps_mkt"])
    tune, test = d.season < "2122", d.season >= "2122"
    versions.append({"version": {0: "Goals only", 1: "xG only"}.get(w, f"{round(w * 100)}% xG, {round((1 - w) * 100)}% goals"),
                     "xg_weight": w, "chosen": w == 0.5,
                     "tune_rps": round(d.rps_model[tune].mean(), 5), "test_rps": round(d.rps_model[test].mean(), 5)})
versions.append({"version": "Betting market", "xg_weight": None, "chosen": False,
                 "tune_rps": round(bt.rps_mkt[bt.season < "2122"].mean(), 5), "test_rps": round(bt.rps_mkt[bt.season >= "2122"].mean(), 5)})
write("model_versions", versions, inp + "; xG = real xG for 2026/27, shot-based estimate before")

played = pl[pl.hg.notna()]
season = played.season.iat[-1]
params = m.fit(played[played.date >= today - pd.Timedelta(days=m.WINDOW)], today, m.prior_centers_for(pl, today, season))
teams = sorted(set(pl[pl.season == season].home))
rat = [{"team": t, "attack": round(params["att"][t], 3), "defence": round(-params["def"][t], 3),
        "overall": round(params["att"][t] - params["def"][t], 3)} for t in teams]
last = played.date.max()
write("ratings", sorted(rat, key=lambda r: -r["overall"]),
      f"Model fitted on all Premier League results through {last:%d %b %Y}")

fx = pd.read_csv(os.path.join(m.OUT, "forecasts.csv"))
fx = fx[fx.league == "Premier League"]
fx_rows = []
for r in fx.itertuples():
    M = m.score_matrix(r.xg_home, r.xg_away); i, j = map(int, r.likely_score.split("-"))
    nn = lambda v: None if pd.isna(v) else v   # no odds yet for games FPL lists before football-data
    fx_rows.append({"match": f"{r.home} v {r.away}", "date": str(r.date), "time": r.time, "home": r.home, "away": r.away,
                    "p_H": r.p_home, "p_D": r.p_draw, "p_A": r.p_away, "mkt_H": nn(r.mkt_home), "mkt_D": nn(r.mkt_draw),
                    "mkt_A": nn(r.mkt_away), "xg_H": r.xg_home, "xg_A": r.xg_away, "likely_score": r.likely_score,
                    "p_likely_score": round(float(M[i, j]), 3), "p_over25": r.over25, "mkt_over25": nn(r.mkt_over25), "p_btts": r.btts, "gap_H": nn(round(r.p_home - r.mkt_home, 3)),
                    "base_H": r.base_home, "base_D": r.base_draw, "base_A": r.base_away, "team_news": bool(r.team_news)})
write("fixtures", fx_rows, f"Model fitted on all results through {last:%d %b %Y}; market = average pre-match odds, margin removed; "
      "team news = Fantasy Premier League injuries, suspensions and form (base_* = before team news)", ("forecast.py", "fpl.py"))

for name in ("league_summary", "league_fixtures"):
    p = os.path.join(OUTD, f"{name}.json")
    rows = json.load(open(p))
    rows = rows["rows"] if isinstance(rows, dict) else rows
    write(name, rows, "football-data.co.uk results, shots, xG (2026/27) and closing odds for 10 leagues; walk-forward test from 2018/19"
          if name == "league_summary" else "fixtures.csv from football-data.co.uk; market = average pre-match odds, margin removed",
          ("build_dashboard.py", "forecast.py"))
