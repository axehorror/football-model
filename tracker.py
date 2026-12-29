"""Prediction tracker: log every forecast before kick-off, then grade it against the result.

- output/history/predictions.csv  — forecasts logged by daily runs (latest before kick-off is kept)
- output/dashboard/tracker.json   — last DAYS days of games: prediction, market, result, right/wrong
Games with no logged forecast fall back to the walk-forward backtest prediction (made with only
earlier games), marked source="recomputed".
"""
import json, os, sys
import numpy as np, pandas as pd
import model as m

HERE = os.path.dirname(os.path.abspath(__file__))
HIST = os.path.join(m.OUT, "history"); os.makedirs(HIST, exist_ok=True)
LOG = os.path.join(HIST, "predictions.csv")
DAYS = 21
today = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else pd.Timestamp.today().normalize()
CODE_OF = {v: k for k, v in m.LEAGUES.items()}
OUTS = ["Home", "Draw", "Away"]
f2 = lambda v: None if v is None or pd.isna(v) or not np.isfinite(float(v)) else round(float(v), 2)
f3 = lambda v: None if v is None or (isinstance(v, float) and not np.isfinite(v)) or pd.isna(v) else round(float(v), 3)

# 1. log new forecasts (the last one made before the game is kept)
cols = ["made_on", "league", "date", "time", "home", "away", "p_home", "p_draw", "p_away",
        "mkt_home", "mkt_draw", "mkt_away", "xg_home", "xg_away", "likely_score",
        "over25", "mkt_over25", "btts", "odds_home", "odds_draw", "odds_away", "odds_over", "odds_under", "base_home", "base_draw", "base_away", "team_news"]  # base_* = before the team-news adjustment
log = pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame(columns=cols)
fx = pd.read_csv(os.path.join(m.OUT, "forecasts.csv"))
fx["made_on"] = str(today.date())
fx = fx.reindex(columns=cols)
# games not yet played: replace the logged forecast with today's, so the latest team news counts
key = ["league", "date", "home", "away"]
fx["date"] = fx.date.astype(str)
log["date"] = log.date.astype(str)
upd = log.merge(fx[key], on=key, how="left", indicator=True)._merge == "both"
new = fx[cols]
log = log[~upd.values]
log = pd.concat([log, new], ignore_index=True)
log.to_csv(LOG, index=False)
print(f"logged {len(new)} forecasts ({int(upd.sum())} updated), {len(log)} in total")

# 2. results + recomputed predictions for the last DAYS days
start = today - pd.Timedelta(days=DAYS)
rows = []
for code, name in m.LEAGUES.items():
    df = m.load_league(code)
    res = df[(df.date >= start) & df.hg.notna()][["date", "home", "away", "hg", "ag"]]
    bt = pd.read_csv(os.path.join(m.OUT, f"backtest_{code}.csv"), parse_dates=["date"])
    bt = bt[bt.date >= start]
    lg = log[log.league == name].copy(); lg["date"] = pd.to_datetime(lg.date); lg = lg[lg.date >= start]  # same window as the results
    rc_path = os.path.join(m.OUT, "forecasts_recent.csv")
    rc = pd.read_csv(rc_path) if os.path.exists(rc_path) else pd.DataFrame(columns=cols)
    rc = rc[rc.league == name].copy(); rc["date"] = pd.to_datetime(rc.date); rc = rc[rc.date >= start]
    games = pd.concat([lg[["date", "home", "away"]], bt[["date", "home", "away"]], rc[["date", "home", "away"]]]).drop_duplicates()
    for g in games.itertuples():
        L = lg[(lg.date == g.date) & (lg.home == g.home) & (lg.away == g.away)]
        B = bt[(bt.date == g.date) & (bt.home == g.home) & (bt.away == g.away)]
        # decimal odds (average across bookmakers): pre-match ones saved with the forecast, else closing ones from the results file
        oddsrc = lambda r: [r.get(k) for k in ("odds_home", "odds_draw", "odds_away", "odds_over", "odds_under")]
        closing = [B.iloc[0].get(k) for k in ("oh", "od", "oa", "o_ov", "o_un")] if len(B) else [np.nan] * 5
        if len(L):
            r = L.iloc[0]
            p = [r.p_home, r.p_draw, r.p_away]; mk = [r.mkt_home, r.mkt_draw, r.mkt_away]
            src, ls, t = "logged before kick-off", r.likely_score, r.time
            ov, bt_, mo = r.get("over25"), r.get("btts"), r.get("mkt_over25")
            odds = oddsrc(r)
            if r.get("team_news") in (True, "True"):
                src = "logged before kick-off, with team news"
        elif not (RC := rc[(rc.date == g.date) & (rc.home == g.home) & (rc.away == g.away)]).empty and \
                bt[(bt.date == g.date) & (bt.home == g.home) & (bt.away == g.away)].empty:
            r = RC.iloc[0]
            p = [r.p_home, r.p_draw, r.p_away]; mk = [r.mkt_home, r.mkt_draw, r.mkt_away]
            src, ls, t = "recomputed", r.likely_score, r.time
            ov, bt_, mo = r.over25, r.btts, r.get("mkt_over25")
            odds = oddsrc(r)
        else:
            r = bt[(bt.date == g.date) & (bt.home == g.home) & (bt.away == g.away)].iloc[0]
            p = [r.ph, r.pd, r.pa]
            o = np.array([r.oh, r.od, r.oa], float)
            mk = list((1 / o) / (1 / o).sum()) if np.isfinite(o).all() else [np.nan] * 3
            src, ls, t = "recomputed", r.top_score, ""
            ov, bt_ = r.over25, r.btts
            mo = (1 / r.o_ov) / (1 / r.o_ov + 1 / r.o_un) if "o_ov" in bt and r.o_ov > 1 and r.o_un > 1 else np.nan
            odds = closing
        odds = [a if f3(a) is not None else b for a, b in zip(odds, closing)]
        oc = np.array([np.nan if f3(v) is None else float(v) for v in odds])
        ev = np.array(p, float) * oc[:3] - 1   # model's expected return per unit at these odds
        vb = int(np.nanargmax(ev)) if np.isfinite(ev).any() else None
        R = res[(res.date == g.date) & (res.home == g.home) & (res.away == g.away)]
        row = {"id": f"{code}-{g.date:%Y%m%d}-{g.home}-{g.away}", "date": f"{g.date:%Y-%m-%d}", "time": t,
               "league": name, "match": f"{g.home} v {g.away}",
               "p_H": round(float(p[0]), 3), "p_D": round(float(p[1]), 3), "p_A": round(float(p[2]), 3),
               "mkt_H": round(float(mk[0]), 3) if np.isfinite(mk[0]) else None,
               "mkt_D": round(float(mk[1]), 3) if np.isfinite(mk[1]) else None,
               "mkt_A": round(float(mk[2]), 3) if np.isfinite(mk[2]) else None,
               "model_pick": OUTS[int(np.argmax(p))], "model_pick_p": round(float(max(p)), 3),
               "market_pick": OUTS[int(np.nanargmax(mk))] if np.isfinite(mk).all() else None,
               "likely_score": ls, "source": src,
               "p_over25": f3(ov), "mkt_over25": f3(mo), "p_btts": f3(bt_),
               "odds_H": f2(oc[0]), "odds_D": f2(oc[1]), "odds_A": f2(oc[2]), "odds_over": f2(oc[3]), "odds_under": f2(oc[4]),
               # value: the outcome where the model's chance x odds is highest, if that beats the odds by 5% or more
               "value_pick": OUTS[vb] if vb is not None and ev[vb] > 0.05 else None,
               "value_edge": f3(ev[vb]) if vb is not None and ev[vb] > 0.05 else None}
        if len(R):
            hg, ag = int(R.hg.iat[0]), int(R.ag.iat[0])
            o = 0 if hg > ag else 1 if hg == ag else 2
            row.update(status="finished", score=f"{hg}-{ag}", result=OUTS[o],
                       model_right=row["model_pick"] == OUTS[o],
                       value_won=None if row["value_pick"] is None else row["value_pick"] == OUTS[o],
                       value_profit=None if row["value_pick"] is None else round(float(oc[vb]) - 1 if row["value_pick"] == OUTS[o] else -1.0, 2),
                       market_right=(row["market_pick"] == OUTS[o]) if row["market_pick"] else None,
                       score_right=ls == f"{hg}-{ag}",
                       over25=hg + ag > 2, btts=hg > 0 and ag > 0,
                       over_right=None if row["p_over25"] is None else (row["p_over25"] > 0.5) == (hg + ag > 2),
                       btts_right=None if row["p_btts"] is None else (row["p_btts"] > 0.5) == (hg > 0 and ag > 0),
                       rps_model=round(m.rps(p, o), 4),
                       rps_market=round(m.rps(mk, o), 4) if np.isfinite(mk).all() else None)
        else:
            row.update(status="pending" if g.date >= today else "awaiting result", score=None, result=None,
                       model_right=None, value_won=None, value_profit=None, market_right=None, score_right=None, over25=None, btts=None, over_right=None, btts_right=None, rps_model=None, rps_market=None)
        rows.append(row)

rows.sort(key=lambda r: (r["date"], r["league"], r["time"] or "", r["match"]), reverse=True)
meta = [{"label": "Input", "value": f"Forecasts logged in output/history/predictions.csv and football-data.co.uk results, {start:%d %b} to {today:%d %b %Y}; games without a logged forecast use the walk-forward backtest prediction"}] + [
    {"label": n, "value": open(os.path.join(HERE, n)).read(), "type": "code", "lang": "python"} for n in ("tracker.py", "model.py")]
json.dump({"rows": rows, "meta": meta}, open(os.path.join(m.OUT, "dashboard", "tracker.json"), "w"), indent=1)
fin = [r for r in rows if r["status"] == "finished"]
print(f"tracker: {len(rows)} games, {len(fin)} finished, model right {sum(r['model_right'] for r in fin)}, "
      f"market right {sum(bool(r['market_right']) for r in fin)}, over 2.5 right {sum(bool(r['over_right']) for r in fin)}, "
      f"BTTS right {sum(bool(r['btts_right']) for r in fin)}, value bets {sum(r['value_won'] is not None for r in fin)} "
      f"profit {sum(r['value_profit'] or 0 for r in fin):+.1f} units")
