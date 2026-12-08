"""Build dashboard JSON files (league_summary, league_fixtures, ratings) from model output."""
import json, os, sys
import numpy as np, pandas as pd
import model as m

OUTD = os.path.join(m.OUT, "dashboard"); os.makedirs(OUTD, exist_ok=True)
today = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else pd.Timestamp.today().normalize()
data = {c: m.load_understat(m.load_league(c)) for c in m.LEAGUES}
coef = m.fit_xg_from_shots(pd.concat(data.values()))

r4 = lambda v, d=4: None if pd.isna(v) else round(float(v), d)
summary = []
for c, name in m.LEAGUES.items():
    bt = pd.read_csv(os.path.join(m.OUT, f"backtest_{c}.csv"))
    s = m.summarize(bt)
    # goals-only version for the xG gain
    m.XG_W = 0.0
    g = m.evaluate(m.backtest_league(m.add_xg_target(data[c].copy(), coef), "2018" if c == "BRA" else "1819"))
    m.XG_W = 0.5
    uses_xg = c != "BRA"
    by = bt.dropna(subset=["rps_mkt"]).groupby("season")[["rps_model", "rps_mkt"]].mean()
    summary.append({"league": name, "code": c, "matches": int(s.games), "accuracy": round(s.accuracy, 4),
                    "model_rps": round(s.rps_model, 4), "market_rps": round(s.rps_market, 4),
                    "base_rps": round(s.rps_base, 4), "skill_pct": round(100 * s.share_of_market_skill, 1),
                    "gap_to_market": round(s.rps_model - s.rps_market, 4),
                    "xg_gain": round(g.rps_model[g.rps_mkt.notna()].mean() - s.rps_model, 4) if uses_xg else None,
                    "uses_xg": uses_xg, "seasons": int(len(by)),
                    "seasons_beating_market": int((by.rps_model < by.rps_mkt).sum()),
                    "bets": int(s.bets), "roi_edge_5pct": round(s.roi, 4),
                    # over/under 2.5 goals vs closing market (Brier score, lower is better); both teams to score vs base rate
                    "ou_brier_model": r4(s.ou_brier_model), "ou_brier_market": r4(s.ou_brier_market),
                    "ou_skill_pct": r4(100 * s.ou_share_of_market_skill, 1), "ou_bets": int(s.ou_bets), "ou_roi": r4(s.ou_roi),
                    "btts_brier_model": r4(s.btts_brier_model), "btts_brier_base": r4(s.btts_brier_base)})
    print(summary[-1], flush=True)

fx = pd.read_csv(os.path.join(m.OUT, "forecasts.csv"))
rows = []
for r in fx.itertuples():
    code = [k for k, v in m.LEAGUES.items() if v == r.league][0]
    df = m.add_xg_target(data[code], coef)
    M = m.score_matrix(r.xg_home, r.xg_away)
    i, j = map(int, r.likely_score.split("-"))
    rows.append({"league": r.league, "match": f"{r.home} v {r.away}", "date": str(r.date), "time": r.time,
                 "p_H": r.p_home, "p_D": r.p_draw, "p_A": r.p_away, "mkt_H": r.mkt_home, "mkt_D": r.mkt_draw,
                 "mkt_A": r.mkt_away, "gap_H": round(r.p_home - r.mkt_home, 3), "xg_H": r.xg_home, "xg_A": r.xg_away,
                 "likely_score": r.likely_score, "p_likely_score": round(float(M[i, j]), 3),
                 "p_over25": r.over25, "mkt_over25": r.mkt_over25, "p_btts": r.btts})
rat = pd.read_csv(os.path.join(m.OUT, "ratings.csv"))
pl = rat[rat.league == "Premier League"].rename(columns={"strength": "overall"})[["team", "attack", "defence", "overall"]]

json.dump(summary, open(os.path.join(OUTD, "league_summary.json"), "w"), indent=1)
json.dump(rows, open(os.path.join(OUTD, "league_fixtures.json"), "w"), indent=1)
json.dump(pl.to_dict("records"), open(os.path.join(OUTD, "ratings.json"), "w"), indent=1)
print(len(rows), "fixtures;", len(pl), "PL teams")
