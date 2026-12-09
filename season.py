"""This season (2026/27): betting simulation per club, and red cards, for the top 30 clubs.

Top 30 clubs = the top 3 by points in each of the 10 European leagues (Brazil plays a calendar-year season).
Simulation: 1 unit on every game the club played. Model = the model's most likely outcome (walk-forward:
predicted using only earlier games). Bookies = the bookmakers' favourite (lowest odds). Both are settled at
the average closing odds: profit = sum of the odds of the winning bets - number of bets.
Only picks with odds of at least MIN_ODDS are bet (each side on its own); the rest are listed as "no bet".
Writes output/dashboard/season_clubs.json, season_games.json and season_leagues.json.
"""
import json, os
import numpy as np, pandas as pd
import model as m

SEASON = "2627"
OUTS = ["Home", "Draw", "Away"]
MIN_ODDS = 1.5
clubs, games_out, league_rows = [], [], []
for code, name in m.LEAGUES.items():
    if code == "BRA":
        continue
    df = m.load_league(code)
    df = df[(df.season == SEASON) & df.hg.notna()]
    bt = pd.read_csv(os.path.join(m.OUT, f"backtest_{code}.csv"))
    bt = bt[bt.season.astype(str) == SEASON].copy()
    bt["date"] = pd.to_datetime(bt.date)
    bt = bt.merge(df[["date", "home", "away", "hr", "ar"]], on=["date", "home", "away"], how="left")
    O = bt[["oh", "od", "oa"]].values.astype(float)
    ok = np.isfinite(O).all(1) & (O > 1).all(1)
    bt = bt[ok].copy(); O = O[ok]
    res = bt.res.values.astype(int)
    mp = bt[["ph", "pd", "pa"]].values.argmax(1)
    kp = O.argmin(1)
    idx = np.arange(len(bt))
    bt["model_pick"], bt["book_pick"] = mp, kp
    bt["model_odds"], bt["book_odds"] = O[idx, mp], O[idx, kp]
    bt["model_bet"], bt["book_bet"] = bt.model_odds >= MIN_ODDS, bt.book_odds >= MIN_ODDS
    bt["model_ret"] = np.where((mp == res) & bt.model_bet, O[idx, mp], 0.0)
    bt["book_ret"] = np.where((kp == res) & bt.book_bet, O[idx, kp], 0.0)
    nm, nb = int(bt.model_bet.sum()), int(bt.book_bet.sum())
    league_rows.append({"league": name, "games": len(bt), "model_bets": nm, "book_bets": nb,
                        "model_won": int((bt.model_ret > 0).sum()), "model_profit": round(float(bt.model_ret.sum() - nm), 2),
                        "book_won": int((bt.book_ret > 0).sum()), "book_profit": round(float(bt.book_ret.sum() - nb), 2)})
    # table: points per team
    pts = {}
    for r in df.itertuples():
        h = 3 if r.hg > r.ag else 1 if r.hg == r.ag else 0
        a = 3 if r.ag > r.hg else 1 if r.hg == r.ag else 0
        for t, p, gf, ga in ((r.home, h, r.hg, r.ag), (r.away, a, r.ag, r.hg)):
            s = pts.setdefault(t, [0, 0, 0])
            s[0] += p; s[1] += gf - ga; s[2] += 1
    top = sorted(pts, key=lambda t: (-pts[t][0], -pts[t][1]))[:3]
    for pos, t in enumerate(top, 1):
        g = bt[(bt.home == t) | (bt.away == t)].sort_values("date")
        home = (g.home == t).values
        own_red = np.where(home, g.hr.fillna(0), g.ar.fillna(0))
        opp_red = np.where(home, g.ar.fillna(0), g.hr.fillna(0))
        gf = np.where(home, g.hg, g.ag); ga = np.where(home, g.ag, g.hg)
        pts_red = sum(3 if f > a else 1 if f == a else 0 for f, a, rc in zip(gf, ga, own_red) if rc > 0)
        n_red_games = int((own_red > 0).sum())
        clubs.append({"club": t, "league": name, "position": pos, "points": pts[t][0], "played": pts[t][2],
                      "games": len(g), "model_bets": int(g.model_bet.sum()), "book_bets": int(g.book_bet.sum()),
                      "model_won": int((g.model_ret > 0).sum()), "model_returned": round(float(g.model_ret.sum()), 2),
                      "model_profit": round(float(g.model_ret.sum() - g.model_bet.sum()), 2),
                      "book_won": int((g.book_ret > 0).sum()), "book_returned": round(float(g.book_ret.sum()), 2),
                      "book_profit": round(float(g.book_ret.sum() - g.book_bet.sum()), 2),
                      "reds": int(own_red.sum()), "opp_reds": int(opp_red.sum()), "red_games": n_red_games,
                      "points_in_red_games": int(pts_red),
                      "ppg_red_games": round(pts_red / n_red_games, 2) if n_red_games else None,
                      "ppg_other": round((pts[t][0] - pts_red) / max(pts[t][2] - n_red_games, 1), 2)})
        for r in g.itertuples():
            games_out.append({"club": t, "league": name, "date": f"{r.date:%Y-%m-%d}", "match": f"{r.home} v {r.away}",
                              "score": f"{int(r.hg)}-{int(r.ag)}", "result": OUTS[int(r.res)],
                              "odds_H": round(r.oh, 2), "odds_D": round(r.od, 2), "odds_A": round(r.oa, 2),
                              "model_pick": OUTS[int(r.model_pick)], "model_odds": round(r.model_odds, 2),
                              "model_bet": bool(r.model_bet), "model_return": round(r.model_ret, 2) if r.model_bet else None,
                              "book_pick": OUTS[int(r.book_pick)], "book_odds": round(r.book_odds, 2),
                              "book_bet": bool(r.book_bet), "book_return": round(r.book_ret, 2) if r.book_bet else None,
                              "red_for_club": int((r.hr if r.home == t else r.ar) or 0) if pd.notna(r.hr) else 0})

HERE = os.path.dirname(os.path.abspath(__file__))
meta = lambda inp: [{"label": "Input", "value": inp}] + [
    {"label": n, "value": open(os.path.join(HERE, n)).read(), "type": "code", "lang": "python"} for n in ("season.py", "model.py")]
src = "football-data.co.uk results, red cards and average closing odds, 2026/27; model picks from the walk-forward backtest"
OUTD = os.path.join(m.OUT, "dashboard"); os.makedirs(OUTD, exist_ok=True)
for name, rows in (("season_clubs", sorted(clubs, key=lambda c: -c["model_profit"])), ("season_games", games_out),
                   ("season_leagues", league_rows)):
    json.dump({"rows": rows, "meta": meta(src)}, open(os.path.join(OUTD, f"{name}.json"), "w"), indent=1, default=float)
c = pd.DataFrame(clubs)
print(c[["club", "league", "points", "games", "model_bets", "model_won", "model_profit", "book_bets", "book_won", "book_profit", "reds", "opp_reds"]].to_string())
print(pd.DataFrame(league_rows).to_string())
print("all 30: model", c.model_profit.sum().round(2), "bookies", c.book_profit.sum().round(2))
