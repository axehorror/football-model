"""This season only: top 5 v bottom 5 in each league, and two tracked bets.

League summary: every game between a top-5 and a bottom-5 team by today's table, from the top team's side
(won/drawn/lost, goals, and a 1-unit bet on the top team at average closing odds; profit = sum of winning odds -
number of bets), split home and away.
Tracked bets (picked from 2018-2026 history in top_bottom.py), using the table on the morning of each game, once both
teams have played 8 games:
  - La Liga: a top-5 team at home to a bottom-5 team, back the top team.
  - Ligue 1: a top-5 team away at a bottom-5 team, back the top team.
Upcoming qualifying games come from output/forecasts.csv (today's table).
Writes output/dashboard/season_tb_leagues.json and season_tb_bets.json.
"""
import json, os
import numpy as np, pandas as pd
import model as m

CUR, N, MIN_PLAYED = "2627", 5, 8
TRACK = {"SP1": ("La Liga: top 5 at home v bottom 5", True), "F1": ("Ligue 1: top 5 away at bottom 5", False)}


def table(games):
    pts, gd, pl = {}, {}, {}
    for r in games.itertuples():
        for t, f, a in ((r.home, r.hg, r.ag), (r.away, r.ag, r.hg)):
            pts[t] = pts.get(t, 0) + (3 if f > a else 1 if f == a else 0)
            gd[t] = gd.get(t, 0) + f - a
            pl[t] = pl.get(t, 0) + 1
    return sorted(pts, key=lambda t: (-pts[t], -gd[t])), pl


def wdl(d):
    return f"{(d.res == 'W').sum()}-{(d.res == 'D').sum()}-{(d.res == 'L').sum()}"


def profit(d):
    o = d[d.odds.notna() & (d.odds > 1)]
    return round(float(o.odds[o.res == "W"].sum() - len(o)), 2)


leagues, bets = [], []
fc = pd.read_csv(os.path.join(m.OUT, "forecasts.csv"))
for code, name in m.LEAGUES.items():
    if code == "BRA":
        continue
    df = m.load_league(code)
    cur = df[(df.season == CUR) & df.hg.notna()].sort_values("date").reset_index(drop=True)
    order, pl = table(cur)
    top, bot = order[:N], order[-N:]
    rows = []
    for r in cur.itertuples():
        for t, b, home in ((r.home, r.away, True), (r.away, r.home, False)):
            if t in top and b in bot:
                gf, ga = (r.hg, r.ag) if home else (r.ag, r.hg)
                rows.append(dict(home=home, gf=gf, ga=ga, odds=r.oh if home else r.oa,
                                 res="W" if gf > ga else "D" if gf == ga else "L"))
    d = pd.DataFrame(rows)
    h, a = d[d.home], d[~d.home]
    leagues.append({"league": name, "top5": ", ".join(top), "bottom5": ", ".join(bot), "games": len(d),
                    "wdl": wdl(d), "win_pct": round(100 * (d.res == "W").mean(), 1),
                    "goals": f"{d.gf.sum():.0f}-{d.ga.sum():.0f}", "avg_odds": round(d.odds.mean(), 2), "profit": profit(d),
                    "home_games": len(h), "home_wdl": wdl(h), "home_profit": profit(h),
                    "away_games": len(a), "away_wdl": wdl(a), "away_profit": profit(a)})
    if code not in TRACK:
        continue
    label, want_home = TRACK[code]
    for i, r in enumerate(cur.itertuples()):
        o, p = table(cur[cur.date < r.date])
        if p.get(r.home, 0) < MIN_PLAYED or p.get(r.away, 0) < MIN_PLAYED:
            continue
        t, b = (r.home, r.away) if want_home else (r.away, r.home)
        if t in o[:N] and b in o[-N:]:
            gf, ga = (r.hg, r.ag) if want_home else (r.ag, r.hg)
            odds = r.oh if want_home else r.oa
            won = gf > ga
            bets.append({"strategy": label, "date": f"{r.date:%Y-%m-%d}", "match": f"{r.home} v {r.away}", "back": t,
                         "back_pos": o.index(t) + 1, "opp_pos": o.index(b) + 1, "odds": round(float(odds), 2),
                         "score": f"{int(r.hg)}-{int(r.ag)}", "status": "won" if won else "lost",
                         "returned": round(float(odds), 2) if won else 0.0})
    for r in fc[fc.league == name].itertuples():
        if pl.get(r.home, 0) < MIN_PLAYED or pl.get(r.away, 0) < MIN_PLAYED:
            continue
        t, b = (r.home, r.away) if want_home else (r.away, r.home)
        if t in top and b in bot:
            odds = r.odds_home if want_home else r.odds_away
            bets.append({"strategy": label, "date": str(r.date), "match": f"{r.home} v {r.away}", "back": t,
                         "back_pos": top.index(t) + 1, "opp_pos": order.index(b) + 1,
                         "odds": round(float(odds), 2) if pd.notna(odds) else None, "score": None,
                         "status": "upcoming", "returned": None})

HERE = os.path.dirname(os.path.abspath(__file__))
meta = [{"label": "Input", "value": "football-data.co.uk results and average closing odds, 2026/27; upcoming games and odds from output/forecasts.csv"},
        {"label": "season_tb.py", "value": open(os.path.join(HERE, "season_tb.py")).read(), "type": "code", "lang": "python"}]
OUTD = os.path.join(m.OUT, "dashboard")
leagues.sort(key=lambda r: -r["win_pct"])
bets.sort(key=lambda r: (r["strategy"], r["date"]))
for nm, rows in (("season_tb_leagues", leagues), ("season_tb_bets", bets)):
    json.dump({"rows": rows, "meta": meta}, open(os.path.join(OUTD, nm + ".json"), "w"), indent=1, default=float)
print(pd.DataFrame(leagues).drop(columns=["top5", "bottom5"]).to_string(index=False))
b = pd.DataFrame(bets)
print(b.to_string(index=False))
s = b[b.status != "upcoming"]
print(s.groupby("strategy").apply(lambda x: pd.Series({"bets": len(x), "won": (x.status == "won").sum(), "profit": round(x.returned.sum() - len(x), 2)})))
