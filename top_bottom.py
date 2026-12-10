"""Top 5 vs bottom 5: how the top teams of each league do against the bottom teams.

For every game between a top-5 and a bottom-5 team, from the top team's side: won/drawn/lost, points per game,
goals, and the profit of a 1-unit bet on the top team to win at average closing odds (profit = sum of winning
odds - number of bets).
- "now":  this season, using today's table (hindsight: the table is known only now).
- "kickoff": every season since 2018/19, using the table on the morning of each game, only once both teams have
  played 8 games. Nothing here is known only afterwards, so this is the one you could have bet on.
Writes output/top_bottom_now.csv, output/top_bottom_kickoff.csv and output/dashboard/top_bottom.json.
"""
import json, os
import numpy as np, pandas as pd
import model as m

CUR, N, MIN_PLAYED = "2627", 5, 8


def table(games):
    pts, gd, pl = {}, {}, {}
    for r in games.itertuples():
        for t, f, a in ((r.home, r.hg, r.ag), (r.away, r.ag, r.hg)):
            pts[t] = pts.get(t, 0) + (3 if f > a else 1 if f == a else 0)
            gd[t] = gd.get(t, 0) + f - a
            pl[t] = pl.get(t, 0) + 1
    order = sorted(pts, key=lambda t: (-pts[t], -gd[t]))
    return order, pl


def side(r, top):
    home = r.home == top
    gf, ga = (r.hg, r.ag) if home else (r.ag, r.hg)
    odds = r.oh if home else r.oa
    return dict(home=home, gf=gf, ga=ga, res="W" if gf > ga else "D" if gf == ga else "L", odds=odds)


def summary(rows):
    d = pd.DataFrame(rows)
    if d.empty:
        return {}
    o = d[d.odds.notna() & (d.odds > 1)]
    won = o.res == "W"
    return {"games": len(d), "won": int((d.res == "W").sum()), "drawn": int((d.res == "D").sum()),
            "lost": int((d.res == "L").sum()), "win_pct": round(100 * (d.res == "W").mean(), 1),
            "ppg": round(d.res.map({"W": 3, "D": 1, "L": 0}).mean(), 2),
            "goals_for": round(d.gf.mean(), 2), "goals_against": round(d.ga.mean(), 2),
            "avg_odds": round(o.odds.mean(), 2), "bets": len(o),
            "profit": round(float(o.odds[won].sum() - len(o)), 2),
            "roi_pct": round(100 * (o.odds[won].sum() / len(o) - 1), 1) if len(o) else None,
            "home_win_pct": round(100 * (d[d.home].res == "W").mean(), 1),
            "away_win_pct": round(100 * (d[~d.home].res == "W").mean(), 1),
            "home_profit": round(float(o[o.home].odds[won[o.home]].sum() - o.home.sum()), 2), "home_bets": int(o.home.sum()),
            "away_profit": round(float(o[~o.home].odds[won[~o.home]].sum() - (~o.home).sum()), 2), "away_bets": int((~o.home).sum())}


now, kick, by_season = [], [], []
for code, name in m.LEAGUES.items():
    if code == "BRA":
        continue
    df = m.load_league(code).dropna(subset=["hg", "ag"]).sort_values("date")
    # this season, today's table
    cur = df[df.season == CUR]
    order, _ = table(cur)
    top, bot = set(order[:N]), set(order[-N:])
    rows = [dict(side(r, r.home if r.home in top else r.away), top=r.home if r.home in top else r.away)
            for r in cur.itertuples() if (r.home in top and r.away in bot) or (r.away in top and r.home in bot)]
    now.append({"league": name, "top5": ", ".join(order[:N]), "bottom5": ", ".join(order[-N:]), **summary(rows)})
    # table at kickoff, all seasons from 2018/19
    allk = []
    for s, g in df[df.season >= "1819"].groupby("season"):
        g = g.reset_index(drop=True)
        rows = []
        for i, r in enumerate(g.itertuples()):
            before = g[g.date < r.date]
            if before.empty:
                continue
            order, pl = table(before)
            if pl.get(r.home, 0) < MIN_PLAYED or pl.get(r.away, 0) < MIN_PLAYED or len(order) < 2 * N:
                continue
            top, bot = set(order[:N]), set(order[-N:])
            if r.home in top and r.away in bot:
                rows.append(side(r, r.home))
            elif r.away in top and r.home in bot:
                rows.append(side(r, r.away))
        by_season.append({"league": name, "season": f"20{s[:2]}/{s[2:]}", **summary(rows)})
        allk += rows
    sm = summary(allk)
    seas = [b for b in by_season if b["league"] == name and b.get("bets")]
    sm["seasons_in_profit"] = f"{sum(b['profit'] > 0 for b in seas)} of {len(seas)}"
    kick.append({"league": name, **sm})

now = sorted(now, key=lambda r: -r["win_pct"])
kick = sorted(kick, key=lambda r: -r["roi_pct"])
os.makedirs(os.path.join(m.OUT, "dashboard"), exist_ok=True)
pd.DataFrame(now).to_csv(os.path.join(m.OUT, "top_bottom_now.csv"), index=False)
pd.DataFrame(kick).to_csv(os.path.join(m.OUT, "top_bottom_kickoff.csv"), index=False)
json.dump({"now": now, "kickoff": kick, "by_season": by_season},
          open(os.path.join(m.OUT, "dashboard", "top_bottom.json"), "w"), indent=1, default=float)
cols = ["league", "games", "won", "drawn", "lost", "win_pct", "ppg", "goals_for", "goals_against", "avg_odds", "bets", "profit", "roi_pct"]
print("THIS SEASON (today's table)"); print(pd.DataFrame(now)[cols].to_string(index=False))
print("\nEVERY SEASON SINCE 2018/19 (table at kickoff)"); print(pd.DataFrame(kick)[cols + ["seasons_in_profit"]].to_string(index=False)); print(pd.DataFrame(kick)[["league", "home_bets", "home_win_pct", "home_profit", "away_bets", "away_win_pct", "away_profit"]].to_string(index=False))
