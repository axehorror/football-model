"""Premier League team news from the official Fantasy Premier League (FPL) data.

For each team, works out how much of its attack and defence is unavailable for the next game:
- attack: share of the team's season xG + xA (expected goal involvements) produced by players who are
  injured, suspended, doubtful or gone, weighted by how unlikely they are to play
- defence: the same with minutes played by goalkeepers and defenders
- form: available players' recent FPL form (points per game, last 30 days) vs their season average,
  weighted by minutes

These become multipliers on the team's attack and defence in the goals model. FPL only gives the
CURRENT status, not history, so the sizes below are judgement, not fitted: the tracker logs the
model with and without them so the effect can be measured on real games.
Saves a dated snapshot in data/fpl/ so the history can be rebuilt later.
"""
import json, os, sys, urllib.request
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FPL = os.path.join(HERE, "data", "fpl"); os.makedirs(FPL, exist_ok=True)
OUT = os.path.join(HERE, "output")

REPLACEMENT = 0.5    # a stand-in produces about half of what the missing player did
DEF_WEIGHT = 0.4     # losing all regular defenders/GK would add ~40% to goals conceded
FORM_WEIGHT = 0.05   # hot/cold form moves goals by at most a few percent
CAP = 0.25           # no team's attack or defence moves more than 25%
NAMES = {"Coventry City": "Coventry", "Hull City": "Hull", "Ipswich Town": "Ipswich", "Man Utd": "Man United",
         "Spurs": "Tottenham"}


def fetch(path):
    req = urllib.request.Request(f"https://fantasy.premierleague.com/api/{path}", headers={"User-Agent": "Mozilla/5.0"})
    return json.load(urllib.request.urlopen(req, timeout=60))


def load(today):
    snap = os.path.join(FPL, f"bootstrap_{today:%Y-%m-%d}.json")
    if os.path.exists(snap):
        boot = json.load(open(snap))
    else:
        boot = fetch("bootstrap-static/")
        keep = ["id", "web_name", "team", "element_type", "status", "chance_of_playing_next_round", "news",
                "minutes", "expected_goal_involvements", "expected_goals", "expected_assists", "form",
                "points_per_game", "starts"]
        boot = {"teams": [{"id": t["id"], "name": t["name"]} for t in boot["teams"]],
                "events": [{k: e[k] for k in ("id", "name", "deadline_time", "is_current", "is_next")} for e in boot["events"]],
                "elements": [{k: p.get(k) for k in keep} for p in boot["elements"]]}
        json.dump(boot, open(snap, "w"))
    fx = fetch("fixtures/?future=1")
    return boot, fx


def team_news(boot):
    teams = {t["id"]: NAMES.get(t["name"], t["name"]) for t in boot["teams"]}
    p = pd.DataFrame(boot["elements"])
    for c in ("minutes", "expected_goal_involvements", "form", "points_per_game"):
        p[c] = pd.to_numeric(p[c], errors="coerce").fillna(0)
    p = p[p.minutes > 0].copy()
    # chance of playing: FPL gives it for flagged players; available players are 100%
    p["play"] = np.where(p.status == "a", 1.0, p.chance_of_playing_next_round.fillna(0).astype(float) / 100)
    p["team_name"] = p.team.map(teams)
    rows, absentees = [], []
    for tid, g in p.groupby("team"):
        xgi, mins = g.expected_goal_involvements, g.minutes
        miss_att = float(((1 - g.play) * xgi).sum() / max(xgi.sum(), 1e-9))
        d = g[g.element_type.isin([1, 2])]
        miss_def = float(((1 - d.play) * d.minutes).sum() / max(d.minutes.sum(), 1e-9))
        av = g[g.play > 0.5]
        ppg = (av.points_per_game * av.minutes).sum() / max(av.minutes.sum(), 1)
        form = (av.form * av.minutes).sum() / max(av.minutes.sum(), 1)
        form_ratio = form / ppg if ppg > 0 else 1.0
        att = np.clip(1 - REPLACEMENT * miss_att + FORM_WEIGHT * np.clip(form_ratio - 1, -1, 1), 1 - CAP, 1 + CAP)
        dfn = np.clip(1 + DEF_WEIGHT * REPLACEMENT * miss_def, 1 - CAP, 1 + CAP)   # >1 = concedes more
        out = g[g.play < 1].copy()
        out["att_share"] = out.expected_goal_involvements / max(xgi.sum(), 1e-9)
        out["min_share"] = out.minutes / max(mins.sum(), 1e-9)
        out = out[(out.min_share > 0.02)].sort_values("min_share", ascending=False)
        names = "; ".join(f"{r.web_name} ({'out' if r.play == 0 else f'{round(r.play * 100)}%'})" for r in out.head(6).itertuples())
        rows.append({"team": teams[tid], "missing_attack_pct": round(100 * miss_att, 1), "missing_defence_pct": round(100 * miss_def, 1),
                     "form_ratio": round(float(form_ratio), 2), "attack_mult": round(float(att), 3), "concede_mult": round(float(dfn), 3),
                     "key_absentees": names or "None"})
        for r in out.itertuples():
            absentees.append({"team": teams[tid], "player": r.web_name, "status": {"i": "Injured", "s": "Suspended", "d": "Doubtful",
                              "u": "Unavailable", "n": "Not available"}.get(r.status, r.status),
                              "chance": round(r.play * 100), "news": r.news, "share_of_team_minutes_pct": round(100 * r.min_share, 1),
                              "share_of_team_xgi_pct": round(100 * r.att_share, 1)})
    return pd.DataFrame(rows).sort_values("attack_mult"), pd.DataFrame(absentees)


def upcoming(boot, fx, today):
    teams = {t["id"]: NAMES.get(t["name"], t["name"]) for t in boot["teams"]}
    rows = []
    for f in fx:
        if not f.get("kickoff_time"):
            continue
        k = pd.Timestamp(f["kickoff_time"]).tz_convert("Europe/London")
        if k.tz_localize(None).normalize() >= today:
            rows.append({"date": k.strftime("%Y-%m-%d"), "time": k.strftime("%H:%M"), "home": teams[f["team_h"]],
                         "away": teams[f["team_a"]], "gameweek": f["event"]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    today = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else pd.Timestamp.today().normalize()
    boot, fx = load(today)
    news, absent = team_news(boot)
    os.makedirs(OUT, exist_ok=True)
    news.to_csv(os.path.join(OUT, "team_news.csv"), index=False)
    absent.to_csv(os.path.join(OUT, "absentees.csv"), index=False)
    upcoming(boot, fx, today).to_csv(os.path.join(OUT, "fpl_fixtures.csv"), index=False)
    code = [{"label": n, "value": open(os.path.join(HERE, n)).read(), "type": "code", "lang": "python"} for n in ("fpl.py", "forecast.py")]
    src = f"Fantasy Premier League API (player status, chance of playing, season xG+xA, minutes, form), {today:%d %b %Y}"
    os.makedirs(os.path.join(OUT, "dashboard"), exist_ok=True)
    for name, df in (("team_news", news), ("absentees", absent)):
        json.dump({"rows": json.loads(df.to_json(orient="records")), "meta": [{"label": "Input", "value": src}] + code},
                  open(os.path.join(OUT, "dashboard", f"{name}.json"), "w"), indent=1)
    print(news.to_string(index=False))
