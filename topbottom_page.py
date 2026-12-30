"""Top 5 v bottom 5, this season, in every league football-data.co.uk covers (its own page).

For every game this season between a top-5 and a bottom-5 team, from the top team's ("our team's") side:
day, kick-off time (UK), home or away, the odds for our team to win (average closing odds, else the
average pre-match odds), the score and the profit of a 1-unit bet: win = odds - 1, draw or loss = -1.
Two groups, each its own tab on the page: "top5" = top 5 v bottom 5 in every league (top 3 v bottom 3 in leagues
of 12 teams or fewer), and "top2" = the mixed rule: top 2 v bottom 2 in small leagues (15 teams or fewer),
top 5 v bottom 5 in normal leagues (16 teams or more), so mid-table teams don't count; and "noeng" = the
mixed rule (top 2 in small leagues, top 5 in the rest) without England's Premier League and Championship; and "mix18" =
the same with 11-17-team leagues as small (top 2), 18+ teams top 5, leagues of 10 or fewer left out.
Two ways of choosing the top and bottom 5, both kept on every game:
  - today's table (what the table says now; flatters the top teams, who are top partly by beating these teams);
  - the table on the morning of the game, once both teams have played MIN_PLAYED games (bettable at the time).
Upcoming qualifying games (today and the next 4 days, by today's table) come from fixtures.csv and
new_league_fixtures.csv, with average odds, and before those list them from openfootball (fixtures_open.py, no odds).
Writes output/dashboard/tb_games.json and tb_leagues.json.
"""
import json, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "raw", "tb")
OUTD = os.path.join(HERE, "output", "dashboard")
MIN_PLAYED = 8
SMALL = 15
GROUPS = {"top5": lambda teams: 3 if teams <= 12 else 5, "top2": lambda teams: 2 if teams <= SMALL else 5,
          "noeng": lambda teams: 2 if teams <= SMALL else 5,
          "mix18": lambda teams: None if teams <= 10 else 2 if teams < 18 else 5,
          "t5b2": lambda teams: (5, 2), "t2b5": lambda teams: (2, 5)}  # (top n, bottom n): top 5 v bottom 2, top 2 v bottom 5, every league
NO_ENG = {"England Premier League", "England Championship"}
LEFT_OUT = {"noeng": NO_ENG, "mix18": NO_ENG}  # third tab: the mixed rule without these; fourth: under 18 teams counts as small, 10 or fewer left out
MAIN = {"E0": "England Premier League", "E1": "England Championship", "E2": "England League One", "E3": "England League Two",
        "EC": "England National League", "SC0": "Scotland Premiership", "SC1": "Scotland Championship",
        "SC2": "Scotland League One", "SC3": "Scotland League Two", "D1": "Germany Bundesliga", "D2": "Germany 2. Bundesliga",
        "I1": "Italy Serie A", "I2": "Italy Serie B", "SP1": "Spain La Liga", "SP2": "Spain Segunda", "F1": "France Ligue 1",
        "F2": "France Ligue 2", "N1": "Netherlands Eredivisie", "B1": "Belgium Pro League", "P1": "Portugal Primeira Liga",
        "T1": "Turkey Super Lig", "G1": "Greece Super League"}
EXTRA = {"AUT": "Austria Bundesliga", "SWZ": "Switzerland Super League", "DNK": "Denmark Superliga",
         "POL": "Poland Ekstraklasa", "ROU": "Romania Liga 1"}
SEASON_EXTRA = "2026/2027"


def num(s):
    return pd.to_numeric(s, errors="coerce")


def first(d, *cols):
    out = pd.Series(np.nan, index=d.index)
    for c in cols:
        if c in d:
            out = out.fillna(num(d[c]))
    return out


def load(code):
    if code in MAIN:
        p = os.path.join(RAW, code + ".csv")
        if not os.path.exists(p):
            return None
        d = pd.read_csv(p, encoding="latin-1", on_bad_lines="skip")
        d.columns = [c.lstrip("﻿ï»¿") for c in d.columns]
        d = d.rename(columns={"HomeTeam": "Home", "AwayTeam": "Away", "FTHG": "HG", "FTAG": "AG"})
    else:
        p = os.path.join(RAW, code + ".csv")
        if not os.path.exists(p):
            return None
        d = pd.read_csv(p, encoding="utf-8-sig", on_bad_lines="skip")
        d = d[d["Season"].astype(str) == SEASON_EXTRA]
    d = d.dropna(subset=["Home", "Away", "Date"])
    if d.empty:
        return None
    return pd.DataFrame({"date": pd.to_datetime(d["Date"], dayfirst=True, errors="coerce"),
                         "time": d["Time"].astype(str) if "Time" in d else "",
                         "home": d["Home"].str.strip(), "away": d["Away"].str.strip(),
                         "hg": num(d["HG"]), "ag": num(d["AG"]),
                         "oh": first(d, "AvgCH", "AvgH", "PSCH", "B365CH", "B365H"),
                         "oa": first(d, "AvgCA", "AvgA", "PSCA", "B365CA", "B365A")}).dropna(subset=["date"]).sort_values(["date", "time"])


def table(games):
    pts, gd, pl = {}, {}, {}
    for r in games.itertuples():
        for t, f, a in ((r.home, r.hg, r.ag), (r.away, r.ag, r.hg)):
            pts[t] = pts.get(t, 0) + (3 if f > a else 1 if f == a else 0)
            gd[t] = gd.get(t, 0) + f - a
            pl[t] = pl.get(t, 0) + 1
    return sorted(pts, key=lambda t: (-pts[t], -gd[t])), pl


def pos(order, t):
    return order.index(t) + 1 if t in order else None


fx = pd.read_csv(os.path.join(HERE, "data", "raw", "fixtures.csv"), encoding="latin-1", on_bad_lines="skip")
fx.columns = [c.lstrip("﻿ï»¿") for c in fx.columns]
COUNTRY = {"AUT": "Austria", "SWZ": "Switzerland", "DNK": "Denmark", "POL": "Poland", "ROU": "Romania"}
pe = os.path.join(HERE, "data", "raw", "new_league_fixtures.csv")
if os.path.exists(pe):  # upcoming games of the extra leagues
    fe = pd.read_csv(pe, encoding="utf-8-sig", on_bad_lines="skip")
    fe = fe[fe.Country.isin(COUNTRY.values())]
    fe = fe.assign(Div=fe.Country.map({v: k for k, v in COUNTRY.items()})).rename(columns={"Home": "HomeTeam", "Away": "AwayTeam"})
    fx = pd.concat([fx, fe], ignore_index=True)
fx["Source"] = "football-data"
po = os.path.join(HERE, "data", "raw", "fixtures_open.csv")
if os.path.exists(po):  # openfootball: the next days' games before football-data lists them (no odds)
    fo = pd.read_csv(po).assign(Source="openfootball")
    have = set(zip(fx.Div, fx.HomeTeam.astype(str).str.strip(), fx.AwayTeam.astype(str).str.strip()))
    fo = fo[[(d, h, a) not in have for d, h, a in zip(fo.Div, fo.HomeTeam, fo.AwayTeam)]]
    fx = pd.concat([fx, fo], ignore_index=True)
TODAY = pd.Timestamp.now("UTC").tz_localize(None).normalize()
UPCOMING_DAYS = 4  # upcoming games: today and the next 4 days
WAIT_DAYS = 7  # past games still without a result stay listed as waiting this long
games, leagues = [], []
scores = {}  # (league, "Home v Away") -> [(date, home goals, away goals)], for the frozen bet list
unreported = []  # data/tb_unreported.json
free_ft = []
for path, src in (("api_results.csv", "API-Football"), ("free_results.csv", "TheSportsDB")):
    f = os.path.join(HERE, "data", path)
    if os.path.exists(f):
        x = pd.read_csv(f, dtype=str).fillna("")
        free_ft.append(x[(x.status.isin(["FT", "AET", "PEN"]) if "status" in x else True) & (x.hg != "") & (x.ag != "")].assign(src=src))
free_ft = pd.concat(free_ft).drop_duplicates(["league", "match"]) if free_ft else pd.DataFrame(columns=["league", "match", "hg", "ag", "src"])
graded = {}  # (league, "Home v Away") -> dates of every meeting with a result (teams can meet 3-4 times a season)
NEAR = pd.Timedelta(days=3)  # a result within 3 days of the fixture date is that fixture (kick-off moved a day or two)


def has_result(dates, day):
    return any(abs(d - day) <= NEAR for d in dates)

for code, name in {**MAIN, **EXTRA}.items():
    d = load(code)
    if d is None:
        continue
    played = d[d.hg.notna() & d.ag.notna()].assign(src="")
    if len(played) < 20:
        continue
    # Results football-data has not posted yet (TheSportsDB, data/free_results.csv), with kick-off time and odds from
    # the fixture list, count as played: in the bets and in the tables of later days. football-data's own row replaces it.
    have = {}
    for h, a, dt in zip(played.home, played.away, played.date):
        have.setdefault((h, a), []).append(dt)
    for m in free_ft[free_ft.league == name].itertuples():
        h, a = m.match.split(" v ")
        f = fx[(fx.Div == code) & (fx.HomeTeam.astype(str).str.strip() == h) & (fx.AwayTeam.astype(str).str.strip() == a)]
        if f.empty:
            continue
        f = f.iloc[-1]
        if has_result(have.get((h, a), []), pd.to_datetime(f.Date, dayfirst=True)):
            continue
        oh = f.AvgH if pd.notna(f.get("AvgH")) else f.get("B365H")
        oa = f.AvgA if pd.notna(f.get("AvgA")) else f.get("B365A")
        played = pd.concat([played, pd.DataFrame([{"date": pd.to_datetime(f.Date, dayfirst=True), "time": str(f.Time) if pd.notna(f.Time) else "",
                            "home": h, "away": a, "hg": float(m.hg), "ag": float(m.ag), "oh": float(oh), "oa": float(oa), "src": m.src}])])
    played = played.sort_values(["date", "time"]).reset_index(drop=True)
    # every game of the last 7 days still without a result, bet or not: it changes the table, so results_free.py looks it up
    have = {}
    for h, a, dt in zip(played.home, played.away, played.date):
        have.setdefault((h, a), []).append(dt)
    for f in fx[fx.Div == code].itertuples():
        day, h, a = pd.to_datetime(f.Date, dayfirst=True), str(f.HomeTeam).strip(), str(f.AwayTeam).strip()
        if TODAY - pd.Timedelta(days=WAIT_DAYS) <= day < TODAY and not has_result(have.get((h, a), []), day):
            unreported.append({"league": name, "match": f"{h} v {a}", "date": f"{day:%Y-%m-%d}"})
    for h, a, dt, hg, ag, sc in zip(played.home, played.away, played.date, played.hg, played.ag, played.src):
        graded.setdefault((name, f"{h} v {a}"), []).append(dt)
        scores.setdefault((name, f"{h} v {a}"), []).append((dt, int(hg), int(ag), sc or "football-data"))
    order, pl = table(played)
    nteams = len(order)
    tables_then = {}
    for r in played.itertuples():
        if r.date not in tables_then:
            before = played[played.date < r.date]
            tables_then[r.date] = table(before) if len(before) else ([], {})
    for group, size in GROUPS.items():
      n = size(nteams)
      if n is None or name in LEFT_OUT.get(group, ()):
          continue
      nt, nb = n if isinstance(n, tuple) else (n, n)
      top, bot = order[:nt], order[-nb:]
      for r in played.itertuples():
        o2, p2 = tables_then[r.date]
        for us, them, home in ((r.home, r.away, True), (r.away, r.home, False)):
            now = us in top and them in bot
            ok_played = p2.get(us, 0) >= MIN_PLAYED and p2.get(them, 0) >= MIN_PLAYED
            then = ok_played and us in o2[:nt] and them in o2[-nb:]
            if not (now or then):
                continue
            gf, ga = (r.hg, r.ag) if home else (r.ag, r.hg)
            odds = r.oh if home else r.oa
            res = "W" if gf > ga else "D" if gf == ga else "L"
            ok = pd.notna(odds) and odds > 1
            games.append({"group": group, "league": name, "date": f"{r.date:%Y-%m-%d}", "time": r.time if r.time not in ("nan", "") else None,
                          "match": f"{r.home} v {r.away}", "team": us, "opponent": them, "side": "H" if home else "A",
                          "pos_now": pos(order, us), "opp_pos_now": pos(order, them),
                          "pos_then": pos(o2, us) if o2 else None, "opp_pos_then": pos(o2, them) if o2 else None,
                          "today_table": bool(now), "match_day_table": bool(then),
                          "odds": round(float(odds), 2) if ok else None, "score": f"{int(r.hg)}-{int(r.ag)}", "result": res,
                          "profit": (round(float(odds) - 1, 2) if res == "W" else -1.0) if ok else None, "status": "played",
                          **({"manual": r.src} if r.src else {})})
      # upcoming, by today's table
      if True:
        f = fx[fx.Div == code]

        for r in f.itertuples():
            h, a = str(r.HomeTeam).strip(), str(r.AwayTeam).strip()
            day = pd.to_datetime(r.Date, dayfirst=True)
            if has_result(graded.get((name, f"{h} v {a}"), []), day) or not (TODAY - pd.Timedelta(days=WAIT_DAYS) <= day <= TODAY + pd.Timedelta(days=UPCOMING_DAYS)):
                continue  # already graded, an old past game, or more than 4 days ahead
            waiting = day < TODAY  # played, but football-data has no result for it yet
            if waiting:  # a played game is chosen by the table on its own match day, like every other past game
                ow, pw = table(played[played.date < day])
            for us, them, home in ((h, a, True), (a, h, False)):
                if waiting:
                    if not (us in ow[:nt] and them in ow[-nb:] and pw.get(us, 0) >= MIN_PLAYED and pw.get(them, 0) >= MIN_PLAYED):
                        continue
                elif not (us in top and them in bot):
                    continue
                if True:
                    odds = getattr(r, "AvgH" if home else "AvgA", np.nan)
                    odds = odds if pd.notna(odds) else getattr(r, "B365H" if home else "B365A", np.nan)
                    games.append({"group": group, "league": name, "date": f"{pd.to_datetime(r.Date, dayfirst=True):%Y-%m-%d}", "time": str(r.Time) if pd.notna(r.Time) and str(r.Time) not in ("", "nan") else None,
                                  "match": f"{h} v {a}", "team": us, "opponent": them, "side": "H" if home else "A",
                                  "pos_now": pos(order, us), "opp_pos_now": pos(order, them),
                                  "pos_then": pos(ow, us) if waiting else None, "opp_pos_then": pos(ow, them) if waiting else None,
                                  "today_table": not waiting or (us in top and them in bot), "match_day_table": waiting,
                                  "odds": round(float(odds), 2) if pd.notna(odds) else None, "score": None, "result": None,
                                  "profit": None, "status": "waiting" if waiting else "upcoming", "source": r.Source,
                                  "date_confirmed": bool(r.Source == "football-data" or r.DateConfirmed is True)})
      leagues.append({"group": group, "league": name, "teams": nteams, "n": nt, "nb": nb, "played": len(played), "top5": ", ".join(top), "bottom5": ", ".join(bot)})

# Waiting games are remembered in a ledger until their result arrives, so none drops out
# when football-data's fixture list moves on (a postponed game stays listed until it is played).
LEDGER = os.path.join(HERE, "data", "tb_waiting.json")
old = json.load(open(LEDGER)) if os.path.exists(LEDGER) else []
seen = {(r["group"], r["league"], r["match"]) for r in games}
games += [r for r in old if (r["group"], r["league"], r["match"]) not in seen
          and not has_result(graded.get((r["league"], r["match"]), []), pd.Timestamp(r["date"]))]
waiting = [r for r in games if r["status"] == "waiting"]
json.dump(waiting, open(LEDGER, "w"), indent=1, default=float)
json.dump(unreported, open(os.path.join(HERE, "data", "tb_unreported.json"), "w"), indent=1)
# Results for games football-data has not posted yet, from API-Football (data/api_results.csv, results_api.py)
# and TheSportsDB (data/free_results.csv, results_free.py). They count at once and are marked with their source;
# once football-data has the game, its own result is used. A game a source reports as postponed or cancelled
# is shown as such and counts for nothing until it is played.
for path, src in (("api_results.csv", "API-Football"), ("free_results.csv", "TheSportsDB")):
    f = os.path.join(HERE, "data", path)
    if not os.path.exists(f):
        continue
    found = {(r.league, r.match): r for r in pd.read_csv(f, dtype=str).fillna("").itertuples()}
    for r in waiting:
        m = found.get((r["league"], r["match"]))
        if m is None or r["status"] != "waiting":
            continue
        st = getattr(m, "status", "FT")
        if st in ("PST", "CANC", "ABD", "Postponed", "Cancelled", "Abandoned"):
            r.update(status="postponed", manual=src)
            continue
        if m.hg == "" or m.ag == "":
            continue
        hg, ag = int(float(m.hg)), int(float(m.ag))
        gf, ga = (hg, ag) if r["side"] == "H" else (ag, hg)
        res = "W" if gf > ga else "D" if gf == ga else "L"
        r.update(status="played", result=res, score=f"{hg}-{ag}", manual=src,
                 profit=(round(r["odds"] - 1, 2) if res == "W" else -1.0) if r["odds"] else None)

# Frozen bet list (data/bets_ledger.csv): every qualifying game is written down while it is upcoming, with the
# positions and odds seen then, and is never taken out afterwards. Until its day it is refreshed each morning
# (positions and odds can still change); if it stops qualifying before kick-off it is kept, marked as such.
# From its day on it is frozen and graded from the result. Proof that no bet is dropped later.
BL = os.path.join(HERE, "data", "bets_ledger.csv")
COLS = ["group", "league", "date", "time", "match", "team", "opponent", "side", "pos_before", "opp_pos_before", "odds",
        "first_listed", "last_checked", "status", "score", "result", "profit", "result_source"]
led = pd.read_csv(BL, dtype=str).fillna("").to_dict("records") if os.path.exists(BL) else []
key = lambda r: (r["group"], r["league"], r["match"], r["date"], r["team"])
book = {key(r): r for r in led}
NOLONGER = "no longer qualifies (table changed before kick-off)"
# one entry per game: an entry left behind under an old date when a game was rescheduled is merged into the new one
STALE = ("waiting for result", "postponed")  # a game that waited or was postponed and now has a later date
for k in [k for k in book if book[k]["status"] in (NOLONGER,) + STALE]:
    if any(o != k and o[:3] == k[:3] and o[4] == k[4] and abs(pd.Timestamp(o[3]) - pd.Timestamp(k[3])) <= pd.Timedelta(days=7)
           and (book[k]["status"] == NOLONGER or o[3] > k[3]) for o in book):
        first = min(book[o]["first_listed"] for o in book if o[:3] == k[:3] and o[4] == k[4])
        book.pop(k)
        for o in book:
            if o[:3] == k[:3] and o[4] == k[4]:
                book[o]["first_listed"] = first
today = f"{TODAY:%Y-%m-%d}"
listed = set()
for r in games:
    if r["status"] != "upcoming":
        continue
    k = key(r)
    if k not in book:  # the same game moved to another day (rescheduled): keep its one entry, under the new date
        moved = [o for o in book if o[:3] == k[:3] and o[4] == k[4] and book[o]["status"] in ("bet", NOLONGER) + STALE
                 and abs(pd.Timestamp(o[3]) - pd.Timestamp(k[3])) <= pd.Timedelta(days=7)]
        if moved:
            book[k] = book.pop(moved[0])
    listed.add(k)
    e = book.setdefault(k, {c: "" for c in COLS} | {"first_listed": today})
    e.update(group=r["group"], league=r["league"], date=r["date"], time=r["time"] or "", match=r["match"], team=r["team"],
             opponent=r["opponent"], side=r["side"], pos_before=r["pos_now"], opp_pos_before=r["opp_pos_now"],
             last_checked=today, status="bet")
    if r["odds"] is not None:
        e["odds"] = r["odds"]
free = {}
for path, src in (("api_results.csv", "API-Football"), ("free_results.csv", "TheSportsDB")):
    f = os.path.join(HERE, "data", path)
    if os.path.exists(f):
        for m in pd.read_csv(f, dtype=str).fillna("").itertuples():
            free.setdefault((m.league, m.match), (m, src))
for k, e in book.items():
    day = pd.Timestamp(e["date"])
    if day >= TODAY and k not in listed and e["status"] == "bet":
        e["status"] = NOLONGER
    if e["status"] == "played":  # the source can change: football-data later posts a TheSportsDB result
        hit = [s for s in scores.get((e["league"], e["match"]), []) if abs(s[0] - day) <= NEAR]
        if hit and len(hit[0]) > 3:
            e["result_source"] = hit[0][3]
        if e["odds"] in ("", None) and e["result"]:  # graded before any odds were known: settle it once they are
            g = [x["odds"] for x in games if x["group"] == e["group"] and x["league"] == e["league"] and x["match"] == e["match"]
                 and x["team"] == e["team"] and x["odds"] is not None and abs(pd.Timestamp(x["date"]) - day) <= NEAR]
            if g:
                e["odds"] = g[0]
                e["profit"] = round(float(g[0]) - 1, 2) if e["result"] == "W" else -1.0
        continue
    if e["status"] not in ("bet", "waiting for result", "postponed") or day >= TODAY:
        continue
    hit = [s for s in scores.get((e["league"], e["match"]), []) if abs(s[0] - day) <= NEAR]
    src = "football-data"
    if not hit and (e["league"], e["match"]) in free:
        m, src = free[(e["league"], e["match"])]
        if getattr(m, "status", "FT") in ("PST", "CANC", "ABD"):
            e.update(status="postponed", result_source=src)
            continue
        if m.hg != "" and m.ag != "":
            hit = [(day, int(float(m.hg)), int(float(m.ag)))]
    if not hit:
        e["status"] = "waiting for result"
        continue
    _, hg, ag, *rest = hit[0]
    src = rest[0] if rest else src
    gf, ga = (hg, ag) if e["side"] == "H" else (ag, hg)
    res = "W" if gf > ga else "D" if gf == ga else "L"
    if e["odds"] in ("", None):  # no odds when it was listed: take the bookmakers' odds that came with the result
        g = [x["odds"] for x in games if x["group"] == e["group"] and x["league"] == e["league"] and x["match"] == e["match"]
             and x["team"] == e["team"] and x["odds"] is not None and abs(pd.Timestamp(x["date"]) - day) <= NEAR]
        if g:
            e["odds"] = g[0]
    odds = float(e["odds"]) if e["odds"] not in ("", None) else None
    e.update(status="played", score=f"{hg}-{ag}", result=res, result_source=src,
             profit=(round(odds - 1, 2) if res == "W" else -1.0) if odds else "")
pd.DataFrame(sorted(book.values(), key=lambda r: (r["date"], r["time"], r["group"], r["league"])), columns=COLS).to_csv(BL, index=False)

g = pd.DataFrame(games)
for L in leagues:
    for key, col in (("now", "today_table"), ("then", "match_day_table")):
        x = g[(g.group == L["group"]) & (g.league == L["league"]) & g[col] & (g.status == "played") & g.profit.notna()]
        L[f"{key}_bets"] = len(x)
        L[f"{key}_wdl"] = f"{(x.result == 'W').sum()}-{(x.result == 'D').sum()}-{(x.result == 'L').sum()}"
        L[f"{key}_profit"] = round(float(x.profit.sum()), 2)
        for s, nm in (("H", "home"), ("A", "away")):
            y = x[x.side == s]
            L[f"{key}_{nm}_bets"] = len(y)
            L[f"{key}_{nm}_profit"] = round(float(y.profit.sum()), 2)
leagues.sort(key=lambda r: -r["now_profit"])
games.sort(key=lambda r: (r["date"], r["time"] or "", r["league"]), reverse=True)
meta = [{"label": "Input", "value": "football-data.co.uk results, kick-off times (UK) and odds, 2026/27, all leagues it covers; upcoming games and odds from its fixtures.csv and new_league_fixtures.csv"},
        {"label": "topbottom_page.py", "value": open(os.path.join(HERE, "topbottom_page.py")).read(), "type": "code", "lang": "python"}]
os.makedirs(OUTD, exist_ok=True)
for nm, rows in (("tb_games", games), ("tb_leagues", leagues)):
    json.dump({"rows": rows, "meta": meta}, open(os.path.join(OUTD, nm + ".json"), "w"), indent=1, default=float)
lg = pd.DataFrame(leagues)
for grp, lg in lg.groupby("group"):
  print("==", grp)
  print(lg[["league", "teams", "played", "now_bets", "now_wdl", "now_profit", "now_home_profit", "now_away_profit", "then_bets", "then_wdl", "then_profit"]].to_string(index=False))
  print("TOTAL today's table:", lg.now_bets.sum(), round(lg.now_profit.sum(), 2), "| match-day table:", lg.then_bets.sum(), round(lg.then_profit.sum(), 2))
print("upcoming:", g[g.status == "upcoming"].groupby("group").size().to_dict())
w = g[g.status == "waiting"].drop_duplicates(["league", "match"])
late = w[pd.to_datetime(w.date) < TODAY - pd.Timedelta(days=3)]
print("games without a result in any source (bets or not):", "none" if not unreported else "; ".join(f"{u['match']} ({u['date']})" for u in unreported))
print("waiting for result:", "none" if w.empty else "; ".join(f"{r.match} ({r.date})" for r in w.itertuples()))
if len(late):
    print("LATE (no result after 3+ days, maybe postponed):", "; ".join(f"{r.match} ({r.date})" for r in late.itertuples()))
