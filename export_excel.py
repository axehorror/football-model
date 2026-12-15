"""Excel file of every top v bottom bet, for checking by hand: output/top_v_bottom_bets.xlsx.

Bets are chosen by the table on the morning of each game (the "Table on the match day" view on the page),
so a bet never appears or disappears later when the table changes. One sheet per tab, then daily and
monthly profit for all four tabs, and the frozen bet list (data/bets_ledger.csv) of upcoming games.
Run after topbottom_page.py.
"""
import json, os
import pandas as pd
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output", "top_v_bottom_bets.xlsx")
TABS = {"top5": "Top 5 all", "top2": "Mix 15", "noeng": "Mix 15 no EPL", "mix18": "Mix 18 no EPL",
        "t2b5": "Top 2 v Bottom 5", "t5b2": "Top 5 v Bottom 2"}
RULES = {"top5": "Top 5 v bottom 5 in every league (top 3 v bottom 3 in leagues of 12 teams or fewer).",
         "top2": "Top 2 v bottom 2 in leagues of 15 teams or fewer, top 5 v bottom 5 in bigger leagues.",
         "noeng": "As Mix 15, without the Premier League and Championship.",
         "mix18": "Leagues of 10 teams or fewer left out; 11-17 teams top 2 v bottom 2; 18+ teams top 5 v bottom 5; no Premier League or Championship.",
         "t2b5": "Every league: a top-2 team against a bottom-5 team.",
         "t5b2": "Every league: a top-5 team against a bottom-2 team."}

g = pd.DataFrame(json.load(open(os.path.join(HERE, "output", "dashboard", "tb_games.json")))["rows"])
bets = g[g.match_day_table & g.status.isin(["played", "waiting", "postponed"])].copy()
bets["Source"] = bets.get("manual", pd.Series(index=bets.index, dtype=object)).fillna("football-data")
bets = bets.sort_values(["date", "time", "league", "match"], na_position="first")


def sheet_rows(b):
    return pd.DataFrame({"Date": b.date, "Kick-off (UK)": b.time, "League": b.league, "Match": b.match,
                         "Our team": b.team, "Home/Away": b.side.map({"H": "Home", "A": "Away"}),
                         "Our position before kick-off": b.pos_then, "Their position before kick-off": b.opp_pos_then,
                         "Odds (our team to win)": b.odds, "Score": b.score,
                         "Result": b.result.map({"W": "Won", "D": "Draw", "L": "Lost"}).fillna(b.status.map({"waiting": "Waiting for result", "postponed": "Postponed"})),
                         "Profit (units)": b.profit, "Result from": b.Source.where(b.status != "waiting", "")})


def daily(b):
    p = b[(b.status == "played") & b.profit.notna()]
    d = p.groupby("date").agg(Bets=("profit", "size"), Won=("result", lambda r: (r == "W").sum()),
                              Drawn=("result", lambda r: (r == "D").sum()), Lost=("result", lambda r: (r == "L").sum()),
                              Units=("profit", "sum")).reset_index()
    d["Units"] = d.Units.round(2)
    d["Running total"] = d.Units.cumsum().round(2)
    return d.rename(columns={"date": "Date"})


def style(ws, money=()):
    head = PatternFill("solid", fgColor="DDE3EA")
    for c in ws[1]:
        c.font, c.fill, c.alignment = Font(bold=True), head, Alignment(wrap_text=True, vertical="top")
    for i, col in enumerate(ws.columns, 1):
        w = max(len(str(c.value)) if c.value is not None else 0 for c in list(col)[1:200] or [col[0]])
        ws.column_dimensions[get_column_letter(i)].width = min(max(10, w + 2), 40)
    ws.freeze_panes = "A2"
    for name in money:
        idx = [c.value for c in ws[1]].index(name) + 1
        for row in ws.iter_rows(min_row=2, min_col=idx, max_col=idx):
            for c in row:
                if isinstance(c.value, (int, float)):
                    c.font = Font(color="1A7F37" if c.value > 0 else "B42318" if c.value < 0 else "000000")


with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
    readme = [["Top v bottom bets, 2026/27", ""],
              ["Updated", f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC"],
              ["Bet", "1 unit on the top team to win. Won = odds - 1. Draw or loss = -1."],
              ["Which teams count", "Positions from the league table on the morning of the game, from the results before that day only "
               "(3 points a win, 1 a draw, then goal difference). Both teams must have played 8 games. A bet chosen this way "
               "never changes later, whatever the table does afterwards."],
              ["Not used here", "The page's \"Today's table\" view chooses past games by the table as it is now. That changes every day, "
               "so old games move in and out of it (hindsight). It is left out of this file."],
              ["Odds", "Average closing odds from football-data.co.uk (pre-match average if closing is missing). Bets with no odds are listed but count for nothing."],
              ["Results", "football-data.co.uk; a game it has not posted yet is settled from TheSportsDB (shown in 'Result from')."],
              ["Frozen bet list", "Upcoming qualifying games, written down from 15 Dec 2026 on with the positions and odds seen then, never removed."]]
    for grp, nm in TABS.items():
        readme.append([nm, RULES[grp]])
    pd.DataFrame(readme, columns=["Item", "Explanation"]).to_excel(xw, sheet_name="Read me", index=False)
    summary = []
    for grp, nm in TABS.items():
        b = bets[bets.group == grp]
        rows = sheet_rows(b)
        rows.to_excel(xw, sheet_name=nm, index=False)
        ws = xw.sheets[nm]
        n = len(rows) + 1
        col = get_column_letter(list(rows.columns).index("Profit (units)") + 1)
        ws.cell(n + 2, 1, "Total").font = Font(bold=True)
        ws[f"{col}{n + 2}"] = f"=SUM({col}2:{col}{n})"
        ws[f"{col}{n + 2}"].font = Font(bold=True)
        style(ws, ["Profit (units)"])
        p = b[(b.status == "played") & b.profit.notna()]
        summary.append([nm, len(p), (p.result == "W").sum(), (p.result == "D").sum(), (p.result == "L").sum(), round(p.profit.sum(), 2)])
    pd.DataFrame(summary, columns=["Tab", "Bets", "Won", "Drawn", "Lost", "Units"]).to_excel(xw, sheet_name="Totals", index=False)
    style(xw.sheets["Totals"], ["Units"])
    dl, ml = [], []
    for grp, nm in TABS.items():
        d = daily(bets[bets.group == grp]).assign(Tab=nm)
        dl.append(d)
        m = d.assign(Month=d.Date.str[:7]).groupby("Month").agg(Bets=("Bets", "sum"), Won=("Won", "sum"), Drawn=("Drawn", "sum"),
                                                                 Lost=("Lost", "sum"), Units=("Units", "sum")).reset_index()
        ml.append(m.assign(Units=m.Units.round(2), Tab=nm))
    d = pd.concat(dl)[["Tab", "Date", "Bets", "Won", "Drawn", "Lost", "Units", "Running total"]]
    d.to_excel(xw, sheet_name="Daily P&L", index=False)
    style(xw.sheets["Daily P&L"], ["Units", "Running total"])
    m = pd.concat(ml)[["Tab", "Month", "Bets", "Won", "Drawn", "Lost", "Units"]]
    m.to_excel(xw, sheet_name="Monthly P&L", index=False)
    style(xw.sheets["Monthly P&L"], ["Units"])
    led = pd.read_csv(os.path.join(HERE, "data", "bets_ledger.csv"))
    led["group"] = led.group.map(TABS)
    led.rename(columns={"group": "Tab", "league": "League", "date": "Date", "time": "Kick-off (UK)", "match": "Match", "team": "Our team",
                        "opponent": "Opponent", "side": "Home/Away", "pos_before": "Our position", "opp_pos_before": "Their position",
                        "odds": "Odds", "first_listed": "First listed", "last_checked": "Last checked", "status": "Status",
                        "score": "Score", "result": "Result", "profit": "Profit (units)", "result_source": "Result from"}).to_excel(xw, sheet_name="Frozen bet list", index=False)
    style(xw.sheets["Frozen bet list"], ["Profit (units)"])
    xw.sheets["Read me"].column_dimensions["B"].width = 110
    for row in xw.sheets["Read me"].iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical="top")
print("wrote", OUT, "|", "; ".join(f"{s[0]}: {s[1]} bets {s[5]:+}" for s in summary))
