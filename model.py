"""Dixon-Coles style goals model with xG blending, walk-forward backtest and forecasts.

Data: football-data.co.uk CSVs in data/raw/ (results, shots, real xG for 2026/27, closing odds).
Understat xG can replace the shot-based estimate via data/understat/*.csv when available
(columns: date, home, away, hxg, axg) -- see load_understat().
"""
import glob, os, sys
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "output")

LEAGUES = {"E0": "Premier League", "E1": "Championship", "SP1": "La Liga", "I1": "Serie A", "D1": "Bundesliga",
           "F1": "Ligue 1", "N1": "Eredivisie", "P1": "Primeira Liga", "B1": "Belgian Pro League",
           "SC0": "Scottish Premiership", "BRA": "Brasileirao"}
HALF_LIFE = 180.0      # days, time-decay of match weights
WINDOW = 3 * 365       # days of history used per fit
XG_W = 0.5             # weight of xG in the blended "goals" target
RHO = -0.06            # Dixon-Coles low-score correction (fixed)
RIDGE = 2.0            # shrinkage of team params toward their prior
NEW_TEAM_PRIOR = (-0.25, 0.25)  # promoted / unseen teams start below average
MAXG = 10


def _parse_dates(s):
    return pd.to_datetime(s, dayfirst=True, errors="coerce", format="mixed")


def load_league(code):
    if code == "BRA":
        d = pd.read_csv(os.path.join(RAW, "BRA.csv"), encoding="utf-8-sig")
        d = d[d["Season"] >= 2016]
        df = pd.DataFrame({"date": _parse_dates(d["Date"]), "home": d["Home"], "away": d["Away"],
                           "hg": d["HG"], "ag": d["AG"], "season": d["Season"].astype(str),
                           "oh": d["AvgCH"], "od": d["AvgCD"], "oa": d["AvgCA"],
                           "mh": d["MaxCH"], "md": d["MaxCD"], "ma": d["MaxCA"]})
        for c in ["hs", "as_", "hst", "ast", "hxg", "axg", "ref", "hr", "ar", "o_ov", "o_un"]:
            df[c] = np.nan
    else:
        frames = []
        for f in sorted(glob.glob(os.path.join(RAW, f"{code}_*.csv"))):
            d = pd.read_csv(f, encoding="latin-1", on_bad_lines="skip")
            d.columns = [c.lstrip("\ufeffï»¿") for c in d.columns]
            d = d.dropna(subset=["HomeTeam", "FTHG"])
            g = lambda c: d[c] if c in d else np.nan
            pick = lambda *cs: next((d[c] for c in cs if c in d and d[c].notna().any()), np.nan)
            frames.append(pd.DataFrame({
                "date": _parse_dates(d["Date"]), "home": d["HomeTeam"], "away": d["AwayTeam"],
                "hg": d["FTHG"], "ag": d["FTAG"], "season": os.path.basename(f)[-8:-4],
                "hs": g("HS"), "as_": g("AS"), "hst": g("HST"), "ast": g("AST"),
                "hxg": g("HxG"), "axg": g("AxG"), "ref": g("Referee"), "hr": g("HR"), "ar": g("AR"),
                "oh": pick("AvgCH", "PSCH", "B365CH", "AvgH"), "od": pick("AvgCD", "PSCD", "B365CD", "AvgD"),
                "oa": pick("AvgCA", "PSCA", "B365CA", "AvgA"),
                "mh": pick("MaxCH", "MaxH"), "md": pick("MaxCD", "MaxD"), "ma": pick("MaxCA", "MaxA"),
                # over/under 2.5 goals: average closing odds, else Pinnacle closing, else pre-match average
                "o_ov": pick("AvgC>2.5", "PC>2.5", "Avg>2.5", "BbAv>2.5"),
                "o_un": pick("AvgC<2.5", "PC<2.5", "Avg<2.5", "BbAv<2.5")}))
        df = pd.concat(frames, ignore_index=True)
    df["league"] = code
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    for c in ["hg", "ag", "hs", "as_", "hst", "ast", "hxg", "axg", "oh", "od", "oa", "mh", "md", "ma", "hr", "ar"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_understat(df):
    """Overlay real xG from data/understat/<code>.csv if present."""
    p = os.path.join(ROOT, "data", "understat", f"{df.league.iat[0]}.csv")
    if not os.path.exists(p):
        return df
    u = pd.read_csv(p, parse_dates=["date"])
    u["date"] = u["date"].dt.normalize()
    m = df.merge(u, how="left", left_on=[df.date.dt.normalize(), "home", "away"],
                 right_on=["date", "home", "away"], suffixes=("", "_u"))
    df["hxg"] = df["hxg"].fillna(m["hxg_u"].values)
    df["axg"] = df["axg"].fillna(m["axg_u"].values)
    return df


def fit_xg_from_shots(all_df):
    """Linear xG estimate from shots on target / off target, fit on rows with real xG."""
    d = all_df.dropna(subset=["hxg", "hs", "hst"])
    X = np.r_[np.c_[d.hst, d.hs - d.hst], np.c_[d.ast, d.as_ - d.ast]]
    y = np.r_[d.hxg, d.axg]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef  # [per shot on target, per other shot]


def add_xg_target(df, coef):
    est_h = coef[0] * df.hst + coef[1] * (df.hs - df.hst)
    est_a = coef[0] * df.ast + coef[1] * (df.as_ - df.ast)
    df["xh"] = df.hxg.fillna(est_h)
    df["xa"] = df.axg.fillna(est_a)
    df["th"] = np.where(df.xh.notna(), (1 - XG_W) * df.hg + XG_W * df.xh, df.hg)
    df["ta"] = np.where(df.xa.notna(), (1 - XG_W) * df.ag + XG_W * df.xa, df.ag)
    return df


def fit(train, asof, prior_centers):
    """Weighted Poisson MLE: log mu_home = home + att_h + def_a ; log mu_away = att_a + def_h."""
    teams = sorted(set(train.home) | set(train.away) | set(prior_centers))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    hi = train.home.map(idx).values; ai = train.away.map(idx).values
    age = (asof - train.date).dt.days.values
    w = 0.5 ** (age / HALF_LIFE)
    yh, ya = train.th.values, train.ta.values
    c_att = np.array([prior_centers.get(t, (0, 0))[0] for t in teams])
    c_def = np.array([prior_centers.get(t, (0, 0))[1] for t in teams])

    def nll(p):
        att, de, home, base = p[:n], p[n:2 * n], p[2 * n], p[2 * n + 1]
        lh = base + home + att[hi] + de[ai]; la = base + att[ai] + de[hi]
        mh, ma = np.exp(lh), np.exp(la)
        f = -np.sum(w * (yh * lh - mh + ya * la - ma)) + RIDGE * (np.sum((att - c_att) ** 2) + np.sum((de - c_def) ** 2))
        rh, ra = w * (mh - yh), w * (ma - ya)
        g = np.zeros_like(p)
        np.add.at(g[:n], hi, rh); np.add.at(g[:n], ai, ra)
        np.add.at(g[n:2 * n], ai, rh); np.add.at(g[n:2 * n], hi, ra)
        g[:n] += 2 * RIDGE * (att - c_att); g[n:2 * n] += 2 * RIDGE * (de - c_def)
        g[2 * n] = rh.sum(); g[2 * n + 1] = rh.sum() + ra.sum()
        return f, g

    p0 = np.r_[c_att, c_def, 0.25, 0.3]
    r = minimize(nll, p0, jac=True, method="L-BFGS-B")
    p = r.x
    return {"att": dict(zip(teams, p[:n])), "def": dict(zip(teams, p[n:2 * n])), "home": p[2 * n], "base": p[2 * n + 1]}


def score_matrix(lh, la):
    g = np.arange(MAXG + 1)
    M = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    M[0, 0] *= 1 - lh * la * RHO; M[0, 1] *= 1 + lh * RHO
    M[1, 0] *= 1 + la * RHO; M[1, 1] *= 1 - RHO
    return M / M.sum()


def predict(params, home, away):
    att, de = params["att"], params["def"]
    dflt = NEW_TEAM_PRIOR
    ah, dh = att.get(home, dflt[0]), de.get(home, dflt[1])
    aa, da = att.get(away, dflt[0]), de.get(away, dflt[1])
    lh = np.exp(params["base"] + params["home"] + ah + da)
    la = np.exp(params["base"] + aa + dh)
    M = score_matrix(lh, la)
    ph, pd_, pa = np.tril(M, -1).sum(), np.trace(M), np.triu(M, 1).sum()
    i, j = np.unravel_index(M.argmax(), M.shape)
    return dict(lh=lh, la=la, ph=ph, pd=pd_, pa=pa, over25=1 - M[np.add.outer(range(MAXG + 1), range(MAXG + 1)) <= 2].sum(),
                btts=M[1:, 1:].sum(), top_score=f"{i}-{j}")


def prior_centers_for(df, asof, season):
    """Teams not in the previous season of this league get the weak-team prior."""
    seasons = sorted(df.season.unique())
    prev = seasons[seasons.index(season) - 1] if seasons.index(season) > 0 else None
    cur = set(df[df.season == season].home)
    prev_teams = set(df[df.season == prev].home) if prev else cur
    pri = {t: (NEW_TEAM_PRIOR if t not in prev_teams else (0.0, 0.0)) for t in cur}
    if df.league.iat[0] == "E1" and prev:  # teams relegated from the Premier League start above average
        e0 = _e0_teams()
        down = e0.get(prev, set()) - e0.get(season, set())
        pri.update({t: (-NEW_TEAM_PRIOR[0], -NEW_TEAM_PRIOR[1]) for t in cur & down})
    return pri


_E0 = {}
def _e0_teams():
    if not _E0:
        e0 = load_league("E0")
        _E0.update({s: set(g.home) for s, g in e0.groupby("season")})
    return _E0


def rps(p, outcome):
    """p = (H, D, A); outcome index 0/1/2."""
    o = np.zeros(3); o[outcome] = 1
    c = np.cumsum(p) - np.cumsum(o)
    return 0.5 * np.sum(c[:2] ** 2)


def backtest_league(df, first_season):
    rows = []
    test = df[(df.season >= first_season) & df.hg.notna()]
    # refit once per week of fixtures
    for wk, block in test.groupby(test.date.dt.to_period("W")):
        asof = block.date.min().normalize()
        train = df[(df.date < asof) & (df.date >= asof - pd.Timedelta(days=WINDOW)) & df.hg.notna()]
        if len(train) < 200:
            continue
        season = block.season.iat[0]
        params = fit(train, asof, prior_centers_for(df, asof, season))
        for r in block.itertuples():
            p = predict(params, r.home, r.away)
            rows.append({"league": r.league, "season": r.season, "date": r.date, "home": r.home, "away": r.away,
                         "hg": r.hg, "ag": r.ag, **p, "oh": r.oh, "od": r.od, "oa": r.oa,
                         "mh": r.mh, "md": r.md, "ma": r.ma, "o_ov": r.o_ov, "o_un": r.o_un})
    return pd.DataFrame(rows)


def evaluate(bt, edge=0.05):
    bt = bt.copy()
    bt["res"] = np.select([bt.hg > bt.ag, bt.hg == bt.ag], [0, 1], 2)
    P = bt[["ph", "pd", "pa"]].values
    bt["rps_model"] = [rps(p, o) for p, o in zip(P, bt.res)]
    bt["correct"] = P.argmax(1) == bt.res
    odds = bt[["oh", "od", "oa"]].values
    has_odds = np.isfinite(odds).all(1) & (odds > 1).all(1)
    imp = 1 / odds; imp = imp / imp.sum(1, keepdims=True)
    bt["rps_mkt"] = np.where(has_odds, [rps(p, o) for p, o in zip(np.nan_to_num(imp), bt.res)], np.nan)
    base = bt.res.value_counts(normalize=True).reindex([0, 1, 2]).values
    bt["rps_base"] = [rps(base, o) for o in bt.res]
    # value bets: model EV > edge at average closing odds, one bet max per match (best EV)
    ev = P * odds - 1
    ev[~has_odds] = -9
    pick = ev.argmax(1)
    bet = ev.max(1) > edge
    win = pick == bt.res.values
    bt["bet"] = bet
    bt["profit"] = np.where(bet, np.where(win, odds[np.arange(len(bt)), pick] - 1, -1), 0.0)
    # over/under 2.5 goals and both teams to score (no BTTS odds in the data: model vs base rate only)
    over = (bt.hg + bt.ag > 2).astype(float).values
    yes = ((bt.hg > 0) & (bt.ag > 0)).astype(float).values
    bt["over"], bt["btts_yes"] = over, yes
    ou = bt[["o_ov", "o_un"]].values.astype(float)
    has_ou = np.isfinite(ou).all(1) & (ou > 1).all(1)
    p_mkt = np.where(has_ou, (1 / ou[:, 0]) / np.nan_to_num((1 / ou).sum(1), nan=1), np.nan)
    bt["p_over_mkt"] = p_mkt
    bt["brier_ou_model"] = (bt.over25 - over) ** 2
    bt["brier_ou_mkt"] = (p_mkt - over) ** 2
    bt["brier_ou_base"] = (over.mean() - over) ** 2
    bt["brier_btts_model"] = (bt.btts - yes) ** 2
    bt["brier_btts_base"] = (yes.mean() - yes) ** 2
    ev_ov, ev_un = bt.over25 * ou[:, 0] - 1, (1 - bt.over25) * ou[:, 1] - 1
    side = np.where(ev_ov >= ev_un, 0, 1)
    bet_ou = has_ou & (np.maximum(ev_ov, ev_un) > edge)
    won = np.where(side == 0, over == 1, over == 0)
    bt["bet_ou"] = bet_ou
    bt["profit_ou"] = np.where(bet_ou, np.where(won, np.where(side == 0, ou[:, 0], ou[:, 1]) - 1, -1), 0.0)
    return bt


def summarize(bt):
    m = bt[bt.rps_mkt.notna()]
    rb, rm, rk = m.rps_base.mean(), m.rps_model.mean(), m.rps_mkt.mean()
    nb = bt.bet.sum()
    return pd.Series({"games": len(bt), "accuracy": bt.correct.mean(), "rps_model": rm, "rps_market": rk,
                      "rps_base": rb, "share_of_market_skill": (rb - rm) / (rb - rk),
                      "bets": int(nb), "roi": bt.profit.sum() / nb if nb else np.nan, **summarize_goals(bt)})


def summarize_goals(bt):
    """Over/under 2.5 (model vs closing market vs base rate, Brier score) and both teams to score."""
    m = bt[bt.brier_ou_mkt.notna()]
    if not len(m):
        return {"ou_games": 0, "ou_brier_model": np.nan, "ou_brier_market": np.nan, "ou_brier_base": np.nan,
                "ou_share_of_market_skill": np.nan, "ou_bets": 0, "ou_roi": np.nan,
                "btts_brier_model": bt.brier_btts_model.mean(), "btts_brier_base": bt.brier_btts_base.mean()}
    b, mo, mk = m.brier_ou_base.mean(), m.brier_ou_model.mean(), m.brier_ou_mkt.mean()
    n = int(bt.bet_ou.sum())
    return {"ou_games": len(m), "ou_brier_model": mo, "ou_brier_market": mk, "ou_brier_base": b,
            "ou_share_of_market_skill": (b - mo) / (b - mk), "ou_bets": n, "ou_roi": bt.profit_ou.sum() / n if n else np.nan,
            "btts_brier_model": bt.brier_btts_model.mean(), "btts_brier_base": bt.brier_btts_base.mean()}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    codes = sys.argv[1:] or list(LEAGUES)
    data = {c: load_understat(load_league(c)) for c in LEAGUES}
    coef = fit_xg_from_shots(pd.concat(data.values()))
    print(f"shot-xG: {coef[0]:.3f} per shot on target, {coef[1]:.3f} per other shot")
    summaries = {}
    for c in codes:
        df = add_xg_target(data[c], coef)
        first = "2018" if c == "BRA" else "1819"
        bt = evaluate(backtest_league(df, first))
        bt.to_csv(os.path.join(OUT, f"backtest_{c}.csv"), index=False)
        summaries[c] = summarize(bt)
        print(LEAGUES[c], summaries[c].round(4).to_dict(), flush=True)
    s = pd.DataFrame(summaries).T
    s.index = [LEAGUES[c] for c in s.index]
    s.to_csv(os.path.join(OUT, "summary.csv"))
    print(s.round(4).to_string())
