"""Fill in results for games football-data.co.uk has not posted yet, from API-Football.

Reads data/tb_waiting.json (played qualifying games still without a result), asks API-Football for
every fixture on each of those dates (one request per date), matches the games by country and team
names, and writes data/api_results.csv (league, match, home goals, away goals, API fixture id).
Only finished games (FT, AET, PEN) are kept. topbottom_page.py uses these results until
football-data has the game. If the API refuses (suspended account, a date outside the free plan's
yesterday-to-tomorrow window, daily limit), it says so in one line and keeps what it has.
The daily run asks each morning, so yesterday's games are always inside that window.
"""
import csv, difflib, json, os, re, sys, unicodedata, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from api_football import HOST, key

WAIT = os.path.join(HERE, "data", "tb_waiting.json")
OUT = os.path.join(HERE, "data", "api_results.csv")
FINISHED = {"FT", "AET", "PEN"}


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(fc|cf|ac|afc|sc|sk|fk|cd|ud|sd|ssc|as|us|bk|if|nfc|calcio|club|de|the)\b", " ", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def sim(a, b):
    a, b = norm(a), norm(b)
    if a and b and (a in b or b in a):
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def fixtures_on(day):
    req = urllib.request.Request(HOST + f"fixtures?date={day}&timezone=Europe/London", headers={"x-apisports-key": key()})
    d = json.load(urllib.request.urlopen(req, timeout=60))
    if d.get("errors"):
        raise RuntimeError(str(d["errors"]))
    return d["response"]


def main():
    waiting = json.load(open(WAIT)) if os.path.exists(WAIT) else []
    games = {(r["league"], r["match"]): r["date"] for r in waiting}
    old = {}
    if os.path.exists(OUT):
        old = {(r["league"], r["match"]): r for r in csv.DictReader(open(OUT))}
    todo = {k: d for k, d in games.items() if k not in old}
    found = {k: v for k, v in old.items() if k in games}  # drop games football-data has graded since
    for day in sorted(set(todo.values())):
        try:
            fx = fixtures_on(day)
        except Exception as e:
            print(f"API-Football: no results for {day} ({e})")
            if "plan" in str(e):
                continue  # the free plan only covers yesterday to tomorrow
            break
        for (league, match), d in todo.items():
            if d != day:
                continue
            home, away = match.split(" v ", 1)
            country = league.split()[0]
            best, score = None, 0.0
            for f in fx:
                if f["league"]["country"] != country:
                    continue
                s = min(sim(home, f["teams"]["home"]["name"]), sim(away, f["teams"]["away"]["name"]))
                if s > score:
                    best, score = f, s
            if best is None or score < 0.6:
                print(f"API-Football: {match} ({day}) not found")
                continue
            st = best["fixture"]["status"]["short"]
            if st not in FINISHED:
                print(f"API-Football: {match} ({day}) status {st}, not finished")
                continue
            found[(league, match)] = {"league": league, "match": match, "hg": best["goals"]["home"],
                                      "ag": best["goals"]["away"], "status": st, "fixture_id": best["fixture"]["id"],
                                      "api_match": f'{best["teams"]["home"]["name"]} v {best["teams"]["away"]["name"]}'}
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, ["league", "match", "hg", "ag", "status", "fixture_id", "api_match"])
        w.writeheader()
        w.writerows(found.values())
    print(f"API-Football: {len(found)} of {len(games)} waiting games have a result")


if __name__ == "__main__":
    main()
