"""Cached downloads from API-Football (v3.football.api-sports.io).

Free plan: 100 requests a day, 10 a minute, seasons 2022-2024 only. Every answer is saved in
data/apifootball/ and never fetched again. The key is read from $API_FOOTBALL_KEY or
~/.config/api-football.key (never from the repo), or injected by the environment's network secret.
"""
import json, os, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "data", "apifootball"); os.makedirs(CACHE, exist_ok=True)
HOST = "https://v3.football.api-sports.io/"
# our league code -> API-Football league id
LEAGUE_IDS = {"E0": 39, "E1": 40, "SP1": 140, "I1": 135, "D1": 78, "F1": 61, "N1": 88, "P1": 94, "B1": 144, "SC0": 179, "BRA": 71}
CUPS = {2: "Champions League", 3: "Europa League", 848: "Conference League"}
_last = [0.0]


def key():
    k = os.environ.get("API_FOOTBALL_KEY")
    p = os.path.expanduser("~/.config/api-football.key")
    return k or (open(p).read().strip() if os.path.exists(p) else "proxy-injects-it")


def get(path, name):
    """GET path once; answers with errors are not cached."""
    f = os.path.join(CACHE, name + ".json")
    if os.path.exists(f):
        d = json.load(open(f))
        if not d.get("errors"):
            return d
    for attempt in range(3):
        time.sleep(max(0, 6.5 - (time.time() - _last[0])))  # stay under 10 a minute
        _last[0] = time.time()
        req = urllib.request.Request(HOST + path, headers={"x-apisports-key": key()})
        d = json.load(urllib.request.urlopen(req, timeout=60))
        err = d.get("errors")
        if not err:
            json.dump(d, open(f, "w"))
            return d
        if "rateLimit" not in str(err):
            raise RuntimeError(f"{path}: {err}")
        time.sleep(30)
    raise RuntimeError(f"{path}: still rate limited")


def european_history(seasons=(2022, 2023, 2024)):
    for lid in CUPS:
        for s in seasons:
            get(f"fixtures?league={lid}&season={s}", f"fixtures_{lid}_{s}")
    for code in ("E0", "SP1", "I1", "D1", "F1", "N1", "P1", "B1", "SC0"):
        for s in seasons:
            get(f"teams?league={LEAGUE_IDS[code]}&season={s}", f"teams_{code}_{s}")


if __name__ == "__main__":
    european_history()
    print("cached:", len(os.listdir(CACHE)), "files")
