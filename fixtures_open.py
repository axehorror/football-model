"""Upcoming fixtures from openfootball (github.com/openfootball/football.json), for the top 5 v bottom 5 page.

football-data.co.uk's fixtures.csv only lists games once their odds are out (often Thursday or Friday for the
weekend), so this adds the next days' games of the leagues openfootball covers, without odds. Team names are
mapped to football-data.co.uk's. Leagues where openfootball gives no kick-off time only carry the round's
nominal date, so those games are marked date_confirmed = False.
Writes data/raw/fixtures_open.csv: Div, Date (dd/mm/yyyy), Time (UK, may be empty), HomeTeam, AwayTeam, DateConfirmed.
A league that fails to download keeps its last file in data/raw/openfootball/.
"""
import difflib, json, os, re, unicodedata, urllib.request
from datetime import datetime, timedelta
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "raw")
OF = os.path.join(RAW, "openfootball")
URL = "https://raw.githubusercontent.com/openfootball/football.json/master/2026-27/{}.json"
LEAGUES = {"en.1": "E0", "en.2": "E1", "de.1": "D1", "it.1": "I1", "es.1": "SP1", "fr.1": "F1", "nl.1": "N1", "pt.1": "P1"}
UK_OFFSET_H = {"nl.1": -1}  # openfootball times are local: Dutch (CET) times are an hour ahead of UK time
NAMES = {"Manchester City FC": "Man City", "Manchester United FC": "Man United", "Queens Park Rangers FC": "QPR",
         "Wolverhampton Wanderers FC": "Wolves", "FC Internazionale Milano": "Inter", "Athletic Club": "Ath Bilbao",
         "Real Betis Balompié": "Betis", "RCD Espanyol de Barcelona": "Espanol", "Racing Club de Lens": "Lens",
         "Olympique Lyonnais": "Lyon", "AZ": "AZ Alkmaar", "NEC": "Nijmegen", "PSV": "PSV Eindhoven",
         "Sport Lisboa e Benfica": "Benfica", "Sporting Clube de Portugal": "Sp Lisbon"}


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(fc|afc|cf|ac|ssc|sc|as|ss|us|ud|cd|rc|rcd|sv|tsg|vfl|vfb|bv|fk|sk|sl|sd|ca|ogc|club|de|1\.|1|calcio|"
               r"futbol|football|hotspur|and|albion|city|united|town|county|wanderers|rovers|athletic)\b", " ", s)
    return re.sub(r"[^a-z]", "", s)


os.makedirs(OF, exist_ok=True)
rows = []
for of, fd in LEAGUES.items():
    p = os.path.join(OF, of + ".json")
    try:
        data = urllib.request.urlopen(URL.format(of), timeout=60).read()
        json.loads(data)
        open(p, "wb").write(data)
    except Exception as e:
        print(f"kept old openfootball {of} ({e})")
    if not os.path.exists(p):
        continue
    d = json.load(open(p))
    t = pd.read_csv(os.path.join(RAW, "tb", fd + ".csv"), encoding="latin-1", on_bad_lines="skip")
    teams = sorted(set(t.HomeTeam.dropna()) | set(t.AwayTeam.dropna()))
    by_norm = {norm(x): x for x in teams}

    def name(o):
        if o in NAMES:
            return NAMES[o]
        n = norm(o)
        if n in by_norm:
            return by_norm[n]
        c = difflib.get_close_matches(n, list(by_norm), 1, 0.5)
        return by_norm[c[0]] if c else None

    for m in d["matches"]:
        h, a = name(m["team1"]), name(m["team2"])
        if not h or not a or h == a:
            print(f"no name match {fd}: {m['team1']} v {m['team2']}")
            continue
        day, tm = m["date"], m.get("time")
        if tm:
            k = datetime.fromisoformat(f"{day}T{tm}") + timedelta(hours=UK_OFFSET_H.get(of, 0))
            day, tm = k.strftime("%Y-%m-%d"), k.strftime("%H:%M")
        rows.append({"Div": fd, "Date": datetime.fromisoformat(day).strftime("%d/%m/%Y"), "Time": tm or "",
                     "HomeTeam": h, "AwayTeam": a, "DateConfirmed": bool(tm)})
pd.DataFrame(rows).to_csv(os.path.join(RAW, "fixtures_open.csv"), index=False)
print("openfootball fixtures:", len(rows))
