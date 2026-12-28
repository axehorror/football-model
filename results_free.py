"""Results for games football-data.co.uk has not posted yet, from TheSportsDB's free API (key 123).

Reads data/tb_waiting.json (played qualifying games still without a result) and data/tb_unreported.json (every other played game football-data has not posted; they change the table) and looks each game up by
team names and date (searchevents.php?e=Home_vs_Away&d=YYYY-MM-DD). TheSportsDB uses full club names
and we use football-data's short ones, so several spellings are tried. Writes data/free_results.csv:
league, match, home goals, away goals, status (FT, AET, PEN = finished; PST = postponed; CANC/ABD),
the event as TheSportsDB names it, and its id. topbottom_page.py uses finished results until
football-data has the game, and marks postponed games. Kept separate from results_api.py (API-Football).
"""
import csv, difflib, json, os, re, time, unicodedata, urllib.parse, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
WAIT = os.path.join(HERE, "data", "tb_waiting.json")
OUT = os.path.join(HERE, "data", "free_results.csv")
BASE = "https://www.thesportsdb.com/api/v1/json/123/searchevents.php"
DONE = {"FT", "AET", "PEN", "Match Finished"}
KEEP = DONE | {"PST", "CANC", "ABD", "Postponed", "Cancelled", "Abandoned"}
# football-data short name -> TheSportsDB name, where the two differ too much to guess
NAMES = {"Man United": "Manchester United", "Man City": "Manchester City", "Nott'm Forest": "Nottingham Forest",
         "Wolves": "Wolverhampton Wanderers", "Sheffield United": "Sheffield United", "Sheffield Weds": "Sheffield Wednesday",
         "QPR": "Queens Park Rangers", "Ath Madrid": "Atletico Madrid", "Ath Bilbao": "Athletic Bilbao",
         "Sociedad": "Real Sociedad", "Betis": "Real Betis", "Espanol": "Espanyol", "Vallecano": "Rayo Vallecano",
         "Celta": "Celta Vigo", "Alaves": "Deportivo Alaves", "La Coruna": "Deportivo de La Coruna",
         "Santander": "Racing Santander", "Inter": "Inter Milan", "Milan": "AC Milan", "Roma": "AS Roma",
         "Paris SG": "Paris Saint-Germain", "Sp Lisbon": "Sporting CP", "Bayern Munich": "Bayern Munich",
         "M'gladbach": "Borussia Monchengladbach", "Dortmund": "Borussia Dortmund", "Leverkusen": "Bayer Leverkusen",
         "Ein Frankfurt": "Eintracht Frankfurt", "PSV Eindhoven": "PSV Eindhoven", "St. Gilloise": "Union Saint-Gilloise",
         "Wolfsberger AC": "Wolfsberger AC", "Salzburg": "Red Bull Salzburg", "Oxford": "Oxford United", "FC Voluntari": "Voluntari", "FC Botosani": "Botoșani", "Volos NFC": "Volos",
         "Tirol": "WSG Tirol", "Altach": "SCR Altach", "SK Rapid": "Rapid Vienna", "Ried": "SV Ried",
         "A. Lustenau": "Austria Lustenau", "Hartberg": "TSV Hartberg", "U. Cluj": "Universitatea Cluj",
         "FC Rapid Bucuresti": "Rapid Bucuresti", "Fylde": "AFC Fylde", "Hearts": "Heart of Midlothian", "Doncaster": "Doncaster Rovers", "Wigan": "Wigan Athletic", "Bristol Rvs": "Bristol Rovers", "Spartans": "The Spartans", "Southend": "Southend United",
         "Queens Park": "Queen's Park", "Raith Rvs": "Raith Rovers", "Cottbus": "Energie Cottbus",
         "Verona": "Hellas Verona", "Amedspor": "Amed", "Goztep": "Göztepe", "Kasimpasa": "Kasımpaşa",
         "Fenerbahce": "Fenerbahçe", "Lausanne": "Lausanne-Sport", "Birmingham": "Birmingham City",
         "West Ham": "West Ham United", "Boston Utd": "Boston United", "Yeovil": "Yeovil Town",
         "Morton": "Greenock Morton", "Airdrie Utd": "Airdrieonians", "Queen of Sth": "Queen of the South",
         "Sociedad B": "Real Sociedad B", "For Sittard": "Fortuna Sittard", "Buyuksehyr": "Istanbul Basaksehir",
         "FCSB": "FCSB", "Zwolle": "PEC Zwolle", "Guimaraes": "Vitória de Guimarães", "Nijmegen": "NEC Nijmegen",
         "Den Haag": "ADO Den Haag", "St Truiden": "Sint-Truiden", "Olympiakos": "Olympiacos", "Oviedo": "Real Oviedo",
         "Andorra": "FC Andorra", "Cadiz": "Cádiz", "Sp Gijon": "Sporting de Gijón", "Leganes": "Leganés",
         "La Coruna": "Deportivo La Coruña", "Sp Braga": "Braga", "Estoril": "Estoril Praia"}


def plain(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def ask(e, day):
    url = BASE + "?" + urllib.parse.urlencode({"e": e, "d": day})
    for attempt in range(4):
        try:
            time.sleep(2.2)  # the free key allows about 30 requests a minute
            return json.load(urllib.request.urlopen(url, timeout=60)).get("event") or []
        except Exception:
            time.sleep(5 * (attempt + 1))
    return []


def words(s):
    return set(re.sub(r"[^a-z0-9]+", " ", plain(s).lower()).split()) - {"fc", "cf", "ac", "sc", "afc", "the", "de", "nfc"}


def same(ours, theirs):
    """True if a word of our name and a word of theirs match, allowing spelling differences (Olympiakos/Olympiacos)."""
    mine = words(NAMES.get(ours, ours)) | words(ours)
    return any(x == y or (len(x) > 3 and len(y) > 3 and difflib.SequenceMatcher(None, x, y).ratio() >= 0.8)
               for x in mine for y in words(theirs))


def find(home, away, day):
    tries = []
    for h in (NAMES.get(home, home), home):
        for a in (NAMES.get(away, away), away):
            tries.append(f"{h} vs {a}")
    tries += [NAMES.get(home, home), home, home.split()[0]]  # home team alone, the away team is checked below
    seen = set()
    for t in [v for x in tries for v in (plain(x), x)]:  # TheSportsDB sometimes needs the accents (Kasımpaşa)
        t = t.replace(" ", "_")
        if t in seen:
            continue
        seen.add(t)
        for ev in ask(t, day):
            if ev.get("dateEvent") == day and same(home, ev.get("strHomeTeam", "")) and same(away, ev.get("strAwayTeam", "")):
                return ev
    return None


def main():
    waiting = json.load(open(WAIT)) if os.path.exists(WAIT) else []
    games = {}
    for r in waiting:
        games[(r["league"], r["match"])] = r["date"]
    # other played games football-data has not posted (not bets, but they change the table)
    un = os.path.join(HERE, "data", "tb_unreported.json")
    for r in (json.load(open(un)) if os.path.exists(un) else []):
        games.setdefault((r["league"], r["match"]), r["date"])
    old = {(r["league"], r["match"]): r for r in csv.DictReader(open(OUT))} if os.path.exists(OUT) else {}
    # finished results never change and are kept: topbottom_page.py counts them as played (in the bets and the
    # tables of later days) until football-data posts the game, so they must not drop out once no longer waiting
    found = {k: v for k, v in old.items() if v["status"] in DONE}
    missing = []
    for (league, match), day in sorted(games.items(), key=lambda x: x[1]):
        if (league, match) in found:
            continue
        home, away = match.split(" v ", 1)
        ev = find(home, away, day)
        if ev is None:
            if (league, match) in old and old[(league, match)]["status"] in KEEP:  # postponed before: keep that
                found[(league, match)] = old[(league, match)]
            else:
                missing.append(f"{match} ({day})")
            continue
        st = ev.get("strStatus") or ""
        if st not in KEEP:
            missing.append(f"{match} ({day}, {st or 'no status'})")
            continue
        found[(league, match)] = {"league": league, "match": match, "hg": ev.get("intHomeScore") or "",
                                  "ag": ev.get("intAwayScore") or "", "status": st,
                                  "source_event": ev.get("strEvent"), "source_id": ev.get("idEvent")}
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, ["league", "match", "hg", "ag", "status", "source_event", "source_id"])
        w.writeheader()
        w.writerows(found.values())
    fin = [v for k, v in found.items() if v["status"] in DONE and k in games]
    pst = [v for k, v in found.items() if v["status"] not in DONE and k in games]
    print(f"TheSportsDB: {len(fin)} of {len(games)} waiting games have a result"
          + (f"; postponed or cancelled: {', '.join(v['match'] + ' (' + v['status'] + ')' for v in pst)}" if pst else ""))
    if missing:
        print("TheSportsDB: not found: " + "; ".join(missing))


if __name__ == "__main__":
    main()
