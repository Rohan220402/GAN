"""Looks an artist and a release up online, so nobody has to explain the music.

Only the artist's name and the title are ever sent, to Apple's music search and to Wikipedia.
Both are free and need no key. Nothing is guessed: what isn't found is left out, and "found" says
whether the release, only the artist, or nothing at all was matched."""
import logging
import re
import string
import time
import unicodedata

import httpx

log = logging.getLogger("art.lookup")
APPLE, WIKI = "https://itunes.apple.com/search", "https://en.wikipedia.org/w/api.php"
WAIT, KEEP = 6, 24 * 3600
MUSIC = r"\b(singer|rapper|musician|songwriter|producer|band|duo|dj|composer|vocalist|hip[- ]hop|disc jockey)\b"
RELEASE = r"\b(album|song|single|extended play|ep|mixtape|soundtrack)\b"
# What a poster can be about, and the words that give it away in an article about the release.
THEMES = {
    "heartbreak": r"heart-?break\w*|break-?ups?|broken heart|lost love|failed relationship",
    "late nights": r"nightlife|late[- ]night|after[- ]hours|night[- ]?time|insomnia|nocturnal",
    "loneliness": r"lonel\w+|isolation|solitude|alone",
    "regret": r"regret\w*|remorse|self-loathing|guilt",
    "love": r"love song|romance|romantic\w*|in love|longing",
    "excess": r"hedonis\w+|decaden\w+|drug use|excess|promiscu\w+",
    "party": r"part(?:y|ies|ying)|club anthem|dance ?floor|celebrat\w+",
    "rage": r"rage|mosh\w*|aggressi\w+|adrenaline|frantic",
    "money and status": r"wealth|luxury|riches|flexing|materialis\w+",
    "street life": r"street life|gangs?|crime|slums?|ghetto|hustl\w+|violence",
    "protest": r"protest\w*|casteis[mt]|caste|racism|police brutality|oppress\w+|social justice|inequality",
    "roots and family": r"ancest\w+|grandmother|grandfather|heritage|homeland|motherhood|fatherhood|roots",
    "faith": r"spiritual\w*|faith|god|devotion\w*|prayer|sufi",
    "death and grief": r"grief|death of|mourning|mortality|tribute to (?:his|her|their) late",
    "mental health": r"depress\w+|anxiety|mental health|therapy|suicid\w+",
    "retro": r"1980s|80s|synth-?wave|retro|disco|nostalgi\w+",
}
_seen = {}


def plain(s):
    s = unicodedata.normalize("NFKD", re.sub(r"['’`]", "", s.lower()).replace("$", "s").replace("&", " and "))
    s = "".join(c for c in s if not unicodedata.combining(c) or "\u0900" <= c <= "\u0dff")
    return " ".join(re.sub(r"[^\w\u0900-\u0dff]+", " ", re.sub(r"[(\[].*?[)\]]", " ", s)).split())


def same_artist(want, got):
    """A name matches inside a credit such as "A & B" or "A feat. B", but never as part of a longer name."""
    bare = lambda s: re.sub(r"^the ", "", plain(s))
    return bare(want) in {bare(got)} | {bare(p) for p in re.split(r",|&|\bfeat\.?|\bft\.?|\bx\b|\bwith\b|\band\b", got, flags=re.I)}


def same_title(want, got):
    got = re.sub(r"\s+-\s+(single|ep)$", "", got, flags=re.I)
    return bool(plain(want)) and plain(want) == plain(got)


def _get(client, url, **params):
    for wait in (1, 2, None):
        r = client.get(url, params=params)
        if r.status_code not in (403, 429, 503) or wait is None:  # both say "slow down" this way now and then
            break
        later = r.headers.get("retry-after", "")
        time.sleep(min(4, max(wait, int(later) if later.isdigit() else 0)))
    r.raise_for_status()
    return r.json()


def _apple(client, artist, title):
    """(release or None, the artist's genre or "")"""
    genre = ""
    if title:
        for entity in ("album", "song"):
            rows = _get(client, APPLE, term=f"{artist} {title}", media="music", country="IN", entity=entity, limit=25).get("results", [])
            key = "collectionName" if entity == "album" else "trackName"
            hits = [r for r in rows if same_artist(artist, r.get("artistName", "")) and same_title(title, r.get(key, ""))]
            if hits:
                r = min(hits, key=lambda r: (bool(re.search(r"[(\[](?!feat|from)", r[key], re.I)), r.get("releaseDate", "9")))  # the original before remixes and deluxe versions
                kind = "single" if entity == "song" or re.search(r" - single$", r[key], re.I) else "album"
                return {"kind": kind, "year": r.get("releaseDate", "")[:4], "genre": r.get("primaryGenreName", ""),
                        "name": re.sub(r" - (single|ep)$", "", r[key], flags=re.I), "by": r["artistName"]}, r.get("primaryGenreName", "")
    for r in _get(client, APPLE, term=artist, media="music", country="IN", entity="musicArtist", limit=10).get("results", []):
        if plain(r.get("artistName", "")) == plain(artist):
            genre = r.get("primaryGenreName", "")
            break
    return None, genre


def _article(client, titles, must):
    """The text of the first article with one of these names whose opening matches every pattern in must."""
    ask = {"action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1, "format": "json"}
    got = _get(client, WIKI, **ask, exintro=1, exlimit=20, titles="|".join(t.replace("|", " ") for t in titles[:20])).get("query", {}).get("pages", {})
    for page in got.values():
        intro = page.get("extract", "")[:900]
        if intro and all(re.search(p, intro, re.I) for p in must):
            full = _get(client, WIKI, **ask, titles=page["title"]).get("query", {}).get("pages", {})
            return next(iter(full.values()), {}).get("extract", "") or intro
    return ""


def _wikipedia(client, artists, names):
    """(the article about the release or "", whether the artist has one)"""
    spelt = lambda xs: list(dict.fromkeys(y for x in xs if x for y in (x, string.capwords(x))))
    kinds, artists = ("album", "song", "EP", "mixtape"), spelt(artists)
    who = "|".join(re.escape(a) for a in artists)
    page = names[-1] and _article(client, [t for n in spelt(names) for t in [n] + [f"{n} ({a} {k})" for a in artists for k in kinds[:2]] + [f"{n} ({k})" for k in kinds]],
                                  [who, RELEASE])
    if page:
        return page, True
    return "", bool(_article(client, [t for a in artists for t in [a] + [f"{a} ({k})" for k in ("rapper", "singer", "musician", "band", "group", "producer")]], [MUSIC]))


def _try(what, nothing, fn, *args):
    try:
        return fn(*args), 0
    except (httpx.HTTPError, ValueError) as e:
        log.warning("%s failed: %s", what, type(e).__name__)
        return nothing, 1


def themes(text, most=3):
    text = re.split(r"\n=+ *(?:Track listing|Personnel|Charts|Certifications|Commercial performance|Accolades|References|Release history)", text)[0]
    counts = {k: len(re.findall(rf"\b(?:{v})\b", text, re.I)) for k, v in THEMES.items()}
    return [k for k in sorted(counts, key=lambda k: -counts[k]) if counts[k] >= 2][:most]  # said once is often about something else


def find(artist: str, title: str = "") -> dict:
    artist, title = artist.strip()[:60], title.strip()[:80]
    out = {"found": "", "online": True, "kind": "", "year": "", "genre": "", "themes": [], "feel": "", "about": "", "name": title, "by": artist}
    if not artist:
        return out
    key = (plain(artist), plain(title))
    if key in _seen and time.time() - _seen[key][0] < KEEP:
        return _seen[key][1]
    with httpx.Client(timeout=WAIT, headers={"User-Agent": "art-skill/1.0"}, follow_redirects=True) as c:
        (release, genre), bad1 = _try("Apple search", (None, ""), _apple, c, artist, title)
        # Apple first: it knows the official spelling, and Wikipedia's page names care about capitals
        name, by = (re.sub(r"\s*[(\[].*", "", release["name"]), release["by"]) if release else (title, artist)
        (page, known), bad2 = _try("Wikipedia", ("", False), _wikipedia, c, [by, artist], [name, title])
    failed = bad1 + bad2
    if release:
        out |= release | {"found": "release"}
    elif genre or known:
        out |= {"genre": genre, "found": "artist"}
    if page:
        out |= {"found": "release", "themes": themes(page)}
        if not out["kind"]:
            out["kind"] = (re.search(r"\b(album|mixtape|ep|extended play|single|song)\b", page[:400], re.I) or ["release"])[0].lower()
            out["year"] = (re.search(r"\b(?:19|20)\d\d\b", page[:700]) or [""])[0]
    out["online"] = failed < 2 if out["found"] else not failed  # half an answer must not read as "doesn't exist"
    out["feel"] = ", ".join(([out["genre"]] if out["genre"] else []) + out["themes"])
    if out["found"] == "release":
        out["about"] = f"{out['name']} by {out['by']}" + (f", {out['kind']}" if out["kind"] else "") + (f", {out['year']}" if out["year"] else "")
    elif out["found"]:
        out["about"] = artist + (f". I couldn't find {title}" if title and not failed else "")
    if not failed:
        _seen[key] = (time.time(), out)
    return out


def latest(artist: str) -> dict:
    """The artist's newest album or EP with its track list, for "make a poster for the latest album".

    Read from the artist's own catalogue page, so namesakes and songs that only mention the name stay out.
    "singles" are the newer one-off songs: they show the person that a newer release exists but isn't an album."""
    out = {"found": False, "online": True, "by": artist.strip(), "name": "", "date": "", "kind": "", "genre": "", "tracks": [], "singles": [], "namesakes": 0}
    if not out["by"]:
        return out
    page = APPLE.replace("/search", "/lookup")
    day = lambda r: r.get("releaseDate", "")[:10]
    try:
        with httpx.Client(timeout=WAIT, headers={"User-Agent": "art-skill/1.0"}, follow_redirects=True) as c:
            who = [r for r in _get(c, APPLE, term=artist, media="music", country="IN", entity="musicArtist", limit=10).get("results", [])
                   if plain(r.get("artistName", "")) == plain(artist)]
            if not who:
                return out
            out |= {"by": who[0]["artistName"], "genre": who[0].get("primaryGenreName", ""), "namesakes": len(who) - 1}
            rows = [r for r in _get(c, page, id=who[0]["artistId"], entity="album", country="IN", limit=200).get("results", [])
                    if r.get("wrapperType") == "collection" and day(r) <= time.strftime("%Y-%m-%d")]
            single = lambda r: bool(re.search(r" - single$", r["collectionName"], re.I)) or r.get("trackCount", 0) < 4
            again = lambda r: bool(re.search(r"\b(deluxe|remix(es|ed)?|instrumentals?|sped up|slowed|live|video album|best of|greatest hits)\b", r["collectionName"], re.I))
            own = [r for r in rows if not single(r) and not again(r) and same_artist(artist, r.get("artistName", ""))]
            newest = max(own, key=day, default=None)
            out["singles"] = [{"name": re.sub(r" - single$", "", r["collectionName"], flags=re.I), "date": day(r)}
                              for r in sorted(rows, key=day, reverse=True) if single(r) and (not newest or day(r) > day(newest))]
            if newest:
                songs = _get(c, page, id=newest["collectionId"], entity="song", country="IN").get("results", [])
                out |= {"found": True, "name": re.sub(r" - ep$", "", newest["collectionName"], flags=re.I), "date": day(newest),
                        "kind": "EP" if re.search(r" - ep$", newest["collectionName"], re.I) else "album",
                        "tracks": [s["trackName"] for s in sorted((s for s in songs if s.get("wrapperType") == "track"), key=lambda s: (s.get("discNumber", 1), s["trackNumber"]))]}
    except (httpx.HTTPError, ValueError, KeyError) as e:
        log.warning("Latest album failed: %s", type(e).__name__)
        out["online"] = False
    return out
