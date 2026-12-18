"""
video_api.py: short video clips for the parts of a story (free stock footage from Pexels).

  POST /video/search   {parts:[text,...], audience, orientation}   header X-Pexels-Key
                       -> {"clips": [ {url, poster, duration, author, author_url, page} | null, ... ]}

This is not AI video generation (that costs money). For each part of the story the language model (Llama on Cloudflare, one short
request for all parts) picks two or three English search words for something you can see in that part, then Pexels returns
a matching clip. The clips play silently, in a loop, next to the story while it is read.

The Pexels key is free (https://www.pexels.com/api/). It comes from the X-Pexels-Key header or the PEXELS_API_KEY variable.
Safety: the search words go through the same blocked-word check as the story. A blocked word is replaced by a neutral search.
Pexels is a general stock site with no children's filter, so the page tells a parent to look at the clips. Pexels asks for a credit
("Video by <name> on Pexels"); the page shows it under every clip.
"""
import json
import os
import re
from typing import Optional

import requests
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

import audience_safety as asafe
import generate_api as g

router = APIRouter(tags=["video"])
PEXELS = "https://api.pexels.com/videos/search"
NEUTRAL_QUERY = "nature landscape"
STOP = set("a an the and or of in on at to with for from by is was were are be been it its he she they them his her their this that these those "
           "then there here as but so into over under up down out very small little big old new one two".split())


class VideoRequest(BaseModel):
    parts: list[str] = Field(..., min_length=1, max_length=30)
    audience: str = "child"
    orientation: str = Field("landscape", pattern="^(landscape|portrait|square)$")


PIXABAY = "https://pixabay.com/api/videos/"


def _pixabay_key(x):
    key = (x or os.environ.get("PIXABAY_API_KEY") or "").strip()
    if key and not re.fullmatch(r"[A-Za-z0-9\-]{15,80}", key):
        raise HTTPException(400, "The Pixabay key in Settings does not look right. It is one long word of letters, numbers and dashes.")
    return key


def _rank(hits, q):
    """Clips whose tags share the most words with the search come first."""
    ws = set(re.findall(r"[a-z]{3,}", q.lower()))
    def score(v):
        tg = set(re.findall(r"[a-z]{3,}", (v.get("tags") or "").lower()))
        return -len(ws & tg)
    return sorted(hits or [], key=score)


def _pixabay_pick(hits, used):
    """First clip of 3 to 40 seconds, medium size (about 1280 wide), not used before."""
    for v in hits or []:
        dur = v.get("duration") or 0
        if not 3 <= dur <= 40 or v.get("id") in used:
            continue
        vs = v.get("videos") or {}
        f = vs.get("medium") or vs.get("small") or vs.get("large")
        if not f or not f.get("url"):
            continue
        user = v.get("user") or "Pixabay"
        return {"id": v.get("id"), "url": f["url"], "poster": ("https://i.vimeocdn.com/video/%s_640x360.jpg" % v["picture_id"]) if v.get("picture_id") else None,
                "duration": dur, "author": user, "author_url": "https://pixabay.com/users/%s-%s/" % (user, v.get("user_id", "")),
                "page": v.get("pageURL") or "https://pixabay.com/videos/", "provider": "Pixabay", "provider_url": "https://pixabay.com"}
    return None


def _key(x_pexels_key):
    key = (x_pexels_key or os.environ.get("PEXELS_API_KEY") or "").strip()
    if not key:
        raise HTTPException(400, "The Pexels key is missing. Add it in Settings (the gear icon) under 'Video clips'. It is free at pexels.com/api.")
    if not re.fullmatch(r"[A-Za-z0-9]{20,80}", key):
        raise HTTPException(400, "The Pexels key in Settings does not look right. It is one long word of letters and numbers.")
    return key


VISIBLE = set("""bird birds kitten kitty cat cats puppy dog dogs rabbit bunny fox bear bears lion tiger elephant monkey horse pony cow pig sheep goat duck
frog fish whale dolphin turtle butterfly bee owl squirrel deer mouse wolf penguin giraffe zebra dragon dinosaur unicorn parrot chicken
house home garden park forest woods jungle mountain mountains hill river lake sea ocean beach island desert farm village town city castle
school bridge cave field meadow flower flowers tree trees grass rain snow storm wind sun sunset moon stars night sky clouds rainbow
boat ship car train bus airplane rocket bicycle kite balloon ball toy toys book cake apple bread cookie pizza fire candle lantern treasure
boy girl baby mother father grandmother grandfather family children king queen princess prince knight pirate fairy wizard robot""".split())
_ALIAS = {"kitty": "kitten", "bunny": "rabbit", "pony": "horse", "birds": "bird", "cats": "cat", "dogs": "dog", "bears": "bear", "flowers": "flower",
          "trees": "tree", "mountains": "mountain", "toys": "toy", "children": "children playing"}


def _heuristic(text):
    """Search words without the language model: the things you can see (animals, places, objects) that the part mentions most."""
    toks = re.findall(r"[a-z]{3,}", (text or "").lower())
    seen = {}
    for i, w in enumerate(toks):
        if w in VISIBLE:
            c, first = seen.get(w, (0, i))
            seen[w] = (c + 1, first)
    if seen:
        best = sorted(seen, key=lambda w: (-seen[w][0], seen[w][1]))[:2]
        return " ".join(_ALIAS.get(w, w) for w in best)
    # no known word: the plain words of the part, without names (capital letters inside a sentence) and filler words
    names = set(w.lower() for w in re.findall(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]{2,}", text or ""))
    words = [w for w in re.findall(r"[A-Za-z]{3,}", text or "") if w.lower() not in STOP and w.lower() not in names]
    return " ".join(words[:2]) or NEUTRAL_QUERY


def _queries(parts, acct, token):
    """One search phrase per part. Llama writes them in one request; plain words are the fallback."""
    n = len(parts)
    out = [None] * n
    try:
        g.start_clock(30 + 2 * n)
        body = "\n".join(f"PART {i + 1}: {' '.join(p.split())[:400]}" for i, p in enumerate(parts))
        msgs = [{"role": "system", "content": "You pick search words for stock video of a children's story. For every PART give 2 or 3 ENGLISH words "
                 "for the MAIN thing you can SEE in that part (an animal, a place, an object, weather, an activity), the way you would type it into a stock-video site. "
                 "Never use character names (like Lily or Sunny): use what they are (girl, bird, kitten). No abstract words (happy, brave, worried), "
                 "nothing violent, scary or adult. Reply with ONLY JSON: {\"queries\": [\"words for part 1\", \"words for part 2\", ...]} "
                 f"with exactly {n} entries, in order."},
                {"role": "user", "content": body}]
        raw = g.cloudflare(msgs, min(1500, 30 * n + 120), acct, token, temp=0.3, kind="pictures")
        d = raw if isinstance(raw, dict) else json.loads(re.search(r"\{.*\}", str(raw), re.S).group(0))      # Cloudflare may hand clean JSON over already unpacked
        arr = d.get("queries", [])
        for i in range(n):
            q = " ".join(str(arr[i]).split())[:60] if i < len(arr) else ""
            out[i] = q or None
    except HTTPException as e:
        if e.status_code in (400, 401, 403):      # bad keys: tell the person instead of hiding it
            raise
    except Exception as e:
        print("[video] the language model could not write search words (%s). Using plain words instead." % str(e)[:160])
    res = [(q if q and re.search(r"[A-Za-z]", q) else None) for q in out]
    srcs = ["llm" if q else "words" for q in res]
    print("[video] search words:", [q or _heuristic(parts[i]) for i, q in enumerate(res)], "from", srcs)
    return [q or _heuristic(parts[i]) for i, q in enumerate(res)], srcs


def _pick(videos, orientation):
    """The best short clip: 4 to 40 seconds, a normal-size mp4 (not 4K), the sharpest file up to 1280 pixels wide."""
    best = None
    for v in videos or []:
        dur = v.get("duration") or 0
        if not 3 <= dur <= 40:
            continue
        files = [f for f in v.get("video_files", []) if f.get("file_type") == "video/mp4" and f.get("link") and 0 < (f.get("width") or 0) <= 1280]
        if not files:
            continue
        f = max(files, key=lambda x: x.get("width") or 0)
        user = v.get("user") or {}
        best = {"id": v.get("id"), "url": f["link"], "poster": v.get("image"), "duration": dur, "author": user.get("name") or "Pexels",
                "author_url": user.get("url") or "https://www.pexels.com", "page": v.get("url") or "https://www.pexels.com/videos/"}
        break
    return best


@router.post("/video/search")
def search(req: VideoRequest, x_pexels_key: Optional[str] = Header(None), x_cf_account: Optional[str] = Header(None),
           x_cf_token: Optional[str] = Header(None), x_pixabay_key: Optional[str] = Header(None)):
    pix = _pixabay_key(x_pixabay_key)
    key = None if pix else _key(x_pexels_key)
    aud = req.audience if req.audience in asafe.AUD_MAX_AGE else "child"
    qs, srcs = _queries(req.parts, x_cf_account, x_cf_token)
    strict = "child"
    qs = [NEUTRAL_QUERY if asafe.unsuitable_words(q, strict) or asafe.unsuitable_words(q, aud) else q for q in qs]
    clips, used = [], set()
    for q in qs:
        if pix:                                   # Pixabay: safesearch is on, which hides adult clips
            try:
                r = requests.get(PIXABAY, params={"key": pix, "q": q, "per_page": 12, "safesearch": "true"}, timeout=20)
            except requests.RequestException as e:
                raise HTTPException(502, "Could not reach Pixabay (" + str(e)[:80] + ").")
            if r.status_code in (400, 401, 403):
                raise HTTPException(401, "Pixabay did not accept the key. Check it in Settings.")
            if r.status_code == 429:
                raise HTTPException(429, "Pixabay says too many requests. Try again in a minute.")
            hits = r.json().get("hits", []) if r.status_code == 200 else []
            if len(hits) < 3 and " " in q:            # too few results for two words: try the first word alone
                try:
                    r2 = requests.get(PIXABAY, params={"key": pix, "q": q.split()[0], "per_page": 12, "safesearch": "true"}, timeout=20)
                    hits = hits + (r2.json().get("hits", []) if r2.status_code == 200 else [])
                except requests.RequestException:
                    pass
            clip = _pixabay_pick(_rank(hits, q), used)
            if clip:
                used.add(clip["id"])
                clip.pop("id")
            clips.append(clip)
            continue
        data = None
        for attempt in range(2):
            try:
                r = requests.get(PEXELS, headers={"Authorization": key}, params={"query": q, "per_page": 8, "orientation": req.orientation, "size": "medium"}, timeout=20)
            except requests.RequestException as e:
                if attempt:
                    raise HTTPException(502, "Could not reach Pexels (" + str(e)[:80] + ").")
                continue
            if r.status_code in (401, 403):
                raise HTTPException(401, "Pexels did not accept the key. Check it in Settings.")
            if r.status_code == 429:
                raise HTTPException(429, "Pexels says too many requests. The free key allows 200 an hour. Try again later.")
            if r.status_code == 200:
                data = r.json()
                break
        vids = (data or {}).get("videos", [])
        clip = _pick([v for v in vids if v.get("id") not in used], req.orientation) or _pick(vids, req.orientation)   # not the same clip twice when there is a choice
        if clip:
            used.add(clip.pop("id"))
        clips.append(clip)
    return {"clips": clips, "queries": qs, "sources": srcs}
