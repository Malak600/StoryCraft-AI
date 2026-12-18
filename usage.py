"""
usage.py: how much of Cloudflare's free daily allowance the app has used today, split into "story" and "pictures".

Cloudflare Workers AI gives 10,000 "Neurons" per day for free (it starts again at 00:00 UTC, 03:00 in Istanbul). The story and the
pictures share that one allowance. This module adds up what each request costs, using Cloudflare's published prices, so the page can
show it and so pictures can be paused before they use the part that stories need. It is an ESTIMATE: it only knows the requests
made through this app, and it is kept in a small file in the user's home folder so it survives a restart.
"""
import json
import os
import threading
import time

FREE_PER_DAY = 10000.0
RESERVE_FOR_STORIES = float(os.environ.get("STORY_RESERVE_PERCENT", "25"))      # pictures stop when less than this is left
# Neurons per one million tokens (input, output), from developers.cloudflare.com/workers-ai/platform/pricing
PRICE = [("llama-3.1-8b-instruct-fp8-fast", (4119, 34868)), ("llama-3.1-8b-instruct-fp8", (13778, 26128)), ("llama-3.1-8b-instruct", (25608, 75147)),
         ("llama-3.3-70b-instruct-fp8-fast", (26668, 204805)), ("gemma-3-12b-it", (31371, 50560)), ("m2m100", (31050, 31050))]
DEFAULT_PRICE = (25608, 75147)
PICTURE_TILE, PICTURE_STEP = 4.80, 9.60                                         # FLUX.1 schnell: per 512x512 tile, and per step

_lock = threading.Lock()
_path = os.environ.get("STORY_USAGE_FILE") or os.path.join(os.path.expanduser("~"), ".storycraft_usage.json")
_state = None


def _today():
    return time.strftime("%Y-%m-%d", time.gmtime())


def _load():
    global _state
    if _state is None or _state.get("date") != _today():
        fresh = {"date": _today(), "story": 0.0, "pictures": 0.0, "other": 0.0, "exhausted": False}
        try:
            with open(_path, "r", encoding="utf-8") as f:
                d = json.load(f)
            if isinstance(d, dict) and d.get("date") == _today():
                fresh.update({k: d[k] for k in ("story", "pictures", "other", "exhausted") if k in d})
        except Exception:
            pass
        _state = fresh
    return _state


def _save():
    try:
        tmp = _path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_state, f)
        os.replace(tmp, _path)
    except Exception:
        pass                                             # the meter is a help, never a reason to fail a request


def add(kind, neurons):
    """kind is "story", "pictures", or "other" (pictures made with a separate account: they do not touch the story's allowance)."""
    try:
        with _lock:
            s = _load()
            s[kind if kind in ("story", "pictures", "other") else "story"] += max(0.0, float(neurons))
            _save()
    except Exception:
        pass


def text_cost(model, tokens_in, tokens_out):
    name = (model or "").split("/")[-1]
    pin, pout = next((p for key, p in PRICE if key in name), DEFAULT_PRICE)
    return (tokens_in * pin + tokens_out * pout) / 1e6


def picture_cost(steps=4, width=1024, height=1024):
    tiles = max(1, round(width / 512)) * max(1, round(height / 512))
    return tiles * PICTURE_TILE + steps * PICTURE_STEP


def mark_exhausted():
    """Cloudflare itself said that today's free allowance is used up. Believed for 30 minutes, then Cloudflare is simply asked again."""
    try:
        with _lock:
            _load()["exhausted"] = time.time()
            _save()
    except Exception:
        pass


def reset():
    """Forget today's count (used by the tests)."""
    global _state
    with _lock:
        _state = {"date": _today(), "story": 0.0, "pictures": 0.0, "other": 0.0, "exhausted": False}
        _save()


def snapshot():
    with _lock:
        s = dict(_load())
    ex = s.get("exhausted")
    s["exhausted"] = bool(ex) and (ex is True or time.time() - float(ex) < 1800)
    used = s["story"] + s["pictures"]
    pct = 100.0 if s["exhausted"] else min(100.0, 100.0 * used / FREE_PER_DAY)
    return {"date": s["date"], "free_per_day": FREE_PER_DAY, "story": round(s["story"]), "pictures": round(s["pictures"]), "used": round(used),
            "percent": round(pct, 1), "story_percent": round(100.0 * s["story"] / FREE_PER_DAY, 1), "pictures_percent": round(100.0 * s["pictures"] / FREE_PER_DAY, 1),
            "other_account": round(s.get("other", 0.0)), "exhausted": bool(s["exhausted"]), "reserve_percent": RESERVE_FOR_STORIES, "one_picture_percent": round(100.0 * picture_cost() / FREE_PER_DAY, 2),
            "resets_utc": "00:00"}


def _reserve(value):
    try:
        return max(0.0, min(90.0, float(value)))
    except (TypeError, ValueError):
        return RESERVE_FOR_STORIES


def pictures_allowed(reserve=None):
    """False when drawing more pictures would eat into the part of today's allowance that is kept for stories."""
    s = snapshot()
    return not s["exhausted"] and s["percent"] < 100.0 - _reserve(reserve)


def paused_message(reserve=None):
    s = snapshot()
    if s["exhausted"]:
        return "Cloudflare says today's free allowance is used up. It starts again at 00:00 UTC (03:00 in Istanbul)."
    return ("Pictures are paused so that stories keep their share: about %d%% of today's free Cloudflare allowance is used, and the last %d%% is kept for stories. "
            "Pictures come back at 00:00 UTC (03:00 in Istanbul)." % (round(s["percent"]), round(_reserve(reserve))))
