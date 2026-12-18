"""
illustrate_api.py: pictures for a story.

  POST /illustrate/plan    {title, parts:[text,...], audience, language}   -> one picture description per part
  POST /illustrate/image   {prompt, steps, seed, ref, audience}            -> one picture (JPEG or PNG bytes)

The page cuts the story into parts (groups of sentences), asks /illustrate/plan for one picture description per part, then
asks /illustrate/image once per part. One picture per request keeps every request short (a few seconds).

Who writes the descriptions (the plan): a language model on Cloudflare reads the story (one small request, about 1 percent of the
free daily allowance). Without it, the opening sentence of each part is used, and the pictures match the story less well.

Who draws (the X-Image-Provider header, or IMAGE_PROVIDER):
  "cloudflare" (default): FLUX.1 schnell on Cloudflare Workers AI. Fast (a few seconds) and it follows the description.
                          One picture costs about 58 of the 10,000 free Neurons per day.
  "gemini":               Google's picture model. Paid: a key without billing answers 429 and draws nothing.
  "pollinations":         free without a key, but one picture every 45 seconds and its free model often ignores the description.
When the chosen service cannot draw (no credit, busy, no answer), Cloudflare draws the picture instead.

Safety: every description is scanned with the same word rules the story uses for that audience. A description that contains a
blocked word is replaced with a calm, neutral scene. The scene comes first in the prompt and the style is kept short (long style lists and "no text" sentences make the model draw writing).
The Cloudflare keys come from the X-CF-Account / X-CF-Token headers or from CF_ACCOUNT_ID / CF_API_TOKEN, as for the story.
"""
import base64
import json
import os
import re
import time
from typing import Optional

import threading
from urllib.parse import quote

import requests
from fastapi import APIRouter, Header, HTTPException, Response
from pydantic import BaseModel, Field

import audience_safety as asafe
import usage
import generate_api as g

router = APIRouter(tags=["illustrate"])
IMAGE_MODEL = os.environ.get("CF_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell")
PLAN_MODEL = os.environ.get("CF_PLAN_MODEL", "@cf/meta/llama-3.3-70b-instruct-fp8-fast")      # reads the story and describes each picture

STYLE = {          # short on purpose: long lists of style words can be drawn as writing inside the picture
    "preschool": "soft watercolor children's book illustration, big simple shapes, bright gentle colors",
    "child": "soft watercolor children's book illustration, warm friendly colors",
    "preteen": "painterly storybook illustration, warm colors",
    "teen": "painterly storybook illustration, soft light",
    "adult": "painterly storybook illustration, soft light",
}
NEUTRAL = "a calm, beautiful place in a storybook, soft light, friendly animals and trees"


class PlanRequest(BaseModel):
    title: str = Field("", max_length=200)
    parts: list[str] = Field(..., min_length=1, max_length=30)
    audience: str = "child"
    language: str = "en"


class ImageRequest(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=2000)
    steps: int = Field(4, ge=1, le=8)
    seed: Optional[int] = Field(None, ge=0, le=2**31 - 1)      # accepted but not used: the model refuses a seed
    ref: Optional[str] = Field(None, max_length=8_000_000)     # Gemini only: the first picture of the story (base64), to keep the same characters
    audience: str = "child"                                     # the word rules of the story's audience are checked once more


# ---------- Pollinations: free without a key, but slow (one picture every 45 seconds) and its free model often ignores the scene ----------
POLL_IMAGE = ["https://image.pollinations.ai/prompt/", "https://gen.pollinations.ai/image/"]
POLL_TEXT = ["https://text.pollinations.ai/openai", "https://gen.pollinations.ai/v1/chat/completions"]
_poll = {"lock": threading.Lock(), "last": 0.0, "gap": 3.0}     # seconds between two picture requests; 46 once the free limit is known


def _provider(x):
    v = (x or os.environ.get("IMAGE_PROVIDER") or "cloudflare").strip().lower()
    return "pollinations" if v.startswith("p") else "gemini" if v.startswith("g") else "cloudflare"


def _poll_key(x):
    key = (x or os.environ.get("POLLINATIONS_KEY") or "").strip()
    if key and not re.fullmatch(r"[A-Za-z0-9_\-\.]{8,200}", key):
        raise HTTPException(400, "The Pollinations key in Settings does not look right. Leave it empty to use the free service without a key.")
    return key


def _poll_text(msgs, max_tokens, key):
    """One chat request to the free Pollinations text model. Returns the answer text, or raises."""
    hdr = {"Content-Type": "application/json"}
    if key:
        hdr["Authorization"] = "Bearer " + key
    last = None
    for url in POLL_TEXT:
        try:
            r = requests.post(url, headers=hdr, json={"model": "openai", "messages": msgs, "temperature": 0.4, "max_tokens": max_tokens, "private": True}, timeout=25)
            if r.status_code == 200:
                try:
                    return r.json()["choices"][0]["message"]["content"]
                except Exception:
                    return r.text
            last = "%s answered %s" % (url.split("/")[2], r.status_code)
        except requests.RequestException as e:
            last = "%s: %s" % (url.split("/")[2], e.__class__.__name__)
    raise RuntimeError(last or "no answer")


def _poll_image(prompt, seed, key):
    """One picture from Pollinations. Without a key the service draws ONE picture every 45 seconds with its small model
    (it answers 402 or 429 when asked sooner), so this waits. With a key the newer address and the FLUX model are used."""
    params = {"width": 640, "height": 832, "nologo": "true", "private": "true", "safe": "true"}
    if seed is not None:
        params["seed"] = seed
    hdr = {"Authorization": "Bearer " + key} if key else {}
    path = quote(prompt[:900], safe="")
    urls = [POLL_IMAGE[1], POLL_IMAGE[0]] if key else [POLL_IMAGE[0]]
    last, limited = None, False
    for attempt in range(3):
        with _poll["lock"]:
            wait = _poll["last"] + (2.0 if key else _poll["gap"]) - time.time()
            if wait > 0:
                time.sleep(min(wait, 50))
            _poll["last"] = time.time()
        url = urls[min(attempt, len(urls) - 1)] + path
        try:
            r = requests.get(url, params=dict(params, model="flux") if key else params, headers=hdr, timeout=(8, 90))
        except requests.RequestException as e:
            last = "Could not reach Pollinations (%s)" % e.__class__.__name__
            continue
        if r.status_code == 200 and _sniff(r.content[:16]):
            if not key:
                _poll["gap"] = 46.0                              # the free limit: the next picture is asked 46 seconds later
            return r.content
        if r.status_code in (402, 429):
            limited = True
            try:
                ra = float(r.headers.get("Retry-After", "45"))
            except (TypeError, ValueError):
                ra = 45.0
            _poll["gap"] = 46.0
            _poll["last"] = time.time() - 46.0 + min(max(ra, 5.0), 50.0)      # wait what the service asks for, then try once more
            last = "Pollinations allows one free picture every 45 seconds"
            continue
        if r.status_code in (401, 403) and key:
            raise HTTPException(401, "Pollinations did not accept the key. Check it in Settings, or leave it empty.")
        last = "Pollinations returned %s: %s" % (r.status_code, r.text[:160] if not _sniff(r.content[:16]) else "")
    if limited:
        raise HTTPException(429, "The free picture service (Pollinations) draws only one picture every 45 seconds, and it is still busy.")
    raise HTTPException(502, last or "Pollinations did not return a picture.")


# ---------- Google Gemini: paid, follows the scene description closely, and can keep the same character in every picture ----------
GEM_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEM_IMAGE_PREF = [m.strip() for m in os.environ.get("GEMINI_IMAGE_MODELS", "gemini-nano-banana-2.1,gemini-2.5-flash-image,gemini-3.1-flash-image").split(",") if m.strip()]
_gem = {"models": None, "at": 0.0, "text_off_until": 0.0, "image_off_until": 0.0}      # text_off_until: Google did not answer the plan, so skip it for a while


def _gem_key(x):
    key = (x or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        raise HTTPException(400, "Add your Gemini API key in Settings (Pictures are drawn by: Gemini). You create it in Google AI Studio.")
    if not re.fullmatch(r"[\x21-\x7e]{10,400}", key):          # any key without spaces: Google has more than one key format
        raise HTTPException(400, "The Gemini API key in Settings does not look right. Copy it again from Google AI Studio.")
    return key


def _gem_fail(r):
    try:
        msg = (r.json().get("error") or {}).get("message", "")
    except Exception:
        msg = r.text[:200]
    msg = re.sub(r"\s+", " ", msg or "")[:220]
    if r.status_code in (401, 403) or "API key not valid" in msg:
        return HTTPException(401, "Google did not accept the Gemini API key (or pictures are not enabled for it). " + msg)
    if r.status_code == 429:
        return HTTPException(429, "Google says the Gemini limit is reached (no credit, billing not set up, or too many requests). " + msg)
    return HTTPException(502, "Gemini returned %s. %s" % (r.status_code, msg))


def _gem_models(key):
    """Names of the models this key can use (asked once every 10 minutes)."""
    if _gem["models"] is not None and time.time() - _gem["at"] < 600:
        return _gem["models"]
    try:
        r = requests.get(GEM_BASE + "/models", params={"pageSize": 1000}, headers={"x-goog-api-key": key}, timeout=(8, 15))
    except requests.RequestException as e:
        raise HTTPException(502, "Could not reach Google (%s)." % e.__class__.__name__)
    if r.status_code != 200:
        raise _gem_fail(r)
    names = [m.get("name", "").split("/")[-1] for m in r.json().get("models", []) if "generateContent" in (m.get("supportedGenerationMethods") or ["generateContent"])]
    _gem["models"], _gem["at"] = names, time.time()
    return names


def _gem_pick(names, kind):
    """kind 'image': the cheapest picture model that exists; kind 'text': a fast text model."""
    if kind == "image":
        forced = os.environ.get("GEMINI_IMAGE_MODEL", "").strip()
        if forced:
            return [forced]
        img = [n for n in names if ("image" in n or "banana" in n) and "imagen" not in n]
        order = [n for n in GEM_IMAGE_PREF if n in img] + [n for n in img if n not in GEM_IMAGE_PREF and "pro" not in n] + [n for n in img if n not in GEM_IMAGE_PREF and "pro" in n]
        return order or GEM_IMAGE_PREF
    bad = ("image", "banana", "imagen", "tts", "live", "audio", "embed", "veo", "computer", "robot", "aqa", "learnlm", "gemma", "research")
    txt = [n for n in names if n.startswith("gemini") and not any(b in n for b in bad)]
    lite = sorted([n for n in txt if "flash-lite" in n and "preview" not in n], reverse=True)
    flash = sorted([n for n in txt if "flash" in n and "lite" not in n and "preview" not in n], reverse=True)
    return (lite[:1] + flash[:1] + [n for n in txt if n not in lite and n not in flash][:1]) or ["gemini-2.5-flash-lite", "gemini-2.5-flash"]


def _gem_text(msgs, max_tokens, key):
    """The picture plan written by a Gemini text model. Returns the answer text, or raises."""
    system = " ".join(m["content"] for m in msgs if m["role"] == "system")
    user = "\n\n".join(m["content"] for m in msgs if m["role"] != "system")
    body = {"contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": {"temperature": 0.4, "maxOutputTokens": max(1024, max_tokens * 2)}}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    if time.time() < _gem["text_off_until"]:
        raise RuntimeError("Google did not answer a moment ago, so the plan is not asked there for a few minutes")
    last = None
    for model in _gem_pick(_gem_models(key), "text")[:2]:
        for think_off in (True, False):
            b = json.loads(json.dumps(body))
            if think_off:
                b["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 0}      # a plan needs no long thinking: answer fast
            t0 = time.time()
            try:
                r = requests.post(f"{GEM_BASE}/models/{model}:generateContent", headers={"x-goog-api-key": key, "Content-Type": "application/json"}, json=b, timeout=(8, 20))
            except requests.RequestException as e:               # no answer in 20 seconds: do not make the user wait, use the other planner
                _gem["text_off_until"] = time.time() + 600
                raise RuntimeError("%s did not answer in time (%s)" % (model, e.__class__.__name__))
            if r.status_code == 400 and think_off:
                continue                                         # this model does not know the thinking switch: ask again without it
            if r.status_code == 200:
                try:
                    parts = r.json()["candidates"][0]["content"]["parts"]
                    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                    if text.strip():
                        print("[illustrate] plan by %s in %.1f s" % (model, time.time() - t0), flush=True)
                        return text
                except Exception:
                    pass
                last = model + ": empty answer"
                break
            last = "%s answered %s %s" % (model, r.status_code, r.text[:120].replace("\n", " "))
            break
    raise RuntimeError(last or "no answer")


def _gem_image(prompt, key, ref=None):
    """One picture from Gemini. ref (optional) is the first picture of the story, sent so the characters look the same."""
    def parts_for(use_ref):
        if use_ref and ref:
            return [{"inlineData": {"mimeType": ref[0], "data": ref[1]}},
                    {"text": "Draw a NEW picture for the next page of the same picture book. Keep exactly the same characters (same faces, hair, clothes, colours) "
                             "and the same drawing style as in the picture above, but show this new scene: " + prompt}]
        return [{"text": prompt}]
    last, net_fail = None, 0
    for model in _gem_pick(_gem_models(key), "image")[:3]:
        for use_ref, cfg in ((True, True), (True, False), (False, False)) if ref else ((False, True), (False, False)):
            gen = {"responseModalities": ["IMAGE"] if cfg else ["TEXT", "IMAGE"]}
            if cfg:
                gen["imageConfig"] = {"aspectRatio": "3:4"}
            try:
                r = requests.post(f"{GEM_BASE}/models/{model}:generateContent", headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                                  json={"contents": [{"role": "user", "parts": parts_for(use_ref)}], "generationConfig": gen}, timeout=(8, 75))
            except requests.RequestException as e:
                last = HTTPException(502, "Google did not answer in time (%s). Check the internet connection, then press the small box of the picture to try again." % e.__class__.__name__)
                net_fail += 1
                if net_fail >= 2:
                    print("[illustrate] Gemini picture failed: %s" % last.detail, flush=True)
                    raise last
                continue
            if r.status_code == 200:
                try:
                    for cand in r.json().get("candidates", []):
                        for p in (cand.get("content") or {}).get("parts", []):
                            d = p.get("inlineData") or p.get("inline_data")
                            if d and d.get("data"):
                                data = base64.b64decode(d["data"])
                                if _sniff(data[:16]):
                                    print("[illustrate] picture by %s%s" % (model, " (same characters as picture 1)" if use_ref and ref else ""), flush=True)
                                    return data
                except Exception:
                    pass
                last = HTTPException(502, "Gemini did not return a picture for this scene (it may have refused the description). Try Redraw.")
                continue
            last = _gem_fail(r)
            if r.status_code in (401, 403, 429):
                raise last
            if r.status_code == 404:
                break                                            # this model does not exist for this key: try the next one
    print("[illustrate] Gemini picture failed: %s" % getattr(last, "detail", last), flush=True)
    raise last or HTTPException(502, "Gemini did not return a picture.")


def _mostly_english(text):
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) > 0.9


def _first_sentence(text, limit=220):
    """The opening of a part: the first sentence, or the first two when the first one is very short ("Oh no!")."""
    ss = re.split(r"(?<=[.!?])\s+", " ".join((text or "").split()))
    out = ss[0] if ss else ""
    if len(out.split()) < 6 and len(ss) > 1:
        out = out + " " + ss[1]
    return out[:limit]


_KINDS = ("cat|kitten|kitty|dog|puppy|bird|parrot|rabbit|bunny|fox|bear|mouse|horse|pony|duck|frog|fish|turtle|owl|squirrel|lion|tiger|elephant|monkey|"
          "dragon|unicorn|robot|teddy bear|teddy|doll|girl|boy|baby|woman|man|mother|mum|mom|mommy|father|dad|daddy|grandmother|grandma|grandfather|grandpa|"
          "sister|brother|aunt|uncle|friend|teacher|farmer|king|queen|princess|prince|knight|fairy|wizard|pirate")
_ADJ = r"(?:(?!(?:with|her|his|their|the|and|on|in|of|to|at|a|an|for|by|from|was|is|had|has)\b)[a-z]+\s+)"
_NAME_KIND = [re.compile(r"\b(?:[Hh]er|[Hh]is|[Tt]heir|[Tt]he|[Aa]n?|[Mm]y|[Oo]ur)\s+(%s{0,2}(?:%s))\s*,?\s+(?:named\s+|called\s+)?([A-Z][a-z]{2,})\b" % (_ADJ, _KINDS)),
              re.compile(r"\b([A-Z][a-z]{2,}),?\s+the\s+(%s{0,2}(?:%s))\b" % (_ADJ, _KINDS)),
              re.compile(r"\b([A-Z][a-z]{2,})\s+(?:was|is)\s+an?\s+(%s{0,2}(?:%s))\b" % (_ADJ, _KINDS))]


def _who_is_who(text):
    """Without the language model: "her cat Whiskers", "Sunny the bird", "Lily was a little girl" -> {"Whiskers": "cat", ...}."""
    out = {}
    for i, rx in enumerate(_NAME_KIND):
        for m in rx.finditer(text or ""):
            kind, name = (m.group(1), m.group(2)) if i == 0 else (m.group(2), m.group(1))
            if name not in out and name.lower() not in ("the", "one", "then", "when", "after"):
                out[name] = " ".join(kind.split())
    return out


def _fallback_scenes(parts):
    """Only used when no language model answers. Returns (character sentence, scenes): the opening of each part, and who each name is."""
    who = _who_is_who(" ".join(parts))
    character = " ".join(f"{name} is a {kind}." for name, kind in list(who.items())[:4])
    out = []
    for i, p in enumerate(parts):
        out.append(_first_sentence(p) if _mostly_english(p) else f"a warm scene from a children's story, part {i + 1} of {len(parts)}")
    return character, out


def _word_rule_audience(audience):
    return audience if audience in asafe.WORD_RULES else "child"


def safe_prompt(prompt, audience):
    """The prompt itself, or None when it holds a word this audience must never meet."""
    return None if asafe.unsuitable_words(prompt, _word_rule_audience(audience)) else prompt


def cast_line(cast, who):
    """Only the characters that are in THIS picture, each with the same fixed look on every page, and how many there are.
    Giving the picture model every character of the story on every page made it draw characters that are not in that part."""
    if not cast or who is None:
        return None
    looks = [cast[k] for k in who if k in cast]
    if not looks:
        return "No people and no animals in this picture, only the place."
    n = len(looks)
    count = {1: "one character only", 2: "exactly two characters", 3: "exactly three characters"}.get(n, f"{n} characters")
    return f"In this picture, {count}: " + "; ".join(looks) + ". Nobody else."


def build_prompt(style, character, scene, audience, who=None, cast=None):
    """The words sent to the picture model. A word this audience must not meet (knife, blood, ...) is taken out of the description,
    so the rest of the scene is still drawn; only when nothing usable is left is a calm, neutral scene drawn instead."""
    scene = " ".join((scene or "").split())
    character = " ".join((cast_line(cast, who) or character or "").split())
    bad = asafe.unsuitable_words(f"{scene} {character}", _word_rule_audience(audience))
    if bad:
        rx = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in sorted(bad, key=len, reverse=True)) + r")\b", re.I)
        scene = re.sub(r"\s+([,.])", r"\1", " ".join(rx.sub(" ", scene).split()))
        character = re.sub(r"\s+([,.])", r"\1", " ".join(rx.sub(" ", character).split()))
    if scene and scene[-1] not in ".!?":
        scene += "."
    full = f"{scene} {character} {style}.".strip()          # the scene first: the model follows the start of the prompt best
    if len(scene.split()) < 3 or safe_prompt(full, audience) is None:      # nothing usable left: a neutral scene instead
        full = f"{NEUTRAL}, {style}."
    return full[:1900]


def _flat(x):
    """A planner sometimes answers with nested objects ({"Emma": "a girl ..."} or [{"part": 1, "scene": "..."}]): keep the describing text."""
    if isinstance(x, str):
        return x.strip()
    if isinstance(x, dict):
        for k in ("scene", "description", "picture", "text", "prompt", "look", "looks", "appearance"):
            if isinstance(x.get(k), str) and x[k].strip():
                return x[k].strip()
        return "; ".join(t for t in (_flat(v) for v in x.values()) if t and not t.isdigit())
    if isinstance(x, (list, tuple)):
        return "; ".join(t for t in (_flat(v) for v in x) if t)
    return "" if x is None or isinstance(x, (int, float, bool)) else str(x)


def _parse_plan(raw):
    """The planner's answer as {"character": str, "scenes": [str, ...]}, or None. It may be text, text in a code fence,
    slightly broken JSON, or an object that is already unpacked (Cloudflare does that when the answer is clean JSON)."""
    d = raw if isinstance(raw, (dict, list)) else None
    if d is None:
        text = re.sub(r"```(?:json|JSON)?", "", str(raw or ""))
        m = re.search(r"\{.*\}", text, re.S)
        cand = m.group(0) if m else text
        for attempt in (cand, re.sub(r",\s*([\]}])", r"\1", cand)):
            try:
                d = json.loads(attempt)
                break
            except Exception:
                d = None
        if d is None:                                        # cut-off or broken JSON: take the quoted sentences of the scenes list
            m = re.search(r'"scenes"\s*:\s*\[(.*)', text, re.S)
            if m:
                ch = re.search(r'"character"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
                d = {"character": ch.group(1) if ch else "", "scenes": re.findall(r'"((?:[^"\\]|\\.){12,})"', m.group(1))}
    if isinstance(d, list):
        d = {"character": "", "scenes": d}
    if not isinstance(d, dict):
        return None
    scenes = None
    for k in ("scenes", "pictures", "images", "parts", "scene"):
        if isinstance(d.get(k), list):
            scenes = d[k]
            break
    if scenes is None:
        return None
    cast = {}
    if isinstance(d.get("cast"), dict):
        for k, v in d["cast"].items():
            k2, v2 = " ".join(str(k).lower().split())[:40], " ".join(_flat(v).split())[:200]
            if k2 and v2:
                cast[k2] = v2
    whos = []
    for x in scenes:
        w = x.get("who") if isinstance(x, dict) else None
        if isinstance(w, str):
            w = [w]
        whos.append([" ".join(str(t).lower().split()) for t in w if str(t).strip()] if isinstance(w, list) else None)
    clean = []
    for x in scenes:
        t = " ".join(_flat(x).split())
        t = re.sub(r"^(?:part|scene|picture|page)\s*\d+\s*[:.\-]\s*", "", t, flags=re.I)
        clean.append(t[:320])
    character = " ".join(_flat(d.get("character") if d.get("character") is not None else d.get("characters")).split())[:400]
    if cast:
        if not character:
            character = "; ".join(f"the {k}: {v}" for k, v in cast.items())[:400]
        for i, t in enumerate(clean):                     # a character named in the scene sentence is in the picture, even if "who" forgot it
            if whos[i] is None:
                continue
            low = t.lower()
            for k in cast:
                if k not in whos[i] and re.search(r"\b" + re.escape(k) + r"s?\b", low):
                    whos[i].append(k)
            whos[i] = [k for k in dict.fromkeys(whos[i]) if k in cast]
    else:
        whos = [None] * len(clean)
    return {"character": character, "scenes": clean, "cast": cast, "who": whos}


def _plan_messages(title, parts):
    n = len(parts)
    numbered = "\n\n".join(f"PART {i + 1}:\n{p[:(1500 if n <= 8 else 700)]}" for i, p in enumerate(parts))
    return [{"role": "system", "content":
             "You are the art director of a children's picture book. Read the story parts and reply with ONLY a JSON object like this: "
             '{"cast": {"girl": "a little girl with curly brown hair and a yellow dress", "cat": "a small white cat with green eyes"}, '
             '"scenes": [{"who": ["girl", "cat"], "scene": "the girl kneels on the grass and holds out a ball of red yarn to the cat, sunny garden"}, ...]}. '
             '"cast" lists every character of the story ONCE, with a short label (girl, cat, grandfather) and a fixed look (kind of person or animal, size, hair or fur color, clothes). '
             "Every picture uses exactly these looks, so the characters stay the same on every page. "
             f'"scenes" has exactly {n} items, one for each part, in order. "who" lists ONLY the cast labels of the characters who are really there in that moment of THAT part '
             "(an empty list when nobody is there). Never add a character the part does not mention. "
             '"scene" is ONE English sentence of at most 30 words that describes the most important moment of THAT part as a picture: '
             "what exactly the characters in \"who\" are doing, the important objects, the place and the light. Refer to characters only by their cast labels. "
             "A reader must recognise that part of the story from the picture, so use the real things of the story (the ball of yarn, the kite, the broken cup), not general words. "
             "Never write a name. Keep every picture SIMPLE: at most three characters, each clearly separate, each with ONE head and the usual number of legs, wings or arms. "
             "One simple background, no crowds, no signs, no writing. Nothing scary, violent or adult. "
             "The story can be in any language, but you always answer in English."},
            {"role": "user", "content": f"Story title: {title or 'untitled'}\n\n{numbered}"}]


@router.post("/illustrate/plan")
def plan(req: PlanRequest, x_cf_account: Optional[str] = Header(None), x_cf_token: Optional[str] = Header(None),
         x_image_provider: Optional[str] = Header(None), x_pollinations_key: Optional[str] = Header(None), x_gemini_key: Optional[str] = Header(None),
         x_cf_pic_account: Optional[str] = Header(None), x_cf_pic_token: Optional[str] = Header(None), x_story_reserve: Optional[str] = Header(None)):
    prov = _provider(x_image_provider)
    x_cf_pic_account = x_cf_pic_account or os.environ.get("CF_PIC_ACCOUNT_ID")     # saved on this computer (Settings)
    x_cf_pic_token = x_cf_pic_token or os.environ.get("CF_PIC_API_TOKEN")
    separate = _separate(x_cf_pic_account, x_cf_pic_token)     # a second Cloudflare account only for pictures: the story's allowance is not touched
    if separate:
        x_cf_account, x_cf_token = x_cf_pic_account.strip(), x_cf_pic_token.strip()
    elif prov == "cloudflare" and not usage.pictures_allowed(x_story_reserve):
        raise HTTPException(429, usage.paused_message(x_story_reserve))
    n_in = len(req.parts)
    g.start_clock(60 + 4 * n_in)                              # a fresh time budget for this request (threads are reused)
    parts = [p.strip()[:4000] for p in req.parts if p and p.strip()]
    if not parts:
        raise HTTPException(400, "The story has no text to illustrate.")
    n = len(parts)
    style = STYLE.get(req.audience, STYLE["child"])
    msgs = _plan_messages(req.title, parts)
    max_tokens = min(3600, 130 * n + 350)
    t0 = time.time()
    got, by, why = None, "", []

    def use(raw, who):
        nonlocal got, by
        d = _parse_plan(raw)
        if d and any(x for x in d["scenes"]):
            got, by = d, who
            return True
        why.append(who + ": the answer was not a usable list of scenes")
        return False

    # 1) Cloudflare: one small request (about 1 percent of the free daily allowance). The big model first, it reads the story best.
    for model in dict.fromkeys([PLAN_MODEL, None]):
        if got:
            break
        g.start_clock(25 if model else 45)                    # the big model gets 25 seconds, then the usual model takes over
        try:
            if use(g.cloudflare(msgs, max_tokens, x_cf_account, x_cf_token, temp=0.3, model=model, kind="other" if separate else "pictures"), "Cloudflare " + (model or os.environ.get("CF_MODEL", "llama-3.1-8b-instruct")).split("/")[-1]):
                break
        except HTTPException as e:
            if e.status_code == 400 and "Cloudflare" in str(e.detail) and ("missing" in str(e.detail) or "not valid" in str(e.detail)):
                if prov == "cloudflare":
                    raise                                      # missing or wrong Cloudflare keys: tell the user, do not hide it
                why.append("Cloudflare: no keys")
                break
            why.append("Cloudflare %s: %s" % ((model or "model").split("/")[-1], str(e.detail)[:100]))
        except Exception as e:
            why.append("Cloudflare: %s" % str(e)[:100])
    # 2) the text model of the chosen picture service
    if not got and prov == "gemini":
        try:
            use(_gem_text(msgs, max_tokens, _gem_key(x_gemini_key)), "Gemini")
        except HTTPException as e:
            why.append("Gemini: %s" % str(e.detail)[:100])
        except Exception as e:
            why.append("Gemini: %s" % str(e)[:100])
    if not got and prov == "pollinations":
        try:
            use(_poll_text(msgs, max_tokens, _poll_key(x_pollinations_key)), "Pollinations")
        except HTTPException as e:
            why.append("Pollinations: %s" % str(e.detail)[:100])
        except Exception as e:
            why.append("Pollinations: %s" % str(e)[:100])

    fb_character, fb_scenes = _fallback_scenes(parts)
    cast, whos = (got.get("cast") or {}, got.get("who") or []) if got else ({}, [])
    if got:
        character, source = got["character"], "llm"
        scenes = [(got["scenes"][i] if i < len(got["scenes"]) and got["scenes"][i] else fb_scenes[i]) for i in range(n)]
        print("[illustrate] plan by %s in %.1f s (%d pictures)" % (by, time.time() - t0, n), flush=True)
    else:
        character, scenes, source = fb_character, fb_scenes, "fallback"
        print("[illustrate] NO language model could plan the pictures (%s). Using the first sentence of each part: the pictures will match the story less well." % "; ".join(why)[:400], flush=True)
    if character:
        print("[illustrate]   characters: %s" % character[:200], flush=True)
    for i, sc in enumerate(scenes):
        print("[illustrate]   picture %d: %s" % (i + 1, sc[:150]), flush=True)
    items = []
    for i, sc in enumerate(scenes):
        who = whos[i] if i < len(whos) else None
        if who is not None:
            print("[illustrate]   picture %d shows: %s" % (i + 1, ", ".join(who) or "only the place"), flush=True)
        pr = build_prompt(style, character, sc, req.audience, who, cast)
        if pr.startswith(NEUTRAL):                           # say it, so the caption under the picture tells the truth
            print("[illustrate]   a description had only words that are not allowed for this audience: a calm scene is drawn instead (%s)" % sc[:80], flush=True)
            sc = "A calm storybook scene (the description of this part had words that are not allowed for this audience)."
        items.append({"scene": sc, "prompt": pr, "who": who})
    return {"cast": cast, "character": character, "style": style, "source": source, "by": by, "scenes": items}


def _sniff(data):
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _image_bytes(r):
    """Cloudflare answers JSON {"result": {"image": base64}} (or the bare image bytes on some models)."""
    ct = (r.headers.get("content-type") or "").lower()
    if ct.startswith("image/"):
        return r.content
    j = r.json()
    res = j.get("result") if isinstance(j.get("result"), dict) else j
    b64 = (res or {}).get("image")
    if not b64:
        return None
    return base64.b64decode(b64)


def _separate(acct, token):
    return bool(acct and acct.strip() and token and token.strip())


def _cf_image(prompt, steps, x_cf_account, x_cf_token, separate=False):
    """One picture from Cloudflare Workers AI (FLUX.1 schnell): about 58 Neurons of the 10,000 free Neurons per day."""
    acct, token = g._creds(x_cf_account, x_cf_token)
    if not re.fullmatch(r"[0-9a-fA-F]{32}", acct):
        raise HTTPException(400, "The Cloudflare Account ID in Settings is not valid (it must be 32 letters and numbers).")
    url = f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/{IMAGE_MODEL}"
    body = {"prompt": prompt, "steps": steps}              # Cloudflare's FLUX schnell REST schema rejects a "seed" field (error 5006), so it is never sent
    r, last = None, None
    for attempt in range(3):
        try:
            r = requests.post(url, headers={"Authorization": f"Bearer {token}"}, json=body, timeout=(8, 90))
        except requests.RequestException as e:
            r, last = None, f"Could not reach Cloudflare ({e.__class__.__name__})"
        else:
            if r.status_code == 200:
                break
            text = r.text[:400]
            if "neurons" in text.lower() or "allocation" in text.lower() or "4006" in text:
                if not separate:
                    usage.mark_exhausted()
                raise HTTPException(429, ("The free allowance of the pictures account is used up for today." if separate else "Today's free allowance on Cloudflare is used up.")
                                    + " It starts again at 00:00 UTC (03:00 in Istanbul).")
            if r.status_code in (401, 403):
                raise HTTPException(r.status_code, "Cloudflare rejected the API token. Check that it can use Workers AI (Settings, gear icon).")
            if r.status_code == 400 and ("flag" in text.lower() or "nsfw" in text.lower() or "3030" in text):
                raise HTTPException(422, "The picture was blocked by Cloudflare's safety filter. Press retry to draw it again.")
            last = f"Cloudflare returned {r.status_code}: {text[:200]}"
            if r.status_code < 500 and r.status_code != 429:
                break
        time.sleep(1.5 * (attempt + 1))
    if r is None or r.status_code != 200:
        raise HTTPException(502, last or "Cloudflare did not return a picture.")
    try:
        data = _image_bytes(r)
    except Exception:
        data = None
    if not data or not _sniff(data[:16]):
        raise HTTPException(502, "Cloudflare answered, but without a picture. Press retry.")
    usage.add("other" if separate else "pictures", usage.picture_cost(steps))
    return data


def _plainer(prompt):
    """The same picture described more plainly, for when the picture service's own safety filter stops a harmless description."""
    p = re.sub(r"\b(?:\w+|\d+)-year-old\b|\b\d+ years? old\b", "", prompt)
    p = re.sub(r"\b(?:little|young|small|tiny)\s+(girl|boy|child|kid)\b", r"\1", p, flags=re.I)
    p = re.sub(r"\b(?:strokes|stroking|stroke|touches|touching|touch)\b", "pets", p, flags=re.I)
    return " ".join(p.split())


_NAMES = {"cloudflare": "Cloudflare", "gemini": "Gemini", "pollinations": "Pollinations"}


@router.post("/illustrate/image")
def image(req: ImageRequest, x_cf_account: Optional[str] = Header(None), x_cf_token: Optional[str] = Header(None),
          x_image_provider: Optional[str] = Header(None), x_pollinations_key: Optional[str] = Header(None), x_gemini_key: Optional[str] = Header(None),
          x_cf_pic_account: Optional[str] = Header(None), x_cf_pic_token: Optional[str] = Header(None), x_story_reserve: Optional[str] = Header(None)):
    """One picture. The chosen service draws it; when that service cannot (no credit, busy, no answer), Cloudflare draws it instead,
    so the story still gets its picture. The answer says who drew it (X-Image-Provider) and why the first choice did not (X-Image-Note)."""
    if asafe.unsuitable_words(req.prompt, _word_rule_audience(req.audience)):      # the page only sends prompts made by /illustrate/plan; checked again anyway
        raise HTTPException(400, "This picture description contains a word that is not suitable for this audience.")
    first = _provider(x_image_provider)
    order = [first] + ([] if first == "cloudflare" else ["cloudflare"])
    x_cf_pic_account = x_cf_pic_account or os.environ.get("CF_PIC_ACCOUNT_ID")     # saved on this computer (Settings)
    x_cf_pic_token = x_cf_pic_token or os.environ.get("CF_PIC_API_TOKEN")
    separate = _separate(x_cf_pic_account, x_cf_pic_token)     # a second Cloudflare account only for pictures
    if separate:
        x_cf_account, x_cf_token = x_cf_pic_account.strip(), x_cf_pic_token.strip()
    t0, errors = time.time(), []
    for prov in order:
        try:
            if prov == "gemini":
                if time.time() < _gem["image_off_until"]:
                    raise HTTPException(429, "Google said a few minutes ago that this Gemini key cannot draw pictures (no credit, or billing is not set up).")
                ref = None
                if req.ref:
                    try:
                        kind = _sniff(base64.b64decode(req.ref[:64] + "=" * (-len(req.ref[:64]) % 4))[:16])
                        ref = (kind, req.ref) if kind else None
                    except Exception:
                        ref = None
                data = _gem_image(req.prompt, _gem_key(x_gemini_key), ref)
            elif prov == "pollinations":
                data = _poll_image(req.prompt, req.seed, _poll_key(x_pollinations_key))
            else:
                if not separate and not usage.pictures_allowed(x_story_reserve):      # stories first: pictures never use the part of the allowance kept for stories
                    raise HTTPException(429, usage.paused_message(x_story_reserve))
                try:
                    data = _cf_image(req.prompt, req.steps, x_cf_account, x_cf_token, separate)
                except HTTPException as e:
                    plain = _plainer(req.prompt)
                    if e.status_code != 422 or plain == req.prompt:
                        raise
                    print("[illustrate] Cloudflare's safety filter stopped this description. Asking once more with a plainer one.", flush=True)
                    data = _cf_image(plain, req.steps, x_cf_account, x_cf_token, separate)
        except HTTPException as e:
            if prov == "gemini" and e.status_code == 429:
                _gem["image_off_until"] = time.time() + 1800
            errors.append((prov, e))
            print("[illustrate] %s could not draw this picture: %s" % (_NAMES[prov], str(e.detail)[:220]), flush=True)
            continue
        secs = time.time() - t0
        print("[illustrate] picture drawn by %s in %.1f s: %s" % (_NAMES[prov], secs, req.prompt[:90]), flush=True)
        hdrs = {"X-Image-Seconds": f"{secs:.1f}", "X-Image-Provider": prov, "Cache-Control": "no-store"}
        if errors:
            note = "%s could not draw it (%s), so Cloudflare drew it." % (_NAMES[errors[0][0]], str(errors[0][1].detail)[:160])
            hdrs["X-Image-Note"] = note.encode("ascii", "ignore").decode("ascii")
        return Response(data, media_type=_sniff(data[:16]) or "image/jpeg", headers=hdrs)
    e0 = errors[0][1]
    detail = str(e0.detail)
    if len(errors) > 1:
        detail += " Cloudflare could not draw it either: " + str(errors[1][1].detail)[:200]
    raise HTTPException(e0.status_code, detail)
