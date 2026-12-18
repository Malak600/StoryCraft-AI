"""
narrate_api.py: POST /narrate -> MP3 audio through ElevenLabs.
The key comes from the X-Eleven-Key header the page sends, or from the ELEVENLABS_API_KEY environment variable.
Five personas get five different voices: child, woman, man, grandfather, grandmother.
"""
import json
import os
from typing import Optional

import requests
from fastapi import APIRouter, Header, HTTPException, Response
from pydantic import BaseModel, Field

import time


def _post(url, **kw):
    """requests.post that waits and retries when ElevenLabs answers 429 (too many requests at once)."""
    for wait in (1.5, 3.0, 5.0, None):
        r = requests.post(url, **kw)
        if r.status_code != 429 or wait is None:
            return r
        time.sleep(wait)


router = APIRouter(tags=["narrate"])
PERSONAS = ["grandfather", "grandmother", "child", "woman", "man", "villain"]       # assignment order
PREFER = {                                   # voices from ElevenLabs' default library that read stories well, best first
    "woman": ["Alice", "Sarah", "Matilda", "Jessica", "Laura"],
    "man": ["Brian", "Daniel", "Charlie", "Eric", "Chris", "Liam"],
    "child": ["Lily", "Matilda", "Jessica"],
    "grandmother": ["Matilda", "Alice", "Sarah"],
    "grandfather": ["Bill", "George", "Daniel", "Brian"],
    "villain": ["Callum", "Clyde", "Harry", "Adam", "Arnold", "George", "Bill"],   # deep, rough voices for villains and monsters
}
TONE_TAG = {"warm": "[warmly]", "adventurous": "[excited]", "calm": "[calmly]", "spooky": "[mysteriously]"}   # used on plain narration sentences
TONE_MAP = {"calm": {"excited": "gentle", "angry": "sad"}, "adventurous": {"gentle": "curious"}, "spooky": {"happy": "curious", "excited": "scared", "gentle": "ominous"}}   # tone bends the sentence emotion
TAGS = {"happy": "[happy]", "excited": "[excited]", "sad": "[sad]", "angry": "[angry]", "scared": "[scared] [trembling voice]",
        "curious": "[curious]", "gentle": "[softly]", "whisper": "[whispering]",
        "menacing": "[menacingly] [deep growling voice] [slowly]", "ominous": "[ominously] [slowly]"}
FEMALE = {"woman", "child", "grandmother"}
_names = {}
_cache = {}                                                              # key -> {persona: voice_id}


def _key(h):
    k = h or os.environ.get("ELEVENLABS_API_KEY")
    if not k:
        raise HTTPException(400, "ElevenLabs key is missing. Add it in Settings (the gear icon).")
    return k.strip()


KIDWORDS = ("child", "kid", "little girl", "little boy", "young girl", "young boy", "cartoon", "toddler")
OLDWORDS = ("old", "elder", "grandma", "grandpa", "granny", "grandmother", "grandfather", "senior", "aged", "wise")


def _gender(v):
    """The voice's gender from its labels; voices without a label are guessed from their description."""
    lab = v.get("labels") or {}
    g = (lab.get("gender") or v.get("gender") or "").lower()
    if g in ("male", "female"):
        return g
    d = " ".join(str(x) for x in (v.get("name"), v.get("description"), lab.get("description"), lab.get("descriptive"))).lower()
    if any(w in d for w in ("woman", "female", "girl", "grandma", "granny", "lady", "mother")):
        return "female"
    if any(w in d for w in ("man ", "male", "boy", "grandpa", "father", "gentleman")):
        return "male"
    return ""


def _score(persona, v):
    lab = v.get("labels") or {}
    g, age, use = _gender(v), (lab.get("age") or "").lower(), (lab.get("use_case") or "").lower()
    d = " ".join(str(x) for x in (v.get("name"), v.get("description"), lab.get("description"), lab.get("descriptive"), use)).lower()
    want = "female" if persona in FEMALE else "male"
    s = 4 if g == want else (-10 if g else 0)        # a voice of the other gender is never chosen while a right one exists
    if persona == "child" and any(w in d for w in KIDWORDS):
        s += 5
    if persona in ("grandfather", "grandmother") and any(w in d for w in OLDWORDS):
        s += 3
    if persona == "villain" and any(w in d for w in ("deep", "gravel", "rasp", "husky", "dark", "villain", "menac", "evil", "gruff", "rough", "intense")):
        s += 5
    if persona == "child" and age == "young":
        s += 2
    if persona in ("grandfather", "grandmother"):
        s += 2 if age == "old" else (1 if age == "middle_aged" else 0)
    if persona in ("woman", "man") and age == "middle_aged":
        s += 1
    if "story" in use or "narrat" in use or "children" in use:
        s += 1
    return s


def voice_map(key, overrides=None):
    if key in _cache and not overrides:
        return _cache[key]
    r = requests.get("https://api.elevenlabs.io/v1/voices", headers={"xi-api-key": key}, timeout=20)
    if r.status_code == 401:
        raise HTTPException(401, "ElevenLabs rejected the key (401). Check that you pasted the full key.")
    if r.status_code != 200:
        raise HTTPException(502, f"ElevenLabs voices: {r.status_code} {r.text[:150]}")
    voices, used, out = r.json().get("voices", []), set(), {}
    _names.update({v["voice_id"]: v.get("name", "voice").split(" - ")[0] for v in voices})
    if not voices:
        raise HTTPException(502, "No voices on this ElevenLabs account.")
    byname = {v.get("name", "").split(" - ")[0].strip().lower(): v for v in voices}
    for p in PERSONAS:
        fixed = (overrides or {}).get(p) or os.environ.get(f"VOICE_{p.upper()}")
        pool = [v for v in voices if v["voice_id"] not in used] or voices
        top = max(pool, key=lambda v: _score(p, v))
        named = next((byname[x.lower()] for x in PREFER[p] if x.lower() in byname and byname[x.lower()]["voice_id"] not in used
                      and _score(p, byname[x.lower()]) >= _score(p, top) - 3), None)   # a preferred name only if it is about as good a fit
        best = fixed or (named or top)["voice_id"]
        if p == "villain" and not fixed and _gender(named or top) == "female":
            best = out.get("man", best)          # no free deep male voice left: the man's voice, read lower by the page
        out[p] = best
        used.add(best)
    if not overrides:
        _cache[key] = out
    return out


# ---------- free voices (Microsoft Edge online voices through the edge-tts package, no key, no monthly limit) ----------
EDGE = {   # language: (woman, man, child voice or None)
    "en": ("en-US-JennyNeural", "en-US-GuyNeural", "en-US-AnaNeural"),
    "ar": ("ar-SA-ZariyahNeural", "ar-SA-HamedNeural", None),
    "tr": ("tr-TR-EmelNeural", "tr-TR-AhmetNeural", None),
    "fr": ("fr-FR-DeniseNeural", "fr-FR-HenriNeural", None),
    "es": ("es-ES-ElviraNeural", "es-ES-AlvaroNeural", None),
    "de": ("de-DE-KatjaNeural", "de-DE-ConradNeural", "de-DE-GiselaNeural"),
    "it": ("it-IT-ElsaNeural", "it-IT-DiegoNeural", None),
    "pt": ("pt-PT-RaquelNeural", "pt-PT-DuarteNeural", None),
    "ru": ("ru-RU-SvetlanaNeural", "ru-RU-DmitryNeural", None),
    "ja": ("ja-JP-NanamiNeural", "ja-JP-KeitaNeural", None),
    "zh": ("zh-CN-XiaoxiaoNeural", "zh-CN-YunxiNeural", "zh-CN-XiaoyiNeural"),
    "hi": ("hi-IN-SwaraNeural", "hi-IN-MadhurNeural", None),
    "ko": ("ko-KR-SunHiNeural", "ko-KR-InJoonNeural", None),
    "nl": ("nl-NL-ColetteNeural", "nl-NL-MaartenNeural", None),
    "pl": ("pl-PL-ZofiaNeural", "pl-PL-MarekNeural", None),
    "id": ("id-ID-GadisNeural", "id-ID-ArdiNeural", None),
}
EDGE_AR_OLD = {"grandmother": "ar-EG-SalmaNeural", "grandfather": "ar-EG-ShakirNeural"}   # a second Arabic pair so grandparents differ from the parents


def free_ok():
    try:
        import edge_tts  # noqa: F401
        return True
    except Exception:
        return False


# How each feeling changes the reading, for every voice service: speed (%), pitch (Hz, free voice) and loudness (%).
# This is what makes a whisper quiet and slow, fear fast and high, and a villain slow and deep, even without Eleven v3.
PROSODY = {"neutral": (0, 0, 0), "happy": (12, 10, 6), "excited": (20, 16, 12), "sad": (-12, -14, -15), "scared": (20, 16, 5),
           "angry": (10, -8, 25), "whisper": (-8, -5, -45), "curious": (6, 9, 0), "gentle": (-6, 4, -12),
           "menacing": (0, -22, 15), "ominous": (-8, -12, -12)}


def edge_voice(persona, lang, tone):
    """Picks a free voice and how to shape it: the child is higher, grandparents are slower and a little lower."""
    w, m, kid = EDGE.get((lang or "en")[:2].lower(), EDGE["en"])
    if persona == "child":
        v, pitch, rate = (kid, 0, -4) if kid else (w, 22, -4)
    elif persona == "grandmother":
        v, pitch, rate = (EDGE_AR_OLD["grandmother"] if lang == "ar" else w), -3, -12
    elif persona == "grandfather":
        v, pitch, rate = (EDGE_AR_OLD["grandfather"] if lang == "ar" else m), -6, -14
    elif persona == "villain":
        v, pitch, rate = (EDGE_AR_OLD["grandfather"] if lang == "ar" else m), -30, 0   # the page deepens it further without slowing it
    else:
        v, pitch, rate = (m if persona == "man" else w), 0, 0
    rate += {"calm": -8, "adventurous": 6, "spooky": -10 if persona != "villain" else 0}.get(tone, 0)
    if tone == "spooky" and persona != "villain":
        pitch -= 4
    return v, f"{pitch:+d}Hz", f"{rate:+d}%"


def edge_say(text, persona, lang, tone, emotion="neutral"):
    try:
        import asyncio
        import edge_tts
    except Exception:
        raise HTTPException(502, "The free voice is not installed. Close the black window and start START_BACKEND.bat again (it installs edge-tts).")
    v, pitch, rate = edge_voice(persona, lang, tone)
    emo = TONE_MAP.get(tone, {}).get(emotion, emotion)
    dr, dp, dv = PROSODY.get(emo, (0, 0, 0))
    rate = f"{max(-50, min(60, int(rate[:-1]) + dr)):+d}%"
    pitch = f"{max(-50, min(50, int(pitch[:-2]) + dp)):+d}Hz"
    volume = f"{max(-60, min(40, dv)):+d}%"

    async def run():
        out = bytearray()
        async for ch in edge_tts.Communicate(text, v, rate=rate, pitch=pitch, volume=volume).stream():
            if ch.get("type") == "audio":
                out += ch["data"]
        return bytes(out)
    last = None
    for _ in range(2):
        try:
            data = asyncio.run(run())
            if data:
                return data, v
        except Exception as e:                     # network hiccup: try once more
            last = e
    raise HTTPException(502, f"The free voice did not answer ({type(last).__name__ if last else 'no audio'}). Check the internet connection and press play again.")


def free_response(req, note):
    data, v = edge_say(req.text, req.persona, req.language, req.tone, req.emotion)
    safe = lambda x: x.encode("ascii", "ignore").decode()[:140]
    return Response(data, media_type="audio/mpeg", headers={"X-Voice-Name": safe(v.split("-")[2].replace("Neural", "")),
                    "X-Voice-Model": "Microsoft free voice", "X-Voice-Note": safe(note)})


class R0:
    status_code = 0
    text = ""


class NarrateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2500)
    persona: str = "woman"
    language: Optional[str] = None
    emotion: str = "neutral"
    tone: str = "warm"


@router.post("/narrate")
def narrate(req: NarrateRequest, x_eleven_key: Optional[str] = Header(None), x_voice_ids: Optional[str] = Header(None),
            x_voice_quality: Optional[str] = Header(None), x_voice_provider: Optional[str] = Header(None)):
    """auto (default): ElevenLabs, and the free Microsoft voice when ElevenLabs has no key or its credits are used up.
    eleven: ElevenLabs only. free: the free voice only."""
    if req.persona not in PERSONAS:
        raise HTTPException(400, f"persona must be one of {PERSONAS}")
    mode = (x_voice_provider or "auto").lower()
    has_key = bool((x_eleven_key or "").strip() or os.environ.get("ELEVENLABS_API_KEY"))
    if mode == "free" or (mode == "auto" and not has_key):
        return free_response(req, "")
    try:
        return eleven(req, x_eleven_key, x_voice_ids, x_voice_quality)
    except HTTPException as e:
        if mode != "auto" or e.status_code == 400 or "429" in str(e.detail):
            raise
        return free_response(req, "ElevenLabs failed (" + str(e.detail)[:60] + "), free voice used")


def eleven(req, x_eleven_key, x_voice_ids, x_voice_quality):
    """Eleven v3 reads emotion tags such as [sad] or [excited]. If v3 is not available on the account, v2 is used without tags."""
    if req.persona not in PERSONAS:
        raise HTTPException(400, f"persona must be one of {PERSONAS}")
    key = _key(x_eleven_key)
    try:
        ov = {k: v.strip() for k, v in json.loads(x_voice_ids).items() if v and v.strip()} if x_voice_ids else None
    except Exception:
        ov = None
    vid = voice_map(key, ov)[req.persona]
    emo = TONE_MAP.get(req.tone, {}).get(req.emotion, req.emotion)
    tag = TAGS.get(emo) or TONE_TAG.get(req.tone, "")
    url, hdr = f"https://api.elevenlabs.io/v1/text-to-speech/{vid}", {"xi-api-key": key, "Accept": "audio/mpeg"}
    text, note, model = f"{tag} {req.text}".strip(), "", "Eleven v3"
    # v3 only accepts stability 0.0 (Creative, most emotion), 0.5 (Natural) or 1.0 (Robust)
    only_v2 = (x_voice_quality or "").lower() == "v2"
    r = _post(url, headers=hdr, timeout=90, json={"text": text, "model_id": "eleven_v3",
                                                         "voice_settings": {"stability": 0.0 if tag else 0.5}}) if not only_v2 else R0()
    if only_v2:
        model, note = "Eleven multilingual v2", "clear mode chosen"
    elif r.status_code in (400, 422):             # maybe the settings were refused: try v3 with its defaults
        note = f"v3 settings refused ({r.status_code})"
        r = _post(url, headers=hdr, timeout=90, json={"text": text, "model_id": "eleven_v3"})
        if r.status_code == 200:
            note = ""
    if only_v2 or r.status_code in (400, 402, 403, 404, 422):   # v2 chosen, or v3 not usable here: older model, no tags
        if not only_v2:
            note = f"v3 not available ({r.status_code}): " + " ".join(r.text.split())[:90]
            model = "Eleven multilingual v2"
        style = {"warm": 0.3, "adventurous": 0.65, "calm": 0.1, "spooky": 0.5}.get(req.tone, 0.3) + (0.35 if emo not in ("neutral", "") else 0)
        stab = {"warm": 0.45, "adventurous": 0.3, "calm": 0.6, "spooky": 0.35}.get(req.tone, 0.45) - (0.15 if emo in ("scared", "angry", "excited", "menacing") else 0)
        speed = max(0.7, min(1.2, 1 + PROSODY.get(emo, (0, 0, 0))[0] / 100))
        vs = {"stability": max(0.0, stab), "similarity_boost": 0.8, "style": min(style, 1.0), "use_speaker_boost": True, "speed": round(speed, 2)}
        r = _post(url, headers=hdr, timeout=90, json={"text": req.text, "model_id": "eleven_multilingual_v2", "voice_settings": vs})
        if r.status_code in (400, 422):            # an older account may refuse the speed setting
            vs.pop("speed", None)
            r = _post(url, headers=hdr, timeout=90, json={"text": req.text, "model_id": "eleven_multilingual_v2", "voice_settings": vs})
    if r.status_code != 200:
        raise HTTPException(502, f"ElevenLabs returned {r.status_code}: {r.text[:200]}")
    safe = lambda x: x.encode("ascii", "ignore").decode()[:140]
    return Response(r.content, media_type="audio/mpeg", headers={"X-Voice-Name": safe(_names.get(vid, "custom voice")),
                    "X-Voice-Model": model, "X-Voice-Note": safe(note)})


@router.get("/voices")
def voices(x_eleven_key: Optional[str] = Header(None)):
    """Which real voice each persona resolves to (for checking)."""
    return voice_map(_key(x_eleven_key))


@router.get("/voices/now")
def voices_now(x_eleven_key: Optional[str] = Header(None), x_voice_ids: Optional[str] = Header(None)):
    """Which voice each persona uses right now, by name, so the user can see why a persona sounds wrong."""
    key = _key(x_eleven_key)
    try:
        ov = {k: v.strip() for k, v in json.loads(x_voice_ids).items() if v and v.strip()} if x_voice_ids else None
    except Exception:
        ov = None
    m = voice_map(key, ov)
    return {p: {"id": vid, "name": _names.get(vid, "custom voice"), "chosen_by_you": bool(ov and ov.get(p))} for p, vid in m.items()}


LIB_QUERY = {   # how to look for each persona in the ElevenLabs voice library
    "child": [{"search": "child", "gender": "female"}, {"search": "kid"}, {"search": "young girl"}, {"age": "young", "use_cases": "characters_animation"}],
    "grandmother": [{"search": "grandma"}, {"search": "old woman"}, {"gender": "female", "age": "old"}],
    "grandfather": [{"search": "grandpa"}, {"search": "old man"}, {"gender": "male", "age": "old"}],
    "woman": [{"gender": "female", "age": "middle_aged", "use_cases": "narrative_story"}],
    "man": [{"gender": "male", "age": "middle_aged", "use_cases": "narrative_story"}],
    "villain": [{"search": "villain"}, {"search": "evil"}, {"search": "deep dark", "gender": "male"}],
}


@router.get("/voices/library")
def voices_library(persona: str, x_eleven_key: Optional[str] = Header(None)):
    """Voices from the public ElevenLabs voice library that fit a persona (child, grandmother, ...), with a sample clip each."""
    if persona not in LIB_QUERY:
        raise HTTPException(400, f"persona must be one of {list(LIB_QUERY)}")
    key, out, seen = _key(x_eleven_key), [], set()
    for q in LIB_QUERY[persona]:
        r = requests.get("https://api.elevenlabs.io/v1/shared-voices", headers={"xi-api-key": key},
                         params={"page_size": 12, "language": "en", "sort": "trending", **q}, timeout=20)
        if r.status_code == 401:
            raise HTTPException(401, "ElevenLabs rejected the key. Make a key with the Voices permission.")
        if r.status_code != 200:
            continue
        for v in r.json().get("voices", []):
            g = (v.get("gender") or "").lower()
            if persona in FEMALE and g == "male" or persona not in FEMALE and g == "female":
                continue                                   # never offer a man's voice for the grandmother, and so on
            if v.get("voice_id") in seen or not v.get("preview_url"):
                continue
            seen.add(v["voice_id"])
            out.append({"owner": v.get("public_owner_id"), "id": v["voice_id"], "name": v.get("name", "voice"),
                        "about": " · ".join(x for x in (v.get("gender"), v.get("age"), v.get("accent"), (v.get("description") or "")[:90]) if x),
                        "preview": v.get("preview_url")})
        if len(out) >= 12:
            break
    if not out:
        raise HTTPException(502, "The ElevenLabs voice library returned no voices. Try again later or add one on elevenlabs.io (Voices > Library).")
    return out[:12]


class AddVoice(BaseModel):
    owner: str
    id: str
    name: str = "StoryCraft voice"


@router.post("/voices/library/add")
def voices_library_add(req: AddVoice, x_eleven_key: Optional[str] = Header(None)):
    """Adds a library voice to the user's ElevenLabs account (My Voices) and returns its new voice id."""
    key = _key(x_eleven_key)
    r = requests.post(f"https://api.elevenlabs.io/v1/voices/add/{req.owner}/{req.id}", headers={"xi-api-key": key},
                      json={"new_name": req.name[:60]}, timeout=30)
    if r.status_code != 200:
        t = r.text[:300]
        if "voice_limit" in t or "limit" in t.lower():
            raise HTTPException(402, "Your ElevenLabs plan has no free voice slot. Remove a voice on elevenlabs.io (My Voices) or upgrade, then try again.")
        if r.status_code in (401, 403):
            raise HTTPException(403, "Your ElevenLabs key cannot add voices. Make a new key with the Voices: Write permission.")
        raise HTTPException(502, f"ElevenLabs could not add the voice ({r.status_code}): {t[:150]}")
    _cache.clear()
    return {"voice_id": r.json().get("voice_id") or req.id}


@router.get("/voices/list")
def voices_list(x_eleven_key: Optional[str] = Header(None)):
    """Every voice on the account with a sample clip, so the user can listen and choose."""
    key = _key(x_eleven_key)
    r = requests.get("https://api.elevenlabs.io/v1/voices", headers={"xi-api-key": key}, timeout=20)
    if r.status_code != 200:
        raise HTTPException(502, f"ElevenLabs voices: {r.status_code} {r.text[:150]}")
    return [{"id": v["voice_id"], "name": v.get("name", "voice"), "labels": v.get("labels") or {}, "preview": v.get("preview_url")}
            for v in r.json().get("voices", [])]
