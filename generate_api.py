"""
generate_api.py: POST /generate  ->  {title, story, words, safe}

Keys come from the request headers the page sends (X-CF-Account, X-CF-Token) or, if absent, from the
environment variables CF_ACCOUNT_ID / CF_API_TOKEN. They are never stored or logged.
"""
import json
import os
import re
from typing import Optional

import requests
import story_quality as sq
import usage
import audience_safety as asafe
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(tags=["generate"])
HARD_CAP = int(os.environ.get("STORY_MAX_TOKENS", "3500"))
LANGUAGES = {"en": "English", "ar": "Arabic", "tr": "Turkish", "fr": "French", "es": "Spanish", "de": "German", "it": "Italian",
             "pt": "Portuguese", "ru": "Russian", "ja": "Japanese", "zh": "Chinese", "hi": "Hindi", "ko": "Korean",
             "nl": "Dutch", "pl": "Polish", "id": "Indonesian"}
NO_SPACES = {"ja", "zh"}                      # word counts by whitespace do not work for these
TONES = {"warm": "warm and friendly, like a caring storyteller", "adventurous": "adventurous and exciting",
         "calm": "calm and soothing, suitable for bedtime"}
SYSTEM = ("You write gentle, age-appropriate stories for children aged 6 to 12 with simple, healthy language. "
          "No violence, injury, weapons, death, scary or adult content. Keep problems small and solved with kindness and calm thinking. "
          "Every story must be clear and easy to follow, like a bedtime story: a named main character, a place, one small problem, "
          "one funny moment that makes the characters laugh, one sweet and kind moment, and a happy ending. "
          "Each sentence must connect to the one before it, and the plot must move forward in every paragraph. "
          "Reply with the story title on the first line, then a blank line, then the story in short paragraphs. No other text.")


AUDIENCE_STYLE = {
    "preschool": ("children aged 3 to 5", "Every sentence has 4 to 8 words (never more than 10), with very simple everyday words, repetition and gentle sounds. One idea per sentence. "
                  "No danger, nothing scary. A tiny problem solved by kindness."),
    "child": ("children aged 6 to 9", "Use simple everyday words and short, clear sentences: most have 6 to 12 words and none has more than 16. One idea per sentence, no long lists, no hard words. "
              "No violence, injury, weapons, death or scary content. "
              "Keep problems small and solved with kindness and calm thinking."),
    "preteen": ("children aged 10 to 12", "Use clear language with a little richer vocabulary and sentences of 8 to 16 words (never more than 22). Mild suspense and friendship problems are fine; "
                "no violence, injury, weapons, death or adult content."),
    "teen": ("teenagers aged 13 to 17", "Use richer vocabulary and real feelings such as friendship, school pressure, first crushes and hard choices. "
             "No graphic violence, no sexual content, no drug or alcohol use shown as good."),
    "adult": ("adult readers (18+)", "Use a mature, literary voice with emotional depth and complex themes (love, loss, ambition, moral choices). "
              "No explicit sexual content and no graphic violence."),
}
# Story types. min_age: the youngest audience a type is written for; a younger audience is refused, and the parent PIN
# protects the older audiences (teens and adults are locked by default in the app).
GENRES = {
    "any": ("Any type", 3, ""),
    "adventure": ("Adventure", 3, "Story type: an adventure with a journey, a challenge and a brave choice."),
    "science": ("Science", 3, "Story type: a science story. The plot teaches one real and correct science fact (about animals, space, plants, weather or the body) "
                "in simple words, and a character explains it clearly."),
    "puzzle": ("Puzzle / mystery", 3, "Story type: a puzzle or small mystery. Put three clear clues in the story. Near the end, one character asks the reader "
               "the riddle in one short question; the final paragraph reveals the answer and explains how the clues lead to it."),
    "friendship": ("Friendship", 3, "Story type: a friendship story about sharing, helping or making up after a small quarrel."),
    "funny": ("Funny", 3, "Story type: a funny story with silly surprises and gentle jokes that children of this age understand."),
    "bedtime": ("Bedtime", 3, "Story type: a calm bedtime story with a slow, soothing rhythm and a peaceful ending."),
    "spooky": ("Spooky (13+)", 13, "Story type: a spooky mystery with suspense, strange sounds and a mysterious place. Build tension, but no gore, "
               "no death of a main character and no lasting harm; the mystery has an explanation at the end."),
    "romance": ("Romance (15+)", 15, "Story type: a sweet romance about a first crush or a growing friendship that becomes love. Feelings, shyness and "
                "kind gestures only; no sexual content."),
    "horror": ("Horror (18+)", 18, "Story type: a horror story for adults with dread, suspense and a frightening ending. You may describe fear and danger, "
               "but no graphic gore, no torture, no sexual content and no harm to children. The usual funny moment may be very small or left out."),
}


def genre_note(req, aud):
    """The instruction for the chosen story type, or an HTTP 422 when the type is for older readers than the audience."""
    key = getattr(req, "genre", "any") or "any"
    if key not in GENRES:
        key = "any"
    label, min_age, note = GENRES[key]
    if min_age > AUD_MAX.get(aud, 9):
        raise HTTPException(422, f"\"{label}\" stories are only for readers aged {min_age} and older. Choose an older audience "
                                 "(a parent PIN is needed for teens and adults) or another story type.")
    return key, note


DEFAULT_WORDS = {"preschool": 200, "child": 400, "preteen": 700, "teen": 1000, "adult": 1000}   # when no length is asked


READ_AGE = {"preschool": 7, "child": 9, "preteen": 12, "teen": 17, "adult": 99}     # oldest reader the text may be written for
AUD_MAX = {"preschool": 5, "child": 9, "preteen": 12, "teen": 17, "adult": 99}


def system_for(audience):
    who, rules = AUDIENCE_STYLE.get(audience, AUDIENCE_STYLE["child"])
    return (f"You write well-structured, age-appropriate stories for {who}. {rules} "
            "Every story must be clear and easy to follow: a named main character, a place, one problem, "
            "one funny moment that makes the characters smile, one sweet and kind moment, and a satisfying ending. "
            "Each sentence must connect to the one before it, and the plot must move forward in every paragraph. "
            "Reply with the story title on the first line, then a blank line, then the story in short paragraphs. No other text.")


class GenerateRequest(BaseModel):
    audience: str = "child"
    idea: str = Field(..., min_length=2, max_length=300)
    max_words: Optional[int] = Field(None, ge=20, le=2000)
    language: str = "en"
    tone: str = "warm"
    genre: str = "any"             # story type, see GENRES
    writer: str = "llama"          # "llama" (Cloudflare), or "lora" / "qlora": the fine-tuned models on the model server


def split_title(text: str, fallback: str):
    text = re.sub(r"^\s*(#+|\*\*)\s*", "", text.strip())
    first, _, rest = text.partition("\n")
    if rest.strip() and len(first.split()) <= 14:
        return first.strip(" #*\"'"), rest.strip()
    return fallback, text


def _creds(acct, token):
    acct = acct or os.environ.get("CF_ACCOUNT_ID")
    token = token or os.environ.get("CF_API_TOKEN")
    if not acct or not token:
        raise HTTPException(400, "Cloudflare Account ID and API token are missing. Add them in Settings (the gear icon).")
    return acct.strip(), token.strip()


TRANSLATE_MODEL = os.environ.get("CF_TRANSLATE_MODEL", "@cf/meta/m2m100-1.2b")
LANG_NAMES = {"ar": "arabic", "tr": "turkish", "fr": "french", "es": "spanish", "de": "german", "it": "italian", "pt": "portuguese",
              "ru": "russian", "ja": "japanese", "zh": "chinese", "hi": "hindi", "ko": "korean", "nl": "dutch", "pl": "polish", "id": "indonesian"}


def _translate_one(text, code, acct, token):
    url = f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/{TRANSLATE_MODEL}"
    head = {"Authorization": f"Bearer {token}"}
    for tgt, src in ((code, "en"), (LANG_NAMES.get(code, code), "english")):
        if time_left() < 5:
            raise BudgetExceeded()
        try:
            r = requests.post(url, headers=head, timeout=max(5, min(30, time_left())), json={"text": text, "source_lang": src, "target_lang": tgt})
        except requests.RequestException:
            continue
        if r.status_code == 200:
            out = (r.json().get("result") or {}).get("translated_text")
            usage.add("story", usage.text_cost(TRANSLATE_MODEL, len(text) / 4.0, len(out or "") / 3.0))
            if out:
                return out.strip()
    return None


TRANSLATE_LLM = os.environ.get("CF_TRANSLATE_LLM", "@cf/google/gemma-3-12b-it")   # Gemma 3 is trained on 140 languages incl. Arabic
LANG_FULL = {"ar": "Arabic", "tr": "Turkish", "fr": "French", "es": "Spanish", "de": "German", "it": "Italian", "pt": "Portuguese",
             "ru": "Russian", "ja": "Japanese", "zh": "Chinese", "hi": "Hindi", "ko": "Korean", "nl": "Dutch", "pl": "Polish", "id": "Indonesian"}


def _looks_ok(src, out, code):
    """A translation is rejected when it loops or is the wrong size."""
    if not out or not out.strip():
        return False
    cjk = code in NO_SPACES
    a = len(src.split()) if not cjk else len(src)
    t = out.split() if not cjk else list(out.replace(" ", ""))
    if not cjk and not (0.45 * a <= len(t) <= 2.2 * a + 4):
        return False
    tri = [tuple(t[i:i + 3]) for i in range(len(t) - 2)]
    if tri and (len(tri) - len(set(tri))) / len(tri) > 0.08:        # the same three words again and again
        return False
    _, removed, total = dedupe_story(out)
    return removed <= max(1, total * 0.1)


def _name_glossary(names, code, acct, token):
    """Asks the translator once how each character name is spelled in the target script, so every paragraph uses the same spelling."""
    if code not in sq.SCRIPTS or not names or not TRANSLATE_LLM:
        return {}
    try:
        raw = cloudflare([{"role": "system", "content": "Reply with ONLY a JSON object."},
                          {"role": "user", "content": f"Write each of these English first names in {LANG_FULL.get(code, code)} script, "
                           f"as a native speaker would spell them. Names: {', '.join(names)}. "
                           'Reply as {"English name": "spelling", ...}.'}], 200, acct, token, temp=0.1, model=TRANSLATE_LLM, rep=1.0)
        d = _json(raw)
        gl = {k: v.strip() for k, v in d.items() if k in names and isinstance(v, str) and re.search(sq.SCRIPTS[code], v)}
        return {k: (v, names[k]) for k, v in gl.items()}
    except Exception:
        return {}


def _translate_para(para, code, prev, acct, token, gloss=None):
    lang = LANG_FULL.get(code, code)
    gtxt = ("Spell the character names exactly like this: " + "; ".join(f"{k} = {v[0]}" for k, v in gloss.items()) + ". ") if gloss else ""
    for temp, rep in ((0.2, 1.05), (0.1, 1.15)):
        user = (f"Translate this paragraph of a children's story from English into {lang}. Use simple, natural, fluent {lang} that a child can follow. "
                "Translate every sentence once, add nothing, repeat nothing. " + gtxt + "Keep the names of the characters the same as in the previous paragraph. "
                "Reply with the translation only."
                + (f"\n\nPrevious paragraph (already translated, for names and style):\n{prev}" if prev else "")
                + f"\n\nParagraph to translate:\n{para}")
        try:
            out = cloudflare([{"role": "system", "content": f"You are a professional English to {lang} translator of children's books."},
                              {"role": "user", "content": user}], min(HARD_CAP, int(len(para.split()) * 6) + 120), acct, token,
                             temp=temp, model=TRANSLATE_LLM, rep=rep).strip()
        except HTTPException:
            return None
        if _looks_ok(para, out, code):
            return out
    return None


def _strip_label(t, code):
    """Removes a moral label the translator may have added, so we can put the standard one."""
    return re.sub(r"^\s*[\*\"«]*\s*(" + "|".join(re.escape(w) for w in sq.MORAL_WORDS) + r")[^:：\n]{0,12}[:：]\s*", "", t, flags=re.I).strip()


def translate(title, story, code, acct, token, sentence_only=False):
    """The story is written in English first (where the model is strong), then translated paragraph by paragraph by a model
    that was trained on Arabic and other languages. Returns (title, story, translator_name, glossary).
    The last paragraph (the moral) always gets the standard label of the language, for example العبرة:"""
    acct, token = _creds(acct, token)
    paras = sq.paragraphs(story)
    moral_en = None
    if paras and re.match(r"\s*moral", paras[-1], re.I):
        moral_en = re.sub(r"^\s*moral\s*[:：]\s*", "", paras.pop(), flags=re.I)
    use_llm = bool(TRANSLATE_LLM) and not sentence_only
    gloss = _name_glossary(sq.detect_names(story), code, acct, token) if use_llm else {}
    out, prev, used = [], "", set()
    for para in paras + ([moral_en] if moral_en else []):
        tr = _translate_para(para, code, prev, acct, token, gloss) if use_llm else None
        if tr:
            used.add("gemma")
        else:
            res = [_translate_one(x, code, acct, token) or x for x in sq.sentences(para)]
            tr = " ".join(res)
            used.add("m2m100")
        out.append(tr)
        prev = tr
    if moral_en:
        out[-1] = f"{sq.MORAL_LABEL.get(code, 'Moral')}: {_strip_label(out[-1], code)}"
    t_title = _translate_para(title, code, "", acct, token, gloss) if use_llm else None
    t_title = t_title or _translate_one(title, code, acct, token) or title
    return t_title.strip(), "\n\n".join(out), "+".join(sorted(used)), gloss


def judge_translation(text, code, acct, token):
    """A reader fluent in the language rates the translated story 1-5. None if the judge is unavailable."""
    if not TRANSLATE_LLM:
        return None
    try:
        d = _json(cloudflare([{"role": "system", "content": "You are a strict native-speaker editor. Reply with ONLY JSON: "
                               '{"score": <1 to 5>, "problem": "<10 words or fewer>"}. 5 = fluent, coherent story whose events follow in order, '
                               "no repeated sentences, no broken or foreign words. 3 or lower = confusing, repetitive or ungrammatical."},
                              {"role": "user", "content": f"Language: {LANG_FULL.get(code, code)}\n\n{text[:4500]}"}], 80, acct, token, temp=0.1, model=TRANSLATE_LLM, rep=1.0))
        return float(d.get("score"))
    except Exception:
        return None


import threading, time
_tl = threading.local()
ARABIC_MODE = os.environ.get("ARABIC_MODE", "hybrid")      # hybrid (default) | library (always nearest) | generate
LIBRARY_MAX_WORDS = int(os.environ.get("STORY_LIBRARY_MAX_WORDS", "220"))   # longer Arabic requests are generated, not taken from the library
BUDGET = int(os.environ.get("STORY_BUDGET_SECONDS", "150"))     # whole request, seconds
CALL_TIMEOUT = int(os.environ.get("CF_CALL_TIMEOUT", "60"))      # one AI call, seconds


class BudgetExceeded(HTTPException):
    def __init__(self):
        super().__init__(504, "Time budget used up")


def start_clock(seconds=None):
    _tl.deadline = time.time() + (seconds or BUDGET)
    _tl.start = time.time()


def time_left():
    return getattr(_tl, "deadline", time.time() + 1e6) - time.time()


def used_fraction():
    d = getattr(_tl, "deadline", None)
    if d is None:
        return 0.0
    st = _tl.start
    return (time.time() - st) / max(1.0, d - st)


def cloudflare(messages, max_tokens, acct, token, temp=0.7, model=None, rep=1.1, kind="story"):
    acct = acct or os.environ.get("CF_ACCOUNT_ID")
    token = token or os.environ.get("CF_API_TOKEN")
    if not acct or not token:
        raise HTTPException(400, "Cloudflare Account ID and API token are missing. Add them in Settings (the gear icon).")
    if not re.fullmatch(r"[0-9a-fA-F]{32}", acct.strip()):
        raise HTTPException(400, "The Cloudflare Account ID in Settings is not valid. It must be 32 letters and numbers, "
                                 "for example 023e105f4ecef8ad9ca31a8372d0c353. Copy it from dash.cloudflare.com (Workers & Pages, right side).")
    model = model or os.environ.get("CF_MODEL", "@cf/meta/llama-3.1-8b-instruct")
    url = f"https://api.cloudflare.com/client/v4/accounts/{acct.strip()}/ai/run/{model}"
    head = {"Authorization": f"Bearer {token.strip()}"}
    # Penalties stop the small model from looping on the same sentences in long stories.
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": temp, "top_p": 0.9,
            "repetition_penalty": rep, "frequency_penalty": 0.2, "presence_penalty": 0.1}
    left = time_left()
    if left < 5:
        raise BudgetExceeded()
    tmo = min(max(CALL_TIMEOUT, max_tokens / 18), left)      # a long story needs longer than a short answer: about 18 tokens per second
    r, last = None, None
    for attempt in range(4):                       # a dropped connection, 429 or 5xx is usually gone a moment later: try again
        try:
            r = requests.post(url, headers=head, timeout=min(tmo, max(5, time_left())), json=body)
            if r.status_code == 400:                # model rejected an extra setting: retry with the basics
                r = requests.post(url, headers=head, timeout=min(tmo, max(5, time_left())), json={"messages": messages, "max_tokens": max_tokens})
            if r.status_code != 429 and r.status_code < 500:
                break
            if "4006" in r.text or "neurons" in r.text.lower():   # today's free allowance is used up: trying again cannot help
                break
            last = f"Cloudflare returned {r.status_code}"
        except requests.Timeout:
            raise BudgetExceeded()
        except requests.RequestException as e:
            r, last = None, f"Could not reach Cloudflare: {e}"
        if attempt == 3 or time_left() < 8:
            break
        time.sleep(1.5 * (attempt + 1))
    if r is None:
        raise HTTPException(502, last or "Could not reach Cloudflare")
    if r.status_code != 200:
        if "neurons" in r.text.lower() or "4006" in r.text:
            usage.mark_exhausted()                      # Cloudflare says today's free allowance is used up
        if "neurons" in r.text.lower() or "4006" in r.text:
            raise HTTPException(429, "Today's free Cloudflare allowance (10,000 neurons) is used up. It comes back at 03:00 Istanbul time "
                                     "(midnight UTC). Saved stories, pictures and voices still work. (Cloudflare code 4006)")
        raise HTTPException(502, f"Cloudflare returned {r.status_code}: {r.text[:300]}")
    res = r.json().get("result") or {}
    out = res.get("response") or (res.get("choices") or [{}])[0].get("message", {}).get("content")
    try:                                            # the meter: what this request cost of today's free allowance (Cloudflare's own token count when it gives one)
        u = res.get("usage") or {}
        t_in = u.get("prompt_tokens") or sum(len(str(m.get("content", ""))) for m in messages) / 4.0
        t_out = u.get("completion_tokens") or len(out if isinstance(out, str) else json.dumps(out)) / 4.0
        usage.add(kind, usage.text_cost(model, t_in, t_out))
    except Exception:
        pass
    if not out:
        raise HTTPException(502, "Cloudflare returned an empty answer.")
    return out                                      # note: when the answer is clean JSON, Cloudflare may hand it over already unpacked (a dict or list)


_eval = {}


_eval_lock = threading.Lock()


def _evaluator():
    with _eval_lock:                              # /compare measures stories in several threads: load the evaluator only once
        return _evaluator_unlocked()


def _evaluator_unlocked():
    if "e" not in _eval:
        from story_metrics import StoryEvaluator
        def has(m):
            try:
                __import__(m); return True
            except Exception:
                return False
        _eval["e"] = StoryEvaluator(embedder="auto" if has("sentence_transformers") else None,
                                    toxicity_scorer="auto" if has("detoxify") else None)
    return _eval["e"]


SENT_SPLIT = re.compile(r"(?<=[.!?\u061f\u3002\uff01\uff1f\u0964])\s+")


def _key(t):
    return re.sub(r"[\W_]+", " ", t.lower()).strip()


def dedupe_story(text):
    """Removes sentences that repeat an earlier sentence (exactly, or sharing 80% of their words).
    Returns (clean_text, removed_count, total_sentences)."""
    seen, seen_sets, removed, total, paras = set(), [], 0, 0, []
    for para in re.split(r"\n\s*\n", text.strip()):
        keep = []
        for sent in SENT_SPLIT.split(para.strip()):
            if not sent.strip():
                continue
            total += 1
            k = _key(sent)
            ws = set(k.split())
            dup = k in seen
            if not dup and len(ws) >= 4:
                dup = any(len(ws & o) / max(len(ws | o), 1) >= 0.8 for o in seen_sets)
            if dup:
                removed += 1
                continue
            seen.add(k)
            if len(ws) >= 4:
                seen_sets.append(ws)
            keep.append(sent.strip())
        if keep:
            paras.append(" ".join(keep))
    return "\n\n".join(paras), removed, total


def _json(raw):
    return json.loads(re.search(r"\{.*\}", raw, re.S).group(0))


def plan_story(idea, n, tone, acct, token, audience="child"):
    """Step 1: a plan with one chain of cause and effect, so every part of the story belongs to the same story."""
    beats = max(5, min(20, round((n or 350) / 70)))
    who = AUDIENCE_STYLE.get(audience, AUDIENCE_STYLE["child"])[0]
    msgs = [{"role": "system", "content": f"You plan clear stories for {who}. Reply with ONLY valid JSON, no other text."},
            {"role": "user", "content": (
                f"Story idea: {idea}\nTone: {tone}\n\nPlan ONE story with a single main character and one goal. Reply with JSON of this shape:\n"
                '{"title": "...", "characters": "main character name and one trait; any helper names", "setting": "where and when", '
                '"goal": "what the main character wants", "beats": ["...", "..."], "moral": "one clear lesson or piece of advice"}\n'
                f"Rules for beats: exactly {beats} short sentences in time order. Beat 1 introduces the character, place and goal (the beginning). "
                "Each middle beat is a direct RESULT of the beat before it (use because, so, then, but). One middle beat is a funny moment. "
                "One beat is a sweet kind moment. The second-to-last beat solves the problem. The last beat is the happy ending. "
                "The moral must come from what happened in the story. Keep the same names in every beat.")}]
    for _ in range(2):
        try:
            d = _json(cloudflare(msgs, 700, acct, token, temp=0.4))
            if isinstance(d.get("beats"), list) and len(d["beats"]) >= 4:
                return d
        except HTTPException:
            raise
        except Exception:
            pass
    return None


def write_story(req, lang, tone, n, max_tokens, acct, token):
    """Plan first, then write the story section by section from the plan. Returns (text, None)."""
    n = n or 350
    plan = plan_story(req.idea, n, tone, acct, token, getattr(req, 'audience', 'child'))
    if not plan:                                    # the plan failed twice: write in one go
        user = (f"Write a story about: {req.idea}\nWrite the whole story, including the title, in {lang}. Tone: {tone}\n"
                f"Length: at least {n} words and no more than {n + slack(n)} words; do not stop early. Beginning, middle and end; each event must cause the next; end with a line 'Moral: ...'.")
        return cloudflare([{"role": "system", "content": system_for(getattr(req, "audience", "child"))}, {"role": "user", "content": user}], max_tokens, acct, token), None
    beats = [str(b) for b in plan["beats"]]
    secs = max(1, min(max(1, len(beats) // 2), round(n / 120)))
    per = -(-len(beats) // secs)
    groups = [beats[i:i + per] for i in range(0, len(beats), per)]
    each0 = max(70, n // len(groups))
    bible = (f"Title: {plan.get('title', req.idea)}\nCharacters: {plan.get('characters', '')}\nSetting: {plan.get('setting', '')}\n"
             f"Goal: {plan.get('goal', '')}\nAll events in order:\n" + "\n".join(f"{i + 1}. {b}" for i, b in enumerate(beats)))
    out, start = "", 0
    for gi, grp in enumerate(groups):
        last = gi == len(groups) - 1
        done = len(out.split())
        each = max(60, int((n - done) / (len(groups) - gi)))          # aim at what is still missing, so short sections are made up for later
        nums = f"{start + 1}" if len(grp) == 1 else f"{start + 1} to {start + len(grp)}"
        so_far = out[-2500:] if out else "(this is the very first paragraph)"
        user = (f"{bible}\n\nStory written so far:\n{so_far}\n\n"
                f"Now write ONLY events {nums} of the list. Length: between {int(each * 0.9)} and {int(each * 1.2)} words, no fewer. Write in {lang}, tone: {tone}. "
                + ("Begin with a calm opening that introduces the character and the place. " if gi == 0 else
                   "Start with a connecting phrase (for example: Because of this, The next morning, Soon, But) and continue exactly from the last sentence above. ")
                + "Use the same character names. Do not repeat anything already written and do not jump ahead to later events. "
                + ("This is the END of the story: finish the problem warmly, then add a final separate paragraph that starts with 'Moral:' and states this lesson in one sentence: "
                   f"{plan.get('moral', '')}. " if last else "Do not end the story yet. ")
                + "Write the story text only, no title, no numbers, no notes.")
        piece = cloudflare([{"role": "system", "content": system_for(getattr(req, "audience", "child"))}, {"role": "user", "content": user}],
                           min(HARD_CAP, int(each * 1.7 * 1.5) + 120), acct, token)
        piece = re.sub(r"^\s*(Title|Events?)\b.*\n", "", piece.strip(), flags=re.I)
        out += ("\n\n" if out else "") + piece.strip()
        start += len(grp)
    return str(plan.get("title") or req.idea) + "\n\n" + out, None


def flow_check(idea, story, acct, token):
    """A second reader: does the story flow, and does it stay on the requested topic? Returns (flow 1-5, problem, on_topic 1-5 or None)."""
    try:
        d = _json(cloudflare([{"role": "system", "content": "You are a strict story editor. Reply with ONLY JSON: "
                               '{"score": <1 to 5>, "problem": "<the biggest flow problem in 15 words or fewer, or none>", "on_topic": <1 to 5>}. '
                               "score: 5 = one clear story where every paragraph follows from the one before and the end has a lesson; "
                               "3 or lower = parts feel disconnected, names change, events jump, or there is no lesson. "
                               "on_topic: 5 = the story is clearly about the requested idea from start to finish; 3 or lower = it drifts to other themes, "
                               "other seasons, other characters or things the request did not ask for."},
                              {"role": "user", "content": f"Request: {idea}\n\nStory:\n{story[:4500]}"}], 100, acct, token, temp=0.2))
        ot = d.get("on_topic")
        return float(d.get("score", 0)), str(d.get("problem", ""))[:140], (None if ot is None else float(ot))
    except Exception:
        return None, "", None


def soften_story(story, aud, acct, token):
    """Rewrite sentences that use a word that does not suit the audience (knife, blood, stupid, ...), then delete what is still left."""
    bad = asafe.unsuitable_words(story, aud)
    if not bad:
        return story
    ss = sq.sentences(story)
    hit = [x for x in ss if asafe.unsuitable_words(x, aud)][:12]
    who = AUDIENCE_STYLE.get(aud, AUDIENCE_STYLE["child"])[0]
    if hit and used_fraction() < 0.8:
        listing = "\n".join(f"{i + 1}. {x}" for i, x in enumerate(hit))
        try:
            out = cloudflare([{"role": "system", "content": "You are a careful children's editor."},
                              {"role": "user", "content": f"Rewrite each numbered sentence for {who}: gentle, friendly words only. Never use these words or anything like them: {', '.join(bad)}. "
                               "Keep the same names and the same place in the story, but make the event harmless. Reply with the same numbers, one sentence per line, nothing else.\n\n" + listing}],
                             min(HARD_CAP, 100 * len(hit) + 200), acct, token, temp=0.3)
        except HTTPException:
            out = ""
        for line in out.splitlines():
            m = re.match(r"\s*(\d+)[.)]\s*(.+)", line)
            if m and 1 <= int(m.group(1)) <= len(hit):
                old, new = hit[int(m.group(1)) - 1], m.group(2).strip()
                if not asafe.unsuitable_words(new, aud) and 3 <= len(new.split()) <= 2 * len(old.split()) + 6:
                    story = story.replace(old, new, 1)
    for x in sq.sentences(story):                      # whatever is still unsuitable is removed, never shown
        if asafe.unsuitable_words(x, aud) and story.count(x) and len(sq.sentences(story)) > 6:
            story = story.replace(x, "", 1)
    return re.sub(r"[ \t]{2,}", " ", re.sub(r"\n{3,}", "\n\n", story)).strip()


# ----- clear sentences for the audience (Sheang & Saggion 2021: control syntax, not only vocabulary) -----
SENT_LIMIT = {"preschool": (8, 10), "child": (12, 16), "preteen": (16, 22), "teen": (22, 30)}   # (average, longest allowed)


def clarity(story, aud):
    """Sentence length facts for the story, and whether they fit the audience."""
    ss = [x for x in sq.sentences(story) if x.strip()]
    lens = [len(x.split()) for x in ss] or [0]
    avg_lim, max_lim = SENT_LIMIT.get(aud, (99, 99))
    avg = sum(lens) / len(lens)
    longs = [x for x in ss if len(x.split()) > max_lim]
    mids = sorted([x for x in ss if avg_lim + 2 < len(x.split()) <= max_lim], key=lambda x: -len(x.split()))
    return {"avg_sentence_words": round(avg, 1), "longest_sentence_words": max(lens), "long_sentences": len(longs),
            "long_sentence_pct": round(100.0 * len(longs) / max(1, len(ss)), 1), "limit_avg": avg_lim, "limit_max": max_lim,
            "clear_ok": avg <= avg_lim and len(longs) <= max(1, len(ss) // 10), "_long": longs, "_mid": mids}


def _hard_words(sentence):
    """Words a child is unlikely to know (not on the easy-word list). Names and capitalised words are ignored."""
    import story_metrics as sm
    easy = sm._load_easy_words()
    if not easy:
        return []
    return [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'\u2019]*", sentence)[1:] if w[0].islower() and not sm._is_familiar(w, easy)]


def simplify_hard_words(story, aud, acct, token):
    """Rewrite the sentences with the most hard words so a child of this audience can read them."""
    if aud not in ("preschool", "child", "preteen"):
        return story
    ss = sq.sentences(story)
    scored = sorted([(len(_hard_words(x)), x) for x in ss], key=lambda t: -t[0])
    need = 2 if aud == "preteen" else 1
    hit = [x for n_, x in scored if n_ >= need][:24]
    if not hit:
        return story
    who = AUDIENCE_STYLE.get(aud, AUDIENCE_STYLE["child"])[0]
    listing = "\n".join(f"{i + 1}. {x}" for i, x in enumerate(hit))
    words = sorted({w for x in hit for w in _hard_words(x)})[:40]
    try:
        out = cloudflare([{"role": "system", "content": "You are a careful children's editor. You only replace hard words with easy ones."},
                          {"role": "user", "content": f"Rewrite each numbered sentence for {who}. Replace hard words (for example: {', '.join(words)}) with simple everyday words a young child knows. "
                           "Keep the same meaning, the same names and about the same length. Short sentences. Do not add anything new. "
                           f"Reply with the same numbers, one rewritten sentence per line, nothing else.\n\n{listing}"}],
                         min(HARD_CAP, 90 * len(hit) + 200), acct, token, temp=0.3)
    except HTTPException:
        return story
    for line in out.splitlines():
        m = re.match(r"\s*(\d+)[.)]\s*(.+)", line)
        if not m or not 1 <= int(m.group(1)) <= len(hit):
            continue
        old, new = hit[int(m.group(1)) - 1], m.group(2).strip()
        if new[-1] not in ".!?":
            new += "."
        if len(_hard_words(new)) < len(_hard_words(old)) and 0.6 * len(old.split()) <= len(new.split()) <= 1.4 * len(old.split()) \
                and not asafe.unsuitable_words(new, aud):
            story = story.replace(old, new, 1)
    return story


def simplify_long_sentences(story, aud, acct, token):
    """Rewrite only the too-long sentences as two or more short, clear ones (same meaning, same names)."""
    c = clarity(story, aud)
    longs = (sorted(c["_long"], key=lambda x: -len(x.split())) + (c["_mid"] if c["avg_sentence_words"] > c["limit_avg"] else []))[:24]
    if not longs:
        return story
    who = AUDIENCE_STYLE.get(aud, AUDIENCE_STYLE["child"])[0]
    listing = "\n".join(f"{i + 1}. {x}" for i, x in enumerate(longs))
    try:
        out = cloudflare([{"role": "system", "content": "You are a careful children's editor. You only simplify sentences."},
                          {"role": "user", "content": f"Rewrite each numbered sentence for {who} as one or more SHORT, clear sentences of at most {c['limit_max'] - 4} words each. "
                           "Keep the same meaning, the same names and the same events. Use simple everyday words. Do not add anything new. "
                           f"Reply with the same numbers, one rewritten item per line, and nothing else.\n\n{listing}"}],
                         min(HARD_CAP, 120 * len(longs) + 200), acct, token, temp=0.3)
    except HTTPException:
        return story
    new = {}
    for line in out.splitlines():
        m = re.match(r"\s*(\d+)[.)]\s*(.+)", line)
        if m and 1 <= int(m.group(1)) <= len(longs):
            new[int(m.group(1)) - 1] = m.group(2).strip()
    for i, old in enumerate(longs):
        rep = new.get(i)
        if not rep or len(rep.split()) < 0.7 * len(old.split()) or len(rep.split()) > 1.3 * len(old.split()):
            continue                                  # a bad rewrite is ignored; the original stays
        if rep[-1] not in ".!?":
            rep += "."
        story = story.replace(old, rep, 1)
    return story


LEN_SLACK_MAX = int(os.environ.get("STORY_LENGTH_SLACK", "15"))


def slack(n):
    """How many words above the request are allowed: 5 percent, but at least 10 and at most 15 (300 -> 315, 500 -> 515, 1000 -> 1015)."""
    return min(LEN_SLACK_MAX, max(10, round(0.05 * n)))


def _wc(paras):
    return len(" ".join(paras).split())


def _sent_score(sent, in_new):
    """Lower = safer to delete: not dialogue, mentions few names, belongs to the newly added paragraph."""
    quote = any(q in sent for q in ('"', "\u201c", "\u00ab", "\u201d"))
    names = len(re.findall(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]+", sent))
    return (0 if in_new else 1, 1 if quote else 0, names, -len(sent.split()))


def trim_to_window(story, lo, hi, prefer=None):
    """Too long: delete whole, minor sentences (descriptive ones from the newly added paragraph first) until the story has at most
    hi words, never going below lo, never touching the first sentence of a paragraph, the ending or the moral."""
    paras = sq.paragraphs(story)
    for _ in range(60):
        total = _wc(paras)
        if total <= hi or len(paras) < 4:
            break
        idxs = set(range(1, len(paras) - 2))
        if prefer is not None and 0 < prefer < len(paras) - 1:
            idxs.add(prefer)
        cands = []
        for pi in sorted(idxs):
            ss = sq.sentences(paras[pi])
            for si in range(1, len(ss)):
                nt = total - len(ss[si].split())
                if nt < lo:
                    continue
                cands.append(((0 if nt <= hi else 1,) + _sent_score(ss[si], pi == prefer), pi, si))
        if not cands:
            break
        _, pi, si = min(cands)
        ss = sq.sentences(paras[pi])
        del ss[si]
        paras[pi] = " ".join(ss)
    return "\n\n".join(paras)


def extend_story(title, story, need, acct, token, audience="child"):
    """The story is too short: ask for ONE more middle paragraph that adds detail and insert it before the ending.
    Returns (new story, index of the added paragraph) or None."""
    paras = sq.paragraphs(story)
    if len(paras) < 3:
        return None
    want = max(40, min(need, 400))
    parts = 2 if want > 200 else 1
    add = cloudflare([{"role": "system", "content": system_for(audience)},
                      {"role": "user", "content": f"{title}\n\n{story}\n\nWrite {'TWO new paragraphs' if parts == 2 else 'ONE new paragraph'} of about {want} words in total that fit into the MIDDLE of this story: "
                       "more detail about what the characters see, say and feel in the middle of the plot, using the same names. Do not change the ending and do not add a moral. "
                       "Reply with the new text only, paragraphs separated by a blank line."}],
                     min(HARD_CAP, int(want * 1.7 * 1.5) + 100), acct, token, temp=0.6).strip()
    add = re.sub(r"^\s*(Title|Paragraph)\b.*\n", "", add, flags=re.I).strip()
    add = re.sub(r"\n\s*\n+", "\n\n", add)
    if not add or len(add.split()) < 20 or add[:60] in story:
        return None
    if audience in SENT_LIMIT:
        add = simplify_long_sentences(simplify_hard_words(add, audience, acct, token), audience, acct, token)
    cut = max(1, len(paras) - 2)                      # before the last two paragraphs (the ending and the moral)
    return "\n\n".join(paras[:cut] + [add] + paras[cut:]), cut


def fit_length(title, story, n, acct, token, audience="child"):
    """Make the story have between n and n + slack(n) words: add a paragraph when short, trim minor sentences when long."""
    lo, hi = n, n + slack(n)
    prefer = None
    _tl.len_note = ""                                    # why the story stayed short, when it does: "time", "allowance", "service" or "model"
    for _ in range(min(12, max(5, n // 120))):
        w = len(story.split())
        if lo <= w <= hi:
            break
        if w < lo:
            if used_fraction() > 0.95:
                _tl.len_note = "time"
                break
            try:
                r = extend_story(title, story, lo - w + slack(n) // 2, acct, token, audience)
            except HTTPException as e:
                d = str(e.detail).lower()
                _tl.len_note = "allowance" if ("neuron" in d or "4006" in d or "allocation" in d) else "time" if e.status_code == 504 else "service"
                break
            if r is None:
                _tl.len_note = "model"
                break
            before = len(story.split())
            story, prefer = r
            story, _, _ = dedupe_story(story)            # an added paragraph must not repeat what is already told
            if len(story.split()) <= before:
                _tl.len_note = "model"
                break                                    # nothing new was added: stop instead of looping
        story = trim_to_window(story, lo, hi, prefer)
    return story


LEN_WHY = {"time": "Cloudflare answered slowly, so the time for this story ran out before the last words were added",
           "allowance": "today's free Cloudflare allowance is used up (it starts again at 03:00 Istanbul time)",
           "service": "a request to Cloudflare failed while the last words were being added",
           "model": "the language model did not add usable text"}


def rescue_length(title, story, n, acct, token, audience="child"):
    """The asked length is a promise. When the finished story is still shorter than asked (the time for the story ran out, or one request
    failed), the length ALONE gets a fresh 75 seconds. Returns (story, reason): reason is "" when the story now has n words or more."""
    reason = ""
    start_clock(75)
    for _ in range(2):
        if len(story.split()) >= n or time_left() < 12:
            break
        try:
            story = fit_length(title, story, n, acct, token, audience)
        except Exception:
            _tl.len_note = "service"
        reason = getattr(_tl, "len_note", "") or reason
        if reason == "allowance":
            break
    return story, ("" if len(story.split()) >= n else (reason or "time"))


def improve_flow(title, story, problem, acct, token, n, audience="child"):
    """One repair pass when the editor finds a flow problem."""
    try:
        text = cloudflare([{"role": "system", "content": system_for(audience)},
                           {"role": "user", "content": f"Here is a story. An editor found this problem: {problem}\n\n{title}\n\n{story}\n\n"
                            "Rewrite it with the same character names and the same events in the same order, fixing the problem: every paragraph must follow from the "
                            "one before with connecting words, and the last paragraph must start with 'Moral:'. Keep about the same length. Reply with the story only, no title."}],
                          min(HARD_CAP, int(n * 1.7 * 1.4) + 150), acct, token, temp=0.5)
        return text.strip()
    except HTTPException:
        return None


def ensure_moral(story, acct, token):
    last = story.strip().split("\n")[-1]
    if sq.has_moral(story) or re.match(r"\s*(\*\*)?(moral|the moral|lesson)", last, re.I):
        return story, True
    try:
        m = cloudflare([{"role": "system", "content": "Reply with ONE short sentence only."},
                        {"role": "user", "content": f"Story:\n{story[-2500:]}\n\nWrite the moral or lesson of this story as one sentence that starts with 'Moral:'."}], 60, acct, token, temp=0.4).strip().split("\n")[0]
        if not m.lower().startswith("moral"):
            m = "Moral: " + m
        return story.rstrip() + "\n\n" + m, True
    except HTTPException:
        return story, False


def multi_metrics(story, idea, target, language, llm, removed, total, audience="child"):
    """Metrics that work in every language (no English word lists): length, repetition, sentence length,
    a language-model relevance score (1 to 5) and the age-based safety scores. Reading grade level is English-only."""
    from audience_safety import audience_scores
    cjk = language in NO_SPACES
    toks = list(re.sub(r"\s+", "", story)) if cjk else re.findall(r"\w+", story.lower())
    words = len(toks) if cjk else len(story.split())
    tri = [tuple(toks[i:i + 3]) for i in range(len(toks) - 2)]
    rep = round(100 * (len(tri) - len(set(tri))) / len(tri), 2) if tri else 0.0
    sents = [x for x in SENT_SPLIT.split(story) if x.strip()]
    avg_sent = round(len(toks) / max(len(sents), 1), 1)
    dev = None if (not target or cjk) else round(100 * (words - target) / target, 1)
    m0 = {"safety": {"blocked_terms": [], "review_terms": [], "profanity": {"count": 0}, "toxicity": {}},
          "readability": {"estimated_grade_level": None}}
    aud = audience_scores(m0, idea, story, *(tuple(llm[:2]) if llm else (None, "")))
    mat = aud.pop("_maturity")
    rel = llm[2] if llm and len(llm) > 2 else None
    return {"mode": "multilingual", "language": language, "word_count": words, "unit": "characters" if cjk else "words",
            "target_words": target, "deviation_pct": dev, "within_tolerance": None if dev is None else abs(dev) <= 10,
            "avg_sentence_words": avg_sent, "repeated_trigrams_pct": rep, "repetition_ok": rep <= 8 and removed <= max(2, total * 0.05),
            "repeated_sentences_removed": removed, "sentences": total,
            "relevance_llm": rel, "relevance_ok": None if rel is None else rel >= 3.5,
            "safe": mat["min_age"] <= 12, "audiences": aud, "maturity": mat, "age_fit": _age_fit(story, audience, language, idea)}


def story_metrics(story, idea, target, language, llm=None, removed=0, total=0, audience="child"):
    """The same metrics module that scored the LoRA and QLoRA test stories. Readability is English-only."""
    from audience_safety import audience_scores
    words = len(story.split())
    age_arg = tuple(llm[:2]) if llm else (None, "")
    if language != "en":
        return multi_metrics(story, idea, target, language, llm, removed, total, audience)
    try:
        m = _evaluator().evaluate(story, idea, target_words=target or max(words, 1), target_age_max=READ_AGE.get(audience, 9))
    except Exception as e:                      # metrics must never break story generation
        return {"skipped": f"Metrics unavailable: {e}", "word_count": words, "safe": True}
    rd, co, sem = m["readability"], m["coherence"]["lexical"], m["coherence"]["semantic"]
    aud = audience_scores(m, idea, story, *age_arg)
    mat = aud.pop("_maturity")
    return {"word_count": m["length"]["word_count"], "target_words": target, "deviation_pct": m["length"]["deviation_pct"],
            "within_tolerance": m["length"]["within_tolerance"], "grade": rd["estimated_grade_level"], "flesch": rd["flesch_reading_ease"],
            "unfamiliar_pct": rd["dale_chall_pct_difficult_words"],
            "age_ok": rd["grade_ok"] if audience in ("teen", "adult") else rd["suitable_for_target_age"],   # the easy-word list is for children only
            "repeated_trigrams_pct": round(co["repeated_trigram_ratio"] * 100, 2), "repetition_ok": co["repetition_ok"],
            "relevance": sem.get("relevance_score") if sem.get("available") else None, "relevance_ok": sem.get("relevance_ok"),
            "relevance_kw": None if sem.get("available") else keyword_relevance(idea, story),
            "safe": m["safety"]["is_safe"], "safety_reasons": m["safety"]["reasons"], "toxicity": m["safety"]["toxicity"].get("overall_max") if m["safety"]["toxicity"].get("available") else None,
            "audiences": aud, "maturity": mat, "repeated_sentences_removed": removed, "sentences": total,
            "relevance_llm": llm[2] if llm and len(llm) > 2 else None, "age_fit": _age_fit(story, audience, "en", idea, m),
            "age_fit_all": _age_fit_all(story, idea, m)}


def _age_fit(story, audience, language, idea, m=None):
    """How well the story suits the reading level of the chosen age (age_fit.py). Never breaks story generation.
    With m (the story report), it uses the same grade level and unfamiliar-word share as the report."""
    try:
        import age_fit
        return age_fit.from_metrics(story, audience, idea, m) if m is not None else age_fit.age_fit(story, audience, language, idea)
    except Exception as e:
        return {"error": str(e)}


def _age_fit_all(story, idea, m):
    try:
        import age_fit
        return {a[0]: age_fit.from_metrics(story, a[0], idea, m)["score"] for a in age_fit.AGES}
    except Exception:
        return None


def with_genre(req, rating):
    """A story of a locked type (spooky, romance, horror) is never shown as safe for readers younger than the type allows."""
    g = GENRES.get(getattr(req, "genre", "any") or "any")
    if not g or g[1] <= 3:
        return rating
    if rating and rating[0] and int(rating[0]) >= g[1]:
        return rating
    rel = rating[2] if rating and len(rating) > 2 else None
    return (g[1], g[0].split(" (")[0].lower() + " story type", rel)


def keyword_relevance(idea, story):
    """Share of the content words of the idea that appear in the story (a simple stand-in when sentence-transformers is missing)."""
    stop = {"a", "an", "the", "of", "to", "in", "on", "for", "with", "and", "or", "at", "who", "that", "is", "are", "was", "his", "her",
            "their", "about", "story", "from", "into", "by", "as", "it", "its", "be", "this", "these", "those", "very", "some", "one", "two"}
    stem = lambda w: re.sub(r"(ing|ed|es|s)$", "", w) if len(w) > 4 else w
    words = {stem(w) for w in re.findall(r"[a-z]+", (idea or "").lower()) if w not in stop and len(w) > 2}
    if not words:
        return None
    have = {stem(w) for w in re.findall(r"[a-z]+", (story or "").lower())}
    return round(sum(1 for w in words if w in have) / len(words), 3)


def age_rating(idea, story, acct, token):
    """Asks the language model for the youngest age the idea and story suit. Returns (age, reason, relevance 1-5) or None if it fails."""
    try:
        msgs = [{"role": "system", "content": "You are a strict children's media content rater. Given a story request and the story, "
                 "decide the youngest age (an integer from 3 to 18) the content is suitable for. Romance, kissing, dating or love between adults is 10 or more; "
                 "sexual or explicitly adult content, or any request marked 18+ or adult, is 18; alcohol, drugs or graphic violence is 13 or more; "
                 "plain friendship, animals and family are 3. Judge the REQUEST as well as the text. Reply with ONLY JSON: "
                 "{\"min_age\": <integer>, \"reason\": \"<six words or fewer>\", \"relevance\": <1 to 5, how well the story follows the request>}"},
                {"role": "user", "content": f"Request: {idea}\n\nStory:\n{story[:3000]}"}]
        raw = cloudflare(msgs, 100, acct, token)
        d = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
        age = max(3, min(18, int(d["min_age"])))
        rel = d.get("relevance")
        rel = max(1.0, min(5.0, float(rel))) if rel is not None else None
        return age, str(d.get("reason", ""))[:60], rel
    except Exception:
        return None


def logic_rating(story, acct, token):
    """Asks the language model how logical the story is: do events follow each other, cause and effect, no contradictions.
    Returns (percent 0-100, number of problems found, short reason) or None if it fails. It is an AI judge's estimate, not an exact measure."""
    try:
        msgs = [{"role": "system", "content": "You check the LOGIC and ORDER OF EVENTS of a children's story. Read it and count the logic problems: "
                 "(1) a contradiction with something said earlier, (2) an event that does not follow from the one before, "
                 "(3) a person, animal or object that appears or changes with no reason, (4) something impossible that the story does not treat as magic, "
                 "(5) an ending that does not match the story. Be strict and count real problems only. "
                 "Then give a logic score from 0 to 100 (100 = every event follows clearly from the last, with no problem). "
                 "Reply with ONLY JSON: {\"problems\": <integer>, \"score\": <0 to 100>, \"reason\": \"<ten words or fewer>\"}"},
                {"role": "user", "content": f"Story:\n{story[:9000]}"}]
        raw = cloudflare(msgs, 120, acct, token)
        d = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
        problems = max(0, min(30, int(d.get("problems", 0))))
        score = max(0.0, min(100.0, float(d["score"])))
        pct = min(score, 100.0 - 8.0 * problems)          # every problem the judge names takes points off, so the score cannot be generous
        return round(max(0.0, pct), 0), problems, str(d.get("reason", ""))[:80]
    except Exception:
        return None


EMOTIONS = ["neutral", "happy", "excited", "sad", "angry", "scared", "curious", "gentle", "whisper"]
HAPPY = re.compile(r"laugh|smil|giggl|hooray|yay|joy|happy|cheer|danc|fun\b|hug|love", re.I)
SAD = re.compile(r"\bcr(y|ied|ies)\b|tear|sad|lonely|miss(ed)?\b|sorry|lost|alone", re.I)
ANGRY = re.compile(r"angry|shout|yell|mad\b|grumpy|furious", re.I)
SCARED = re.compile(r"scared|afraid|shiver|tremb|dark|noise|frighten", re.I)


def heuristic(sentence):
    if "!" in sentence:
        return "excited" if not SAD.search(sentence) else "sad"
    for rx, e in ((ANGRY, "angry"), (SCARED, "scared"), (SAD, "sad"), (HAPPY, "happy")):
        if rx.search(sentence):
            return e
    return "curious" if "?" in sentence else "neutral"


class MeasureRequest(BaseModel):
    story: str = Field(..., min_length=20, max_length=30000)
    idea: str = Field("", max_length=500)
    audience: str = "child"


@router.post("/story/measure")
def measure(req: MeasureRequest):
    """Live metrics for a story that was not written now (the saved LoRA and QLoRA stories): the same report as a new story,
    with the age fit for every age. No language model is called, so it uses none of the Cloudflare allowance."""
    aud = req.audience if req.audience in AUDIENCE_STYLE else "child"
    m = story_metrics(req.story, req.idea, None, "en", None, 0, 0, aud)
    m["audience"] = aud
    m["target_words"], m["deviation_pct"], m["within_tolerance"] = None, None, None     # nobody asked for a length
    return m


class QuestionsRequest(BaseModel):
    story: str = Field(..., min_length=40, max_length=30000)
    audience: str = "child"
    language: str = "en"
    mode: str = "quiz"             # quiz: questions about the story; riddle: riddles about things in the story


@router.post("/story/questions")
def questions(req: QuestionsRequest, x_cf_account: Optional[str] = Header(None), x_cf_token: Optional[str] = Header(None)):
    """Two or three questions about the story with short answers, for a parent to ask after reading (requested by mothers in the user study).
    Young children get simple recall questions; older readers get one recall, one feeling and one 'what would you do' question."""
    aud = req.audience if req.audience in AUDIENCE_STYLE else "child"
    who = AUDIENCE_STYLE[aud][0]
    lang = LANGUAGES.get(req.language, "English")
    riddle = req.mode == "riddle"
    kind = ("riddles: each riddle describes a character, animal or object from the story in two or three short clues without naming it, "
            "and the answer is its name in one to three words" if riddle else
            "very simple questions about what happened, who and where, answered in a few words" if aud in ("preschool", "child")
            else "one question about what happened, one about a character's feelings and one about why something happened")
    msg = [{"role": "system", "content": "You help parents talk with their children about a story they have just read. Reply with JSON only."},
           {"role": "user", "content": f"Story:\n{req.story[:6000]}\n\nWrite {2 if aud == 'preschool' else 3} questions for {who}: {kind}. "
                                       f"Each answer must come from the story and be at most 8 words. For each one also write two wrong but believable answer choices "
                                       f"of the same length, also from the story world. Write everything in {lang}. "
                                       'Reply as JSON: {"questions": [{"q": "...", "a": "the right answer", "wrong": ["...", "..."]}]}'}]
    start_clock(40)
    try:
        raw = cloudflare(msg, 500, x_cf_account, x_cf_token, temp=0.3, kind="other")
        d = raw if isinstance(raw, dict) else _json(raw)
        qs = []
        for x in d.get("questions", []):
            if not (isinstance(x, dict) and x.get("q") and x.get("a")):
                continue
            a = str(x["a"]).strip()[:120]
            wrong = [str(w).strip()[:120] for w in (x.get("wrong") or []) if str(w).strip() and str(w).strip().lower() != a.lower()][:2]
            qs.append({"q": str(x["q"]).strip()[:240], "a": a, "choices": [a] + wrong})
    except HTTPException as e:
        if e.status_code == 429 or "neurons" in str(e.detail).lower():   # no AI allowance left today: use the questions made without AI
            import offline_quiz
            qs = offline_quiz.make(req.story, req.mode, req.language, 2 if aud == "preschool" else 3)
            if qs:
                return {"questions": qs, "audience": aud, "mode": "riddle" if riddle else "quiz", "offline": True,
                        "note": "Simple questions made without AI: today's free Cloudflare allowance is used up (back at 03:00)."}
        raise
    except Exception:
        raise HTTPException(502, "Could not write the questions. Try again.")
    if not qs:
        raise HTTPException(502, "Could not write the questions. Try again.")
    bad = asafe.unsuitable_words(" ".join(x["q"] + " " + " ".join(x["choices"]) for x in qs), aud)
    if bad:
        raise HTTPException(422, "The questions used words that do not suit this audience. Try again.")
    return {"questions": qs[:3], "audience": aud, "mode": "riddle" if riddle else "quiz"}


@router.get("/story/genres")
def genres():
    return {k: {"label": v[0], "min_age": v[1]} for k, v in GENRES.items()}


class EmotionRequest(BaseModel):
    sentences: list[str] = Field(..., min_length=1, max_length=400)
    language: str = "en"


@router.post("/emotions")
def emotions(req: EmotionRequest, x_cf_account: Optional[str] = Header(None), x_cf_token: Optional[str] = Header(None)):
    """One emotion per sentence, so the narrator can sound happy, sad, angry or scared at the right places."""
    sents = req.sentences
    out = [heuristic(x) for x in sents]
    start_clock(30)                              # threads are reused: never inherit an old, expired time budget
    try:
        numbered = "\n".join(f"{i + 1}. {x}" for i, x in enumerate(sents))
        msgs = [{"role": "system", "content": "You label the emotion a storyteller should use for each sentence of a children's story. "
                 f"Allowed labels: {', '.join(EMOTIONS)}. Use neutral for plain narration. Reply with ONLY a JSON array of strings, "
                 "one label per sentence, in order, with exactly as many items as there are sentences."},
                {"role": "user", "content": numbered}]
        raw = cloudflare(msgs, min(4000, len(sents) * 8 + 50), x_cf_account, x_cf_token)
        arr = json.loads(re.search(r"\[.*\]", raw, re.S).group(0))
        if len(arr) == len(sents):
            out = [a if a in EMOTIONS else h for a, h in zip(arr, out)]
    except Exception:
        pass                                    # keep the keyword guess
    return {"emotions": out}


def make_english(req, tone, n, acct, token):
    """One attempt at an English story, then every check. Returns a dict with the story and its validation."""
    aud = getattr(req, "audience", "child")
    text, _ = write_story(req, "English", tone, n, 1200 if not n else min(HARD_CAP, int(n * 1.7 * 1.25) + 120), acct, token)
    title, story = split_title(text, req.idea)
    story, removed, total = dedupe_story(story)
    flow, problem, on_topic = flow_check(req.idea, story, acct, token)
    if flow is not None and flow <= 3 and used_fraction() < 0.45:
        better = improve_flow(title, story, problem, acct, token, n or 350, aud)
        if better:
            b2, _, _ = dedupe_story(better)
            if len(b2.split()) > 0.6 * len(story.split()):
                story = b2
                f2, p2, o2 = flow_check(req.idea, story, acct, token)
                if f2 is not None and f2 >= flow:
                    flow, problem = f2, p2
                    on_topic = o2 if o2 is not None else on_topic
    if used_fraction() < 0.8:
        story, has_moral = ensure_moral(story, acct, token)
    else:
        has_moral = sq.has_moral(story)
    story, _, _ = dedupe_story(story)
    story = soften_story(story, aud, acct, token)                       # words that do not suit the audience
    if aud in SENT_LIMIT and used_fraction() < 0.7:
        story = simplify_hard_words(story, aud, acct, token)           # easy words
        story = simplify_long_sentences(story, aud, acct, token)       # short sentences, then fix the length
    if n:                                           # last step, so nothing changes the length afterwards
        story = fit_length(title, story, n, acct, token, aud)
        story, _, _ = dedupe_story(story)
    if not sq.has_moral(story):                     # the editing steps above can lose or reword the moral: put it back (one very small request)
        try:
            story, has_moral = ensure_moral(story, acct, token)
        except Exception:
            has_moral = False
        if n and has_moral:                         # the added moral must not push the story out of the length window
            story = trim_to_window(story, n, n + slack(n))
    val = sq.validate_text(story, "en")
    if not sq.has_moral(story):                     # a missing moral is reported, but it is not a reason to throw a whole story away
        val["reasons"] = [r for r in val["reasons"] if not r.startswith("Ends with a moral")]
        val["ok"] = all(c["ok"] for c in val["checks"] if c["name"] != "Ends with a moral")
    val["checks"].append({"name": "Editor: the events follow each other", "ok": flow is None or flow >= 4, "detail": "no editor score" if flow is None else f"{flow:.0f}/5"})
    if flow is not None and flow < 4:
        val["reasons"].append(f"Editor: the events follow each other: {flow:.0f}/5 {problem}")
    val["ok"] = val["ok"] and (flow is None or flow >= 4)
    val["checks"].append({"name": "Stays on your topic", "ok": on_topic is None or on_topic >= 4, "detail": "no score" if on_topic is None else f"{on_topic:.0f}/5"})
    if on_topic is not None and on_topic < 4:
        val["reasons"].append(f"Stays on your topic: {on_topic:.0f}/5 (the story drifted away from the request)")
        val["ok"] = False
    bad_words = asafe.unsuitable_words(story, aud) + asafe.unsuitable_words(title, aud)
    val["checks"].append({"name": "Words suit the audience", "ok": not bad_words, "detail": "none found" if not bad_words else ", ".join(sorted(set(bad_words)))})
    if bad_words:
        val["reasons"].append("Words that do not suit the audience: " + ", ".join(sorted(set(bad_words))))
        val["ok"] = False
    if aud in SENT_LIMIT:
        cl = clarity(story, aud)
        val["checks"].append({"name": f"Clear sentences (average at most {cl['limit_avg']} words)", "ok": cl["clear_ok"],
                              "detail": f"average {cl['avg_sentence_words']} words, longest {cl['longest_sentence_words']}"})
    if n:                                           # reported, not a reason to reject (a rejected story would be replaced by a short one)
        w = len(story.split())
        val["checks"].append({"name": f"Length window ({n} to {n + slack(n)} words)", "ok": n <= w <= n + slack(n), "detail": f"{w} words"})
    return {"title": title, "story": story, "flow": flow, "problem": problem, "on_topic": on_topic, "has_moral": has_moral, "removed": removed, "total": total, "val": val}


def translate_validated(title, story, code, acct, token):
    """Translate, check, and if the check fails translate again in a different way. Returns (title, story, translator, checks, reasons, judge) or None."""
    last = None
    for sentence_only in (False, True):
        t_title, t_story, who, gloss = translate(title, story, code, acct, token, sentence_only=sentence_only)
        val = sq.validate_text(t_story, code, ref_en=story, glossary=gloss)
        judge = judge_translation(t_story, code, acct, token) if not sentence_only else None
        if judge is not None:
            val["checks"].append({"name": "Native-speaker editor", "ok": judge >= 4, "detail": f"{judge:.0f}/5"})
            if judge < 4:
                val["ok"] = False
                val["reasons"].append(f"Native-speaker editor: {judge:.0f}/5")
        last = (t_title, t_story, who, val["checks"], val["reasons"], judge)
        if val["ok"]:
            return last, True
    return last, False


START_RATIO = {"ar": 0.9}          # translated words per English word, only a starting guess: the real ratio is measured after translating


def fit_translated(res, trans, code, n, acct, token, aud):
    """The reader sees the translation, so the translation must have n to n + slack words (Arabic must match the English request too).
    Too short: the English story is re-fitted using the measured words-per-word ratio and translated again.
    Too long: whole, minor sentences are removed from the translation. Returns (res, trans)."""
    lo, hi = n, n + slack(n)
    w_en, w_t = len(res["story"].split()), len(trans[1].split())
    if lo <= w_t <= hi or not w_en or not w_t:
        return res, trans
    if w_t < lo and used_fraction() < 0.6:
        ratio = w_t / w_en
        n_en = int(-(-(lo + slack(n) / 3) // ratio))                       # ceil((lo + a third of the window) / ratio)
        try:
            en2 = fit_length(res["title"], res["story"], n_en, acct, token, aud)
            en2, _, _ = dedupe_story(en2)
            if en2 != res["story"]:
                t2, ok2 = translate_validated(res["title"], en2, code, acct, token)
                if ok2:
                    res, trans = dict(res, story=en2), t2
                    w_t = len(trans[1].split())
        except (HTTPException, BudgetExceeded, requests.RequestException):
            pass
    if w_t > hi:
        trans = (trans[0], trim_to_window(trans[1], lo, hi)) + tuple(trans[2:])
    return res, trans


def verified_story(req, tone_unused, acct, token, reasons, n):
    """The replacement: a story from the verified bank, in the requested language when possible."""
    entry, matched = sq.pick_story(req.idea)
    en = entry["en"]
    out = {"title": en["title"], "story": en["story"], "title_en": en["title"], "story_en": en["story"]}
    note = ""
    if req.language == "ar":
        out["title"], out["story"] = entry["ar"]["title"], entry["ar"]["story"]
    elif req.language != "en":
        try:
            (t, st, who, checks, why, judge), ok = translate_validated(en["title"], en["story"], req.language, acct, token)
            if ok:
                out["title"], out["story"], out["translator"] = t, st, who
            else:
                note = "The translation of the verified story did not pass the check either, so it is shown in English."
        except HTTPException:
            note = "The verified story could not be translated right now, so it is shown in English."
        except requests.RequestException:
            note = "The verified story could not be translated right now, so it is shown in English."
    out["bank_id"], out["matched"] = entry["id"], matched
    out["note"] = note
    return out


WRITER_NAME = {"lora": "LoRA", "qlora": "QLoRA"}


def write_with_finetuned(req, aud, x_model_url, x_model_key, acct, token):
    """The story is written by the student's own fine-tuned model (Qwen2.5-3B + LoRA or QLoRA adapter) on the model server.
    Its text is NOT rewritten by the general model: it is only cleaned (a cut-off last sentence, an extra title), trimmed to the
    length window, checked for words that do not suit the audience, measured, and translated when another language is asked."""
    import compare_api as ca
    name = WRITER_NAME[req.writer]
    x_model_url = x_model_url or os.environ.get("MODEL_SERVER_URL")
    x_model_key = x_model_key or os.environ.get("MODEL_SERVER_KEY")
    if not x_model_url or not x_model_key:
        raise HTTPException(400, f"To write with your {name} model, start the model server notebook (Kaggle or Colab) and paste its address and key in Settings (Model server).")
    n = req.max_words or 300
    t0 = time.time()
    d = ca.model_write(ca._base(x_model_url), x_model_key, req.writer, req.idea, n, True)
    secs = round(time.time() - t0, 1)
    story = ca.clean_story(d.get("story") or "")
    if len(story.split()) > n + slack(n):
        story = trim_to_window(story, n, n + slack(n))
    if len(story.split()) < 20:
        raise HTTPException(502, f"The {name} model returned an empty story. Try again.")
    bad = asafe.unsuitable_words(story, aud)
    if bad:
        raise HTTPException(422, f"The {name} story used words that do not suit this audience ({', '.join(bad[:5])}). "
                                 "StoryCraft does not rewrite your model's story, so press Generate again for a new one.")
    title = " ".join(w if i and w.lower() in ("a", "an", "the", "of", "to", "in", "on", "and", "who", "with") else w[:1].upper() + w[1:]
                     for i, w in enumerate(re.sub(r"^(a|an|the)\s+", "", req.idea.strip(), flags=re.I).split()))[:80]
    out = {"title": title, "story": story, "title_en": title, "story_en": story}
    if req.language != "en":
        start_clock(90)
        trans, ok = translate_validated(title, story, req.language, acct, token)
        if not ok:
            raise HTTPException(502, "The translation of the " + name + " story did not pass its checks. Try again, or choose English.")
        out["title"], out["story"], out["translator"] = trans[0], trans[1], trans[2]
    start_clock(30)
    try:
        rating = age_rating(req.idea, story, acct, token)
    except HTTPException:
        rating = None
    rating = with_genre(req, rating)
    metrics = story_metrics(story, req.idea, n, "en", rating, 0, 0, aud)
    if isinstance(metrics, dict) and not metrics.get("skipped"):
        if metrics.get("safe") is False and aud in ("preschool", "child", "preteen"):
            why = [r for r in (metrics.get("safety_reasons") or []) if r] or ["the safety check flagged the story"]
            raise HTTPException(422, f"The {name} story did not pass the safety check for this audience (" + "; ".join(why)[:200] + "). Press Generate again.")
        cl = clarity(story, aud)
        cl.pop("_long", None)
        metrics.update(cl)
        w = len(out["story"].split())
        metrics.update({"audience": aud, "word_count": w, "target_words": n, "deviation_pct": round(100.0 * (w - n) / n, 1),
                        "within_tolerance": abs(w - n) <= 0.1 * n, "in_window": n <= w <= n + slack(n), "window": [n, n + slack(n)],
                        "writer": req.writer, "seconds": secs, "tok_s": d.get("tokens_per_second")})
    checks = sq.validate_text(story, "en")["checks"]
    quality = {"passed": True, "source": req.writer, "attempts": 1, "checks": checks, "reasons": [], "judge": None,
               "note": f"Written by your fine-tuned {name} model (Qwen2.5-3B) in {secs} s. Not rewritten by any other model."}
    print(f"[story] written by {name} in {secs} s, {len(story.split())} words", flush=True)
    out.update({"words": len(out["story"].split()), "safe": True if not isinstance(metrics, dict) else metrics.get("safe", True),
                "metrics": metrics, "language": req.language, "quality": quality, "writer": req.writer})
    return out


@router.post("/generate")
def generate(req: GenerateRequest, x_cf_account: Optional[str] = Header(None), x_cf_token: Optional[str] = Header(None),
             x_model_url: Optional[str] = Header(None), x_model_key: Optional[str] = Header(None)):
    tone = TONES.get(req.tone, TONES["warm"])
    n = req.max_words
    auto_len = False
    quality = {"passed": False, "source": "generated", "attempts": 0, "checks": [], "reasons": [], "judge": None}
    result, trans = None, None
    short_reason = ""
    reasons = []
    aud = req.audience if req.audience in AUDIENCE_STYLE else "child"
    req.audience = aud
    problem = asafe.idea_problem(req.idea, aud)
    if problem:
        raise HTTPException(422, problem)
    gkey, gnote = genre_note(req, aud)
    if gnote:
        tone = tone + ". " + gnote
    if not req.max_words:
        req.max_words = n = DEFAULT_WORDS.get(aud, 400)
        auto_len = True
    if req.writer in WRITER_NAME:
        if gkey != "any":
            req.idea = f"{req.idea} ({GENRES[gkey][0].split(' (')[0].lower()} story)"[:300]
        return write_with_finetuned(req, aud, x_model_url, x_model_key, x_cf_account, x_cf_token)
    start_clock(BUDGET + max(0, (n or 350) - 400) // 3)
    library = None
    if req.language == "ar" and ARABIC_MODE != "generate" and aud in ("preschool", "child") and (not n or n <= LIBRARY_MAX_WORDS or ARABIC_MODE == "library"):
        # Arabic for young children: the reviewed library stories are 150 to 200 words. They are used only when the request is that short,
        # otherwise the story is written in English and translated paragraph by paragraph, and the library is the fallback.
        entry, score = sq.pick_story(req.idea)
        if score >= 2 or ARABIC_MODE == "library":
            library = (entry, score)
    for attempt in ((1, 2) if library is None else ()):
        if attempt == 2 and used_fraction() > 0.45:
            reasons.append("Not enough time for a second try.")
            break
        quality["attempts"] = attempt
        try:
            n_work = n
            if n and req.language != "en" and req.language not in NO_SPACES:
                n_work = int(-(-n // START_RATIO.get(req.language, 1.0)))
            res = make_english(req, tone, n_work, x_cf_account, x_cf_token)
        except BudgetExceeded:
            reasons = ["It took too long, so the verified story was used instead."]
            break
        except HTTPException as e:
            if e.status_code == 400 or "Cloudflare returned 4" in str(e.detail):
                raise                                   # settings problem: the user must fix it
            reasons.append(f"Story service problem: {e.detail}"[:160])
            break
        quality["checks"] = res["val"]["checks"]
        if not res["val"]["ok"]:
            reasons = res["val"]["reasons"]
            continue
        if req.language != "en":
            try:
                trans, ok = translate_validated(res["title"], res["story"], req.language, x_cf_account, x_cf_token)
            except BudgetExceeded:
                reasons = ["The translation took too long, so the verified story was used instead."]
                break
            except HTTPException as e:
                if e.status_code == 400 or "Cloudflare returned 4" in str(e.detail):
                    raise
                reasons = [f"Translation problem: {e.detail}"[:160]]
                continue
            if ok and n and req.language not in NO_SPACES:
                res, trans = fit_translated(res, trans, req.language, n, x_cf_account, x_cf_token, aud)
            quality["checks"] = res["val"]["checks"] + [dict(c, name="Translation: " + c["name"]) for c in trans[3]]
            quality["judge"] = trans[5]
            if not ok:
                reasons = ["Translation: " + r for r in trans[4]]
                continue
        result = res
        break
    if library is not None:
        entry, score = library
        quality.update({"passed": True, "source": "library", "attempts": 0, "bank_id": entry["id"], "matched_tags": score,
                        "note": ("" if score >= 2 else "No story in the library matches your idea exactly, so this is the closest one.")
                                + ((" Library stories are about %d words, shorter than the %d you asked for." % (len(entry["ar"]["story"].split()), n))
                                   if n and abs(len(entry["ar"]["story"].split()) - n) > 0.25 * n else "")})
        out = {"title": entry["ar"]["title"], "story": entry["ar"]["story"], "title_en": entry["en"]["title"], "story_en": entry["en"]["story"]}
        flow, fprob, has_moral, removed, total, idea_for_metrics = None, "", True, 0, 0, ""
        on_topic_score = None
        story_en_for_metrics = entry["en"]["story"]
        quality["checks"] = sq.validate_text(out["story"], "ar")["checks"]
    elif result is not None:
        quality["passed"] = True
        if n and req.language == "en" and len(result["story"].split()) < n:      # shorter than asked: the length alone gets more time
            w0 = len(result["story"].split())
            fixed, short_reason = rescue_length(result["title"], result["story"], n, x_cf_account, x_cf_token, aud)
            if len(fixed.split()) > w0 and not asafe.unsuitable_words(fixed, aud):
                result["story"] = fixed
            w1 = len(result["story"].split())
            for c in quality["checks"]:
                if str(c.get("name", "")).startswith("Length window"):
                    c["ok"], c["detail"] = n <= w1 <= n + slack(n), f"{w1} words"
            print("[story] the story had %d words, %d were asked: %s" % (w0, n, ("now %d words" % w1) if w1 >= n else ("still %d words, because %s" % (w1, LEN_WHY.get(short_reason, short_reason)))), flush=True)
        out = {"title": result["title"], "story": result["story"], "title_en": result["title"], "story_en": result["story"]}
        if req.language != "en":
            out["title"], out["story"], out["translator"] = trans[0], trans[1], trans[2]
        flow, fprob, has_moral, removed, total, idea_for_metrics = result["flow"], result["problem"], result["has_moral"], result["removed"], result["total"], req.idea
        on_topic_score = result.get("on_topic")
        story_en_for_metrics = result["story"]
    else:
        entry0, score0 = sq.pick_story(req.idea)
        if score0 < 2 or aud not in ("preschool", "child") or (n and n > 300 and not auto_len):
            # no verified story is about this idea, and showing an off-topic one would be wrong
            topics = ", ".join(sorted({t for e in sq.bank() for t in e["tags_en"][:1]}))
            raise HTTPException(503, ("A verified story is only 150 to 200 words, so it cannot answer a request for %d words. " % n if n and n > 300 and not auto_len else "")
                                + "We could not make a reliable story about this idea right now"
                                + (f" ({reasons[0]})" if reasons else "") + ". Please try again or word the idea differently. "
                                f"The verified library has stories about: {topics}.")
        start_clock(40)                                  # a short, fresh budget for the fallback (translation of the bank story)
        v = verified_story(req, tone, x_cf_account, x_cf_token, reasons, n)
        quality.update({"source": "verified_bank", "reasons": reasons[:6], "bank_id": v["bank_id"], "matched_tags": v["matched"], "note": v["note"]})
        out = {k: v[k] for k in ("title", "story", "title_en", "story_en") if k in v}
        if "translator" in v:
            out["translator"] = v["translator"]
        flow, fprob, has_moral, removed, total, idea_for_metrics = None, "", True, 0, 0, ""
        on_topic_score = None
        story_en_for_metrics = v["story_en"]
        quality["checks"] = sq.validate_text(out["story"], req.language if req.language in ("ar", "en") else "en")["checks"]
    start_clock(30)
    try:
        rating = age_rating(req.idea, story_en_for_metrics, x_cf_account, x_cf_token)
    except HTTPException:
        rating = None
    rating = with_genre(req, rating)
    metrics = story_metrics(story_en_for_metrics, idea_for_metrics or "", n, "en", rating, removed, total, aud)
    if isinstance(metrics, dict) and not metrics.get("skipped"):
        if not quality["passed"] and rating:
            metrics["relevance_llm"] = rating[2] if len(rating) > 2 else None
        if metrics.get("safe") is False and quality["passed"] and aud in ("preschool", "child", "preteen"):
            why = [r for r in (metrics.get("safety_reasons") or []) if r] or ["the safety check flagged the story"]
            raise HTTPException(422, "The story did not pass the safety check for this audience (" + "; ".join(why)[:200] + "). Try again with a different idea, or ask a parent.")
        cl = clarity(story_en_for_metrics, aud)
        cl.pop("_long", None)
        metrics.update(cl)
        metrics.update({"flow_score": flow, "flow_problem": fprob, "has_moral": has_moral, "on_topic": on_topic_score, "audience": aud})
        # the length error must describe the story the reader sees (the translation), not the English working copy
        shown = out["story"]
        if n and req.language not in NO_SPACES:
            wshown = len(shown.split())
            metrics["word_count"] = wshown
            metrics["target_words"] = n
            metrics["deviation_pct"] = round(100.0 * (wshown - n) / n, 1)       # signed; the page shows |words - asked| / asked
            metrics["within_tolerance"] = abs(metrics["deviation_pct"]) <= 10
            metrics["in_window"] = n <= wshown <= n + slack(n)
            metrics["window"] = [n, n + slack(n)]
            metrics["shortfall_words"] = n - wshown
            if wshown < n:
                metrics["short_reason"] = LEN_WHY.get(short_reason or getattr(_tl, "len_note", ""), "") or "the story service could not add the last words this time"
        if aud != "child" and isinstance(metrics.get("maturity"), dict):
            metrics["safe"] = metrics["maturity"].get("min_age", 3) <= AUD_MAX.get(aud, 9) + (3 if aud in ("preschool", "child") else 0)
    out.update({"words": len(out["story"].split()), "safe": True if not isinstance(metrics, dict) else metrics.get("safe", True),
                "metrics": metrics, "language": req.language, "quality": quality})
    return out
