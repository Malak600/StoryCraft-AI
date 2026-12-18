"""
story_quality.py: checks every story BEFORE it is shown, plus the bank of verified replacement stories.

A story passes only if all of these hold (works for Arabic and every other language, no English word lists):
  - no repeated sentences (exact, or sharing 80% of their words)
  - no repeated 3-word phrases beyond a small limit, and no 4-word phrase used 3 or more times
  - enough different words (lexical diversity) and every paragraph brings new words (the story moves forward)
  - the text is really in the target script (Arabic stays Arabic, not a mix)
  - it has a beginning, a middle and an ending: at least 4 paragraphs
  - the last paragraph is a moral ("Moral:", "العبرة:" ...)
  - for translations: same number of paragraphs and similar length as the English original, and the character names
    are spelled the same way every time
"""
import hashlib
import json
import os
import re
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
_bank = {}

SCRIPTS = {"ar": r"[؀-ۿݐ-ݿ]", "ru": r"[Ѐ-ӿ]", "ja": r"[぀-ヿ一-鿿]",
           "zh": r"[一-鿿]", "ko": r"[가-힯]", "hi": r"[ऀ-ॿ]"}
MORAL_LABEL = {"en": "Moral", "ar": "العبرة", "tr": "Ders", "fr": "Morale", "es": "Moraleja", "de": "Moral", "it": "Morale", "pt": "Moral",
               "ru": "Мораль", "ja": "教訓", "zh": "寓意", "hi": "सीख", "ko": "교훈", "nl": "Moraal", "pl": "Morał", "id": "Pesan moral"}
MORAL_WORDS = ("moral", "lesson", "العبرة", "الحكمة", "الدرس", "المغزى", "ders", "morale", "moraleja", "мораль", "教訓", "寓意", "सीख", "교훈", "moraal", "morał", "pesan")
NO_SPACES = {"ja", "zh"}
SENT_SPLIT = re.compile(r"(?<=[.!?؟。！？।])\s+")


def bank():
    if "b" not in _bank:
        with open(os.path.join(HERE, "story_bank.json"), encoding="utf-8") as f:
            _bank["b"] = json.load(f)
    return _bank["b"]


# ---------- text helpers ----------
def norm(s):
    """Lowercase, strip Arabic diacritics and unify letter variants so words can be compared."""
    s = unicodedata.normalize("NFKC", s.lower())
    s = re.sub(r"[ً-ٰٟـ]", "", s)
    return s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي").replace("ة", "ه")


def tokens(text, lang):
    t = norm(text)
    if lang in NO_SPACES:
        return [c for c in t if c.strip() and c.isalnum()]
    return re.findall(r"\w+", t)


def sentences(text):
    return [x.strip() for x in SENT_SPLIT.split(text.strip()) if x.strip()]


def paragraphs(text):
    return [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def repeated_sentence_count(text, lang):
    seen, sets, rep = set(), [], 0
    for s in sentences(text):
        k = " ".join(tokens(s, lang))
        ws = set(k.split()) if lang not in NO_SPACES else set(k)
        dup = k in seen
        if not dup and len(ws) >= 4:
            dup = any(len(ws & o) / max(len(ws | o), 1) >= 0.8 for o in sets)
        if dup:
            rep += 1
            continue
        seen.add(k)
        if len(ws) >= 4:
            sets.append(ws)
    return rep, len(sentences(text))


def ngram_stats(toks):
    tri = [tuple(toks[i:i + 3]) for i in range(len(toks) - 2)]
    rep3 = 100 * (len(tri) - len(set(tri))) / len(tri) if tri else 0.0
    quad = {}
    for i in range(len(toks) - 3):
        k = tuple(toks[i:i + 4])
        quad[k] = quad.get(k, 0) + 1
    return rep3, max(quad.values()) if quad else 0


def detect_names(story_en):
    """Capitalised words whose lower-case form never appears: these are character names."""
    words = re.findall(r"[A-Za-z]+", story_en)
    low = {w for w in words if w[0].islower()}
    cnt = {}
    for w in words:
        if w[0].isupper() and w.lower() not in low and len(w) >= 3 and w not in ("Moral", "Lesson"):
            cnt[w] = cnt.get(w, 0) + 1
    return {w: c for w, c in cnt.items()}


def has_moral(text):
    paras = paragraphs(text)
    if not paras:
        return False
    first = norm(re.sub(r"^[\s*#>\"'«]+", "", paras[-1]))[:40]
    first = re.sub(r"^(and )?(so,? )?(the |a |our |today's )?", "", first)[:14]      # "The moral of the story is ..." is a moral too
    return any(first.startswith(norm(w)) for w in MORAL_WORDS)


# ---------- the gate ----------
def validate_text(text, lang="en", ref_en=None, glossary=None):
    """Returns {"ok": bool, "checks": [{"name","ok","detail"}], "reasons": [...]}."""
    toks = tokens(text, lang)
    paras = paragraphs(text)
    n = len(toks)
    checks = []

    def add(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("Enough text", n >= (60 if lang not in NO_SPACES else 120), f"{n} {'characters' if lang in NO_SPACES else 'words'}")
    add("Beginning, middle and end (4+ paragraphs)", len(paras) >= 4, f"{len(paras)} paragraphs")
    rep, tot = repeated_sentence_count(text, lang)
    add("No repeated sentences", rep == 0 or (tot >= 20 and rep / tot <= 0.03), f"{rep} of {tot}")
    rep3, maxq = ngram_stats(toks if lang not in NO_SPACES else ["".join(toks[i:i + 2]) for i in range(0, len(toks) - 1, 2)])
    # long stories (and stories for little children) naturally reuse short phrases such as "he said", so the limit grows a little with length
    lim3 = 6.0 + 4.0 * min(1.0, n / 1000.0)
    limq = 2 + n // 450
    add("No repeated phrases", rep3 <= lim3 and maxq <= limq, f"{rep3:.1f}% repeated 3-word phrases (limit {lim3:.0f}%), most repeated 4-word phrase x{maxq} (limit {limq})")
    div = len(set(toks)) / n if n else 0
    if lang not in NO_SPACES:
        # the share of different words falls naturally as a story gets longer, so the minimum falls with length
        mind = 0.42 - 0.14 * min(1.0, max(0.0, (n - 200) / 800.0))
        add("Varied vocabulary", n < 80 or div >= mind, f"{div:.2f} (minimum {mind:.2f})")
    # every paragraph must bring new words (the story moves forward instead of circling)
    # (compared with the last three paragraphs only: in a long story every word has been used somewhere earlier, which is normal)
    recent, low = [], []
    for p in paras[:-1] if has_moral(text) and len(paras) > 1 else paras:
        pt = [t for t in tokens(p, lang) if len(t) >= (3 if lang == 'ar' else 4) or lang in NO_SPACES]
        if len(pt) >= 8:
            seen = set().union(*recent) if recent else set()
            new = len([t for t in set(pt) if t not in seen]) / len(set(pt))
            if seen and new < 0.35:
                low.append(round(new, 2))
        recent = (recent + [set(pt)])[-3:]
    allowed = 0 if n <= 500 else 1                    # one slow paragraph is tolerated in a long story
    add("Each paragraph moves the story forward", len(low) <= allowed, "ok" if len(low) <= allowed else f"paragraphs mostly reuse earlier words {low}")
    add("Ends with a moral", has_moral(text), "last paragraph is the lesson" if has_moral(text) else "last paragraph is not a lesson")
    if lang in SCRIPTS:
        letters = [c for c in text if c.isalpha()]
        good = len(re.findall(SCRIPTS[lang], text))
        share = good / len(letters) if letters else 0
        add("Written in the right language", share >= 0.85, f"{share:.0%} of letters")
    if ref_en:
        en_p, en_w = paragraphs(ref_en), len(ref_en.split())
        add("Same structure as the English original", abs(len(paras) - len(en_p)) <= 1, f"{len(paras)} vs {len(en_p)} paragraphs")
        ratio = (n / en_w) if en_w else 0
        lo, hi = (0.55, 1.6) if lang not in NO_SPACES else (0.9, 5.5)
        add("Same length as the English original", lo <= ratio <= hi, f"{ratio:.2f}x")
    if glossary:
        t_norm = norm(text)
        bad = []
        for name, (form, count) in glossary.items():
            have = t_norm.count(norm(form))
            if have < max(1, int(0.6 * count)):
                bad.append(f"{name}→{form} x{have}/{count}")
        add("Character names are spelled the same every time", not bad, "ok" if not bad else "; ".join(bad))
    return {"ok": all(c["ok"] for c in checks), "checks": checks, "reasons": [f"{c['name']}: {c['detail']}" for c in checks if not c["ok"]]}


# ---------- the verified bank ----------
def _toks_for_match(idea):
    return [t for t in re.findall(r"\w+", norm(idea)) if len(t) >= 2]


def _strip_al(t):
    return t[2:] if t.startswith("ال") and len(t) > 4 else t


def pick_story(idea, exclude=()):
    """The verified story that fits the idea best. Returns (entry, number_of_matching_tags).
    A tag that belongs to many stories (boy, friend, garden) counts less than a rare one (dark, dragon)."""
    it = {_strip_al(t) for t in _toks_for_match(idea)}
    entries = bank()
    tagsets = [{_strip_al(norm(t)) for t in e["tags_en"] + e["tags_ar"]} for e in entries]
    df = {}
    for ts in tagsets:
        for t in ts:
            df[t] = df.get(t, 0) + 1

    def hit(t, tg):
        if t == tg:
            return 2
        if len(t) >= 4 and len(tg) >= 4 and (t.startswith(tg) or tg.startswith(t)):
            return 1
        return 0

    best, best_w, best_n = [], -1.0, 0
    for e, ts in zip(entries, tagsets):
        if e["id"] in exclude:
            continue
        w, n = 0.0, 0
        for tg in ts:
            for t in it:
                h = hit(t, tg)
                if h:
                    w += h / df[tg]
                    n += h
        if w > best_w + 1e-9:
            best, best_w, best_n = [e], w, n
        elif abs(w - best_w) <= 1e-9:
            best.append(e)
    if not best:
        best = entries
    h = int(hashlib.sha1(idea.encode("utf-8")).hexdigest(), 16)
    chosen = best[h % len(best)]
    n = 0
    ts = tagsets[entries.index(chosen)]
    for tg in ts:
        for t in it:
            n += hit(t, tg)
    return chosen, n
