"""
age_fit.py: how well one story suits the reading level of a child of the chosen age (a percentage), with the reasons.

It does not only look for forbidden words. It measures five things a child of that age needs, each scored 0-100:

  1. Short sentences      average words per sentence            (limit per age below)
  2. Easy words           share of words on the Dale-Chall list of words most 4th graders know
  3. Reading grade        Flesch-Kincaid grade level (age is about grade + 5)
  4. Short words          share of words with three or more syllables
  5. Suitable content     adult themes (romance, violence, ...) and words that do not suit the age

A part scores 100 while it is inside the limit for the age and loses points for each step outside it.
Age fit % = 30% content + 70% the four reading parts (17.5% each).
An average must not hide one bad part: if any reading part scores below 50%, the story is at most 84% ("a little hard");
below 20%, at most 64% ("too hard").
Label: 85+ "Great fit", 65-84 "OK, a little hard", below 65 "Too hard for this age" (or "Not suitable" when content fails).

Limits are based on common guidance for children's books (early readers: sentences of about 5-8 words, grade 0-2;
chapter books for 6-9: about 10-12 words, grade 2-4). It is a transparent estimate, not a validated test.
Reading parts are English-only; in other languages only sentence length and content are scored.
"""
import re
from functools import lru_cache

AGES = [  # id, label, ages, longest average sentence, lowest easy-word %, highest grade, highest long-word %, oldest age
    ("preschool", "3-5", 8, 90, 2.0, 5, 5),
    ("child", "6-9", 12, 85, 4.0, 8, 9),
    ("preteen", "10-12", 16, 80, 7.0, 12, 12),
    ("teen", "13-17", 22, 75, 11.0, 16, 17),
]
LIMITS = {a[0]: a for a in AGES}
_SENT = re.compile(r"(?<=[.!?。！？])[\"'”’]?\s+")
_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)


@lru_cache(maxsize=20000)
def _syllables(w):
    """The same syllable count as the story report (story_metrics.own_syllables)."""
    import story_metrics
    return story_metrics.own_syllables(w)


def _easy_pct(words):
    try:
        import story_metrics as sm
        easy = sm._load_easy_words()
        if not easy:
            return None
        names = {w for w in words if w[:1].isupper()}           # names count as known words
        ok = sum(1 for w in words if w in names or sm._is_familiar(w, easy))
        return 100.0 * ok / max(len(words), 1)
    except Exception:
        return None


def _grade(text, words, sents):
    syl = sum(_syllables(w) for w in words)
    return 0.39 * len(words) / max(len(sents), 1) + 11.8 * syl / max(len(words), 1) - 15.59


def _part(name, value, limit, ok, score, unit, why):
    return {"name": name, "value": None if value is None else round(value, 1), "limit": limit, "unit": unit,
            "ok": ok, "score": round(max(0.0, min(100.0, score)), 1), "why": why}


def age_fit(story, audience="child", language="en", idea="", grade=None, unfamiliar_pct=None):
    """Returns {audience, ages, score, label, reading_age, parts:[...], tips:[...]} for one story and one audience."""
    if audience not in LIMITS:                                   # adults: no reading limit
        return {"audience": audience, "ages": "18+", "score": 100.0, "label": "Great fit", "parts": [], "tips": [], "reading_age": None}
    _, ages, max_sent, min_easy, max_grade, max_long, max_age = LIMITS[audience]
    text = re.sub(r"(?im)^\s*(moral:.*|the end\.?)\s*$", "", story or "").strip()
    sents = [s for s in _SENT.split(re.sub(r"\s*\n+\s*", " ", text)) if _WORD.search(s)]
    words = _WORD.findall(text)
    parts, tips = [], []
    avg = len(words) / max(len(sents), 1)
    s1 = 100 if avg <= max_sent else 100 - 12 * (avg - max_sent)
    parts.append(_part("Short sentences", avg, f"≤ {max_sent}", avg <= max_sent, s1, "words per sentence",
                       f"Children aged {ages} follow sentences of up to about {max_sent} words."))
    if avg > max_sent:
        tips.append(f"Sentences are {avg:.0f} words long on average; split them to about {max_sent}.")
    english = language == "en"
    if english and len(words) >= 30:
        easy = (100.0 - unfamiliar_pct) if unfamiliar_pct is not None else _easy_pct(words)
        if easy is not None:
            s2 = 100 if easy >= min_easy else 100 - 6 * (min_easy - easy)
            parts.append(_part("Easy words", easy, f"≥ {min_easy}%", easy >= min_easy, s2, "% known words",
                               "Share of words on the Dale-Chall list of words most young children know."))
            if easy < min_easy:
                tips.append(f"{100 - easy:.0f}% of the words are not on the easy-word list; use simpler words.")
        g = grade if grade is not None else _grade(text, words, sents)
        s3 = 100 if g <= max_grade else 100 - 15 * (g - max_grade)
        parts.append(_part("Reading grade", g, f"≤ {max_grade:g}", g <= max_grade, s3, "school grade",
                           f"Estimated grade level (the same number as in the story report). Ages {ages} read up to about grade {max_grade:g}."))
        long_pct = 100.0 * sum(1 for w in words if _syllables(w) >= 3) / max(len(words), 1)
        s4 = 100 if long_pct <= max_long else 100 - 7 * (long_pct - max_long)
        parts.append(_part("Short words", long_pct, f"≤ {max_long}%", long_pct <= max_long, s4, "% words with 3+ syllables",
                           "Long words (three or more syllables) are hard for young readers."))
        if long_pct > max_long:
            tips.append(f"{long_pct:.0f}% of the words are long (3+ syllables).")
        reading_age = round(max(3.0, g + 5), 1)
    else:
        reading_age = None
    try:
        import audience_safety as asafe
        min_age, why = asafe.maturity_scan(idea, story)
        bad = asafe.unsuitable_words(story, audience)
    except Exception:
        min_age, why, bad = 3, [], []
    content_ok = min_age <= max_age and not bad
    s5 = 100 - (60 if min_age > max_age else 0) - 15 * len(bad)
    parts.append(_part("Suitable content", None, f"themes for ages ≤ {max_age}", content_ok, s5, "",
                       "; ".join(why) if why else ("Words that do not suit this age: " + ", ".join(bad) if bad else "No adult themes or unsuitable words found.")))
    if bad:
        tips.append("Remove: " + ", ".join(bad[:6]) + ".")
    reading = [p["score"] for p in parts if p["name"] != "Suitable content"]
    score = 0.3 * parts[-1]["score"] + 0.7 * sum(reading) / len(reading)
    worst = min(reading) if reading else 100
    if worst < 20:                      # one reading part is far beyond what this age can do: never more than "too hard"
        score = min(score, 64)
    elif worst < 50:                    # one part is well outside the limit: the average must not hide it ("a little hard" at best)
        score = min(score, 84)
    if not content_ok:
        score = min(score, 50)
        label = "Not suitable for this age"
    else:
        label = "Great fit" if score >= 85 else "OK, a little hard" if score >= 65 else "Too hard for this age"
    return {"audience": audience, "ages": ages, "score": round(score, 1), "label": label, "reading_age": reading_age,
            "parts": parts, "tips": tips}


def from_metrics(story, audience, idea, metrics):
    """age_fit with the reading grade and unfamiliar words of the story report (StoryEvaluator), so the numbers agree."""
    rd = (metrics or {}).get("readability") or {}
    return age_fit(story, audience, "en", idea, rd.get("estimated_grade_level"), rd.get("dale_chall_pct_difficult_words"))


def best_age(story, language="en", idea=""):
    """The youngest age group the story is a great fit for (used to sort the saved LoRA and QLoRA stories by age)."""
    res = {a[0]: age_fit(story, a[0], language, idea) for a in AGES}
    for a in AGES:
        if res[a[0]]["score"] >= 85:
            return a[0], res
    return "teen", res
