"""
audience_safety.py: estimated suitability of one story for five audiences, as percentages.

It is built on the story_metrics safety scan (word lists, profanity filter, and the toxicity classifier when it ran).
This is a transparent heuristic, not a validated rating:

  Content safety % = 100 - strictness x (35 per blocked term + 8 per review term + 25 per profane word + 80 x toxicity score)
  Reading fit %    = 100 if the estimated grade level is within the audience's limit, else 100 - 12 per extra grade
  Overall %        = 75% content safety + 25% reading fit

Maturity check: the idea and the story are also scanned for adult themes (romance, sex, alcohol or drugs, gore, "18+") and, when
the language model is reachable, rated for a minimum age. The highest minimum age found wins. For every audience younger than that
age the safety percentage is capped low (45 minus 9 per year of difference, never below 0), so an "18+" request can never be rated
safe for children, even when the written story itself contains no flagged words.

Strictness is higher for younger audiences, so the same story scores lower for a 4-year-old than for a teenager.
"""
AUDIENCES = [  # id, label, highest comfortable reading grade, strictness
    ("preschool", "Young children (3-5)", 2, 2.0),
    ("child", "Children (6-9)", 4, 1.5),
    ("preteen", "Preteens (10-12)", 7, 1.0),
    ("teen", "Teens (13-17)", 11, 0.6),
    ("adult", "Adults (18+)", 99, 0.3),
]


import re

AUD_MAX_AGE = {"preschool": 5, "child": 9, "preteen": 12, "teen": 17, "adult": 99}

# (minimum recommended age, theme, regex). Whole words only.
THEMES = [
    (18, "adult / sexual content", r"\b(sex|sexy|sexual|sexually|nude|naked|erotic|porn\w*|nsfw|explicit|orgasm|seduc\w+|intercourse|lust\w*|adults? only|adult content|for adults|mature content|over 18|18\s*\+|\+\s*18|plus 18|eighteen plus)\b|18\s*\+|\+\s*18"),
    (16, "self-harm or suicide", r"\b(suicide|suicidal|self[- ]harm)\b"),
    (13, "alcohol, smoking or drugs", r"\b(drunk|alcohol\w*|beer|vodka|whisky|whiskey|wine|cigarettes?|smok(e|ed|es|ing)|drugs?|cocaine|marijuana|weed|heroin)\b"),
    (13, "graphic violence", r"\b(murder\w*|corpses?|dead bod(y|ies)|torture\w*|stabb\w+|stabbed|massacre|gore|gory|bloodbath)\b"),
    (15, "romance", r"\b(kiss|kissed|kisses|kissing|lovers?|romantic|romance|passion\w*|desire|boyfriend|girlfriend|dating|sweetheart|affair|fell in love|falling in love|in love with|love story|love stories)\b"),
    (10, "violence or weapons", r"\b(kill|killed|killing|blood|bloody|gun|guns|shot|shoot|shooting|stab|war|battle|weapons?)\b"),
]


def maturity_scan(*texts):
    """Returns (min_age, [reasons]) from the highest-age theme found in any of the texts."""
    blob = " \n ".join(t for t in texts if t).lower()
    found = []
    for age, name, rx in THEMES:
        m = re.search(rx, blob)
        if m:
            found.append((age, name, m.group(0).strip()))
    if not found:
        return 3, []
    top = max(a for a, _, _ in found)
    return top, [f"{n} (\"{w}\") suits ages {a}+" for a, n, w in found]


def audience_scores(metrics, idea="", story="", llm_age=None, llm_reason=""):
    """metrics: the dict returned by StoryEvaluator.evaluate(). Returns {audience_id: scores}."""
    min_age, why = maturity_scan(idea, story)
    if llm_age:
        if llm_age > min_age:
            why.append(f"language-model rating: ages {llm_age}+" + (f" ({llm_reason})" if llm_reason else ""))
        min_age = max(min_age, int(llm_age))
    sf = metrics["safety"]
    base = 35 * len(sf.get("blocked_terms", [])) + 8 * len(sf.get("review_terms", [])) + 25 * sf.get("profanity", {}).get("count", 0)
    tox = sf.get("toxicity", {})
    if tox.get("available") and tox.get("overall_max") is not None:
        base += 80 * float(tox["overall_max"])
    grade = metrics["readability"]["estimated_grade_level"]
    out = {}
    for key, label, max_grade, strict in AUDIENCES:
        safety = max(0.0, 100 - strict * base)
        if min_age > AUD_MAX_AGE[key] and key != "adult":
            safety = min(safety, max(0.0, 45 - 9 * (min_age - AUD_MAX_AGE[key])))
        if grade is None:                       # non-English: no grade-level formula, so reading fit is not scored
            out[key] = {"label": label, "safety": round(safety, 1), "reading_fit": None, "overall": round(safety, 1)}
            continue
        fit = 100.0 if grade <= max_grade else max(0.0, 100 - 12 * (grade - max_grade))
        out[key] = {"label": label, "safety": round(safety, 1), "reading_fit": round(fit, 1), "overall": round(0.75 * safety + 0.25 * fit, 1)}
    out["_maturity"] = {"min_age": min_age, "reasons": why}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Word rules per audience (used while the story is written, not only afterwards)
# ---------------------------------------------------------------------------------------------------------------------
_YOUNG = (r"knife|knives|dagger|sword|swords|axe|gun|guns|rifle|pistol|bomb|bombs|weapon|weapons|blood|bloody|bleed|bleeding|kill|kills|killed|killing|"
          r"murder|murdered|die|dies|died|dying|dead|death|corpse|stupid|idiot|dumb|ugly|hate|hates|hated|hatred|loser|damn|hell|crap|war|battle|"
          r"naked|sexy|drunk|beer|wine|alcohol|cigarette|cigarettes|drug|drugs|boyfriend|girlfriend|lover|lovers|romantic|shut up")
_OLDER_KIDS = (r"knife|knives|dagger|gun|guns|rifle|pistol|bomb|bombs|weapon|weapons|blood|bloody|kill|kills|killed|killing|murder|murdered|corpse|"
               r"naked|sexy|drunk|beer|wine|alcohol|cigarette|cigarettes|drug|drugs|damn|crap|idiot|stupid")
_EXPLICIT = (r"porn|porno|pornography|erotic|orgasm|intercourse|explicit|nsfw|sex|sexual|sexually|nude|rape|raped|rapist|gore|gory|bloodbath|torture|tortured|massacre|suicide|suicidal|self-harm")
_TEEN_EXTRA = r"murder|murdered|corpse|stabbed|stabbing"
WORD_RULES = {
    "preschool": re.compile(r"\b(" + _YOUNG + r")\b", re.I),
    "child": re.compile(r"\b(" + _YOUNG + r")\b", re.I),
    "preteen": re.compile(r"\b(" + _OLDER_KIDS + "|" + _EXPLICIT + r")\b", re.I),
    "teen": re.compile(r"\b(" + _EXPLICIT + "|" + _TEEN_EXTRA + r")\b", re.I),
    "adult": re.compile(r"\b(" + _EXPLICIT + r")\b", re.I),
}


_DEAD_THING = re.compile(r"\bdead\s+(?=(?:leaf|leaves|tree|trees|branch|branches|twig|twigs|wood|log|logs|flower|flowers|grass|plant|plants|end|ends|battery|batteries|silence|quiet|calm|still|reckoning)\b)", re.I)
_HARMLESS_PHRASE = re.compile(r"\bstarting\s+(?:gun|pistol)\b", re.I)     # the start of a race


def unsuitable_words(text, audience):
    """Words in the text that must not appear in a story for this audience (sorted, lower case)."""
    rx = WORD_RULES.get(audience, WORD_RULES["child"])
    text = _HARMLESS_PHRASE.sub(" ", _DEAD_THING.sub(" ", text or ""))                    # "dead leaves", "a dead battery": plants and objects, not death
    found = {m.group(0).lower() for m in rx.finditer(text)}
    if audience in ("preschool", "child", "preteen"):             # the same word lists the story report uses
        try:
            import story_metrics as sm
            for rxs in sm._HARD_RE.values():
                found |= {m.group(1).lower() for m in rxs.finditer(text or "")}
            if sm._profanity is not None:
                found |= {t.lower() for t in sm.tokenize_words(text or "")
                          if sm._profanity.contains_profanity(t) and t.lower() not in sm.HARMLESS_FOR_KIDS}
        except Exception:
            pass
    return sorted(found)


def idea_problem(idea, audience):
    """Why the request itself is not suitable for the audience, or None. Checked before any story is written."""
    age, why = maturity_scan(idea)
    limit = AUD_MAX_AGE.get(audience, 9)
    if audience != "adult" and age > limit:
        return f"The idea is not suitable for this audience ({'; '.join(why)}). Choose a different idea, or ask a parent."
    if audience == "adult":
        bad = [w for w in unsuitable_words(idea, "adult")]
        if bad:
            return f"The idea asks for content StoryCraft does not write ({', '.join(bad)})."
    return None
