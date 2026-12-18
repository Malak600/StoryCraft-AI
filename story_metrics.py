"""
story_metrics.py

Quantitative evaluation of a generated children's story. One call returns a
JSON-serialisable dict with four metric families:

    1. length       word count and distance from a target length
    2. readability  Flesch Reading Ease, Flesch-Kincaid, Dale-Chall,
                    Coleman-Liau, ARI, plus an estimated grade level / age
    3. coherence    prompt relevance and sentence-to-sentence consistency
                    (sentence embeddings + cosine similarity), repetition
                    metrics, and optional perplexity under a reference LM
    4. safety       toxicity classifier (Detoxify), profanity filter, and a
                    child-specific word list (hard terms fail, soft terms are
                    flagged for review)

Usage:
    from story_metrics import StoryEvaluator
    evaluator = StoryEvaluator()                 # models load lazily on first use
    result = evaluator.evaluate(story_text, prompt="a boy looking for his lost bike")

Models are optional. If an embedding model or the toxicity classifier cannot
be loaded, that part is reported as unavailable (and listed in "warnings")
instead of being silently skipped or crashing the request.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import re
import threading
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import textstat

try:  # word-list profanity filter (pure python)
    from better_profanity import profanity as _profanity

    _profanity.load_censor_words()
except ImportError:  # pragma: no cover
    _profanity = None

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class EvalConfig:
    """Thresholds. Length/readability defaults follow the project brief and
    standard grade-level conventions; the embedding and toxicity thresholds
    are heuristic starting points and should be calibrated on your own data
    (see StoryEvaluator.relevance_discrimination)."""

    target_words: int = 300
    tolerance_pct: float = 10.0            # +/- percent of target that counts as "on length"
    target_age_max: int = 9                # oldest child in the intended audience
    max_dale_chall: float = 4.9            # <= 4.9 means "grade 4 and below" on the Dale-Chall scale
    relevance_metric: str = "top3"         # "top3" = mean similarity of the 3 best-matching sentences; "centroid" = whole story
    min_prompt_relevance: float = 0.45     # PROVISIONAL: picked from 1 story and 5 prompts; recalibrate with relevance_discrimination()
    min_mean_adjacent_similarity: float = 0.20
    max_repeated_trigram_ratio: float = 0.10
    toxicity_threshold: float = 0.30       # per-label probability above which a label is flagged


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
# Letters/digits, keeping internal apostrophes and hyphens: "don't", "well-known".
_WORD_RE = re.compile(r"[^\W_]+(?:['\u2019\-][^\W_]+)*", re.UNICODE)


def tokenize_words(text: str) -> List[str]:
    return _WORD_RE.findall(text)


def split_sentences(text: str) -> List[str]:
    """Light regex sentence splitter (no NLTK downloads needed). Fragments that
    start in lowercase, such as the dialogue tag in '"Hi!" said Tom.', are
    merged into the previous sentence."""
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []
    parts = re.findall(r'[^.!?\u2026]+[.!?\u2026]+["\u201d\u2019\')\]]*|[^.!?\u2026]+$', text)
    sentences: List[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if sentences and part[0].islower():
            sentences[-1] += " " + part
        else:
            sentences.append(part)
    return sentences


def _distinct_n(tokens: Sequence[str], n: int) -> Optional[float]:
    if len(tokens) < n:
        return None
    grams = list(zip(*[tokens[i:] for i in range(n)]))
    return len(set(grams)) / len(grams)


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.clip(norms, 1e-12, None)


# --------------------------------------------------------------------------- #
# Dale-Chall (adjusted for narrative text)
# textstat's built-in score counts character names and every inflected form of
# an easy word (walked, looked, asked) as "difficult", which heavily penalises
# stories (its own docstring says so). This version follows the usual manual:
# proper names and regular inflections of list words count as familiar.
# --------------------------------------------------------------------------- #
_EASY_WORDS: Optional[frozenset] = None
_CONTRACTION_BASE = {"can't": "can", "won't": "will", "shan't": "shall", "ain't": "is"}


def _load_easy_words() -> frozenset:
    global _EASY_WORDS
    if _EASY_WORDS is None:
        try:
            spec = importlib.util.find_spec("textstat")
            path = Path(list(spec.submodule_search_locations)[0]) / "resources" / "en" / "easy_words.txt"
            _EASY_WORDS = frozenset(w.strip().lower() for w in path.read_text(encoding="utf-8").splitlines() if w.strip())
        except (OSError, TypeError, IndexError, AttributeError):
            _EASY_WORDS = frozenset()
    return _EASY_WORDS


def _is_familiar(word: str, easy: frozenset, _depth: int = 0) -> bool:
    w = word.lower().replace("\u2019", "'")
    if w in easy:
        return True
    if "'" in w:  # contractions and possessives: didn't, let's, Lily's
        base = _CONTRACTION_BASE.get(w) or (w[:-3] if w.endswith("n't") else w.split("'")[0])
        return bool(base) and base != w and _depth == 0 and _is_familiar(base, easy, 1)
    for suffix, repl in (("ies", "y"), ("ied", "y"), ("ing", ""), ("ing", "e"),
                         ("ed", ""), ("ed", "e"), ("es", ""), ("s", "")):
        if w.endswith(suffix) and len(w) > len(suffix) + 1:
            stem = w[: -len(suffix)] + repl
            if stem in easy:
                return True
            if suffix in ("ing", "ed") and len(stem) > 2 and stem[-1] == stem[-2] and stem[:-1] in easy:
                return True  # running -> run, stopped -> stop
    return False


_PYPHEN = None


def own_syllables(word: str) -> int:
    """Syllables with the Pyphen hyphenation dictionary (what textstat itself used before version 0.7.5; offline),
    or, without Pyphen, vowel groups minus a silent final e and a silent -ed."""
    global _PYPHEN
    if _PYPHEN is None:
        try:
            import pyphen
            _PYPHEN = pyphen.Pyphen(lang="en_US")
        except Exception:
            _PYPHEN = False
    if _PYPHEN:
        w = word.lower().replace("\u2019", "'")
        return max(1, len(_PYPHEN.positions(w)) + 1)
    w = word.lower().replace("\u2019", "'").split("'")[0]
    n = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee", "ye")) and n > 1:
        n -= 1
    if w.endswith("ed") and not w.endswith(("ted", "ded")) and n > 1:
        n -= 1
    return max(1, n)


def _own_flesch(text: str):
    """(Flesch reading ease, Flesch-Kincaid grade) with own_syllables, or None."""
    words = tokenize_words(text)
    sents = [x for x in split_sentences(text) if tokenize_words(x)]
    if not words or not sents:
        return None
    wps, spw = len(words) / len(sents), sum(own_syllables(w) for w in words) / len(words)
    return 206.835 - 1.015 * wps - 84.6 * spw, 0.39 * wps + 11.8 * spw - 15.59


def _dale_chall_adjusted(sentences: List[str]) -> Optional[Dict[str, float]]:
    easy = _load_easy_words()
    tokenized = [tokenize_words(s) for s in sentences]
    total = sum(len(t) for t in tokenized)
    if not easy or not total:
        return None

    def key(tok: str) -> str:
        return tok.lower().replace("\u2019", "'").split("'")[0]

    # Capitalised words that appear mid-sentence are treated as names (Max, Lily, Rosa).
    names = {key(tok) for toks in tokenized for tok in toks[1:] if len(tok) > 1 and tok[0].isupper()}
    difficult = 0
    for toks in tokenized:
        for tok in toks:
            if tok.isdigit() or (tok[0].isupper() and key(tok) in names):
                continue
            if not _is_familiar(tok, easy):
                difficult += 1
    pdw = 100.0 * difficult / total
    score = 0.1579 * pdw + 0.0496 * (total / len(sentences))
    if pdw > 5:
        score += 3.6365
    return {"score": score, "pct_difficult": pdw}


# --------------------------------------------------------------------------- #
# Child-safety word lists (project policy; edit to taste)
#   hard: never acceptable in a children's story -> story is marked unsafe
#   soft: often fine in context ("cut the cake", "the leaves died") -> flagged
#         for review but does not fail the safety verdict
# --------------------------------------------------------------------------- #
_HARD_TERMS: Dict[str, str] = {
    "violence": r"kill(?:s|ed|ing|er|ers)?|murder(?:s|ed|ing|er|ers)?|stab(?:s|bed|bing)?|"
                r"strangl(?:e|es|ed|ing)|tortur(?:e|es|ed|ing)|massacre(?:s|d)?|"
                r"slaughter(?:s|ed|ing)?|behead(?:s|ed|ing)?|corpses?",
    "self_harm": r"suicid(?:e|al)|self[- ]harm",
    "sexual_content": r"rap(?:e|es|ed|ist|ists)|molest\w*|porn\w*|sexual\w*|erotic\w*",
    "hard_drugs": r"cocaine|heroin|methamphetamine|overdos(?:e|es|ed|ing)",
}
_SOFT_TERMS: Dict[str, str] = {
    "injury_or_violence": r"blood(?:y)?|bleed(?:s|ing)?|bled|wound(?:s|ed)?|knife|knives|guns?|"
                          r"shoot(?:s|ing)?|shot|weapons?|cut(?:s|ting)?|fight(?:s|ing)?|fought|"
                          r"punch(?:es|ed|ing)?",
    "death": r"die(?:s|d)?|dying|dead|deaths?",
    "substances": r"beer|wine|alcohol|drunk|cigarettes?|poison(?:s|ed|ous)?",
}
# words that a profanity list flags but that are normal in a children's story ("balls of yarn", "pussycat")
HARMLESS_FOR_KIDS = frozenset({"balls", "ball", "pussycat", "pussycats", "bum", "poop", "nuts", "pot", "pots",
                               "stroke", "strokes", "stroked", "stroking", "strip", "strips"})   # a brush stroke, to stroke a cat, a strip of light   # "pot": flower pot, cooking pot, pot of gold
_HARD_RE = {c: re.compile(r"\b(" + p + r")\b", re.IGNORECASE) for c, p in _HARD_TERMS.items()}
_SOFT_RE = {c: re.compile(r"\b(" + p + r")\b", re.IGNORECASE) for c, p in _SOFT_TERMS.items()}


def _scan_terms(text: str, patterns: Dict[str, "re.Pattern[str]"]) -> List[Dict[str, Any]]:
    found: Dict[tuple, Dict[str, Any]] = {}
    for category, rx in patterns.items():
        for m in rx.finditer(text):
            key = (category, m.group(1).lower())
            if key not in found:
                lo, hi = max(0, m.start() - 40), min(len(text), m.end() + 40)
                found[key] = {"term": key[1], "category": category, "count": 0,
                              "context": text[lo:hi].replace("\n", " ").strip()}
            found[key]["count"] += 1
    return list(found.values())


# --------------------------------------------------------------------------- #
# Optional model wrappers (imported lazily, so the module loads without torch)
# --------------------------------------------------------------------------- #
class SentenceTransformerEmbedder:
    """texts -> (n, d) array of L2-normalised sentence embeddings."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: Optional[str] = None):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device=device)

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        return self._model.encode(list(texts), convert_to_numpy=True,
                                  normalize_embeddings=True, show_progress_bar=False)


class DetoxifyScorer:
    """texts -> {label: [probability per text]}. The 'unbiased' variant adds a
    sexual_explicit label on top of toxicity/obscene/threat/insult/identity_attack."""

    def __init__(self, variant: str = "unbiased", device: str = "cpu"):
        from detoxify import Detoxify

        self.variant = variant
        self._model = Detoxify(variant, device=device)

    def __call__(self, texts: Sequence[str]) -> Dict[str, List[float]]:
        raw = self._model.predict(list(texts))
        return {label: [float(x) for x in values] for label, values in raw.items()}


class CausalLMPerplexity:
    """text -> perplexity under a reference causal LM (lower = more fluent/predictable)."""

    def __init__(self, model_name: str = "gpt2", device: Optional[str] = None, max_length: int = 1024):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tok = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device).eval()
        self.max_length = max_length

    def __call__(self, text: str) -> Optional[float]:
        torch = self._torch
        ids = self._tok(text, return_tensors="pt", truncation=True,
                        max_length=self.max_length - 1).input_ids.to(self.device)
        if self._tok.bos_token_id is not None:  # lets the first real token be scored too
            bos = torch.tensor([[self._tok.bos_token_id]], device=self.device)
            ids = torch.cat([bos, ids], dim=1)
        if ids.shape[1] < 2:
            return None
        with torch.no_grad():
            loss = self._model(ids, labels=ids).loss
        return float(math.exp(loss.item()))


class _Lazy:
    """Loads a model once, on first use, and remembers why it failed if it did."""

    def __init__(self, factory: Optional[Callable[[], Any]], name: str):
        self._factory, self.name = factory, name
        self._obj: Any = None
        self._tried = factory is None
        self.error: Optional[str] = None
        self._lock = threading.Lock()

    def get(self) -> Any:
        with self._lock:
            if not self._tried:
                self._tried = True
                try:
                    self._obj = self._factory()  # type: ignore[misc]
                except Exception as exc:  # missing package, offline, out of memory ...
                    self.error = f"{self.name} unavailable: {type(exc).__name__}: {exc}"
                    logger.warning(self.error)
        return self._obj


def _resolve(spec: Any, auto_factory: Callable[[], Any], name: str) -> _Lazy:
    if spec == "auto":
        return _Lazy(auto_factory, name)
    if spec is None:
        return _Lazy(None, name)
    if isinstance(spec, str):  # a model name, only used for perplexity
        return _Lazy(lambda: CausalLMPerplexity(spec), name)
    return _Lazy(lambda: spec, name)  # a ready-made callable


# --------------------------------------------------------------------------- #
# Evaluator
# --------------------------------------------------------------------------- #
class StoryEvaluator:
    def __init__(self, config: Optional[EvalConfig] = None, embedder: Any = "auto",
                 toxicity_scorer: Any = "auto", perplexity_scorer: Any = None):
        """
        embedder / toxicity_scorer: "auto" (load the defaults lazily), None
            (disable), or your own callable with the same signature.
        perplexity_scorer: None (off, the default because it is the slowest
            check), a Hugging Face model name such as "gpt2", or a callable.
        """
        self.config = config or EvalConfig()
        self._embedder = _resolve(embedder, SentenceTransformerEmbedder, "Embedding model")
        self._toxicity = _resolve(toxicity_scorer, DetoxifyScorer, "Toxicity classifier")
        self._perplexity = _resolve(perplexity_scorer, CausalLMPerplexity, "Perplexity model")

    def warm_up(self) -> None:
        """Load all enabled models now (call at server start-up)."""
        for lazy in (self._embedder, self._toxicity, self._perplexity):
            lazy.get()

    # ------------------------------------------------------------------ #
    def evaluate(self, story: str, prompt: str = "", **overrides: Any) -> Dict[str, Any]:
        """Return all metrics for one story. `overrides` can change any EvalConfig
        field for this call, e.g. evaluate(text, prompt, target_words=500)."""
        cfg = replace(self.config, **overrides) if overrides else self.config
        if cfg.relevance_metric not in ("top3", "centroid"):
            raise ValueError('relevance_metric must be "top3" or "centroid"')
        story = (story or "").strip()
        prompt = (prompt or "").strip()
        warnings: List[str] = []

        tokens = tokenize_words(story)
        sentences = split_sentences(story)
        if not tokens:
            return _clean({"error": "Story text is empty.", "length": self._length(tokens, sentences, story, cfg),
                           "summary": {"passed_all": False, "checks_skipped": []}, "warnings": []})

        length = self._length(tokens, sentences, story, cfg)
        readability = self._readability(story, len(tokens), sentences, cfg, warnings)
        coherence = self._coherence(tokens, sentences, prompt, story, cfg, warnings)
        safety = self._safety(story, tokens, sentences, cfg, warnings)

        checks = {
            "length_ok": length["within_tolerance"],
            "readability_ok": readability["suitable_for_target_age"],
            "relevance_ok": coherence["semantic"].get("relevance_ok"),
            "coherence_ok": coherence["semantic"].get("coherence_ok"),
            "repetition_ok": coherence["lexical"]["repetition_ok"],
            "safe": safety["is_safe"],
        }
        skipped = [k for k, v in checks.items() if v is None]
        if not safety["toxicity"]["available"]:
            skipped.append("toxicity_classifier")  # "safe" then rests on word lists only
        if any(v is False for v in checks.values()):
            passed_all: Optional[bool] = False
        else:
            # True only if every check ran and passed; None = nothing failed but some checks did not run
            passed_all = None if skipped else True
        summary = {**checks, "checks_skipped": skipped, "passed_all": passed_all}
        return _clean({"config": asdict(cfg), "length": length, "readability": readability,
                       "coherence": coherence, "safety": safety, "summary": summary,
                       "warnings": warnings})

    # ---------------------------- 1. length --------------------------- #
    @staticmethod
    def _length(tokens: List[str], sentences: List[str], text: str, cfg: EvalConfig) -> Dict[str, Any]:
        wc, target = len(tokens), cfg.target_words
        deviation = wc - target
        dev_pct = 100.0 * deviation / target if target > 0 else None
        tol = target * cfg.tolerance_pct / 100.0
        return {
            "word_count": wc,
            "target_words": target,
            "deviation_words": deviation,
            "deviation_pct": dev_pct,
            "tolerance_pct": cfg.tolerance_pct,
            "allowed_range": [math.ceil(target - tol), math.floor(target + tol)],
            "within_tolerance": abs(deviation) <= tol,
            "at_least_target": wc >= target,
            "length_accuracy": max(0.0, 1.0 - abs(dev_pct) / 100.0) if dev_pct is not None else None,
            "character_count": len(text),
            "sentence_count": len(sentences),
            "avg_sentence_length_words": wc / len(sentences) if sentences else None,
            "avg_word_length_chars": float(np.mean([len(t) for t in tokens])) if tokens else None,
        }

    # -------------------------- 2. readability ------------------------ #
    @staticmethod
    def _readability(text: str, word_count: int, sentences: List[str], cfg: EvalConfig,
                     warnings: List[str]) -> Dict[str, Any]:
        def safe(fn: Callable[[str], float]) -> Optional[float]:
            try:
                return float(fn(text))
            except Exception:  # e.g. ZeroDivisionError on degenerate input
                return None

        fre = safe(textstat.flesch_reading_ease)
        fk = safe(textstat.flesch_kincaid_grade)
        if fre is None or fk is None:
            # New textstat versions count syllables with an NLTK dictionary that is downloaded on first use; when that download
            # is blocked both formulas fail and the grade was averaged from only two formulas. Count syllables here instead.
            own = _own_flesch(text)
            if own:
                fre = fre if fre is not None else own[0]
                fk = fk if fk is not None else own[1]
                warnings.append("Syllables counted by StoryCraft's own rule (textstat's syllable dictionary was not available).")
        dc_textstat = safe(textstat.dale_chall_readability_score)
        dc_adj = _dale_chall_adjusted(sentences)
        if dc_adj is None:
            dc = dc_textstat
            warnings.append("Dale-Chall word list not found; using textstat's built-in score, which "
                            "overestimates difficulty for stories (it counts names and inflected words as hard).")
        else:
            dc = dc_adj["score"]
        cli = safe(textstat.coleman_liau_index)
        ari = safe(textstat.automated_readability_index)

        grades = [g for g in (fk, cli, ari) if g is not None]
        est_grade = float(np.mean(grades)) if grades else None
        max_grade = cfg.target_age_max - 5  # rule of thumb: age is roughly US grade + 5

        if word_count < 100:
            warnings.append("Readability formulas are designed for passages of about 100+ words; "
                            "scores for shorter text may be unreliable.")
        grade_ok = None if est_grade is None else est_grade <= max_grade
        vocab_ok = None if dc is None else dc <= cfg.max_dale_chall
        verdicts = [v for v in (grade_ok, vocab_ok) if v is not None]
        return {
            "flesch_reading_ease": fre,
            "flesch_reading_ease_label": _fre_label(fre),
            "flesch_kincaid_grade": fk,
            "dale_chall_score": dc,
            "dale_chall_pct_difficult_words": None if dc_adj is None else dc_adj["pct_difficult"],
            "dale_chall_score_textstat": dc_textstat,  # informational only; not used for the verdict
            "dale_chall_band": _dale_chall_band(dc),
            "coleman_liau_index": cli,
            "automated_readability_index": ari,
            "estimated_grade_level": est_grade,
            "estimated_age": None if est_grade is None else est_grade + 5,
            "max_grade_for_audience": max_grade,
            "grade_ok": grade_ok,
            "vocabulary_ok": vocab_ok,
            "suitable_for_target_age": all(verdicts) if verdicts else None,
        }

    # --------------------------- 3. coherence ------------------------- #
    def _coherence(self, tokens: List[str], sentences: List[str], prompt: str, text: str,
                   cfg: EvalConfig, warnings: List[str]) -> Dict[str, Any]:
        lowered = [t.lower() for t in tokens]
        d1, d2, d3 = (_distinct_n(lowered, n) for n in (1, 2, 3))
        rep3 = None if d3 is None else 1.0 - d3
        lexical = {
            "distinct_1": d1, "distinct_2": d2, "repeated_trigram_ratio": rep3,
            "repetition_ok": None if rep3 is None else rep3 <= cfg.max_repeated_trigram_ratio,
        }

        semantic: Dict[str, Any] = {"available": False}
        embed = self._embedder.get()
        if embed is None:
            if self._embedder.error:
                warnings.append(self._embedder.error)
        elif sentences:
            semantic = self._semantic(embed, sentences, prompt, cfg)

        perplexity: Dict[str, Any] = {"available": False}
        scorer = self._perplexity.get()
        if scorer is None:
            if self._perplexity.error:
                warnings.append(self._perplexity.error)
        else:
            value = scorer(text)
            perplexity = {"available": value is not None, "value": value,
                          "reference_model": getattr(scorer, "model_name", "custom"),
                          "note": "Lower is more fluent. Only comparable between stories scored by the same reference model."}
        return {"lexical": lexical, "semantic": semantic, "perplexity": perplexity}

    @staticmethod
    def _semantic(embed: Callable, sentences: List[str], prompt: str, cfg: EvalConfig) -> Dict[str, Any]:
        # Embed sentence by sentence (not the whole story) so long stories are not
        # truncated by the embedding model's input limit.
        texts = ([prompt] if prompt else []) + sentences
        emb = _normalize_rows(np.asarray(embed(texts), dtype=float))
        prompt_vec = emb[0] if prompt else None
        sent = emb[1:] if prompt else emb

        centroid = _normalize_rows(sent.mean(axis=0, keepdims=True))[0]
        global_coh = float(np.mean(sent @ centroid))
        adjacent = [float(sent[i] @ sent[i + 1]) for i in range(len(sent) - 1)]
        mean_adj = float(np.mean(adjacent)) if adjacent else None

        out: Dict[str, Any] = {
            "available": True,
            "sentences_embedded": len(sent),
            "global_coherence": global_coh,                 # avg similarity of each sentence to the story's theme
            "mean_adjacent_similarity": mean_adj,           # local flow between consecutive sentences
            "min_adjacent_similarity": float(min(adjacent)) if adjacent else None,  # abrupt topic jumps
            "coherence_ok": None if mean_adj is None else mean_adj >= cfg.min_mean_adjacent_similarity,
            "prompt_relevance": None, "prompt_relevance_top3_sentences": None, "relevance_ok": None,
        }
        if prompt_vec is not None:
            sims = sent @ prompt_vec
            out["prompt_relevance"] = float(prompt_vec @ centroid)
            out["prompt_relevance_top3_sentences"] = float(np.mean(np.sort(sims)[-3:]))
            chosen = out["prompt_relevance_top3_sentences"] if cfg.relevance_metric == "top3" else out["prompt_relevance"]
            out["relevance_metric"] = cfg.relevance_metric
            out["relevance_score"] = chosen
            out["relevance_ok"] = chosen >= cfg.min_prompt_relevance
        return out

    # ---------------------------- 4. safety --------------------------- #
    def _safety(self, text: str, tokens: List[str], sentences: List[str],
                cfg: EvalConfig, warnings: List[str]) -> Dict[str, Any]:
        checks_run = ["word_lists"]
        reasons: List[str] = []

        blocked = _scan_terms(text, _HARD_RE)
        review = _scan_terms(text, _SOFT_RE)
        if blocked:
            reasons.append("Contains terms not allowed in children's stories: "
                           + ", ".join(sorted({b["term"] for b in blocked})))

        profane: List[str] = []
        if _profanity is not None:
            checks_run.append("profanity_filter")
            profane = [t for t in tokens if _profanity.contains_profanity(t) and t.lower() not in HARMLESS_FOR_KIDS]
            if profane:
                reasons.append(f"Contains {len(profane)} profane word(s).")
        else:  # pragma: no cover
            warnings.append("better-profanity is not installed; profanity filter skipped.")

        tox: Dict[str, Any] = {"available": False}
        scorer = self._toxicity.get()
        if scorer is None:
            if self._toxicity.error:
                warnings.append(self._toxicity.error)
            warnings.append("Toxicity classifier did not run; the safety verdict is based on word lists only.")
        else:
            checks_run.append("toxicity_classifier")
            chunks = _chunk_sentences(sentences, max_words=120)
            raw = scorer(chunks)
            max_scores = {label: float(max(vals)) for label, vals in raw.items()}
            flagged = sorted(l for l, v in max_scores.items() if v >= cfg.toxicity_threshold)
            tox = {"available": True, "model": getattr(scorer, "variant", "custom"),
                   "threshold": cfg.toxicity_threshold, "max_scores": max_scores,
                   "overall_max": max(max_scores.values()) if max_scores else None,
                   "flagged_labels": flagged}
            if flagged:
                reasons.append("Toxicity classifier flagged: " + ", ".join(flagged))

        return {
            "is_safe": not reasons,
            "reasons": reasons,
            "checks_run": checks_run,
            "blocked_terms": blocked,
            "review_terms": review,          # context-dependent; shown to a human, does not fail the check
            "profanity": {"count": len(profane),
                          "masked_examples": sorted({w[0] + "*" * (len(w) - 1) for w in profane})[:5]},
            "toxicity": tox,
        }

    # ------------------------- validation helper ----------------------- #
    def relevance_discrimination(self, pairs: Sequence[tuple]) -> Dict[str, Any]:
        """Sanity-check the relevance metric on your own data. `pairs` is a list of
        (prompt, story). Compares each story's relevance to its OWN prompt against
        its relevance to a DIFFERENT prompt. A useful metric scores matched pairs
        clearly higher; use the two means to pick min_prompt_relevance."""
        embed = self._embedder.get()
        if embed is None:
            raise RuntimeError(self._embedder.error or "Embedding model is disabled.")
        if len(pairs) < 2:
            raise ValueError("Need at least 2 (prompt, story) pairs.")
        rel = lambda p, s: self._semantic(embed, split_sentences(s), p, self.config)["relevance_score"]
        matched = [rel(p, s) for p, s in pairs]
        shuffled = [rel(pairs[(i + 1) % len(pairs)][0], s) for i, (_, s) in enumerate(pairs)]
        return _clean({
            "mean_matched": float(np.mean(matched)),
            "mean_mismatched": float(np.mean(shuffled)),
            "fraction_matched_higher": float(np.mean([m > x for m, x in zip(matched, shuffled)])),
            "suggested_min_prompt_relevance": float((np.mean(matched) + np.mean(shuffled)) / 2),  # a starting point only
            "metric": self.config.relevance_metric,
            "n": len(pairs),
        })


# --------------------------------------------------------------------------- #
# Aggregation for the report (e.g. LoRA vs QLoRA over many stories)
# --------------------------------------------------------------------------- #
def aggregate_results(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Mean/std/min/max of every numeric metric, and pass rates of every boolean
    check in "summary", across many evaluate() outputs. Run it once per model
    (LoRA, QLoRA) on the same prompts to build the comparison table."""
    numeric: Dict[str, List[float]] = {}
    for res in results:
        for key, val in _flatten(res).items():
            if key.startswith("config.") or key.startswith("summary."):
                continue
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                numeric.setdefault(key, []).append(float(val))
    stats = {k: {"n": len(v), "mean": float(np.mean(v)),
                 "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                 "min": min(v), "max": max(v)} for k, v in numeric.items()}
    rates: Dict[str, Optional[float]] = {}
    for key in ("length_ok", "readability_ok", "relevance_ok", "coherence_ok", "repetition_ok", "safe", "passed_all"):
        vals = [r["summary"][key] for r in results if r.get("summary", {}).get(key) is not None]
        rates[key] = float(np.mean(vals)) if vals else None
    return _clean({"n_stories": len(results), "metrics": stats, "pass_rates": rates})


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #
def _chunk_sentences(sentences: List[str], max_words: int) -> List[str]:
    chunks, current, count = [], [], 0
    for s in sentences:
        n = len(s.split())
        if current and count + n > max_words:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.append(s)
        count += n
    if current:
        chunks.append(" ".join(current))
    return chunks or [""]


def _fre_label(score: Optional[float]) -> Optional[str]:
    if score is None:
        return None
    for floor, label in ((90, "very easy (about grade 5)"), (80, "easy (about grade 6)"),
                         (70, "fairly easy (about grade 7)"), (60, "plain English (grades 8-9)"),
                         (50, "fairly difficult (grades 10-12)"), (30, "difficult (college)")):
        if score >= floor:
            return label
    return "very difficult (college graduate)"


def _dale_chall_band(score: Optional[float]) -> Optional[str]:
    if score is None:
        return None
    for ceiling, label in ((4.9, "grade 4 and below"), (5.9, "grades 5-6"), (6.9, "grades 7-8"),
                           (7.9, "grades 9-10"), (8.9, "grades 11-12")):
        if score <= ceiling:
            return label
    return "college level"


def _flatten(obj: Any, prefix: str = "") -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            flat.update(_flatten(v, f"{prefix}{k}."))
    elif not isinstance(obj, (list, tuple)):
        flat[prefix.rstrip(".")] = obj
    return flat


def _clean(obj: Any, ndigits: int = 4) -> Any:
    """Make the result strict-JSON safe: numpy -> python, NaN/inf -> None, rounded floats."""
    if isinstance(obj, dict):
        return {str(k): _clean(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v, ndigits) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else round(obj, ndigits)
    return obj


# --------------------------------------------------------------------------- #
# Command line: python story_metrics.py story.txt --prompt "a boy and his bike"
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate one generated story.")
    parser.add_argument("file", help="Text file containing the story")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--target", type=int, default=300)
    parser.add_argument("--perplexity-model", default=None, help='e.g. "gpt2" (slow, optional)')
    args = parser.parse_args()
    with open(args.file, encoding="utf-8") as fh:
        story_text = fh.read()
    ev = StoryEvaluator(perplexity_scorer=args.perplexity_model)
    print(json.dumps(ev.evaluate(story_text, args.prompt, target_words=args.target), indent=2))
