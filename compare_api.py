"""
compare_api.py: write the SAME idea with the fine-tuned LoRA and QLoRA models (served from your Colab GPU, see
StoryCraft_Model_Server_Colab.ipynb) and measure both stories with the same metrics module used in the experiment.

  POST /compare        {idea, words, enforce_length}   headers: X-Model-URL, X-Model-Key (+ X-CF-Account / X-CF-Token for the judge)
  GET  /compare/ping   headers: X-Model-URL             is the model server reachable?
"""
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import requests
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

import generate_api as g

router = APIRouter()
POLL_SECONDS = 3


def _base(url):
    url = (url or os.environ.get("MODEL_SERVER_URL") or "").strip().rstrip("/")
    if not re.match(r"^https://[a-zA-Z0-9.-]+(:\d+)?$", url):
        raise HTTPException(400, "The model server address in Settings must look like https://something.trycloudflare.com (copy it from the Colab notebook).")
    return url


_JUNK_LINE = re.compile(r"(?im)^\s*(?:\*\*|#{1,4}\s|note\s*:|notes\s*:|educational value|age[- ]appropriate|instruction|disclaimer|word count|discussion questions?|questions? for|answer key|\[end|---)")
_JUNK_INLINE = re.compile(r"(?i)(?:float\s*:|margin\s*:|\.flt|style\s*=|</?[a-z]+[^>]*>|instruction complete|###)")
_THE_END = re.compile(r"(?im)^\s*the end\.?\s*$")


def clean_story(text):
    """A fine-tuned model that is forced to keep writing (to reach a long word count) can run past the end of the story into notes,
    'educational value' lists or broken code. Keep only the story: stop at 'The End', at the first note/list heading, or at the first junk."""
    s = (text or "").replace("\r", "").strip()
    m = _THE_END.search(s)
    if m:
        s = s[:m.start()].rstrip()
    for rx in (_JUNK_LINE, _JUNK_INLINE):
        m = rx.search(s)
        if m and m.start() > len(s) * 0.25:
            s = s[:m.start()].rstrip()
    end = max(s.rfind("."), s.rfind("!"), s.rfind("?"))
    if end > len(s) * 0.6:
        s = s[: end + 1]
    return s.strip()


class CompareRequest(BaseModel):
    idea: str = Field(..., min_length=2, max_length=300)
    words: int = Field(300, ge=50, le=1000)
    enforce_length: bool = True
    base_seconds: Optional[float] = Field(None, ge=0, le=36000)   # how long StoryCraft took to write that story with Llama
    base_story: Optional[str] = Field(None, max_length=20000)     # the story StoryCraft already wrote for this idea (third model)


def measure(story, idea, words, ended, extra, acct, token):
    """One row, in the same shape as the 50 saved test stories (plus speed and a language-model relevance score)."""
    m = g._evaluator().evaluate(story, idea, target_words=words)
    L, R, C = m["length"], m["readability"], m["coherence"]["lexical"]
    row = {"idea": idea, "story": story, "words": L["word_count"], "dev_pct": round(L["deviation_pct"], 1), "on_length": bool(L["within_tolerance"]),
           "grade": round(R["estimated_grade_level"], 2), "flesch": round(R["flesch_reading_ease"], 1),
           "difficult_pct": round(R["dale_chall_pct_difficult_words"], 1), "rep_pct": round(C["repeated_trigram_ratio"] * 100, 1),
           "rep_ok": bool(C["repetition_ok"]), "read_ok": R["suitable_for_target_age"], "ended": bool(ended), "relevance": None, "safe": None,
           "relevance_llm": None, "min_age": None}
    cl = g.clarity(story, "child")
    row.update({"avg_sentence": cl["avg_sentence_words"], "long_sentence_pct": cl["long_sentence_pct"], "clear_ok": cl["clear_ok"]})
    try:                                                         # how easy the story is for a child of each age (age_fit.py)
        import age_fit
        row["age_fit"] = {k[0]: age_fit.from_metrics(story, k[0], idea, m)["score"] for k in age_fit.AGES}
    except Exception:
        row["age_fit"] = None
    row.update(extra)
    g.start_clock(40)                                            # threads are reused: never inherit an old, expired time budget
    try:
        rating = g.age_rating(idea, story, acct, token)          # (min age, reason, relevance 1-5) from the language model
    except HTTPException:
        rating = None
    if rating:
        row["min_age"] = rating[0]
        row["relevance_llm"] = rating[2] if len(rating) > 2 else None
    row["logic_pct"] = row["logic_problems"] = None
    g.start_clock(40)
    try:
        lg = g.logic_rating(story, acct, token)                  # (percent, problems found, reason) from the language model judge
    except HTTPException:
        lg = None
    if lg:
        row["logic_pct"], row["logic_problems"] = lg[0], lg[1]
    row["safe"] = bool(m["safety"]["is_safe"]) and (row["min_age"] is None or row["min_age"] <= 12)
    return row


def model_write(base, key, method, idea, words, enforce_length=True):
    """One story from the fine-tuned model server (LoRA or QLoRA adapter on Kaggle or Colab)."""
    if True:
        body = {"method": method, "idea": idea, "words": words, "enforce_length": enforce_length}
        hdr = {"X-Model-Key": key}
        try:
            r = requests.post(base + "/start", headers=hdr, timeout=30, json=body)
            if r.status_code == 404:           # an older Colab notebook without /start: one long request (fails above ~100 s on the free tunnel)
                if words > 300:
                    raise HTTPException(409, "OLD COLAB NOTEBOOK: this model server is the old version, so stories above 300 words time out (error 524). Stop the Colab cell, open the NEW StoryCraft_Model_Server_Colab.ipynb, run it again, and paste the new address and key in Settings.")
                r = requests.post(base + "/write", headers=hdr, timeout=120 + int(words * 0.6), json=body)
            else:
                if r.status_code == 200:
                    jid, deadline, bad = r.json()["job"], time.time() + 240 + words * 1.2, 0
                    while time.time() < deadline:
                        time.sleep(POLL_SECONDS)
                        try:
                            q = requests.get(base + "/result/" + jid, headers=hdr, timeout=30)
                        except requests.RequestException:
                            bad += 1
                            if bad > 8: raise
                            continue
                        if q.status_code != 200:
                            bad += 1
                            if bad > 8: raise HTTPException(502, f"The model server answered {q.status_code} while the story was being written.")
                            continue
                        j = q.json()
                        if j.get("status") == "done": return j["result"]
                        if j.get("status") == "error": raise HTTPException(502, "The model server failed: " + str(j.get("detail")))
                    raise HTTPException(504, "The model server took too long. Try fewer words.")
        except requests.RequestException as e:
            raise HTTPException(502, f"Cannot reach the model server ({e.__class__.__name__}). Is the Colab cell still running?")
        if r.status_code == 401:
            raise HTTPException(401, "The model server key is wrong. Copy the KEY printed by the Colab notebook.")
        if r.status_code != 200:
            raise HTTPException(502, f"The model server answered {r.status_code}: {r.text[:200]}")
        return r.json()


@router.get("/compare/ping")
def ping(x_model_url: Optional[str] = Header(None)):
    base = _base(x_model_url)
    try:
        r = requests.get(base + "/health", timeout=15)
    except requests.RequestException as e:
        raise HTTPException(502, f"Cannot reach the model server ({e.__class__.__name__}). Is the Colab cell still running?")
    if r.status_code != 200:
        raise HTTPException(502, f"The model server answered {r.status_code}.")
    out = r.json()
    out["async_jobs"] = False        # does this Colab notebook have the new /start endpoint?
    try:
        out["async_jobs"] = requests.post(base + "/start", headers={"X-Model-Key": "x"}, json={}, timeout=15).status_code != 404
    except requests.RequestException:
        pass
    return out


@router.post("/compare")
def compare(req: CompareRequest, x_model_url: Optional[str] = Header(None), x_model_key: Optional[str] = Header(None),
            x_cf_account: Optional[str] = Header(None), x_cf_token: Optional[str] = Header(None)):
    base = _base(x_model_url)
    x_model_key = x_model_key or os.environ.get("MODEL_SERVER_KEY")
    if not x_model_key:
        raise HTTPException(400, "The model server key is missing. Paste it in Settings (gear icon, Model server).")

    def call(method):
        return model_write(base, x_model_key, method, req.idea, req.words, req.enforce_length)

    # Speed: the GPU writes the two stories one after the other (so the measured writing times stay fair), but everything else runs at the
    # same time: the general model (Llama on Cloudflare) writes its story while the GPU works, and each story is measured while the next one is written.
    t_start = time.time()
    pool = ThreadPoolExecutor(max_workers=4)
    base_text = (req.base_story or "").strip()

    def base_job():
        text, secs = base_text, req.base_seconds                   # the story StoryCraft already wrote, and how long that took
        if not text and x_cf_account and x_cf_token:               # typed idea: let the general model write it as well (and time it)
            t0 = time.time()
            try:
                text = g.generate(g.GenerateRequest(idea=req.idea, max_words=req.words, language="en", audience="child"), x_cf_account, x_cf_token)["story"]
                secs = round(time.time() - t0, 1)
            except Exception:
                text = ""
        return measure(text, req.idea, req.words, True, {"seconds": secs, "is_base": True}, x_cf_account, x_cf_token) if text else None

    base_future = pool.submit(base_job)
    futures = {}
    try:
        for method in ("lora", "qlora"):
            d = call(method)
            n = req.words
            raw0 = d["story"]
            d["story"] = clean_story(raw0)
            d["cleaned_words"] = len(raw0.split()) - len(d["story"].split())
            story0 = d["story"]
            if len(story0.split()) > n + g.slack(n):                   # too long: drop whole minor sentences, never cut mid-sentence
                d["story"] = g.trim_to_window(story0, n, n + g.slack(n))
                d["trimmed_words"] = len(story0.split()) - len(d["story"].split())
            futures[method] = pool.submit(measure, d["story"], req.idea, req.words, d.get("ended_naturally"),
                                          {"trimmed_words": d.get("trimmed_words", 0), "cleaned_words": d.get("cleaned_words", 0), "seconds": d.get("seconds"), "tok_s": d.get("tokens_per_second"),
                                           "new_tokens": d.get("new_tokens"), "peak_vram_mib": d.get("peak_vram_mib")}, x_cf_account, x_cf_token)
        out = {m: f.result() for m, f in futures.items()}
        try:
            base_res = base_future.result()
        except Exception:
            base_res = None
        if base_res:
            out["base"] = base_res
    finally:
        pool.shutdown(wait=False)
    out["seconds_total"] = round(time.time() - t_start, 1)
    out["words_requested"] = req.words
    out["enforce_length"] = req.enforce_length
    return out
