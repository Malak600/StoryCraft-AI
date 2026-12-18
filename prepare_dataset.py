"""
prepare_dataset.py

Builds a labeled {instruction, story} dataset for fine-tuning, from the
TinyStories dataset (free, child-appropriate, ~2M short stories).

Why TinyStories: it's already written to be understandable by young
children, so it matches this project's "audience = Children" requirement
without needing you to write or license your own story corpus.

Length and tone are NOT in the raw dataset, so this script adds them:
  - length: bucketed from the actual word count (ground truth, not guessed)
  - tone: a simple keyword-based heuristic (transparent, explainable,
    good enough for a graduation project -- document this choice in your
    report as a known simplification)

Usage:
    pip install datasets
    python prepare_dataset.py --out stories_dataset.jsonl --limit 3000
"""

import argparse
import json
import re

from datasets import load_dataset

TONE_KEYWORDS = {
    "adventurous": ["adventure", "explore", "journey", "quest", "brave", "forest", "mountain", "treasure"],
    "funny":       ["laugh", "giggle", "silly", "funny", "joke", "tickle"],
    "gentle":      ["gentle", "quiet", "calm", "soft", "sleep", "cuddle", "warm", "hug"],
    "lighthearted": [],  # default fallback when no other tone keyword matches
}


def guess_tone(text: str) -> str:
    lower = text.lower()
    scores = {tone: sum(lower.count(kw) for kw in kws) for tone, kws in TONE_KEYWORDS.items() if kws}
    best_tone = max(scores, key=scores.get) if scores else "lighthearted"
    return best_tone if scores.get(best_tone, 0) > 0 else "lighthearted"


def length_bucket(word_count: int) -> str:
    if word_count < 150:
        return "short"
    if word_count < 350:
        return "medium"
    return "long"


def build_instruction(length: str, tone: str) -> str:
    return (
        f"Write a {length} story for young children. "
        f"The tone should be {tone}. Use simple, healthy, age-appropriate language only."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="stories_dataset.jsonl")
    parser.add_argument("--limit", type=int, default=3000, help="Number of examples to include")
    args = parser.parse_args()

    print("Downloading TinyStories (this may take a few minutes the first time)...")
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)

    written = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for row in ds:
            story = row["text"].strip()
            word_count = len(story.split())
            if word_count < 30:
                continue  # skip near-empty rows

            length = length_bucket(word_count)
            tone = guess_tone(story)
            instruction = build_instruction(length, tone)

            f.write(json.dumps({"instruction": instruction, "story": story}) + "\n")
            written += 1
            if written >= args.limit:
                break

    print(f"Wrote {written} examples to {args.out}")


if __name__ == "__main__":
    main()
