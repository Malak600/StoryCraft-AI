"""
compare_results.py

Reads results_lora.json and results_qlora.json (produced by train_compare.py)
and prints the final side-by-side metrics matrix -- this is the table to put
directly in your report / show your professor.

Usage:
    python compare_results.py
"""

import json
import os

ROWS = [
    ("Dataset size (stories)", "dataset_size", "{}"),
    ("Examples seen in training", "examples_seen", "{}"),
    ("Trainable parameters", "trainable_params", "{:,}"),
    ("Trainable %", "trainable_pct", "{}%"),
    ("Total training time (s)", "total_train_time_seconds", "{}s"),
    ("Time per step (s)", "seconds_per_step", "{}s"),
    ("Peak GPU memory (MB)", "peak_gpu_memory_mb", "{} MB"),
    ("Final training loss", "final_train_loss", "{:.4f}"),
    ("Validation perplexity", "eval_perplexity", "{:.3f}"),
    ("Inference time per story (s)", "inference_seconds_per_story", "{}s"),
]


def load(path):
    if not os.path.exists(path):
        print(f"Missing {path} -- run train_compare.py for that method first.")
        return None
    with open(path) as f:
        return json.load(f)


def fmt(value, pattern):
    if value is None:
        return "n/a"
    try:
        return pattern.format(value)
    except Exception:
        return str(value)


def main():
    lora = load("results_lora.json")
    qlora = load("results_qlora.json")
    if not lora or not qlora:
        return

    col1, col2 = 32, 20
    print(f"{'Metric':<{col1}}{'LoRA':<{col2}}{'QLoRA':<{col2}}")
    print("-" * (col1 + col2 * 2))
    for label, key, pattern in ROWS:
        print(f"{label:<{col1}}{fmt(lora.get(key), pattern):<{col2}}{fmt(qlora.get(key), pattern):<{col2}}")

    faster = "LoRA" if lora["seconds_per_step"] < qlora["seconds_per_step"] else "QLoRA"
    leaner = "LoRA" if lora["peak_gpu_memory_mb"] < qlora["peak_gpu_memory_mb"] else "QLoRA"
    print(f"\nFaster training (this run): {faster}")
    print(f"Lower peak GPU memory (this run): {leaner}")

    for label, data in [("LoRA", lora), ("QLoRA", qlora)]:
        if data.get("examples_seen", 0) < 1000:
            print(f"\nWARNING: {label} run only trained on {data['examples_seen']} examples "
                  f"(below the 1000-story minimum) -- rerun with more --steps before presenting this.")


if __name__ == "__main__":
    main()
