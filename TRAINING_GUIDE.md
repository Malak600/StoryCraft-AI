# Fixing Both Professor Notes

## Note 1: "You need a metrics matrix comparing LoRA vs QLoRA"

Right now your app only *cites* published numbers (from the LoRA and QLoRA
papers). Your professor wants YOUR OWN measured results, from YOUR OWN
training run, on YOUR OWN model and dataset. That's the difference between
a literature review and an experiment.

### The metrics matrix to collect (run each method once, fill this in)

| Metric | What it measures | How it's logged |
|---|---|---|
| **Dataset size / examples seen** | Proof you trained on at least 1000 stories, not just generated them | Printed and saved automatically; `compare_results.py` warns if either run is under 1000 |
| **Trainable parameters** | How much of the model is actually being updated | `peft` reports this automatically when you wrap the model |
| **Peak GPU memory (MB)** | The real memory cost difference between LoRA and QLoRA | `torch.cuda.max_memory_allocated()` |
| **Time per training step (s)** | Raw training speed | Wall-clock timer around each step |
| **Total training time for N steps** | End-to-end speed comparison | Wall-clock timer around the whole loop |
| **Final training loss** | Whether the model is actually learning | Standard cross-entropy loss, logged each step |
| **Validation perplexity** | A proxy for output quality (lower = better) | Computed on a held-out slice you don't train on |
| **Inference latency (s/story)** | How fast the *trained* model generates a 300-word story afterward | Wall-clock timer around `model.generate()` |

The script below (`train_compare.py`) logs every one of these automatically
and writes them to `results_lora.json` / `results_qlora.json`. Run it twice
— once with `--method lora`, once with `--method qlora` — then run
`compare_results.py` to get the final side-by-side table to show your
professor.

## Note 2: "Train your dataset with a model — how, and which model?"

Three decisions, explained below: **which base model**, **what data**, and
**the actual training steps**.

### Which model

**Recommended: Qwen2.5-3B-Instruct**
- Open-weight, Apache 2.0 license (free to use for a graduation project)
- Strong instruction-following already, so it fine-tunes well for following
  audience/length/tone instructions specifically
- Small enough (3B) that **both** LoRA and QLoRA comfortably fit on a free
  Google Colab T4 GPU (16GB) — important, because if the model is too big,
  LoRA might fail to fit at all and you won't get a fair comparison
- Alternative if you want a bigger, more "serious" model for the report:
  **Mistral-7B-Instruct-v0.3**. A 7B model is a legitimate, realistic choice
  to mention in your report too — but expect LoRA (full 16-bit base) to be
  noticeably tighter on a free T4's 16GB, while QLoRA fits with headroom to
  spare. That contrast is actually a *good result* to report: it's a real,
  measured demonstration of exactly why QLoRA exists.

### What data ("database")

You don't have a hand-labeled story dataset, so build one this way:

1. **Base corpus: TinyStories** (free, on Hugging Face `datasets`) — a
   dataset of ~2 million short, simple stories specifically generated to be
   understandable by young children. This matches your audience requirement
   directly without you writing 2 million stories yourself.
2. **Turn it into instruction-following data**: `prepare_dataset.py` below
   downloads TinyStories, buckets each story by word count into
   short/medium/long (your "length" parameter), and applies a simple
   keyword-based tone tag (adventurous / gentle / funny / lighthearted) —
   transparent, explainable, and good enough for a graduation project (you
   can say in your report: "tone labels were assigned heuristically based on
   keyword presence, as a lightweight approximation; a production system
   would use a trained classifier instead").
3. Output: a JSONL file of
   `{"instruction": "Write a short, gentle story for children about...",
   "story": "..."}` pairs — exactly the instruction/response shape you fine-tune on.

### The actual training steps

```bash
pip install torch transformers peft bitsandbytes datasets accelerate

# 1. Build the dataset: at least 1000 stories (your professor's requirement)
python prepare_dataset.py --out stories_dataset.jsonl --limit 1200

# 2. Train with LoRA -- steps x batch_size must be >= dataset size to
#    actually train on all of it, not just have it sitting in the file.
#    1200 stories, 95% train split = 1140; batch_size 2 -> steps = 570
python train_compare.py --method lora --data stories_dataset.jsonl --steps 570 --batch_size 2

# 3. Same for QLoRA -- use the SAME steps/batch_size so the comparison is fair
python train_compare.py --method qlora --data stories_dataset.jsonl --steps 570 --batch_size 2

# 4. Produce the final comparison table (also verifies both runs hit 1000+)
python compare_results.py
```

**Important: always use the same `--steps` and `--batch_size` for both LoRA
and QLoRA runs.** If one method sees more training examples than the other,
the comparison isn't fair anymore — any speed/quality difference you report
could just be because one run did more work, not because of the method
itself.

`prepare_dataset.py` will print a warning and tell you the exact `--steps`
value needed if your chosen steps×batch_size would see fewer stories than
your dataset actually has — use that number.

Run this on **Google Colab** (free T4 GPU) if your own machine has no GPU —
upload the four scripts, run the same four commands in a Colab cell. At
~570 steps, each run takes roughly 30-45 minutes on a free T4 — budget
1.5-2 hours total for both runs before your meeting.
