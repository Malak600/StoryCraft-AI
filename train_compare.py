"""
train_compare.py

Fine-tunes a base model on your story dataset using EITHER LoRA or QLoRA
(chosen with --method), and logs the real metrics matrix your professor
asked for: trainable parameters, peak GPU memory, training time, training
loss, validation perplexity, and inference latency.

Run this script twice -- once per method -- then run compare_results.py to
get the final side-by-side table.

Usage:
    python train_compare.py --method lora  --data stories_dataset.jsonl --steps 200
    python train_compare.py --method qlora --data stories_dataset.jsonl --steps 200
"""

import argparse
import json
import time

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"

# Old GPUs (like the free Colab T4) do not support bf16 natively; use fp16 there.
USE_BF16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
COMPUTE_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16


def format_example(example):
    text = f"### Instruction:\n{example['instruction']}\n\n### Story:\n{example['story']}"
    return {"text": text}


def load_model_and_tokenizer(method: str):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if method == "qlora":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=COMPUTE_DTYPE,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, quantization_config=bnb_config, device_map="auto"
        )
        model = prepare_model_for_kbit_training(model)
    else:  # plain LoRA on a full-precision frozen base
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, torch_dtype=COMPUTE_DTYPE, device_map="auto"
        )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    return model, tokenizer


def count_trainable_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["lora", "qlora"], required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out_path = args.out or f"results_{args.method}.json"

    print(f"Loading model with method={args.method}...")
    model, tokenizer = load_model_and_tokenizer(args.method)
    trainable, total = count_trainable_params(model)
    print(f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.3f}%)")

    print("Loading dataset...")
    raw = load_dataset("json", data_files=args.data, split="train")
    dataset_size = len(raw)
    raw = raw.train_test_split(test_size=0.05, seed=42)
    train_ds = raw["train"].map(format_example)
    eval_ds = raw["test"].map(format_example)

    # How many training examples this run will actually see.
    examples_seen = args.steps * args.batch_size
    print(f"Dataset has {dataset_size} stories. This run will see {examples_seen} "
          f"examples ({args.steps} steps x {args.batch_size} batch size).")
    if examples_seen < len(train_ds):
        min_steps = -(-len(train_ds) // args.batch_size)  # ceil division
        print(f"WARNING: {examples_seen} < {len(train_ds)} available training stories. "
              f"To train on the full set at least once, use --steps {min_steps} "
              f"(or more, for multiple epochs).")

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=512, padding="max_length")

    train_tok = train_ds.map(tokenize, batched=True, remove_columns=train_ds.column_names)
    eval_tok = eval_ds.map(tokenize, batched=True, remove_columns=eval_ds.column_names)

    collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=f"./checkpoints_{args.method}",
        per_device_train_batch_size=args.batch_size,
        max_steps=args.steps,
        logging_steps=10,
        save_strategy="no",
        eval_strategy="no",
        bf16=USE_BF16,
        fp16=not USE_BF16,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        data_collator=collator,
    )

    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    train_result = trainer.train()
    total_train_time = time.time() - start
    peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    print("Evaluating validation perplexity...")
    eval_metrics = trainer.evaluate(eval_dataset=eval_tok)
    eval_loss = eval_metrics.get("eval_loss")
    perplexity = float(torch.exp(torch.tensor(eval_loss))) if eval_loss is not None else None

    print("Measuring inference latency on one sample story...")
    model.eval()
    sample_prompt = "### Instruction:\nWrite a short story for young children. The tone should be gentle.\n\n### Story:\n"
    inputs = tokenizer(sample_prompt, return_tensors="pt").to(model.device)
    infer_start = time.time()
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=300, do_sample=True, temperature=0.8)
    inference_seconds = time.time() - infer_start

    results = {
        "method": args.method,
        "base_model": BASE_MODEL,
        "dataset_size": dataset_size,
        "examples_seen": examples_seen,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100 * trainable / total, 4),
        "steps": args.steps,
        "total_train_time_seconds": round(total_train_time, 2),
        "seconds_per_step": round(total_train_time / args.steps, 3),
        "peak_gpu_memory_mb": round(peak_memory_mb, 1),
        "final_train_loss": train_result.training_loss,
        "eval_loss": eval_loss,
        "eval_perplexity": perplexity,
        "inference_seconds_per_story": round(inference_seconds, 2),
    }

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved metrics to {out_path}:")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
