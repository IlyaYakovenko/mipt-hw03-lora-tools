"""Train a LoRA adapter on the supplied training split only."""
import argparse
import json
import random
import time
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainingArguments)
from common import prompt

MODEL = "Qwen/Qwen3.5-0.8B"
ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--target", choices=["all", "attention"], default="all")
    p.add_argument("--quantized", action="store_true")
    p.add_argument("--max-examples", type=int, default=5000)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--negative-fraction", type=float, default=0.25)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--resume-from-checkpoint", default=None)
    args = p.parse_args()
    random.seed(42)
    torch.manual_seed(42)
    with open(args.train, encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()][:args.max_examples]
    augmented = list(rows)
    for row in rows:
        names = {call["name"] for call in row["answers"]}
        candidates = [tool["name"] for tool in row["tools"] if tool["name"] in names]
        if candidates and random.random() < args.negative_fraction:
            missing = random.choice(candidates)
            augmented.append({**row, "tools": [t for t in row["tools"] if t["name"] != missing], "answers": []})
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    examples = []
    for row in augmented:
        start = tok(prompt(tok, row), add_special_tokens=False)["input_ids"]
        end = tok(json.dumps(row["answers"], ensure_ascii=False) + tok.eos_token, add_special_tokens=False)["input_ids"]
        if len(start) + len(end) <= args.max_length:
            examples.append({"input_ids": start + end, "labels": [-100] * len(start) + end})
    if not examples:
        raise ValueError("No examples fit --max-length")
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16) if args.quantized else None
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, device_map="auto", quantization_config=quant)
    if args.quantized:
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05,
                           target_modules="all-linear" if args.target == "all" else ATTENTION, task_type="CAUSAL_LM"))
    model.config.use_cache = False
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def collate(batch):
        size = max(len(x["input_ids"]) for x in batch)
        return {"input_ids": torch.tensor([x["input_ids"] + [tok.pad_token_id] * (size-len(x["input_ids"])) for x in batch]),
                "attention_mask": torch.tensor([[1]*len(x["input_ids"]) + [0]*(size-len(x["input_ids"])) for x in batch]),
                "labels": torch.tensor([x["labels"] + [-100]*(size-len(x["labels"])) for x in batch])}
    training = TrainingArguments(output_dir=args.output, num_train_epochs=args.epochs, per_device_train_batch_size=1,
        gradient_accumulation_steps=8, learning_rate=2e-4, fp16=True, bf16=False, logging_steps=25,
        save_strategy="steps", save_steps=50, save_total_limit=2, report_to="none", remove_unused_columns=False, seed=42)
    trainer = Trainer(model=model, args=training, train_dataset=Dataset.from_list(examples), data_collator=collate)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    elapsed = (time.monotonic() - start) / 60
    model.save_pretrained(args.output)
    tok.save_pretrained(args.output)
    with open(args.output + "/resources.json", "w", encoding="utf-8") as out:
        json.dump({"trainable_params": params, "train_minutes": elapsed,
                   "peak_memory_gb": torch.cuda.max_memory_reserved()/1024**3,
                   "training_examples": len(examples), "original_examples": len(rows)}, out, indent=2)


if __name__ == "__main__":
    main()

