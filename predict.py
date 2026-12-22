import argparse
import json
from contextlib import nullcontext
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import prompt, parse_calls

MODEL = "Qwen/Qwen3.5-0.8B"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--few-shot", help="JSONL training file from which to take three examples")
    p.add_argument("--raw-output", help="Optional JSONL file with unparsed model output")
    args = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, device_map="auto")
    if args.adapter.lower() != "none":
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    examples = []
    if args.few_shot:
        with open(args.few_shot, encoding="utf-8") as source:
            examples = [json.loads(next(source)) for _ in range(3)]
    raw_context = open(args.raw_output, "w", encoding="utf-8") if args.raw_output else nullcontext(None)
    with open(args.input, encoding="utf-8") as source, open(args.output, "w", encoding="utf-8") as out, raw_context as raw:
        for line in source:
            row = json.loads(line)
            inputs = tokenizer(prompt(tokenizer, row, examples), return_tensors="pt").to(model.device)
            with torch.inference_mode():
                result = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            text = tokenizer.decode(result[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            out.write(json.dumps({"id": row["id"], "calls": parse_calls(text)}, ensure_ascii=False) + "\n")
            out.flush()
            if raw is not None:
                raw.write(json.dumps({"id": row["id"], "text": text}, ensure_ascii=False) + "\n")
                raw.flush()


if __name__ == "__main__":
    main()

