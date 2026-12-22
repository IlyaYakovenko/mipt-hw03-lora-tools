"""Collect measured experiment resources and exact-match scores."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Course homework directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("course_score", args.data / "score.py")
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    ref, _ = scorer.read_jsonl(args.data / "data" / "dev.jsonl")
    records = []
    for name in ("lora8_attention", "lora8_all", "lora16_all", "qlora16_all"):
        resource_file = args.experiments / name / "resources.json"
        pred_file = args.experiments / (name + ".jsonl")
        if not resource_file.exists() or not pred_file.exists():
            print(f"Incomplete experiment: {name}")
            continue
        resources = json.loads(resource_file.read_text(encoding="utf-8"))
        pred, malformed = scorer.read_jsonl(pred_file)
        result = scorer.score(pred, ref)
        if malformed or result["missing"] or result["duplicates"] or result["extra_ids"]:
            raise ValueError(f"Invalid prediction coverage for {name}")
        records.append(dict(name=name, trainable_params=resources["trainable_params"],
                            train_minutes=resources["train_minutes"],
                            peak_memory_gb=resources["peak_memory_gb"],
                            dev_accuracy=result["accuracy"]))
    fields = ["name", "trainable_params", "train_minutes", "peak_memory_gb", "dev_accuracy"]
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()

