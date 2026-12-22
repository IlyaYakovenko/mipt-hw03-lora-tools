"""Run the baseline and adapter comparison using the course's dev split."""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Course homework directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-examples", type=int, default=512)
    args = parser.parse_args()
    course, output = args.data.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    train, dev = course / "data/train.jsonl", course / "data/dev.jsonl"

    def run(name, command):
        print(f"Starting {name}", flush=True)
        with (output / (name + ".log")).open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-u", *map(str, command)], stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        print(f"Finished {name}", flush=True)

    def predict_and_score(name, adapter, options=()):
        predictions = output / (name + ".jsonl")
        run(name + "_predict", [HERE / "predict.py", "--adapter", adapter, "--input", dev,
                                "--output", predictions, *options])
        run(name + "_score", [course / "score.py", "--pred", predictions, "--ref", dev,
                              "--errors", output / (name + "_errors.jsonl")])

    predict_and_score("base_zero", "none")
    predict_and_score("base_three", "none", ["--few-shot", train])
    variants = [
        ("lora8_attention", ["--rank", "8", "--alpha", "16", "--target", "attention"]),
        ("lora8_all", ["--rank", "8", "--alpha", "16"]),
        ("lora16_all", ["--rank", "16", "--alpha", "32"]),
        ("qlora16_all", ["--rank", "16", "--alpha", "32", "--quantized"]),
    ]
    for name, options in variants:
        adapter = output / name
        run(name + "_train", [HERE / "train.py", "--train", train, "--output", adapter,
                              "--max-examples", args.max_examples, *options])
        predict_and_score(name, adapter)
    run("collect", [HERE / "collect.py", "--experiments", output, "--data", course,
                    "--output", output / "experiments.csv"])


if __name__ == "__main__":
    main()

