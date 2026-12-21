import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent

MODELS = {
    "deepclean": "dc-train.py",
    "deepclean-transform": "dc-transform-train.py",
    "pcc": "pcc-train.py",
}

LABELS = {
    "deepclean": "DeepClean",
    "deepclean-transform": "DeepClean-Transform",
    "pcc": "Per-channel CNN",
}


def select_model():
    keys = list(MODELS)
    print("Select a model:")
    for i, key in enumerate(keys, start=1):
        print(f"  {i}. {LABELS[key]}")
    choice = input("Model: ").strip()
    if choice.isdigit():
        index = int(choice)
        if 1 <= index <= len(keys):
            return keys[index - 1]
    key = choice.lower()
    if key in MODELS:
        return key
    for name, label in LABELS.items():
        if key == label.lower():
            return name
    raise SystemExit(f"Unknown model: {choice}")


def main():
    parser = argparse.ArgumentParser(
        add_help=False,
        description="Train DeepClean, DeepClean-Transform, or Per-channel CNN.",
    )
    parser.add_argument(
        "-h",
        "--help",
        action="store_true",
        help="Show this help, or the selected training script's help",
    )
    parser.add_argument(
        "--model",
        choices=list(MODELS),
        help="Model to train. Prompts if omitted. Remaining arguments are passed to that training script.",
    )
    args, forwarded = parser.parse_known_args()
    if args.help and args.model is None and not forwarded:
        parser.print_help()
        return
    if args.help:
        forwarded = ["--help", *forwarded]
    model = args.model or select_model()
    script = ROOT / MODELS[model]
    cmd = [sys.executable, str(script), *forwarded]
    print("Running:", " ".join(cmd), flush=True)
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
