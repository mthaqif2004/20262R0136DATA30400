"""Entry point for CPU retrieval, GPU training, inference, and rank fusion."""

import argparse
from pathlib import Path

from retrieval.data import DEFAULT_DATA, Project


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("bm25", "mine", "dense", "train", "fuse"):
        sub = commands.add_parser(command)
        training = command in ("mine", "train")
        sub.add_argument("--split", choices=("train", "all") if training else ("dev", "holdout", "test"),
                         default="train" if training else "dev")
        if command in ("bm25", "mine", "train", "fuse"):
            sub.add_argument("--title-weight", type=int, choices=(1, 2), default=2)
        if command in ("dense", "train"):
            sub.add_argument("--batch-size", type=int, default=12 if training else 48)
        if command in ("dense", "fuse"):
            sub.add_argument("--model", choices=("frozen", "tuned"), default="frozen")
            sub.add_argument("--trained-on", choices=("train", "all"), default="train")
        if command == "train":
            sub.add_argument("--epochs", type=int, default=2)
        if command == "fuse":
            sub.add_argument("--weights", type=int, nargs=2, metavar=("BM25", "DENSE"), default=(1, 1))
    args = parser.parse_args()
    if args.command == "fuse" and min(args.weights) < 1:
        parser.error("Fusion weights must be positive integers")
    if getattr(args, "batch_size", 1) <= 0 or getattr(args, "epochs", 1) <= 0:
        parser.error("Batch size and epochs must be positive")
    if getattr(args, "model", None) == "tuned" and args.trained_on == "all" and args.split != "test":
        parser.error("An all-label refit can only be evaluated on test queries")
    project = Project(args.data, args.out)
    if args.command in ("bm25", "mine"):
        from retrieval.lexical import run
    elif args.command == "fuse":
        from retrieval.fusion import run
    else:
        from retrieval.neural import run
    run(project, args)


if __name__ == "__main__":
    main()
