"""
merge_newdata.py

Merges original TALLRec training data with Amazon review data for the same domain.
Creates:
  TALLRec-main/data/movie/train_new.json  = movie/train.json + amazon_movie_train.json
  TALLRec-main/data/book/train_new.json   = book/train.json  + amazon_book_train.json

Shuffled with seed=42. Original train.json, valid.json, test.json are NOT modified.

Run preprocess_amazon.py first to generate amazon_movie_train.json and amazon_book_train.json.
"""

import json
import os
import random

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.join(BASE_DIR, "TALLRec-main")
DATA_DIR = os.path.join(CODE_DIR, "data")

SHUFFLE_SEED = 42

PAIRS = [
    (
        os.path.join(DATA_DIR, "movie", "train.json"),
        os.path.join(DATA_DIR, "amazon_movie_train.json"),
        os.path.join(DATA_DIR, "movie", "train_new.json"),
        "movie",
    ),
    (
        os.path.join(DATA_DIR, "book", "train.json"),
        os.path.join(DATA_DIR, "amazon_book_train.json"),
        os.path.join(DATA_DIR, "book", "train_new.json"),
        "book",
    ),
]


def merge(orig_path, extra_path, out_path, domain):
    print(f"\n[{domain.upper()}]")
    if not os.path.exists(orig_path):
        print(f"  ERROR: original train not found: {orig_path}")
        return
    if not os.path.exists(extra_path):
        print(f"  ERROR: Amazon data not found: {extra_path}")
        print("  Run preprocess_amazon.py first.")
        return

    with open(orig_path) as f:
        orig = json.load(f)
    with open(extra_path) as f:
        extra = json.load(f)

    print(f"  Original  : {len(orig):,} examples")
    print(f"  Amazon    : {len(extra):,} examples")

    merged = orig + extra
    random.seed(SHUFFLE_SEED)
    random.shuffle(merged)

    with open(out_path, "w") as f:
        json.dump(merged, f, indent=4)

    yes = sum(1 for s in merged if s["output"] == "Yes.")
    no = len(merged) - yes
    print(f"  Merged    : {len(merged):,} examples  (Yes={yes}, No={no})")
    print(f"  Saved to  : {out_path}")


if __name__ == "__main__":
    for orig_path, extra_path, out_path, domain in PAIRS:
        merge(orig_path, extra_path, out_path, domain)
