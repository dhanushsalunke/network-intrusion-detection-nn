"""Classify network connections with a trained model.

Input is a CSV in NSL-KDD format (41 feature columns; label columns, if
present, are ignored).

Usage:
    python predict.py --task binary data/KDDTest+.txt --limit 10
"""

from __future__ import annotations

import argparse
import os

from nids.data import TASKS, read_records, Preprocessor
from nids.nn import MLP


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--task", choices=TASKS, default="binary")
    p.add_argument("--model-dir", default="models")
    p.add_argument("--limit", type=int, default=0, help="only show the first N rows")
    args = p.parse_args()

    classes = TASKS[args.task]
    model = MLP.load(os.path.join(args.model_dir, f"{args.task}_mlp.npz"))
    prep = Preprocessor.load(os.path.join(args.model_dir, f"{args.task}_preprocessor.json"))

    rows, labels = read_records(args.csv)
    if args.limit:
        rows, labels = rows[:args.limit], labels[:args.limit]
    proba = model.predict_proba(prep.transform(rows))

    print(f"{'#':>5}  {'protocol':8} {'service':10} {'prediction':10} {'confidence':>10}  actual")
    for i, (row, pr, actual) in enumerate(zip(rows, proba, labels)):
        k = int(pr.argmax())
        print(f"{i:5d}  {row[1]:8} {row[2]:10} {classes[k]:10} {pr[k]:10.1%}  {actual}")


if __name__ == "__main__":
    main()
