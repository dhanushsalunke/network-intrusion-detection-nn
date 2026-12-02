"""Train and evaluate the intrusion-detection network on NSL-KDD.

Usage:
    python train.py --task binary
    python train.py --task multiclass --epochs 40
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from nids.data import TASKS, TEST_FILE, TRAIN_FILE, Preprocessor, download, encode_labels, read_records
from nids.metrics import report
from nids.nn import MLP


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=TASKS, default="binary")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--hidden", type=int, nargs="*", default=[128, 64])
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--no-class-weights", action="store_true",
                   help="disable inverse-frequency class weighting")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def balanced_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    """Inverse-frequency weights (sqrt-damped) so rare attacks are not ignored."""
    counts = np.bincount(y, minlength=n_classes).astype(float)
    w = np.sqrt(counts.sum() / (n_classes * np.maximum(counts, 1)))
    return w / w.mean()


def save_plots(task, hist, rep, classes, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(hist.train_loss, label="train loss")
    ax.plot(hist.val_loss, label="validation loss")
    ax.axvline(hist.best_epoch - 1, ls="--", c="gray", lw=1, label="best epoch")
    ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy"); ax.set_title(f"Training curve ({task})")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{task}_training_curve.png"), dpi=120)
    plt.close(fig)

    cm = np.array(rep["confusion_matrix"])
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.2 * len(classes) + 2, 1.1 * len(classes) + 1.5))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xticks(range(len(classes)), classes); ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted"); ax.set_ylabel("actual")
    ax.set_title(f"Test-set confusion matrix ({task})")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{task}_confusion_matrix.png"), dpi=120)
    plt.close(fig)


def main():
    args = parse_args()
    classes = TASKS[args.task]
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    download(args.data_dir)
    train_rows, train_raw = read_records(os.path.join(args.data_dir, TRAIN_FILE))
    test_rows, test_raw = read_records(os.path.join(args.data_dir, TEST_FILE))

    prep = Preprocessor().fit(train_rows)
    X_all, y_all = prep.transform(train_rows), encode_labels(train_raw, args.task)
    X_test, y_test = prep.transform(test_rows), encode_labels(test_raw, args.task)

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(X_all))
    n_val = int(len(X_all) * args.val_frac)
    val_idx, tr_idx = order[:n_val], order[n_val:]
    X_tr, y_tr, X_val, y_val = X_all[tr_idx], y_all[tr_idx], X_all[val_idx], y_all[val_idx]
    print(f"task={args.task}  features={X_tr.shape[1]}  train={len(X_tr)}  "
          f"val={len(X_val)}  test={len(X_test)}")
    print("train class counts:", dict(zip(classes, np.bincount(y_tr, minlength=len(classes)).tolist())))

    cw = None if args.no_class_weights else balanced_weights(y_tr, len(classes))
    fit_kw = dict(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                  weight_decay=args.weight_decay, class_weight=cw)

    results = {"task": args.task, "classes": classes, "config": vars(args)}
    for name, hidden, dropout in [("logistic_regression_baseline", [], 0.0),
                                  ("mlp", args.hidden, args.dropout)]:
        print(f"\n== {name}  hidden={hidden} ==")
        model = MLP(X_tr.shape[1], hidden, len(classes), dropout=dropout, seed=args.seed)
        hist = model.fit(X_tr, y_tr, X_val, y_val, **fit_kw)
        rep = report(y_test, model.predict(X_test), classes)
        rep.update(params=model.n_params, best_epoch=hist.best_epoch,
                   train_seconds=round(hist.seconds, 1),
                   val_accuracy=hist.val_acc[hist.best_epoch - 1])
        results[name] = rep
        print(f"  test accuracy={rep['accuracy']:.4f}  macro_f1={rep['macro_f1']:.4f}  "
              f"detection_rate={rep['detection_rate']:.4f}  false_alarm_rate={rep['false_alarm_rate']:.4f}")
        if name == "mlp":
            model.save(os.path.join("models", f"{args.task}_mlp.npz"))
            prep.save(os.path.join("models", f"{args.task}_preprocessor.json"))
            save_plots(args.task, hist, rep, classes, "results")

    with open(os.path.join("results", f"{args.task}_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved models/{args.task}_mlp.npz and results/{args.task}_*")


if __name__ == "__main__":
    main()
