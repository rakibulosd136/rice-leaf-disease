"""Evaluation helpers: confusion matrix, classification report, training curves. (Shared)"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from .config import DOCS_DIR


def evaluate_model(model, test_ds, y_test, class_names, name, out_dir=DOCS_DIR):
    """Test set e model mape. docs/ e confusion matrix (png) ar results_<name>.json save kore.
    `name` e space dio na, jemon: "custom_cnn", "efficientnetv2b0"."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    y_prob = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    y_test = np.asarray(y_test)

    acc = float((y_pred == y_test).mean())
    labels = list(range(len(class_names)))
    report = classification_report(y_test, y_pred, labels=labels, target_names=class_names,
                                   output_dict=True, zero_division=0)
    print(f"===== {name} | Test accuracy: {acc:.4f} =====")
    print(classification_report(y_test, y_pred, labels=labels, target_names=class_names,
                                zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix: {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(out_dir / f"confusion_matrix_{name}.png", dpi=150)
    plt.show()

    result = {
        "name": name,
        "accuracy": acc,
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "per_class": {c: report[c] for c in class_names},
    }
    with open(out_dir / f"results_{name}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def plot_history(hists, name, out_dir=DOCS_DIR):
    """Training/validation loss ar accuracy curve. hists = ekta History ba History er list."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not isinstance(hists, (list, tuple)):
        hists = [hists]

    def cat(key):
        return sum([h.history[key] for h in hists], [])

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(cat("loss"), label="train")
    ax[0].plot(cat("val_loss"), label="val")
    ax[0].set_title(f"{name}: Loss")
    ax[0].set_xlabel("epoch")
    ax[0].legend()
    ax[1].plot(cat("accuracy"), label="train")
    ax[1].plot(cat("val_accuracy"), label="val")
    ax[1].set_title(f"{name}: Accuracy")
    ax[1].set_xlabel("epoch")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"curves_{name}.png", dpi=150)
    plt.show()
