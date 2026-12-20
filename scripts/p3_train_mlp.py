"""Controlled MLP comparison: height correction, smoothing, foot stabilization.

Train and select checkpoints using validation videos only. Test evaluation is
a separate explicit command, intended after the final model is selected.
"""
from pathlib import Path
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results" / "mlp_preprocessing"
DATASETS = {
    "target": DATA_DIR,
    "refined": ROOT / "data" / "dataset_refined",
    "stabilized": ROOT / "data" / "dataset_stabilized",
}
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
SEED = 42


# Preserve the instructor's baseline architecture and import compatibility.
class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def read_labels(path):
    labels = json.loads((path / "labels.json").read_text(encoding="utf-8-sig"))
    if sorted(labels.values()) != list(range(3)):
        raise ValueError("Expected exactly three labels with IDs 0, 1, 2.")
    return [name for name, _ in sorted(labels.items(), key=lambda item: item[1])]


def load_split(path, split):
    X = np.load(path / f"X_{split}.npy", allow_pickle=False)
    y = np.load(path / f"y_{split}.npy", allow_pickle=False)
    info = pd.read_csv(path / f"window_index_{split}.csv", encoding="utf-8-sig")
    if X.ndim != 3 or X.shape[1:] != (30, 99) or len(X) == 0:
        raise ValueError(f"Invalid {split} input shape: {X.shape}")
    if y.shape != (len(X),) or len(info) != len(X):
        raise ValueError(f"Input/label/index size mismatch in {split}.")
    if not np.isfinite(X).all() or set(y.tolist()) != {0, 1, 2}:
        raise ValueError(f"Invalid coordinates or missing class in {split}.")
    if not np.array_equal(info["window_index"].to_numpy(), np.arange(len(X))):
        raise ValueError(f"Invalid window indices in {split}.")
    if not np.array_equal(info["label_id"].to_numpy(), y):
        raise ValueError(f"Mismatch between {split} labels and metadata.")
    return X.astype(np.float32), y.astype(np.int64), info


def validate_comparison():
    """Check source split, labels, and window positions before training."""
    baseline = DATASETS["target"]
    base_labels = read_labels(baseline)
    split_manifest = pd.read_csv(baseline / "split_manifest.csv")
    assert split_manifest.groupby("source_video_id")["split"].nunique().max() == 1, (
        "A source video appears in multiple splits.")
    for variant, path in DATASETS.items():
        if read_labels(path) != base_labels:
            raise ValueError(f"{variant}: label mapping differs.")
        if not pd.read_csv(path / "split_manifest.csv").equals(split_manifest):
            raise ValueError(f"{variant}: source split differs from baseline.")
        # Validate metadata only for held-out test, not its inputs/predictions.
        for split in ("train", "val", "test"):
            base_index = pd.read_csv(baseline / f"window_index_{split}.csv")
            index = pd.read_csv(path / f"window_index_{split}.csv")
            if not index.equals(base_index):
                raise ValueError(f"{variant}: {split} window indices differ.")
            expected_sources = set(split_manifest.loc[
                split_manifest["split"] == split, "source_video_id"])
            if set(index["source_video_id"]) != expected_sources:
                raise ValueError(f"{variant}: {split} source mismatch.")
    return base_labels


def make_loader(X, y, shuffle=False):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, generator=generator)


def confusion_matrix(y, pred, n=3):
    matrix = np.zeros((n, n), dtype=np.int64)
    np.add.at(matrix, (np.asarray(y, dtype=int), np.asarray(pred, dtype=int)), 1)
    return matrix


def classification_metrics(y, pred, n=3):
    cm = confusion_matrix(y, pred, n)
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros(n), where=cm.sum(axis=0) != 0)
    recall = np.divide(tp, cm.sum(axis=1), out=np.zeros(n), where=cm.sum(axis=1) != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(n), where=(precision + recall) != 0)
    return {
        "accuracy": float(tp.sum() / cm.sum()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "confusion": cm,
        "precision": precision, "recall": recall, "f1": f1,
    }


def clip_predictions(info, y, probs, names):
    """One prediction per clip via the mean of its window probabilities."""
    info = info.reset_index(drop=True)
    records, truth, predictions, true_probs = [], [], [], []
    for clip_id, group in info.groupby("clip_id", sort=False):
        idx = group.index.to_numpy()
        clip_labels = np.unique(y[idx])
        if len(clip_labels) != 1:
            raise ValueError(f"Inconsistent labels within {clip_id}")
        label = int(clip_labels[0])
        p = probs[idx].mean(axis=0)
        pred = int(p.argmax())
        record = {
            "clip_id": clip_id,
            "source_video_id": group["source_video_id"].iloc[0],
            "ground_truth": names[label],
            "subgroup_ground_truth": group["subgroup"].iloc[0],
            "predicted_class": names[pred],
            "correct": bool(label == pred),
            "confidence": float(p[pred]),
            "windows": len(idx),
        }
        record.update({f"probability_{name}": float(p[i]) for i, name in enumerate(names)})
        records.append(record)
        truth.append(label)
        predictions.append(pred)
        true_probs.append(float(p[label]))
    metrics = classification_metrics(truth, predictions, len(names))
    metrics["nll"] = float(-np.log(np.clip(true_probs, 1e-12, 1.0)).mean())
    return metrics, pd.DataFrame(records)


def evaluate(model, loader, y, info, criterion, device, names):
    model.eval()
    loss, probabilities = 0.0, []
    with torch.no_grad():
        for X, target in loader:
            X, target = X.to(device), target.to(device)
            logits = model(X)
            loss += criterion(logits, target).item() * len(target)
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
    probs = np.concatenate(probabilities)
    pred = probs.argmax(axis=1)
    wm = classification_metrics(y, pred, len(names))
    cm, table = clip_predictions(info, y, probs, names)
    wm["loss"] = loss / len(y)
    return wm, cm, table, probs


def save_confusion(matrix, names, path, title):
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(matrix, cmap="Blues", vmin=0)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "#1d2939")
    ax.set_xticks(range(len(names)), names, rotation=22, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=.8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_curves(history, path, variant):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    e = history["epoch"]
    axes[0].plot(e, history["train_loss"], label="Train")
    axes[0].plot(e, history["val_window_loss"], label="Validation")
    axes[0].set(title="Cross-entropy loss", xlabel="Epoch")
    axes[0].legend()
    axes[1].plot(e, history["train_window_accuracy"], label="Train windows")
    axes[1].plot(e, history["val_window_accuracy"], label="Validation windows")
    axes[1].plot(e, history["val_clip_accuracy"], label="Validation clips", linestyle="--")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylim=(0, 1.05))
    axes[1].legend()
    fig.suptitle(variant)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_predictions(folder, split, info, y, probs, names, wm, cm, clip_table):
    folder.mkdir(parents=True, exist_ok=True)
    windows = info.copy()
    pred = probs.argmax(axis=1)
    windows["predicted_class"] = [names[i] for i in pred]
    windows["correct"] = pred == y
    for i, name in enumerate(names):
        windows[f"probability_{name}"] = probs[:, i]
    windows.to_csv(folder / f"{split}_window_predictions.csv", index=False, encoding="utf-8-sig")
    clip_table.to_csv(folder / f"{split}_clip_predictions.csv", index=False, encoding="utf-8-sig")
    for level, metrics in (("window", wm), ("clip", cm)):
        matrix = metrics["confusion"]
        pd.DataFrame(matrix, index=names, columns=names).to_csv(
            folder / f"{split}_{level}_confusion.csv", encoding="utf-8-sig")
        pd.DataFrame({"class": names, "precision": metrics["precision"],
                      "recall": metrics["recall"], "f1": metrics["f1"],
                      "support": matrix.sum(axis=1)}).to_csv(
            folder / f"{split}_{level}_class_metrics.csv", index=False, encoding="utf-8-sig")
        save_confusion(matrix, names, folder / f"{split}_{level}_confusion.png",
                       f"{split.capitalize()} — {level} confusion")


def train_variant(variant, device, names):
    print(f"\n========== {variant.upper()} ==========")
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    path = DATASETS[variant]
    X_train, y_train, _ = load_split(path, "train")
    X_val, y_val, val_info = load_split(path, "val")
    train_loader = make_loader(X_train, y_train, shuffle=True)
    val_loader = make_loader(X_val, y_val)
    model = ActionMLP(num_classes=len(names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    folder = RESULT_DIR / variant
    checkpoint = MODEL_DIR / variant / "best_mlp.pth"
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    best_score = (-1.0, -float("inf"))
    best_epoch = 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss, train_correct = 0.0, 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y)
            train_correct += int((logits.argmax(dim=1) == y).sum().item())
        wm, cm, _, _ = evaluate(model, val_loader, y_val, val_info, criterion, device, names)
        row = {"epoch": epoch, "train_loss": train_loss / len(y_train),
               "train_window_accuracy": train_correct / len(y_train),
               "val_window_loss": wm["loss"], "val_window_accuracy": wm["accuracy"],
               "val_window_macro_f1": wm["macro_f1"], "val_clip_accuracy": cm["accuracy"],
               "val_clip_macro_f1": cm["macro_f1"], "val_clip_nll": cm["nll"]}
        history.append(row)
        # Primary: independent clip accuracy. Tie-break: clip probability NLL.
        score = (cm["accuracy"], -cm["nll"])
        if score > best_score:
            best_score, best_epoch = score, epoch
            torch.save(model.state_dict(), checkpoint)
        print(f"Epoch {epoch:02d}/{EPOCHS} | "
              f"Train Loss: {row['train_loss']:.4f} | Train Acc: {row['train_window_accuracy']:.3f} | "
              f"Val Loss: {wm['loss']:.4f} | Val Window Acc: {wm['accuracy']:.3f} | "
              f"Val Clip Acc: {cm['accuracy']:.3f}")

    # Reload selected checkpoint before reporting and exporting validation predictions.
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    wm, cm, table, probs = evaluate(model, val_loader, y_val, val_info, criterion, device, names)
    history = pd.DataFrame(history)
    history.to_csv(folder / "training_history.csv", index=False)
    save_curves(history, folder / "training_curves.png", variant)
    save_predictions(folder, "val", val_info, y_val, probs, names, wm, cm, table)
    summary = {
        "variant": variant, "best_epoch": best_epoch,
        "val_window_accuracy": wm["accuracy"], "val_window_macro_f1": wm["macro_f1"],
        "val_clip_accuracy": cm["accuracy"], "val_clip_macro_f1": cm["macro_f1"],
        "val_clip_nll": cm["nll"], "val_clips": len(table),
        "checkpoint": str(checkpoint.relative_to(ROOT)).replace(os.sep, "/"),
    }
    print(f"Best epoch {best_epoch} | Val Window Acc: {wm['accuracy']:.3f} | "
          f"Val Clip Acc: {cm['accuracy']:.3f} ({int(table['correct'].sum())}/{len(table)}) | "
          f"Val Clip NLL: {cm['nll']:.4f}")
    print(table[["clip_id", "ground_truth", "predicted_class", "confidence"]].to_string(index=False))
    return summary


def final_test(variant, device, names):
    checkpoint = MODEL_DIR / variant / "best_mlp.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Train {variant} before evaluation.")
    X, y, info = load_split(DATASETS[variant], "test")
    model = ActionMLP(num_classes=len(names)).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    wm, cm, table, probs = evaluate(model, make_loader(X, y), y, info,
                                    nn.CrossEntropyLoss(), device, names)
    folder = RESULT_DIR / variant
    save_predictions(folder, "test", info, y, probs, names, wm, cm, table)
    result = {"variant": variant, "test_window_accuracy": wm["accuracy"],
              "test_window_macro_f1": wm["macro_f1"],
              "test_clip_accuracy": cm["accuracy"], "test_clip_macro_f1": cm["macro_f1"],
              "test_clips": len(table)}
    (folder / "test_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(table.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-test", choices=list(DATASETS),
                        help="Evaluate a saved final model on test videos; do not use for model selection.")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Device: {device}")
    names = validate_comparison()
    if args.final_test:
        final_test(args.final_test, device, names)
        return

    summaries = [train_variant(variant, device, names) for variant in DATASETS]
    table = pd.DataFrame(summaries)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULT_DIR / "comparison.csv", index=False, encoding="utf-8-sig")
    recommended = max(summaries, key=lambda d: (d["val_clip_accuracy"], -d["val_clip_nll"]))
    (RESULT_DIR / "validation_selection.json").write_text(
        json.dumps(recommended, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n========== VALIDATION COMPARISON ==========")
    print(table.drop(columns=["checkpoint"]).to_string(index=False))
    print(f"Validation-selected candidate: {recommended['variant']}")
    print("Results: results/mlp_preprocessing/")
    print("Test predictions have NOT been generated. Reserve the test set until model selection is final.")


if __name__ == "__main__":
    main()
