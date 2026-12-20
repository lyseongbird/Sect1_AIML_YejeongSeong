"""Experiment 4: identical joint-angle MLP with Dropout(0.2).

Train from scratch with the same data, seed, epochs, hidden sizes and
optimizer. Never use test predictions to choose a model.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import p3_train_mlp as base
import p3_2_joint_angle_experiment as angles

torch = base.torch
nn = base.nn
ROOT = base.ROOT
DATA_DIR = angles.DATA_DIR
RESULT_DIR = base.RESULT_DIR / "joint_angles_dropout"
CHECKPOINT = base.MODEL_DIR / "joint_angles_dropout" / "best_mlp.pth"
FEATURE_COUNT = angles.FEATURE_COUNT
DROPOUT_RATE = 0.2


class DropoutActionMLP(nn.Module):
    """Same learnable architecture as ActionMLP, with two dropout layers."""
    def __init__(self, input_size=30 * FEATURE_COUNT, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def get_features(split):
    # Recompute the exact same deterministic features without changing p3_2 outputs.
    X, y, info = base.load_split(DATA_DIR, split)
    features = angles.append_joint_angles(X)
    # Ensure the previous experiment's saved arrays match, when present.
    previous = angles.FEATURE_DIR / f"X_{split}.npy"
    if previous.exists():
        saved = np.load(previous, allow_pickle=False)
        if not np.array_equal(features, saved):
            raise ValueError(f"{split}: joint-angle features differ from experiment 3.")
    print(f"X_{split}: {features.shape} (same features as Experiment 3)")
    return features, y, info


def train(device, names):
    # Ensure this comparison is on the identical original video/Window split.
    base.validate_comparison()
    comparison_path = base.RESULT_DIR / "comparison_all.csv"
    if not comparison_path.is_file():
        raise FileNotFoundError("Run p3 and p3_2 before the dropout experiment.")
    torch.manual_seed(base.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(base.SEED)
    X_train, y_train, _ = get_features("train")
    X_val, y_val, val_info = get_features("val")
    train_loader = base.make_loader(X_train, y_train, shuffle=True)
    val_loader = base.make_loader(X_val, y_val)
    model = DropoutActionMLP(input_size=30 * FEATURE_COUNT, num_classes=len(names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=base.LEARNING_RATE)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    (RESULT_DIR / "model_config.json").write_text(json.dumps({
        "variant": "joint_angles_dropout", "input_size": 30 * FEATURE_COUNT,
        "num_classes": len(names), "dropout": DROPOUT_RATE, "hidden_layers": [128, 64],
        "seed": base.SEED, "epochs": base.EPOCHS, "batch_size": base.BATCH_SIZE,
        "learning_rate": base.LEARNING_RATE
    }, indent=2), encoding="utf-8")
    best_score = (-1.0, -float("inf"))
    best_epoch = 0
    history = []

    for epoch in range(1, base.EPOCHS + 1):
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
        wm, cm, _, _ = base.evaluate(model, val_loader, y_val, val_info, criterion, device, names)
        row = {
            "epoch": epoch,
            "train_loss": train_loss / len(y_train),
            "train_window_accuracy": train_correct / len(y_train),
            "val_window_loss": wm["loss"],
            "val_window_accuracy": wm["accuracy"],
            "val_window_macro_f1": wm["macro_f1"],
            "val_clip_accuracy": cm["accuracy"],
            "val_clip_macro_f1": cm["macro_f1"],
            "val_clip_nll": cm["nll"],
        }
        history.append(row)
        score = (cm["accuracy"], -cm["nll"])
        if score > best_score:
            best_score, best_epoch = score, epoch
            torch.save(model.state_dict(), CHECKPOINT)
        print(f"Epoch {epoch:02d}/{base.EPOCHS} | Train Loss: {row['train_loss']:.4f} | "
              f"Train Acc: {row['train_window_accuracy']:.3f} | Val Loss: {wm['loss']:.4f} | "
              f"Val Window Acc: {wm['accuracy']:.3f} | Val Clip Acc: {cm['accuracy']:.3f}")

    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    wm, cm, table, probs = base.evaluate(model, val_loader, y_val, val_info, criterion, device, names)
    history = pd.DataFrame(history)
    history.to_csv(RESULT_DIR / "training_history.csv", index=False)
    base.save_curves(history, RESULT_DIR / "training_curves.png", "joint angles + dropout 0.2")
    base.save_predictions(RESULT_DIR, "val", val_info, y_val, probs, names, wm, cm, table)
    summary = {
        "variant": "joint_angles_dropout",
        "best_epoch": best_epoch,
        "val_window_accuracy": wm["accuracy"],
        "val_window_macro_f1": wm["macro_f1"],
        "val_clip_accuracy": cm["accuracy"],
        "val_clip_macro_f1": cm["macro_f1"],
        "val_clip_nll": cm["nll"],
        "val_clips": len(table),
        "checkpoint": CHECKPOINT.relative_to(ROOT).as_posix(),
    }
    previous = pd.read_csv(comparison_path)
    if set(previous["variant"]) != {"target", "refined", "stabilized", "joint_angles"} or len(previous) != 4:
        raise ValueError("Expected the original four experiments in comparison_all.csv.")
    comparison = pd.concat([previous, pd.DataFrame([summary])], ignore_index=True)
    comparison.to_csv(base.RESULT_DIR / "comparison_with_dropout.csv", index=False, encoding="utf-8-sig")
    selected = comparison.sort_values(
        ["val_clip_accuracy", "val_clip_nll"], ascending=[False, True], kind="stable"
    ).iloc[0].to_dict()
    (base.RESULT_DIR / "validation_selection_with_dropout.json").write_text(
        json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n========== VALIDATION PREDICTIONS ==========")
    print(f"Best epoch: {best_epoch}")
    print(table[["clip_id", "ground_truth", "predicted_class", "confidence"]].to_string(index=False))
    print("\n========== ALL FIVE EXPERIMENTS ==========")
    print(comparison.drop(columns=["checkpoint"]).to_string(index=False))
    print(f"Validation-selected candidate: {selected['variant']}")
    print("Results: results/mlp_preprocessing/comparison_with_dropout.csv")
    print("Test predictions have NOT been generated.")


def final_test(device, names):
    if not CHECKPOINT.is_file():
        raise FileNotFoundError("Train joint_angles_dropout before testing.")
    X, y, info = get_features("test")
    model = DropoutActionMLP(input_size=30 * FEATURE_COUNT, num_classes=len(names)).to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    wm, cm, table, probs = base.evaluate(
        model, base.make_loader(X, y), y, info, nn.CrossEntropyLoss(), device, names)
    base.save_predictions(RESULT_DIR, "test", info, y, probs, names, wm, cm, table)
    summary = {
        "variant": "joint_angles_dropout",
        "test_window_accuracy": wm["accuracy"],
        "test_window_macro_f1": wm["macro_f1"],
        "test_clip_accuracy": cm["accuracy"],
        "test_clip_macro_f1": cm["macro_f1"],
        "test_clips": len(table),
    }
    (RESULT_DIR / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(table.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-test", action="store_true", help="Only test the final selected dropout model.")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    names = base.read_labels(DATA_DIR)
    print(f"Device: {device}")
    print(f"Experiment 4: joint-angle MLP + Dropout({DROPOUT_RATE})")
    if args.final_test:
        final_test(device, names)
    else:
        train(device, names)


if __name__ == "__main__":
    main()
