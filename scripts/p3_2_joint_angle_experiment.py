"""Experiment 3: append 8 bilateral joint angles to the refined XYZ input.

Same split, 30-frame windows, MLP hidden layers, optimizer and seed as p3.
Test data is evaluated only with the explicit --final-test option.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import p3_train_mlp as base

torch = base.torch
nn = base.nn
ROOT = base.ROOT
DATA_DIR = ROOT / "data" / "dataset_refined"
RESULT_DIR = base.RESULT_DIR / "joint_angles"
CHECKPOINT = base.MODEL_DIR / "joint_angles" / "best_mlp.pth"
FEATURE_DIR = ROOT / "data" / "dataset_joint_angles"

# Triplets are (first point, angle vertex, last point), using BlazePose IDs.
ANGLE_TRIPLETS = {
    "left_knee": (23, 25, 27),
    "right_knee": (24, 26, 28),
    "left_hip": (11, 23, 25),
    "right_hip": (12, 24, 26),
    "left_shoulder": (23, 11, 13),
    "right_shoulder": (24, 12, 14),
    "left_elbow": (11, 13, 15),
    "right_elbow": (12, 14, 16),
}
FEATURE_COUNT = 99 + len(ANGLE_TRIPLETS)


def append_joint_angles(X):
    """Compute unsigned 3D joint angles per resampled frame, scaled to [0,1]."""
    if X.ndim != 3 or X.shape[1:] != (30, 99):
        raise ValueError(f"Expected (N, 30, 99) coordinates, got {X.shape}")
    pose = X.reshape(len(X), 30, 33, 3).astype(np.float64)
    angles = []
    for name, (a, b, c) in ANGLE_TRIPLETS.items():
        v1 = pose[:, :, a] - pose[:, :, b]
        v2 = pose[:, :, c] - pose[:, :, b]
        length1 = np.linalg.norm(v1, axis=-1)
        length2 = np.linalg.norm(v2, axis=-1)
        if np.any(length1 < 1e-8) or np.any(length2 < 1e-8):
            raise ValueError(f"{name}: a zero-length bone was detected; inspect this data.")
        cosine = np.sum(v1 * v2, axis=-1) / (length1 * length2)
        angle = np.arccos(np.clip(cosine, -1.0, 1.0)) / np.pi
        angles.append(angle)
    features = np.concatenate((X, np.stack(angles, axis=-1)), axis=-1).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite joint-angle feature.")
    return features


def get_features(split):
    X, y, info = base.load_split(DATA_DIR, split)
    features = append_joint_angles(X)
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(FEATURE_DIR / f"X_{split}.npy", features)
    np.save(FEATURE_DIR / f"y_{split}.npy", y)
    info.to_csv(FEATURE_DIR / f"window_index_{split}.csv", index=False, encoding="utf-8-sig")
    config = {
        "parent_variant": "refined",
        "coordinate_features": 99,
        "angle_features": list(ANGLE_TRIPLETS),
        "angle_triplets": ANGLE_TRIPLETS,
        "angle_encoding": "unsigned radians divided by pi",
        "frames": 30,
        "features_per_frame": FEATURE_COUNT,
        "input_size": 30 * FEATURE_COUNT,
        "seed": base.SEED,
    }
    (FEATURE_DIR / "feature_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8")
    for file in ("labels.json", "split_manifest.csv"):
        (FEATURE_DIR / file).write_bytes((DATA_DIR / file).read_bytes())
    print(f"X_{split}: {features.shape} (XYZ + 8 joint angles)")
    return features, y, info


def train(device, names):
    # Ensure this comparison is on the identical original video/Window split.
    base.validate_comparison()
    comparison_path = base.RESULT_DIR / "comparison.csv"
    if not comparison_path.is_file():
        raise FileNotFoundError("Run the three original p3 models first.")
    torch.manual_seed(base.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(base.SEED)
    X_train, y_train, _ = get_features("train")
    X_val, y_val, val_info = get_features("val")
    train_loader = base.make_loader(X_train, y_train, shuffle=True)
    val_loader = base.make_loader(X_val, y_val)
    model = base.ActionMLP(input_size=30 * FEATURE_COUNT, num_classes=len(names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=base.LEARNING_RATE)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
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
    base.save_curves(history, RESULT_DIR / "training_curves.png", "refined + joint angles")
    base.save_predictions(RESULT_DIR, "val", val_info, y_val, probs, names, wm, cm, table)
    summary = {
        "variant": "joint_angles",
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
    comparison = pd.concat([previous, pd.DataFrame([summary])], ignore_index=True)
    comparison.to_csv(base.RESULT_DIR / "comparison_all.csv", index=False, encoding="utf-8-sig")
    selected = comparison.sort_values(
        ["val_clip_accuracy", "val_clip_nll"], ascending=[False, True], kind="stable"
    ).iloc[0].to_dict()
    (base.RESULT_DIR / "validation_selection_all.json").write_text(
        json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n========== VALIDATION PREDICTIONS ==========")
    print(f"Best epoch: {best_epoch}")
    print(table[["clip_id", "ground_truth", "predicted_class", "confidence"]].to_string(index=False))
    print("\n========== ALL FOUR EXPERIMENTS ==========")
    print(comparison.drop(columns=["checkpoint"]).to_string(index=False))
    print(f"Validation-selected candidate: {selected['variant']}")
    print("Results: results/mlp_preprocessing/comparison_all.csv")
    print("Test predictions have NOT been generated.")


def final_test(device, names):
    if not CHECKPOINT.is_file():
        raise FileNotFoundError("Train joint_angles before testing.")
    X, y, info = get_features("test")
    model = base.ActionMLP(input_size=30 * FEATURE_COUNT, num_classes=len(names)).to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    wm, cm, table, probs = base.evaluate(
        model, base.make_loader(X, y), y, info, nn.CrossEntropyLoss(), device, names)
    base.save_predictions(RESULT_DIR, "test", info, y, probs, names, wm, cm, table)
    summary = {
        "variant": "joint_angles",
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
    parser.add_argument("--final-test", action="store_true", help="Only test the final selected joint-angle model.")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    names = base.read_labels(DATA_DIR)
    print(f"Device: {device}")
    print(f"Experiment 3: refined XYZ + {len(ANGLE_TRIPLETS)} joint angles")
    if args.final_test:
        final_test(device, names)
    else:
        train(device, names)


if __name__ == "__main__":
    main()
