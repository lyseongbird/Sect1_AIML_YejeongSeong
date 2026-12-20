"""Experiment 5: compare pelvis-relative XYZ and pelvis-relative + torso-scale XYZ.

Reuse the existing refined dataset, original video-level split and p3 MLP.
No joint angles, dropout, or changes to existing files. Train/validation only
unless --diagnostic-test is explicitly selected. The previously seen test
set is not an independent final evaluation for these new experiments.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

PARENT = "refined"
VARIANTS = ("hip_centered", "hip_centered_scaled")


def normalize_xyz(X, scale=False):
    """Center each frame using hip midpoint; optional constant per-window scale.

    Torso size is the median distance from shoulder midpoint to hip midpoint
    across the 30-frame window. Using one divisor avoids artificial per-frame
    scale changes. No statistics are fitted across videos/splits.
    """
    X = np.asarray(X)
    if X.ndim != 3 or X.shape[1:] != (30, 99) or not len(X):
        raise ValueError(f"Expected nonempty (N, 30, 99); got {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError("Non-finite coordinates in source dataset.")
    pose = X.reshape(-1, 30, 33, 3).astype(np.float64)
    hip = (pose[:, :, 23] + pose[:, :, 24]) / 2
    shoulder = (pose[:, :, 11] + pose[:, :, 12]) / 2
    torso = np.linalg.norm(shoulder - hip, axis=-1)
    divisor = np.median(torso, axis=1)
    centered = pose - hip[:, :, None, :]
    if scale:
        invalid = np.flatnonzero(~np.isfinite(divisor) | (divisor < 1e-6))
        if len(invalid):
            raise ValueError(f"Degenerate torso length in windows {invalid[:10].tolist()}; inspect source pose.")
        centered /= divisor[:, None, None, None]
    out = centered.reshape(X.shape).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite normalized coordinates.")
    return out, divisor


def prepare(base, variant, split):
    source = base.DATASETS[PARENT]
    dest = base.ROOT / "data" / f"dataset_{variant}"
    X, y, info = base.load_split(source, split)
    X_new, scale = normalize_xyz(X, scale=variant == VARIANTS[1])
    dest.mkdir(parents=True, exist_ok=True)
    np.save(dest / f"X_{split}.npy", X_new)
    np.save(dest / f"y_{split}.npy", y)
    info.to_csv(dest / f"window_index_{split}.csv", index=False, encoding="utf-8-sig")
    for name in ("labels.json", "split_manifest.csv"):
        (dest / name).write_bytes((source / name).read_bytes())
    config = {
        "parent_variant": PARENT, "variant": variant, "frames": 30,
        "features_per_frame": 99, "pelvis_center": "per-frame midpoint of landmarks 23 and 24",
        "scale": "median shoulder-midpoint to hip-midpoint distance within each window"
                 if variant == VARIANTS[1] else "none",
        "shoulder_landmarks": [11, 12], "hip_landmarks": [23, 24],
        "orientation_alignment": False, "preserves_world_translation": False,
        "joint_angles": False, "dropout": False, "seed": base.SEED,
        "evaluation_note": "Original test data has been inspected; further test comparisons are diagnostic only."
    }
    (dest / "feature_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"{variant} | {split}: {X_new.shape} | median torso scale range "
          f"{scale.min():.4f} to {scale.max():.4f} (source coordinate units)")
    return dest, X_new, y, info


def train(base, device, names):
    # Validate the original split BEFORE adding new entries to the in-memory mapping.
    base.validate_comparison()
    previous_path = base.RESULT_DIR / "comparison_with_dropout.csv"
    if not previous_path.is_file():
        raise FileNotFoundError(f"Missing {previous_path.relative_to(base.ROOT)}. "
                                "Keep the earlier five-experiment results.")
    previous = pd.read_csv(previous_path)
    if set(previous["variant"]) != {"target", "refined", "stabilized", "joint_angles", "joint_angles_dropout"}:
        raise ValueError("Expected the five earlier validation experiments in comparison_with_dropout.csv.")
    summaries = []
    for variant in VARIANTS:
        for split in ("train", "val"):
            dest, _, _, _ = prepare(base, variant, split)
        base.DATASETS[variant] = dest  # Runtime-only extension; existing p3 is unchanged.
        result = base.train_variant(variant, device, names)
        folder = base.RESULT_DIR / variant
        (folder / "validation_summary.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        summaries.append(result)
    comparison = pd.concat([previous, pd.DataFrame(summaries)], ignore_index=True)
    output = base.RESULT_DIR / "comparison_with_normalization.csv"
    comparison.to_csv(output, index=False, encoding="utf-8-sig")
    print("\n========== VALIDATION COMPARISON (ALL SEVEN) ==========")
    print(comparison.drop(columns=["checkpoint"], errors="ignore").to_string(index=False))
    print(f"Results: {output.relative_to(base.ROOT)}")
    print("No new test predictions generated. Use independent new videos for final evaluation.")


def diagnostic_test(base, device, names, variant):
    """Explicitly compare a saved model on the old, already inspected test set."""
    torch, nn = base.torch, base.nn
    checkpoint = base.MODEL_DIR / variant / "best_mlp.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Train {variant} first.")
    _, X, y, info = prepare(base, variant, "test")
    model = base.ActionMLP(num_classes=len(names)).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    wm, cm, table, probs = base.evaluate(
        model, base.make_loader(X, y), y, info, nn.CrossEntropyLoss(), device, names)
    folder = base.RESULT_DIR / variant
    base.save_predictions(folder, "diagnostic_test", info, y, probs, names, wm, cm, table)
    result = {
        "variant": variant, "evaluation": "diagnostic_on_previously_inspected_test",
        "test_window_accuracy": wm["accuracy"], "test_window_macro_f1": wm["macro_f1"],
        "test_clip_accuracy": cm["accuracy"], "test_clip_macro_f1": cm["macro_f1"],
        "test_clips": len(table),
    }
    (folder / "diagnostic_test_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(table.to_string(index=False))
    print("Diagnostic only; not an independent final test.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic-test", choices=VARIANTS,
                        help="Evaluate a saved model on the already inspected test set for analysis only.")
    args = parser.parse_args()
    import p3_train_mlp as base
    torch = base.torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    names = base.read_labels(base.DATASETS[PARENT])
    print(f"Device: {device}")
    print("Experiment 5: pelvis-centered XYZ -> pelvis-centered + torso-scale XYZ")
    if args.diagnostic_test:
        diagnostic_test(base, device, names, args.diagnostic_test)
    else:
        train(base, device, names)


if __name__ == "__main__":
    main()
