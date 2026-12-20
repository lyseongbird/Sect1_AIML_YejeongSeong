"""Build comparable baseline/smoothed/stabilized motion datasets for the instructor's MLP.

Use the clip manifest, split by original video BEFORE windowing,
resample to a common FPS, and preserve source metadata for later evaluation/UI.
"""
from pathlib import Path
import csv
import json
import unicodedata

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "processed"
MANIFEST = ROOT / "data" / "cropped_videos" / "clip_manifest.csv"
METRICS = INPUT_DIR / "refinement_metrics.csv"
OUTPUT_DIR = ROOT / "data" / "dataset"              # Baseline: target
REFINED_OUTPUT_DIR = ROOT / "data" / "dataset_refined"
STABILIZED_OUTPUT_DIR = ROOT / "data" / "dataset_stabilized"
VARIANT_OUTPUTS = {"target": OUTPUT_DIR, "refined": REFINED_OUTPUT_DIR,
                   "stabilized": STABILIZED_OUTPUT_DIR}

SEQ_LENGTH = 30
STRIDE = 15
TARGET_FPS = 30.0
SEED = 42
VAL_RATIO = 0.2
TEST_RATIO = 0.2
LABELS = {"Plié": 0, "Port de Bras": 1, "Développé": 2}

# The collection workbook identifies these two sources as Isabel Pulido.
# Keep this known cross-class creator overlap in training, not across splits.
# Other creators are not independently verified by this script.
KNOWN_SAME_CREATOR = [("PL_009", "PB_002")]


def class_name(value):
    key = "".join(c for c in unicodedata.normalize("NFKD", str(value))
                  if not unicodedata.combining(c)).casefold().strip()
    names = {"plie": "Plié", "plies": "Plié",
             "port de bras": "Port de Bras", "port_de_bras": "Port de Bras",
             "developpe": "Développé", "developpes": "Développé"}
    if key not in names:
        raise ValueError(f"Unknown main class: {value!r}")
    return names[key]


def load_manifest():
    with MANIFEST.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Empty clip manifest.")
    metrics = pd.read_csv(METRICS)
    if metrics["clip_id"].duplicated().any():
        raise ValueError("Duplicate clip IDs in refinement metrics.")
    fps = dict(zip(metrics["clip_id"], metrics["fps"]))
    clip_ids = set()
    source_classes = {}
    for row in rows:
        clip, source = row["clip_id"], row["source_video_id"]
        if clip in clip_ids:
            raise ValueError(f"Duplicate clip: {clip}")
        clip_ids.add(clip)
        main_class = class_name(row["main_class"])
        if source in source_classes and source_classes[source] != main_class:
            raise ValueError(f"Source {source} has inconsistent main-class labels.")
        source_classes[source] = main_class
        row["main_class"] = main_class
        row["fps"] = float(fps[clip])
        if not np.isfinite(row["fps"]) or row["fps"] <= 0:
            raise ValueError(f"Invalid FPS: {clip}")
    return rows, source_classes


def split_video_paths(source_classes):
    """Stratified reproducible video-level split (not window-level)."""
    rng = np.random.default_rng(SEED)
    forced_train = {source for group in KNOWN_SAME_CREATOR
                    if all(s in source_classes for s in group) for source in group}
    split = {}
    for name in LABELS:
        sources = sorted(s for s, c in source_classes.items() if c == name)
        if len(sources) < 3:
            raise ValueError(f"{name}: need at least 3 distinct videos for train/val/test.")
        n_val = max(1, round(len(sources) * VAL_RATIO))
        n_test = max(1, round(len(sources) * TEST_RATIO))
        candidates = [s for s in sources if s not in forced_train]
        if len(candidates) < n_val + n_test or len(sources) <= n_val + n_test:
            raise ValueError(f"{name}: insufficient independent videos for split.")
        rng.shuffle(candidates)
        val = set(candidates[:n_val])
        test = set(candidates[n_val:n_val + n_test])
        for source in sources:
            split[source] = "val" if source in val else "test" if source in test else "train"
    return split


def load_motion(clip_id, variant):
    motion = np.load(INPUT_DIR / f"{clip_id}_{variant}.npy", allow_pickle=False)
    frame_ids = np.load(INPUT_DIR / f"{clip_id}_frame_ids.npy", allow_pickle=False)
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"{clip_id}: invalid motion shape {motion.shape}")
    if len(frame_ids) != len(motion) or len(motion) == 0:
        raise ValueError(f"{clip_id}: frame ID count mismatch or empty sequence.")
    if not np.isfinite(motion).all():
        raise ValueError(f"{clip_id}: invalid coordinates.")
    if np.any(np.diff(frame_ids) != 1):
        raise ValueError(f"{clip_id}: missing internal frames; inspect before windowing.")
    return motion, frame_ids


def resample_motion(motion, frame_ids, fps):
    """Linear sampling on the common 30 FPS timeline, without extrapolation."""
    duration = (len(motion) - 1) / fps
    new_count = int(np.floor(duration * TARGET_FPS + 1e-9)) + 1
    new_times = np.arange(new_count, dtype=np.float64) / TARGET_FPS
    old_times = np.arange(len(motion), dtype=np.float64) / fps
    flat = motion.reshape(len(motion), 99)
    sampled = np.stack([np.interp(new_times, old_times, flat[:, j])
                        for j in range(99)], axis=1)
    # Seconds measured from the original cropped video timeline.
    return sampled.reshape(new_count, 33, 3), new_times + frame_ids[0] / fps


def create_sequences(motion):
    """Instructor's 30-frame inputs with 15-frame stride; (N,30,99)."""
    return [(start, motion[start:start + SEQ_LENGTH].reshape(SEQ_LENGTH, 99))
            for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE)]


def write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def build_dataset():
    rows, source_classes = load_manifest()
    splits = split_video_paths(source_classes)
    # All three input variants share splits, timings, labels, and window indices.
    buffers = {v: {s: [] for s in ("train", "val", "test")}
               for v in VARIANT_OUTPUTS}
    y = {s: [] for s in ("train", "val", "test")}
    metadata = {s: [] for s in ("train", "val", "test")}
    summary = []
    for row in rows:
        clip_id, source = row["clip_id"], row["source_video_id"]
        label = LABELS[row["main_class"]]
        split = splits[source]
        variant_windows = {}
        for variant in buffers:
            motion, frame_ids = load_motion(clip_id, variant)
            sampled, times = resample_motion(motion, frame_ids, row["fps"])
            windows = create_sequences(sampled)
            if not windows:
                raise ValueError(f"{clip_id}: fewer than {SEQ_LENGTH} frames at {TARGET_FPS:g} FPS.")
            if variant == "target":
                ref_ids, ref_shape, ref_times = frame_ids.copy(), motion.shape, times.copy()
            elif motion.shape != ref_shape or not np.array_equal(frame_ids, ref_ids) or not np.array_equal(times, ref_times):
                raise ValueError(f"{clip_id}: baseline/refinement timelines differ.")
            variant_windows[variant] = windows
        base_starts = [x[0] for x in variant_windows["target"]]
        if any([x[0] for x in windows] != base_starts
               for windows in variant_windows.values()):
            raise ValueError(f"{clip_id}: window indices differ between variants.")
        for variant, windows in variant_windows.items():
            buffers[variant][split].extend(seq for _, seq in windows)
        for start, _ in variant_windows["target"]:
            metadata[split].append({
                "window_index": len(y[split]),
                "clip_id": clip_id,
                "source_video_id": source,
                "main_class": row["main_class"],
                "subgroup": row.get("subgroup", ""),
                "label_id": label,
                "start_sec": float(ref_times[start]),
                "end_sec_inclusive": float(ref_times[start + SEQ_LENGTH - 1]),
            })
            y[split].append(label)
        summary.append({
            "clip_id": clip_id,
            "source_video_id": source,
            "main_class": row["main_class"],
            "subgroup": row.get("subgroup", ""),
            "split": split,
            "source_url": row.get("source_url", ""),
            "clip_path": row["clip_path"],
            "source_fps": row["fps"],
            "resampled_frames": len(ref_times),
            "windows": len(variant_windows["target"]),
        })
        print(f"{clip_id:15s} | {split:5s} | {row['fps']:6.2f} -> {TARGET_FPS:g} FPS | {len(variant_windows['target']):3d} windows")

    for split in y:
        if set(y[split]) != set(LABELS.values()):
            raise ValueError(f"{split}: one or more classes missing.")
    config = {"sequence_length": SEQ_LENGTH, "stride": STRIDE,
              "fps": TARGET_FPS, "seed": SEED, "features": "33 x xyz positions",
              "split_unit": "source_video_id", "known_creator_groups": KNOWN_SAME_CREATOR,
              "resampling": "linear",
              "normalization": "none beyond existing height correction"}
    for variant, out_dir in VARIANT_OUTPUTS.items():
        out_dir.mkdir(parents=True, exist_ok=True)
        for split in y:
            X = np.asarray(buffers[variant][split], dtype=np.float32)
            labels = np.asarray(y[split], dtype=np.int64)
            np.save(out_dir / f"X_{split}.npy", X)
            np.save(out_dir / f"y_{split}.npy", labels)
            write_csv(out_dir / f"window_index_{split}.csv", metadata[split])
        (out_dir / "labels.json").write_text(json.dumps(LABELS, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "dataset_config.json").write_text(
            json.dumps(dict(config, variant=variant), ensure_ascii=False, indent=2),
            encoding="utf-8")
        write_csv(out_dir / "split_manifest.csv", summary)
    print("\nVideo-level split:")
    for name, label in LABELS.items():
        counts = [sum(source_classes[src] == name and s == split
                      for src, s in splits.items()) for split in ("train", "val", "test")]
        print(f"  {name}: train={counts[0]}, val={counts[1]}, test={counts[2]}")
    print("\nDataset shapes (same for all three variants):")
    for split in y:
        counts = [y[split].count(i) for i in LABELS.values()]
        print(f"  X_{split}: ({len(y[split])}, {SEQ_LENGTH}, 99) | class windows: {counts}")
    print("Saved baseline: data/dataset")
    print("Saved refined: data/dataset_refined")
    print("Saved stabilized: data/dataset_stabilized")
    print("Verified: each source video belongs to exactly one split.")


if __name__ == "__main__":
    build_dataset()
