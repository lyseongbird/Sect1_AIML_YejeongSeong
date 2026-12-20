"""Experiment 1: baseline Height Correction vs Adaptive Temporal Smoothing."""
import argparse
import csv
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_KEYPOINTS_DIR = ROOT / "data" / "raw_keypoints"
OUT_DIR = ROOT / "data" / "processed"
MANIFEST = ROOT / "data" / "cropped_videos" / "clip_manifest.csv"

# Same parameters as Assignment 3, expressed in metres/second
# (0.05 m/frame at its 24 FPS reference).
MAX_STRENGTH = 0.8
SPEED_THRESHOLD = 0.05 * 24.0
LEFT_FOOT, RIGHT_FOOT = 31, 32
BONES = [(11, 13), (13, 15), (12, 14), (14, 16),
         (23, 25), (25, 27), (24, 26), (26, 28),
         (11, 12), (23, 24)]


def load_raw_keypoints(path):
    with np.load(path, allow_pickle=True) as archive:
        data = np.asarray(archive["data"], dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != 6 or not len(data):
        raise ValueError(f"Invalid raw keypoint data: {data.shape}")
    if not np.isfinite(data).all():
        raise ValueError("Raw keypoints contain non-finite values.")
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    frame_ids, points, visibility = [], [], []
    for frame, group in df.groupby("frame", sort=True):
        group = group.sort_values("landmark")
        if int(frame) != frame or frame < 0 or not np.array_equal(
            group["landmark"].to_numpy(), np.arange(33)
        ):
            raise ValueError(f"Invalid keypoint IDs in frame {frame}.")
        frame_ids.append(int(frame))
        points.append(group[["x", "y", "z"]].to_numpy())
        visibility.append(group["visibility"].to_numpy())
    return np.asarray(frame_ids), np.asarray(points), np.asarray(visibility)


def create_height_corrected_target(raw_seq):
    """Unchanged baseline mathematical operation from p1_2."""
    seq = raw_seq.copy()
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    seq[:, :, 1] -= foot_y[:, None]
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq


def adaptive_smoothing(target_seq, frame_ids, fps):
    """Three-frame, speed-adaptive smoothing from Assignment 3.

    Scale speed by source FPS, never smooth over missing-frame gaps,
    and restore ground alignment. Keep genuine fast motion less smoothed.
    This experiment does not use Foot Sliding Correction or new trimming.
    """
    seq = target_seq.copy()
    if len(seq) < 3:
        return seq
    velocity = np.linalg.norm(seq[1:] - seq[:-1], axis=2) * fps
    speed = np.maximum(velocity[:-1], velocity[1:])
    averaged = (seq[:-2] + seq[1:-1] + seq[2:]) / 3.0
    strength = MAX_STRENGTH * (1.0 - np.clip(speed / SPEED_THRESHOLD, 0.0, 1.0))
    consecutive = np.diff(frame_ids) == 1
    strength *= (consecutive[:-1] & consecutive[1:])[:, None]
    strength = strength[:, :, None]
    seq[1:-1] = seq[1:-1] * (1.0 - strength) + averaged * strength
    return create_height_corrected_target(seq)


def read_video_info(path):
    # FFprobe was installed for timestamp-based clipping in p1.
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0",
               "-show_entries", "stream=avg_frame_rate,nb_frames",
               "-of", "json", str(path)]
    info = json.loads(subprocess.check_output(command, text=True))
    stream = info["streams"][0]
    fps = float(Fraction(stream["avg_frame_rate"]))
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid source FPS.")
    count = stream.get("nb_frames")
    count = int(count) if count and str(count).isdigit() else None
    return fps, count


def acceleration_rms(seq, frame_ids, fps):
    """RMS second difference, m/s², over consecutive frames only.

    A motion roughness proxy; real acceleration also contributes to it.
    """
    consecutive = np.diff(frame_ids) == 1
    valid = consecutive[:-1] & consecutive[1:]
    if not np.any(valid):
        return float("nan")
    acceleration = np.diff(seq, n=2, axis=0)[valid] * fps**2
    return float(np.sqrt(np.mean(np.sum(acceleration**2, axis=2))))


def bone_length_variation_cm(seq):
    lengths = np.stack([np.linalg.norm(seq[:, a] - seq[:, b], axis=1)
                        for a, b in BONES], axis=1)
    return float(np.mean(np.std(lengths, axis=0)) * 100.0)


def foot_height_error_cm(seq):
    return float(np.mean(np.abs(np.minimum(
        seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1]))) * 100.0)


def export_unity_csv(seq, path, visibility=None):
    # Preserve the existing Unity column layout and sequential frame indices.
    n = len(seq)
    df = pd.DataFrame({
        "frame": np.repeat(np.arange(n), 33),
        "landmark": np.tile(np.arange(33), n),
        "x": seq[:, :, 0].reshape(-1),
        "y": seq[:, :, 1].reshape(-1),
        "z": seq[:, :, 2].reshape(-1),
        "visibility": np.ones(n * 33) if visibility is None else visibility.reshape(-1),
    })
    df.to_csv(path, index=False, encoding="utf-8")


def read_manifest(clip_id):
    with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"clip_id", "source_video_id", "main_class", "clip_path"}.issubset(rows[0]):
        raise ValueError("Clip manifest is missing required columns or has no rows.")
    ids = [row["clip_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate clip IDs in the manifest.")
    if clip_id:
        rows = [row for row in rows if row["clip_id"] == clip_id]
    if not rows:
        raise ValueError(f"No matching clip: {clip_id}")
    return rows


def process_clip(row):
    clip_id = row["clip_id"]
    raw_path = RAW_KEYPOINTS_DIR / f"{clip_id}.npz"
    video_path = ROOT / row["clip_path"]
    fps, total = read_video_info(video_path)
    frame_ids, raw, visibility = load_raw_keypoints(raw_path)
    if total is not None and frame_ids[-1] >= total:
        raise ValueError("Raw frame IDs exceed cropped video length. Recheck extraction.")
    target = create_height_corrected_target(raw)
    raw_out = OUT_DIR / f"{clip_id}_raw.npy"
    target_out = OUT_DIR / f"{clip_id}_target.npy"
    # Protect existing baseline files; detect stale results before processing.
    for path, sequence in ((raw_out, raw), (target_out, target)):
        if path.exists():
            previous = np.load(path, allow_pickle=False)
            if previous.shape != sequence.shape or not np.allclose(
                previous, sequence, rtol=1e-6, atol=1e-7
            ):
                raise ValueError(f"Existing baseline differs from current raw input: {path.name}. Back it up and rerun p1_2.")
    # Run the same baseline if it has not yet been generated.
    for path, sequence in ((raw_out, raw), (target_out, target)):
        if not path.exists():
            np.save(path, sequence)
    baseline_csv = OUT_DIR / f"{clip_id}_target.csv"
    if not baseline_csv.exists():
        export_unity_csv(target, baseline_csv)

    refined = adaptive_smoothing(target, frame_ids, fps)
    np.save(OUT_DIR / f"{clip_id}_refined.npy", refined)
    np.save(OUT_DIR / f"{clip_id}_frame_ids.npy", frame_ids)
    export_unity_csv(refined, OUT_DIR / f"{clip_id}_refined.csv", visibility)

    internal_gaps = int(frame_ids[-1] - frame_ids[0] + 1 - len(frame_ids))
    missing = (total - len(frame_ids)) if total is not None else None
    coverage = (100.0 * len(frame_ids) / total) if total else None
    before = acceleration_rms(target, frame_ids, fps)
    after = acceleration_rms(refined, frame_ids, fps)
    reduction = 100.0 * (before - after) / before if np.isfinite(before) and before > 0 else float("nan")
    delta_cm = np.linalg.norm(refined - target, axis=2) * 100.0
    metrics = {
        "clip_id": clip_id,
        "source_video_id": row["source_video_id"],
        "main_class": row["main_class"],
        "subgroup": row.get("subgroup", ""),
        "fps": fps,
        "video_frames": total,
        "detected_frames": len(frame_ids),
        "missing_frames": missing,
        "internal_missing_frames": internal_gaps,
        "detection_coverage_pct": coverage,
        "mean_visibility": float(visibility.mean()),
        "low_visibility_pct": float(100 * np.mean(visibility < 0.5)),
        "raw_floor_error_cm": foot_height_error_cm(raw),
        "target_floor_error_cm": foot_height_error_cm(target),
        "refined_floor_error_cm": foot_height_error_cm(refined),
        "target_acceleration_rms_m_s2": before,
        "refined_acceleration_rms_m_s2": after,
        "acceleration_reduction_pct": reduction,
        "target_bone_length_variation_cm": bone_length_variation_cm(target),
        "refined_bone_length_variation_cm": bone_length_variation_cm(refined),
        "mean_joint_change_cm": float(delta_cm.mean()),
        "max_joint_change_cm": float(delta_cm.max()),
    }
    coverage_text = f"{coverage:.1f}%" if coverage is not None else "unknown"
    print(f"  Frames: {len(frame_ids)} | FPS: {fps:.3f} | Coverage: {coverage_text}")
    print(f"  RMS acceleration: {before:.3f} -> {after:.3f} m/s^2 ({reduction:+.1f}% reduction)")
    print(f"  Mean joint change: {delta_cm.mean():.3f} cm | Max: {delta_cm.max():.3f} cm")
    print(f"  Foot height error: {metrics['target_floor_error_cm']:.3f} -> {metrics['refined_floor_error_cm']:.3f} cm")
    if missing or internal_gaps:
        print("  Warning: missing frames; original frame IDs preserved, not interpolated.")
    print(f"  Saved {clip_id}_refined.npy and CSV")
    return metrics, target, refined, fps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip_id", nargs="?", help="Process a single clip; omit to process the manifest.")
    parser.add_argument("--view", action="store_true", help="Compare one clip in PoseViser.")
    args = parser.parse_args()
    if args.view and not args.clip_id:
        parser.error("--view requires a clip ID.")
    rows = read_manifest(args.clip_id)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_name = f"refinement_metrics_{args.clip_id}.csv" if args.clip_id else "refinement_metrics.csv"
    print(f"Manifest clips: {len(rows)}")
    print("Experiment 1: Height Correction -> Adaptive Temporal Smoothing")
    results, errors = [], []
    for i, row in enumerate(rows, start=1):
        print(f"[{i}/{len(rows)}] {row['clip_id']}")
        try:
            metrics, target, refined, fps = process_clip(row)
            results.append(metrics)
        except Exception as error:
            print(f"  FAILED: {error}")
            errors.append({"clip_id": row["clip_id"], "error": str(error)})
    if results:
        pd.DataFrame(results).to_csv(OUT_DIR / report_name, index=False, encoding="utf-8-sig")
        print(f"Metrics saved: data/processed/{report_name}")
    # Always update the error report so old failures cannot be mistaken for current ones.
    error_name = report_name.replace("metrics", "errors")
    pd.DataFrame(errors, columns=["clip_id", "error"]).to_csv(
        OUT_DIR / error_name, index=False, encoding="utf-8-sig")
    print(f"Refined clips: {len(results)}/{len(rows)}")
    if errors:
        print(f"Errors saved: data/processed/{error_name}")
        raise SystemExit(1)
    if args.view:
        import sys
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from utils.viser_test import PoseViser
        print("Left: Target (baseline height correction)")
        print("Right: Refined (adaptive smoothing)")
        print("Note: missing detections, if any, are skipped in both previews.")
        PoseViser(fps=fps).play_two_sequences(target, refined)


if __name__ == "__main__":
    main()
