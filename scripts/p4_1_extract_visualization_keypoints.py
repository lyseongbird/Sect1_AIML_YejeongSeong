"""Extract screen-space BlazePose landmarks for visualization only.

Run from the existing final_project environment. By default, process the
three held-out Test clips; --all processes the full selected dataset.
No changes to the original video files, 3D keypoints, datasets or checkpoints.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "dataset" / "split_manifest.csv"
OUT = ROOT / "data" / "visualization_keypoints"
PREVIEWS = ROOT / "results" / "visualization_previews"
N_JOINTS = 33
MIN_VISIBILITY = 0.5

# Screen-space drawing only: anatomical left, right, and torso.
LEFT = [(11, 13), (13, 15), (23, 25), (25, 27),
        (27, 29), (29, 31), (27, 31)]
RIGHT = [(12, 14), (14, 16), (24, 26), (26, 28),
         (28, 30), (30, 32), (28, 32)]
TORSO = [(11, 12), (11, 23), (12, 24), (23, 24)]
COLORS = {"left": (174, 224, 111), "right": (173, 154, 249),
          "torso": (238, 235, 230)}  # OpenCV BGR
JOINTS = sorted(set(j for pair in LEFT + RIGHT + TORSO for j in pair))


def select_clips(all_clips=False, clip_id=None):
    if not MANIFEST.is_file():
        raise FileNotFoundError("Missing data/dataset/split_manifest.csv. Run p2_create_dataset.py first.")
    df = pd.read_csv(MANIFEST, encoding="utf-8-sig", keep_default_na=False)
    required = {"clip_id", "split", "clip_path", "source_fps", "main_class", "subgroup"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing manifest columns: {sorted(required - set(df.columns))}")
    if df.clip_id.duplicated().any():
        raise ValueError("Duplicate clip IDs in split_manifest.csv.")
    if clip_id:
        df = df[df.clip_id == clip_id]
    elif not all_clips:
        df = df[df.split == "test"]
    if df.empty:
        raise ValueError("No matching clips in the dataset manifest.")
    return df


def fingerprint(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def native_timestamps(video):
    """Read presentation timestamps, in the same display order as decoded frames."""
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0",
               "-show_entries", "frame=best_effort_timestamp_time",
               "-of", "json", str(video)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
    except FileNotFoundError as e:
        raise RuntimeError("ffprobe is required. Use the existing FFmpeg installation.") from e
    frames = json.loads(result.stdout).get("frames", [])
    try:
        ts = np.asarray([float(f["best_effort_timestamp_time"]) for f in frames], dtype=np.float64)
    except (KeyError, ValueError) as e:
        raise ValueError(f"Missing frame presentation timestamps: {video.name}") from e
    if not len(ts) or not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
        raise ValueError(f"Invalid frame presentation timestamps: {video.name}")
    return ts - ts[0]


def image_points(result):
    """Normalized image x/y and visibility; y increases downwards, not upwards."""
    if result.pose_landmarks is None:
        return np.full((N_JOINTS, 3), np.nan, dtype=np.float32), False
    entries = result.pose_landmarks.landmark
    data = np.asarray([(p.x, p.y, p.visibility) for p in entries], dtype=np.float32)
    if data.shape != (N_JOINTS, 3):
        raise ValueError(f"Expected 33 image landmarks, got {data.shape}")
    # Retain out-of-frame coordinates, but never display a non-finite point.
    data[~np.isfinite(data).all(axis=1)] = np.nan
    return data, True


def draw_overlay(cv2, frame, points):
    height, width = frame.shape[:2]
    valid = (np.isfinite(points).all(axis=1)
             & (points[:, 2] >= MIN_VISIBILITY)
             & (points[:, 0] >= 0) & (points[:, 0] <= 1)
             & (points[:, 1] >= 0) & (points[:, 1] <= 1))
    xy = np.zeros((N_JOINTS, 2), dtype=np.int32)
    xy[valid] = np.rint(points[valid, :2] * [width - 1, height - 1]).astype(np.int32)
    thickness = max(2, round(min(width, height) / 240))
    radius = max(3, thickness + 1)
    for connections, color in [(TORSO, COLORS["torso"]), (LEFT, COLORS["left"]),
                               (RIGHT, COLORS["right"])]:
        for a, b in connections:
            if valid[a] and valid[b]:
                pa, pb = tuple(xy[a]), tuple(xy[b])
                cv2.line(frame, pa, pb, (22, 22, 26), thickness + 3, cv2.LINE_AA)
                cv2.line(frame, pa, pb, color, thickness, cv2.LINE_AA)
    for j in JOINTS:
        if valid[j]:
            color = COLORS["left"] if j % 2 else COLORS["right"]
            cv2.circle(frame, tuple(xy[j]), radius + 1, (22, 22, 26), -1, cv2.LINE_AA)
            cv2.circle(frame, tuple(xy[j]), radius, color, -1, cv2.LINE_AA)
    return frame


def extract(row, cv2, mp, preview=False):
    clip_id = str(row.clip_id)
    video = ROOT / str(row.clip_path)
    if not video.is_file():
        raise FileNotFoundError(f"Missing cropped clip: {row.clip_path}")
    ts = native_timestamps(video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open video: {row.clip_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError(f"Invalid video FPS: {clip_id}")
    if abs(fps - float(row.source_fps)) > 0.05:
        cap.release()
        raise ValueError(f"FPS differs from dataset manifest: {clip_id}")
    all_points, detected = [], []
    writer = None
    temp_preview = PREVIEWS / f"{clip_id}_overlay.part.mp4"
    preview_path = PREVIEWS / f"{clip_id}_overlay.mp4"
    h264_temp = PREVIEWS / f"{clip_id}_overlay.h264.part.mp4"
    try:
        # Reset tracker at each clip; keep the same model settings as 3D extraction.
        with mp.solutions.pose.Pose(
                static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                enable_segmentation=False, min_detection_confidence=0.5,
                min_tracking_confidence=0.5) as pose:
            width = height = None
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                h, w = frame.shape[:2]
                if width is None:
                    width, height = w, h
                    if preview:
                        PREVIEWS.mkdir(parents=True, exist_ok=True)
                        writer = cv2.VideoWriter(str(temp_preview), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 fps, (width, height))
                        if not writer.isOpened():
                            raise RuntimeError("Preview writer could not initialize. Run without --preview.")
                elif (w, h) != (width, height):
                    raise ValueError("Changing video resolution is not supported.")
                result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                points, found = image_points(result)
                all_points.append(points)
                detected.append(found)
                if writer is not None:
                    writer.write(draw_overlay(cv2, frame, points))
        if not all_points or len(all_points) != len(ts):
            raise ValueError(f"Frame mismatch: OpenCV decoded {len(all_points)}, ffprobe reported {len(ts)}.")
        if writer is not None:
            writer.release()
            writer = None
            # H.264/MP4 preview for common Windows and browser players.
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                            "-i", str(temp_preview), "-an", "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                            str(h264_temp)], check=True)
            h264_temp.replace(preview_path)

        data = np.asarray(all_points, dtype=np.float32)
        detected = np.asarray(detected, dtype=bool)
        frame_ids = np.arange(len(data), dtype=np.int64)
        OUT.mkdir(parents=True, exist_ok=True)
        outfile = OUT / f"{clip_id}_2d.npz"
        temp = OUT / f"{clip_id}_2d.part.npz"
        try:
            np.savez_compressed(temp, image_landmarks=data, frame_ids=frame_ids,
                                times_sec=ts, detected=detected,
                                fps=np.float64(fps), width=np.int32(width),
                                height=np.int32(height), video_sha256=np.str_(fingerprint(video)),
                                schema_version=np.int32(1))
            temp.replace(outfile)
        finally:
            if temp.exists():
                temp.unlink()
        coverage = float(detected.mean() * 100)
        visible = np.isfinite(data).all(axis=2) & (data[:, :, 2] >= MIN_VISIBILITY)
        print(f"  Frames: {len(data)} | FPS: {fps:.3f} | Pose coverage: {coverage:.1f}%")
        print(f"  Saved: {outfile.relative_to(ROOT)} | shape: {data.shape}")
        if preview:
            print(f"  Preview: {preview_path.relative_to(ROOT)}")
        return {"clip_id": clip_id, "split": row.split, "main_class": row.main_class,
                "subgroup": row.subgroup, "clip_path": row.clip_path,
                "fps": fps, "frames": len(data), "width": width, "height": height,
                "pose_coverage_percent": coverage,
                "visible_landmark_percent": float(visible.mean() * 100),
                "data_path": outfile.relative_to(ROOT).as_posix()}
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        for path in (temp_preview, h264_temp):
            if path.exists():
                path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="Extract all selected clips.")
    group.add_argument("--clip", help="Extract one clip ID, e.g. PB_003_clip01.")
    parser.add_argument("--preview", action="store_true", help="Also save silent overlay preview MP4s.")
    args = parser.parse_args()
    import cv2
    import mediapipe as mp
    rows = select_clips(args.all, args.clip)
    print(f"Visualization-only 2D extraction | clips: {len(rows)}")
    reports = []
    for i, row in enumerate(rows.itertuples(index=False), 1):
        print(f"[{i}/{len(rows)}] {row.clip_id} | {row.main_class} | {row.split}")
        reports.append(extract(row, cv2, mp, args.preview))
    # Scope-specific CSV avoids replacing an earlier full-dataset report.
    scope = args.clip or ("all" if args.all else "test")
    report = OUT / f"extraction_summary_{scope}.csv"
    pd.DataFrame(reports).to_csv(report, index=False, encoding="utf-8-sig")
    print(f"Completed {len(reports)}/{len(rows)} clips.")
    print(f"Summary: {report.relative_to(ROOT)}")
    print("Existing 3D keypoints, datasets and models were not modified.")


if __name__ == "__main__":
    main()
