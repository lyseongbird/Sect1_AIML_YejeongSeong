# scripts/p1_create_raw_keypoints.py
# Assignment 3 baseline: add timestamp-based video cropping only.
# This stage deliberately stops before extracting BlazePose keypoints.

import os
import sys
import csv
import math
import shutil
import subprocess
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

# NEW: same relative-path structure as the original project.
EXCEL_PATH = os.path.join(ROOT, "Ballet_Motion_Dataset.xlsx")
CROPPED_VIDEO_DIR = os.path.join(ROOT, "data", "cropped_videos")
MANIFEST_PATH = os.path.join(CROPPED_VIDEO_DIR, "clip_manifest.csv")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)
os.makedirs(CROPPED_VIDEO_DIR, exist_ok=True)


def download_youtube(url, name=None):
    # If already downloaded, use Video ID as the filename and reuse it.
    if name is not None:
        filepath = os.path.join(RAW_VIDEO_DIR, f"{name}.mp4")
        if os.path.isfile(filepath):
            print(f"Already downloaded: {filepath}")
            return filepath, name

    from pytubefix import YouTube

    yt = YouTube(url)
    if name is None:
        name = yt.title.replace(" ", "_").replace("/", "_")
    filepath = os.path.join(RAW_VIDEO_DIR, f"{name}.mp4")
    yt.streams.filter(file_extension='mp4').first().download(
        output_path=RAW_VIDEO_DIR,
        filename=f"{name}.mp4"
    )
    print(f"Downloaded: {filepath}")
    return filepath, name


# NEW: read only Selected rows and all timestamp intervals from the Excel file.
def load_selected_videos():
    df = pd.read_excel(EXCEL_PATH, sheet_name="Video Log", engine="openpyxl")
    required = ["Video ID", "Class", "Subtype", "Source",
                "Use Timestamps (s)", "Selection"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing Excel columns: {missing}")

    selected = df[df["Selection"].astype(str).str.strip().str.lower() == "selected"]
    videos = []
    seen_ids = set()

    for _, row in selected.iterrows():
        if row[required].isna().any():
            raise ValueError(f"Missing information for {row['Video ID']}")

        video_id = str(row["Video ID"]).strip()
        if video_id in seen_ids:
            raise ValueError(f"Duplicate Video ID: {video_id}")
        seen_ids.add(video_id)

        intervals = []
        for interval in str(row["Use Timestamps (s)"]).split(";"):
            start, end = map(float, interval.strip().split("-"))
            if not (math.isfinite(start) and math.isfinite(end)
                    and 0 <= start < end):
                raise ValueError(f"Invalid timestamp: {video_id}: {interval}")
            intervals.append((start, end))

        videos.append({
            "video_id": video_id,
            "main_class": str(row["Class"]).strip(),
            "subgroup": str(row["Subtype"]).strip(),
            "source": str(row["Source"]).strip(),
            "intervals": intervals,
        })

    if not videos:
        raise ValueError("No Selected videos found in the Excel file.")
    return videos


def get_video_duration(video_path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=duration", "-of", "default=nw=1:nk=1",
         video_path],
        capture_output=True, text=True, check=True
    )
    try:
        duration = float(result.stdout.strip())
    except ValueError:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", video_path],
            capture_output=True, text=True, check=True
        )
        duration = float(result.stdout.strip())
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid video duration: {video_path}")
    return duration


# NEW: save one continuous interval as one MP4.
def crop_video(video_path, start_sec, end_sec, output_path):
    duration = get_video_duration(video_path)
    # Allow only small rounding differences at the end of the source file.
    if start_sec >= duration or end_sec > duration + 0.10:
        raise ValueError(
            f"Interval {start_sec:.2f}-{end_sec:.2f}s is outside "
            f"the source duration ({duration:.3f}s)."
        )
    actual_end = min(end_sec, duration)
    if actual_end < end_sec:
        print(f"End rounded to source duration: {actual_end:.3f}s")

    # Re-encode instead of stream-copying so arbitrary timestamps can be cut.
    # No change to source resolution or frame rate is requested.
    temp_path = output_path[:-4] + ".part.mp4"
    try:
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-ss", str(start_sec), "-i", video_path,
                "-t", str(actual_end - start_sec),
                "-map", "0:v:0", "-map", "0:a:0?",
                "-c:v", "libx264", "-crf", "18", "-preset", "fast",
                "-c:a", "aac", "-movflags", "+faststart", temp_path
            ],
            capture_output=True, text=True, check=True
        )
        os.replace(temp_path, output_path)
    finally:
        if os.path.isfile(temp_path):
            os.remove(temp_path)

    return actual_end


# Delay initialization until the original keypoint stage is actually used.
# This preserves the original shared pose model and its settings.
pose_model = None


def initialize_pose_model():
    global pose_model, cv2, np, tqdm
    if pose_model is not None:
        return
    import cv2
    import numpy as np
    import mediapipe as mp
    from tqdm import tqdm

    mp_pose = mp.solutions.pose
    pose_model = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )


def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"):
    initialize_pose_model()
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy())
    print(f"📌 Saved 3D keypoints → {out_path}")


def main():
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError(
            "FFmpeg/FFprobe not found. In Anaconda Prompt, install with: "
            "conda install -c conda-forge ffmpeg"
        )

    videos = load_selected_videos()
    print(f"Selected original videos: {len(videos)}")
    print(f"Requested clips: {sum(len(v['intervals']) for v in videos)}")

    # Each clip retains its source Video ID for later video-level splitting.
    manifest = []
    errors = []

    for video in videos:
        video_id = video["video_id"]
        try:
            video_path, name = download_youtube(video["source"], video_id)
        except Exception as error:
            errors.append(f"{video_id}: download failed: {error}")
            print(errors[-1])
            continue

        for clip_no, (start, end) in enumerate(video["intervals"], start=1):
            clip_id = f"{video_id}_clip{clip_no:02d}"
            output_path = os.path.join(CROPPED_VIDEO_DIR, f"{clip_id}.mp4")
            try:
                actual_end = crop_video(video_path, start, end, output_path)
                print(f"Saved {clip_id}: {start:.2f}-{actual_end:.3f}s")
                manifest.append({
                    "source_video_id": video_id,
                    "clip_id": clip_id,
                    "main_class": video["main_class"],
                    "subgroup": video["subgroup"],
                    "source_url": video["source"],
                    "start_sec": start,
                    "end_sec": end,
                    "actual_end_sec": actual_end,
                    "clip_path": os.path.relpath(output_path, ROOT).replace(os.sep, "/")
                })
                # The existing extract_3d_keypoints() is NOT called yet.
            except Exception as error:
                detail = getattr(error, "stderr", None) or str(error)
                errors.append(f"{clip_id}: crop failed: {detail.strip()}")
                print(errors[-1])

    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8-sig") as f:
        columns = ["source_video_id", "clip_id", "main_class", "subgroup",
                   "source_url", "start_sec", "end_sec", "actual_end_sec",
                   "clip_path"]
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(manifest)

    print(f"Saved clips: {len(manifest)}")
    print(f"Manifest: {MANIFEST_PATH}")
    if errors:
        print(f"Errors: {len(errors)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
