# Extract raw BlazePose keypoints from previously cropped videos.
# Uses the existing Assignment 3 extraction function without algorithm changes.

import csv
import math
import os
import sys

import p1_create_raw_keypoints as p1


def load_cropped_clips():
    # Confirm the crop manifest matches the current Excel selections/timestamps.
    expected = {}
    for video in p1.load_selected_videos():
        for i, interval in enumerate(video["intervals"], start=1):
            clip_id = f"{video['video_id']}_clip{i:02d}"
            expected[clip_id] = interval

    if not os.path.isfile(p1.MANIFEST_PATH):
        raise FileNotFoundError("Run scripts/p1_create_raw_keypoints.py first.")

    clips = []
    seen = set()
    with open(p1.MANIFEST_PATH, "r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            clip_id = row["clip_id"]
            if clip_id not in expected or clip_id in seen:
                raise ValueError(f"Unexpected or duplicate clip: {clip_id}")
            start, end = expected[clip_id]
            if not (math.isclose(float(row["start_sec"]), start, abs_tol=1e-6)
                    and math.isclose(float(row["end_sec"]), end, abs_tol=1e-6)):
                raise ValueError(f"Crop timestamps do not match Excel: {clip_id}. Re-run p1 first.")

            video_path = os.path.join(p1.CROPPED_VIDEO_DIR, f"{clip_id}.mp4")
            if not os.path.isfile(video_path) or os.path.getsize(video_path) == 0:
                raise FileNotFoundError(f"Missing or empty cropped video: {clip_id}")
            clips.append((clip_id, video_path))
            seen.add(clip_id)

    missing = set(expected) - seen
    if missing:
        raise ValueError("Incomplete crop manifest. Re-run p1. Missing: " + ", ".join(sorted(missing)))
    return clips


def main():
    clips = load_cropped_clips()
    os.makedirs(p1.RAW_KEYPOINT_DIR, exist_ok=True)
    print(f"Cropped clips to extract: {len(clips)}")
    saved = 0
    errors = []

    for i, (clip_id, video_path) in enumerate(clips, start=1):
        print(f"[{i}/{len(clips)}] Extracting {clip_id}", flush=True)
        try:
            # The original extraction function initializes the Pose model.
            p1.extract_3d_keypoints(video_path, p1.RAW_KEYPOINT_DIR, clip_id)

            # Check for empty output; do not fill or modify missing landmarks.
            import numpy as np
            with np.load(os.path.join(p1.RAW_KEYPOINT_DIR, f"{clip_id}.npz")) as raw:
                data = raw["data"]
                if data.ndim != 2 or data.shape[1] != 6 or len(data) == 0:
                    raise ValueError("No valid raw landmark rows were extracted.")
            saved += 1
        except Exception as error:
            errors.append(f"{clip_id}: {error}")
            print(f"Extraction failed: {errors[-1]}")
        finally:
            # Each independent clip starts with a fresh tracking/smoothing state.
            # The model settings and the per-frame extraction remain unchanged.
            if p1.pose_model is not None:
                p1.pose_model.close()
                p1.pose_model = None

    print(f"Saved non-empty raw keypoint files: {saved}/{len(clips)}")
    if errors:
        print("Extraction errors:")
        for error in errors:
            print(error)
        sys.exit(1)


if __name__ == "__main__":
    main()
