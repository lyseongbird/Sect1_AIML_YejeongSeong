import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

# Additional Post-Processing: Foot Sliding Correction
def correct_foot_sliding(target_seq):

    seq = target_seq.copy()

    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # Calculate the center of both feet
    foot_center = (
        seq[:, LEFT_FOOT, :] +
        seq[:, RIGHT_FOOT, :]
    ) / 2

    # Reference foot position
    reference = foot_center[0].copy()

    # Correct horizontal displacement (X, Z)
    seq[:, :, 0] -= (
        foot_center[:, 0] - reference[0]
    )[:, None]

    seq[:, :, 2] -= (
        foot_center[:, 2] - reference[2]
    )[:, None]

    return seq

# Additional Post-Processing: Adaptive Temporal Smoothing
def adaptive_smoothing(target_seq):

    seq = target_seq.copy()

    if len(seq) < 3:
        return seq

    # Calculate joint displacement between frames
    velocity = np.linalg.norm(
        seq[1:] - seq[:-1],
        axis=2
    )

    # Calculate motion speed for each joint
    speed = np.maximum(
        velocity[:-1],
        velocity[1:]
    )

    # Calculate 3-frame moving average
    averaged = (
        seq[:-2] +
        seq[1:-1] +
        seq[2:]
    ) / 3.0

    # Adjust smoothing strength according to motion speed
    strength = 0.8 * (
        1.0 - np.clip(speed / 0.05, 0.0, 1.0)
    )

    strength = strength[:, :, None]

    # Apply adaptive smoothing
    seq[1:-1] = (
        seq[1:-1] * (1.0 - strength) +
        averaged * strength
    )

    # Restore ground alignment after smoothing
    seq = create_height_corrected_target(seq)

    return seq

# Additional Post-Processing: Adaptive Foot Sliding Correction
def adaptive_foot_sliding(target_seq):

    seq = target_seq.copy()

    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # Ground contact threshold
    ground_threshold = 0.04

    # Horizontal movement threshold
    movement_threshold = 0.035

    # Correction strength
    correction_strength = 0.65

    # Store horizontal translation
    offsets = np.zeros((len(seq), 3))

    for t in range(1, len(seq)):

        offsets[t] = offsets[t - 1]

        corrections = []
        weights = []

        for foot in [LEFT_FOOT, RIGHT_FOOT]:

            previous = seq[t - 1, foot]
            current = seq[t, foot]

            movement = current - previous
            movement[1] = 0

            speed = np.linalg.norm(movement)

            # Estimate continuous foot contact
            if (
                current[1] < ground_threshold
                and previous[1] < ground_threshold
                and speed < movement_threshold
            ):

                weight = 1.0 - (
                    speed / movement_threshold
                )

                corrections.append(-movement)
                weights.append(weight)

        # Apply correction using estimated support feet
        if corrections:

            correction = np.average(
                corrections,
                axis=0,
                weights=weights
            )

            offsets[t] += (
                correction * correction_strength
            )

    # Apply horizontal translation to all joints
    seq[:, :, 0] += offsets[:, 0, None]
    seq[:, :, 2] += offsets[:, 2, None]

    return seq

# Additional Post-Processing: Trim Invalid Motion
def trim_motion(raw_seq, frame_ids, fps=24,
                start_sec=2.95, end_sec=27.0):

    seq = raw_seq.copy()

    start_frame = int(start_sec * fps)
    end_frame = int(end_sec * fps)

    valid = (
        (frame_ids >= start_frame) &
        (frame_ids < end_frame)
    )

    return seq[valid]

def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    paths = glob(f"{RAW_KEYPOINTS_DIR}/*.npz")
    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        OUTPUT_PATH = (
                os.path.join(OUT_DIR,
                f"{base}_target.csv")
            )
        export_unity_csv(target_seq,OUTPUT_PATH)

    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    name = "[IITERNITI]_IVE_-_'Love_Dive'_dance_cover_by_Sarang_이터니티_사랑_#shorts"

    fps = 24

    raw = np.load(
        os.path.join(OUT_DIR, f"{name}_raw.npy")
    )

    data = np.load(
        os.path.join(RAW_KEYPOINTS_DIR, f"{name}.npz"),
        allow_pickle=True
    )["data"]

    frame_ids = np.unique(data[:, 0])

    # Before: Professor's Height Adjustment
    target = create_height_corrected_target(raw)

    # After: Additional Post-Processing
    valid = (
        (frame_ids >= int(2.95 * fps)) &
        (frame_ids < int(27.0 * fps))
    )

    trimmed = target[valid].copy()

    smoothed = adaptive_smoothing(trimmed)
    refined = adaptive_foot_sliding(smoothed)

    # Synchronize frame counts for comparison
    valid_indices = np.where(valid)[0]

    refined_full = target.copy()

    refined_full[valid] = refined

    # Replace unstable opening frames
    refined_full[:valid_indices[0]] = refined[0]

    # Replace unstable ending frames
    refined_full[valid_indices[-1] + 1:] = refined[-1]

    # Save refined motion
    np.save(
        os.path.join(OUT_DIR, f"{name}_refined.npy"),
        refined_full
    )

    export_unity_csv(
        refined_full,
        os.path.join(OUT_DIR, f"{name}_refined.csv")
    )

    print("Target:", target.shape)
    print("Refined:", refined_full.shape)

    vis = PoseViser(fps=fps)

    vis.play_two_sequences(target, refined_full)


if __name__ == "__main__":
    main()