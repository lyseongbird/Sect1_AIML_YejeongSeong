"""Experiment 2: selective horizontal foot stabilization after smoothing.

This experiment estimates likely contact from BlazePose foot tips 31/32.
It does not claim to recover true world-space root motion or actual contact.
Only global X/Z translation is applied; all relative joint positions and Y
coordinates are preserved. Baseline and smoothing outputs remain unchanged.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Reuse the existing refinement script's manifest, raw data and CSV functions.
from p1_3_motion_refinement import (
    ROOT, RAW_KEYPOINTS_DIR, OUT_DIR, read_manifest, load_raw_keypoints,
    read_video_info, export_unity_csv, foot_height_error_cm,
)

FOOT_IDS = [31, 32]
GROUND_THRESHOLD = 0.04          # metres, above the estimated floor
HORIZONTAL_SPEED_THRESHOLD = 0.35  # m/s; conservative for ballet
VERTICAL_SPEED_THRESHOLD = 0.20    # m/s; avoid changing-contact frames
MIN_VISIBILITY = 0.50
MIN_CONTACT_DURATION = 0.10     # seconds; require a sustained contact candidate
CORRECTION_STRENGTH = 0.65      # as in Assignment 3
MAX_HORIZONTAL_OFFSET = 0.25    # metres; limit accumulated drift correction


def contact_candidates(seq, frame_ids, visibility, fps):
    """Return one boolean per adjacent-frame transition and foot.

    This is a heuristic, not ground-truth contact. Height correction has
    already forced the lower foot tip to Y=0, so height alone is insufficient.
    """
    feet = seq[:, FOOT_IDS, :]
    delta = np.diff(feet, axis=0)
    horizontal_speed = np.linalg.norm(delta[:, :, [0, 2]], axis=2) * fps
    vertical_speed = np.abs(delta[:, :, 1]) * fps
    near_floor = (feet[:-1, :, 1] <= GROUND_THRESHOLD) & (
        feet[1:, :, 1] <= GROUND_THRESHOLD)
    visible = (visibility[:-1, FOOT_IDS] >= MIN_VISIBILITY) & (
        visibility[1:, FOOT_IDS] >= MIN_VISIBILITY)
    contiguous = (np.diff(frame_ids) == 1)[:, None]
    mask = (near_floor & visible & contiguous &
            (horizontal_speed < HORIZONTAL_SPEED_THRESHOLD) &
            (vertical_speed < VERTICAL_SPEED_THRESHOLD))

    # Remove isolated or short runs of contact candidates.
    min_steps = max(1, int(np.ceil(MIN_CONTACT_DURATION * fps)))
    for foot in range(len(FOOT_IDS)):
        indices = np.flatnonzero(mask[:, foot])
        if not len(indices):
            continue
        for run in np.split(indices, np.where(np.diff(indices) != 1)[0] + 1):
            if len(run) < min_steps:
                mask[run, foot] = False
    return mask, horizontal_speed


def stabilize_foot_sliding(seq, frame_ids, visibility, fps):
    """Adapt Assignment 3's weighted support-foot translation to ballet."""
    mask, speed = contact_candidates(seq, frame_ids, visibility, fps)
    offsets = np.zeros((len(seq), 2), dtype=np.float64)
    if len(seq) < 2:
        return seq.copy(), mask, offsets, 0

    feet_xz = seq[:, FOOT_IDS, :][:, :, [0, 2]]
    delta = np.diff(feet_xz, axis=0)
    cap_count = 0

    for t in range(1, len(seq)):
        offsets[t] = offsets[t - 1]
        chosen = mask[t - 1]
        if not np.any(chosen):
            continue

        # Lower speed and higher visibility imply more reliable candidates.
        weight = (1.0 - speed[t - 1, chosen] / HORIZONTAL_SPEED_THRESHOLD)
        weight *= np.minimum(visibility[t - 1, FOOT_IDS],
                             visibility[t, FOOT_IDS])[chosen]
        correction = -np.average(delta[t - 1, chosen], axis=0, weights=weight)
        proposed = offsets[t] + CORRECTION_STRENGTH * correction
        distance = np.linalg.norm(proposed)
        if distance > MAX_HORIZONTAL_OFFSET:
            proposed *= MAX_HORIZONTAL_OFFSET / distance
            cap_count += 1
        offsets[t] = proposed

    result = seq.copy()
    result[:, :, 0] += offsets[:, 0, None]
    result[:, :, 2] += offsets[:, 1, None]
    return result, mask, offsets, cap_count


def contact_speed(seq, mask, fps):
    """Mean horizontal speed on exactly the same candidate transitions."""
    feet_xz = seq[:, FOOT_IDS, :][:, :, [0, 2]]
    speed = np.linalg.norm(np.diff(feet_xz, axis=0), axis=2) * fps
    return float(speed[mask].mean()) if np.any(mask) else float("nan")


def process_clip(row):
    clip_id = row["clip_id"]
    fps, _ = read_video_info(ROOT / row["clip_path"])
    frame_ids, raw, visibility = load_raw_keypoints(
        RAW_KEYPOINTS_DIR / f"{clip_id}.npz")
    source_frame_ids = np.load(OUT_DIR / f"{clip_id}_frame_ids.npy", allow_pickle=False)
    refined = np.load(OUT_DIR / f"{clip_id}_refined.npy", allow_pickle=False)
    if (refined.shape != raw.shape or not np.array_equal(frame_ids, source_frame_ids)
            or not np.isfinite(refined).all()):
        raise ValueError("Refined data and original frame IDs do not match.")
    stabilized, mask, offsets, cap_count = stabilize_foot_sliding(
        refined, frame_ids, visibility, fps)

    before = contact_speed(refined, mask, fps)
    after = contact_speed(stabilized, mask, fps)
    reduction = ((before - after) / before * 100.0
                 if np.isfinite(before) and before > 0 else float("nan"))
    displacement = np.linalg.norm(offsets, axis=1) * 100.0
    # Check all joints relative to the left hip. A rigid translation preserves
    # relative positions, even while changing absolute X/Z.
    rel_before = refined - refined[:, 23:24, :]
    rel_after = stabilized - stabilized[:, 23:24, :]
    relative_error = float(np.max(np.linalg.norm(
        rel_after - rel_before, axis=2)) * 100.0)
    if not np.allclose(refined[:, :, 1], stabilized[:, :, 1], atol=1e-10):
        raise ValueError("Unexpected vertical modification.")
    if relative_error > 1e-5:
        raise ValueError("Unexpected relative joint deformation.")

    np.save(OUT_DIR / f"{clip_id}_stabilized.npy", stabilized)
    export_unity_csv(stabilized, OUT_DIR / f"{clip_id}_stabilized.csv", visibility)

    possible = mask.shape[0]
    one_or_more = int(np.count_nonzero(np.any(mask, axis=1)))
    left_count = int(mask[:, 0].sum())
    right_count = int(mask[:, 1].sum())
    moving_offsets = int(np.count_nonzero(
        np.linalg.norm(np.diff(offsets, axis=0), axis=1) > 1e-10))

    metrics = {
        "clip_id": clip_id,
        "source_video_id": row["source_video_id"],
        "main_class": row["main_class"],
        "subgroup": row.get("subgroup", ""),
        "fps": fps,
        "detected_frames": len(refined),
        "left_contact_candidate_transitions": left_count,
        "right_contact_candidate_transitions": right_count,
        "support_candidate_pct": 100.0 * one_or_more / possible if possible else 0.0,
        "corrected_transitions": moving_offsets,
        "before_support_speed_m_s": before,
        "after_support_speed_m_s": after,
        "support_speed_reduction_pct": reduction,
        "mean_horizontal_offset_cm": float(displacement.mean()),
        "max_horizontal_offset_cm": float(displacement.max()),
        "offset_cap_transitions": cap_count,
        "max_relative_joint_error_cm": relative_error,
        "before_floor_error_cm": foot_height_error_cm(refined),
        "after_floor_error_cm": foot_height_error_cm(stabilized),
    }
    print(f"  Candidate support transitions: {one_or_more}/{possible} "
          f"(L={left_count}, R={right_count})")
    if np.any(mask):
        print(f"  Estimated support speed: {before:.4f} -> {after:.4f} m/s "
              f"({reduction:+.1f}% reduction)")
    else:
        print("  No eligible contact candidates; motion unchanged.")
    print(f"  Horizontal offset: mean {displacement.mean():.3f} cm, "
          f"max {displacement.max():.3f} cm | cap hits: {cap_count}")
    print(f"  Max relative joint error: {relative_error:.8f} cm")
    print(f"  Saved {clip_id}_stabilized.npy and CSV")
    return metrics, refined, stabilized, fps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip_id", nargs="?", help="One clip ID, or omit for all manifest clips.")
    parser.add_argument("--view", action="store_true", help="Compare smoothing vs stabilization.")
    args = parser.parse_args()
    if args.view and not args.clip_id:
        parser.error("--view requires one clip ID.")
    rows = read_manifest(args.clip_id)
    print(f"Manifest clips: {len(rows)}")
    print("Experiment 2: Adaptive Smoothing -> Selective Foot Stabilization")
    metrics, errors = [], []
    for index, row in enumerate(rows, 1):
        print(f"[{index}/{len(rows)}] {row['clip_id']}")
        try:
            result, before, after, fps = process_clip(row)
            metrics.append(result)
        except Exception as error:
            print(f"  FAILED: {error}")
            errors.append({"clip_id": row["clip_id"], "error": str(error)})
    suffix = f"_{args.clip_id}" if args.clip_id else ""
    report = OUT_DIR / f"foot_stabilization_metrics{suffix}.csv"
    if metrics:
        pd.DataFrame(metrics).to_csv(report, index=False, encoding="utf-8-sig")
        print(f"Metrics saved: data/processed/{report.name}")
    error_report = OUT_DIR / f"foot_stabilization_errors{suffix}.csv"
    pd.DataFrame(errors, columns=["clip_id", "error"]).to_csv(
        error_report, index=False, encoding="utf-8-sig")
    print(f"Stabilized clips: {len(metrics)}/{len(rows)}")
    if errors:
        raise SystemExit(1)
    if args.view:
        import sys
        from pathlib import Path
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from utils.viser_test import PoseViser
        print("Left: Adaptive Smoothing | Right: Selective Foot Stabilization")
        PoseViser(fps=fps).play_two_sequences(before, after)


if __name__ == "__main__":
    main()
