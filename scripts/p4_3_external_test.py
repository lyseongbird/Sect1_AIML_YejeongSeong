"""Evaluate three NEW ballet clips using the frozen body_motion MLP.

Put this in final_project/scripts. Example (from final_project):
    python scripts/p4_3_external_test.py
    python scripts/p4_3_external_test.py --video data/external_test/self_test.mp4
Or supply manually cut clips, in PL, PB, DV order:
    python scripts/p4_3_external_test.py --clips pl.mp4 pb.mp4 dv.mp4
Never trains, changes the model/scaler, or adds test data to the old dataset.
"""
from pathlib import Path
from datetime import datetime
import argparse
import json
import subprocess
import shutil

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch

import p1_3_motion_refinement as refinement
import p2_create_dataset as dataset
import p3_train_mlp as base
import p3_5_visibility_motion_experiment as features
from p4_1_extract_visualization_keypoints import draw_overlay, image_points

ROOT = Path(__file__).resolve().parent.parent
VARIANT = "body_motion"
MODEL = ROOT / "checkpoints" / VARIANT / "best_mlp.pth"
CONFIG = ROOT / "results" / "mlp_preprocessing" / VARIANT / "feature_config.json"
NAMES_ASCII = ["Plie", "Port de Bras", "Developpe"]
IDS = ["SELF_PL", "SELF_PB", "SELF_DV"]
DEFAULT_TIMES = [6.0, 12.0, 16.0, 31.0, 33.0, 52.0]


def run_ffmpeg(*args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *map(str,args)],
                   check=True)


def make_clip(src, dst, start, end):
    if not 0 <= start < end:
        raise ValueError("Clip start/end times must be ordered.")
    run_ffmpeg("-ss", start, "-i", src, "-t", end-start, "-an", "-c:v", "libx264",
               "-preset", "fast", "-crf", 18, "-pix_fmt", "yuv420p", dst)


def extract(video):
    fps, _ = refinement.read_video_info(video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video}")
    ids, world, vis, screen = [], [], [], []
    i = 0
    try:
        with mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2,
                smooth_landmarks=True, enable_segmentation=False,
                min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                pts2d, _ = image_points(res)
                screen.append(pts2d)
                if res.pose_world_landmarks:
                    a = np.array([(q.x, -q.y, q.z, q.visibility)
                                  for q in res.pose_world_landmarks.landmark], dtype=np.float64)
                    if a.shape == (33,4) and np.isfinite(a).all():
                        ids.append(i)
                        world.append(a[:,:3])
                        vis.append(a[:,3])
                i += 1
                if i % 60 == 0:
                    print(f"    {i} frames processed", flush=True)
    finally:
        cap.release()
    if not ids:
        raise RuntimeError(f"No valid world landmarks: {video.name}")
    return fps, i, np.asarray(ids), np.asarray(world), np.asarray(vis), np.asarray(screen)


def build_windows(raw, ids, visibility, fps):
    # Use identical original height correction and smoothing.
    refined = refinement.adaptive_smoothing(
        refinement.create_height_corrected_target(raw), ids, fps)
    X, V, times = [], [], []
    # Original training loader refuses internal gaps. For external test only,
    # retain contiguous runs and do not fabricate missing landmarks or cross gaps.
    breaks = np.where(np.diff(ids) != 1)[0] + 1
    for j in np.split(np.arange(len(ids)), breaks):
        if not len(j):
            continue
        sampled, t = dataset.resample_motion(refined[j], ids[j], fps)
        v = np.stack([np.interp(t, ids[j]/fps, visibility[j,k])
                      for k in range(33)], axis=1)
        for start, seq in dataset.create_sequences(sampled):
            X.append(seq)
            V.append(v[start:start+dataset.SEQ_LENGTH])
            times.append((float(t[start]), float(t[start+dataset.SEQ_LENGTH-1])))
    if not X:
        raise RuntimeError("No valid continuous 30-frame windows; inspect pose detection.")
    return np.asarray(X,dtype=np.float32), np.asarray(V,dtype=np.float32), np.asarray(times)


def add_text(frame, msg, row, color=(255,255,255)):
    h,w = frame.shape[:2]
    scale = max(.5, w/1050)
    y = int((38+row*39)*scale)
    cv2.putText(frame,msg,(int(18*scale),y),cv2.FONT_HERSHEY_SIMPLEX,
                scale,color,max(1,round(2*scale)),cv2.LINE_AA)


def annotate(video, out, screen, fps, times, probs, truth, average):
    cap = cv2.VideoCapture(str(video))
    temp = out.with_name(out.stem + "_temp.mp4")
    writer = None
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h,w = frame.shape[:2]
            if writer is None:
                writer = cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
                if not writer.isOpened():
                    raise RuntimeError("Failed to initialize video writer.")
            if idx < len(screen):
                draw_overlay(cv2,frame,screen[idx])
            head = min(h,round(166*max(.5,w/1050)))
            cv2.rectangle(frame,(0,0),(w,head),(24,25,30),-1)
            cp = int(average.argmax())
            add_text(frame,f"Ground truth: {NAMES_ASCII[truth]}",0)
            add_text(frame,f"Clip: {NAMES_ASCII[cp]}  {average[cp]*100:.1f}%",1,
                     (140,245,160) if cp==truth else (100,140,255))
            sec = idx/fps
            valid = np.flatnonzero((times[:,0] <= sec+1e-7) & (times[:,1] >= sec-1e-7))
            if len(valid):
                k = valid[np.argmin(np.abs(times[valid].mean(axis=1)-sec))]
                pred = int(probs[k].argmax())
                add_text(frame,f"Window: {NAMES_ASCII[pred]}  {probs[k,pred]*100:.1f}%",2)
                add_text(frame,f"PL {probs[k,0]*100:.0f}% | PB {probs[k,1]*100:.0f}% | DV {probs[k,2]*100:.0f}%",3)
            else:
                add_text(frame,"Window: no valid window",2,(170,170,170))
            writer.write(frame)
            idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    run_ffmpeg("-i",temp,"-an","-c:v","libx264","-preset","fast","-crf",20,
               "-pix_fmt","yuv420p","-movflags","+faststart",out)
    temp.unlink()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video",type=Path,default=ROOT/"data"/"external_test"/"self_test.mp4")
    p.add_argument("--clips",type=Path,nargs=3,metavar=("PL","PB","DV"))
    p.add_argument("--times",type=float,nargs=6,default=DEFAULT_TIMES,
                   help="Start/end seconds for PL, PB, DV in the original video.")
    p.add_argument("--no-overlay",action="store_true",help="Skip overlay videos, only calculate results.")
    args=p.parse_args()
    if not MODEL.exists():
        raise FileNotFoundError(f"Existing trained checkpoint missing: {MODEL}. Do not retrain on self-test clips.")
    if not CONFIG.exists():
        raise FileNotFoundError(f"Existing training feature scaler missing: {CONFIG}")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("FFmpeg and FFprobe must be available in the current environment.")
    names=base.read_labels(ROOT/"data"/"dataset_refined")
    cfg=json.loads(CONFIG.read_text(encoding="utf-8"))
    if cfg["variant"] != VARIANT or cfg["reliability_weighting"]:
        raise RuntimeError("Wrong model/feature configuration; expected body_motion.")
    model=base.ActionMLP(input_size=cfg["input_size"],num_classes=len(names))
    model.load_state_dict(torch.load(MODEL,map_location="cpu",weights_only=True))
    model.eval()
    out=ROOT/"results"/"external_test"/datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True,exist_ok=False)
    sources=[]
    if args.clips:
        sources=[x.resolve() for x in args.clips]
        if not all(x.is_file() for x in sources):
            raise FileNotFoundError("One or more supplied clips are missing.")
    else:
        if not args.video.is_file():
            raise FileNotFoundError(f"Put your original video here: {args.video}")
        for i,cid in enumerate(IDS):
            clip=out/f"{cid}.mp4"
            make_clip(args.video.resolve(),clip,*args.times[2*i:2*i+2])
            sources.append(clip)
    rows, windows=[],[]
    for truth,(cid,video) in enumerate(zip(IDS,sources)):
        print(f"\n[{truth+1}/3] {cid} | ground truth: {names[truth]}",flush=True)
        try:
            fps,total,ids,raw,vis,screen=extract(video)
            X,V,times=build_windows(raw,ids,vis,fps)
            A,Q,order=features.describe(X,V,False)
            if list(order)!=cfg["feature_names"]:
                raise RuntimeError("Feature names/order differ from trained checkpoint.")
            inputs=features.transform(A,Q,np.asarray(cfg["median"]),np.asarray(cfg["std"]),False)
            with torch.no_grad():
                probs=torch.softmax(model(torch.from_numpy(inputs)),dim=1).numpy()
            avg=probs.mean(axis=0)
            pred=int(avg.argmax())
            row={"clip_id":cid,"ground_truth":names[truth],"predicted_class":names[pred],
                 "correct":pred==truth,"confidence":float(avg[pred]),
                 "windows":len(probs),"window_accuracy":float((probs.argmax(1)==truth).mean()),
                 "total_frames":total,"detected_frames":len(ids),
                 "pose_coverage_pct":100*len(ids)/total,
                 "internal_missing_frames":int(ids[-1]-ids[0]+1-len(ids)),
                 "lower_visibility_mean":float(vis[:,23:33].mean()),
                 **{f"probability_{name}":float(avg[k]) for k,name in enumerate(names)}}
            rows.append(row)
            for k,prob in enumerate(probs):
                predk=int(prob.argmax())
                windows.append({"clip_id":cid,"start_sec":times[k,0],"end_sec_inclusive":times[k,1],
                                "ground_truth":names[truth],"predicted_class":names[predk],
                                "correct":predk==truth,"confidence":float(prob[predk]),
                                **{f"probability_{name}":float(prob[j]) for j,name in enumerate(names)}})
            # Save each completed prediction immediately, before rendering.
            pd.DataFrame(rows).to_csv(out/"clip_predictions.csv",index=False,encoding="utf-8-sig")
            pd.DataFrame(windows).to_csv(out/"window_predictions.csv",index=False,encoding="utf-8-sig")
            print(f"  Prediction: {names[pred]} ({avg[pred]*100:.1f}%)",flush=True)
            print(f"  Window accuracy: {row['window_accuracy']*100:.1f}% | Pose coverage: {row['pose_coverage_pct']:.1f}%",flush=True)
            if not args.no_overlay:
                try:
                    annotate(video,out/f"{cid}_prediction.mp4",screen,fps,times,probs,truth,avg)
                except Exception as err:
                    print(f"  WARNING: overlay failed, prediction CSV is saved: {err}",flush=True)
        except Exception as err:
            print(f"  FAILED: {err}",flush=True)
            rows.append({"clip_id":cid,"ground_truth":names[truth],"predicted_class":"NO_PREDICTION",
                         "correct":False,"error":str(err)})
            pd.DataFrame(rows).to_csv(out/"clip_predictions.csv",index=False,encoding="utf-8-sig")
    correct=sum(bool(row["correct"]) for row in rows)
    classified=sum(row["predicted_class"]!="NO_PREDICTION" for row in rows)
    summary={"model":VARIANT,"evaluation":"external_unseen_self_recorded",
             "source_recording_count":1 if not args.clips else None,
             "clip_count":len(rows),"classified_clips":classified,"correct_clips":correct,
             "clip_accuracy_all_attempts":correct/len(rows),
             "window_count":len(windows),
             "window_accuracy":sum(bool(row["correct"]) for row in windows)/len(windows) if windows else None,
             "notes":"One self-recorded session; windows overlap and are not independent. No retraining. Missing-frame gaps excluded from windows; failed clips counted incorrect."}
    (out/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    print("\n"+pd.DataFrame(rows)[["clip_id","ground_truth","predicted_class","correct"]].to_string(index=False))
    print(f"\nClip accuracy (all attempts): {correct}/{len(rows)}")
    print(f"Results: {out}",flush=True)


if __name__=="__main__":
    main()
