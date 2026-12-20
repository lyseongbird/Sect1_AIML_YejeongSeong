"""Populate the original ballet demo UI with actual SELF pose traces.
Place in final_project/scripts, then run:
python scripts/p4_4_external_demo_original.py --run results/external_test/20261220_233402
Uses the existing SELF clips and prediction CSVs; no training and no model prediction rerun.
"""
import argparse
import csv
import json
import re
from pathlib import Path
import webbrowser

import cv2
import numpy as np
import p4_3_external_test as external
import p4_2_classification_demo as demo
import p1_3_motion_refinement as refinement

ROOT = Path(__file__).resolve().parent.parent
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT/'results/external_test/20261220_233402')
    parser.add_argument('--no-open',action='store_true')
    args=parser.parse_args()
    run=args.run.resolve()
    template=ROOT/'results/ballet_demo_body_motion_diagnostic.html'
    html=template.read_text(encoding='utf-8')
    m=re.search(r'(<script id="payload" type="application/json">)(.*?)(</script>)',html,re.S)
    if not m: raise RuntimeError('Original demo has no JSON payload')
    old=json.loads(m.group(2))
    names=old['names']
    def p(row): return [float(row['probability_'+n]) for n in names]
    rows=read(run/'clip_predictions.csv')
    all_windows=read(run/'window_predictions.csv')
    clips=[]
    for row in rows:
        cid=row['clip_id']
        print(f'Extracting visualization only: {cid}',flush=True)
        rawfile=run/f'{cid}.mp4'
        if not rawfile.is_file():
            raise FileNotFoundError(f'Missing original clip: {rawfile}. Use the trimmed SELF clip, not the prediction-overlay video.')
        fps,n,ids,raw,vis,screen=external.extract(rawfile)
        if n != int(row['total_frames']) or not np.isclose(fps,30,atol=.05):
            raise ValueError(f'{cid}: original clip does not match recorded results')
        refined=refinement.adaptive_smoothing(refinement.create_height_corrected_target(raw),ids,fps)
        cap=cv2.VideoCapture(str(rawfile))
        try: width,height=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally: cap.release()
        frame_times=np.arange(n,dtype=float)/fps
        valid=np.isfinite(screen).all(axis=2)&(screen[:,:,2]>=.5)&(screen[:,:,:2]>=0).all(axis=2)&(screen[:,:,:2]<=1).all(axis=2)
        image=[[np.round(pt[:2],6).tolist() if ok else None for pt,ok in zip(frame,mask)] for frame,mask in zip(screen,valid)]
        ws=[dict(start=float(w['start_sec']),end=float(w['end_sec_inclusive']),pred=w['predicted_class'],p=p(w)) for w in all_windows if w['clip_id']==cid]
        graph=demo.motion_graph(dict(id=cid,gt=row['ground_truth'],pose=refined,frame_ids=ids),frame_times)
        clips.append(dict(id=cid,gt=row['ground_truth'],pred=row['predicted_class'],p=p(row),correct=row['correct']=='True',windows=ws,video=rawfile.name,fps=float(fps),width=width,height=height,times=frame_times.tolist(),image=image,coverage=float(row['pose_coverage_pct'])/100,graph=graph,baseline=None,subgroup='Unseen self-recorded clip'))
    payload=dict(variant='body_motion',model=old['model'],names=names,clips=clips,correct_clips=sum(c['correct'] for c in clips),correct_windows=sum(w['correct']=='True' for w in all_windows),n_windows=len(all_windows),summary=json.loads((run/'summary.json').read_text(encoding='utf-8')),connections=old['connections'],groups=old['groups'],motion_kind='refined')
    html=html[:m.start(2)]+json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False)+html[m.end(2):]
    html=html.replace('Previously inspected clips · diagnostic review','Unseen self-recorded clips · external test')
    html=html.replace('id="autoNext">','id="autoNext" checked>')
    html=html.replace("set('totals','Diagnostic clips:","set('totals','External test clips:")
    dest=run/'ballet_demo_external_original_ui.html'
    dest.write_text(html,encoding='utf-8')
    print(f'Original UI + external predictions + actual motion traces: {dest}')
    if not args.no_open: webbrowser.open(dest.as_uri())
if __name__=='__main__': main()
