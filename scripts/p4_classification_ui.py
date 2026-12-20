"""Create a local interactive ballet classification dashboard from real test results.

Run after final testing. No web server, retraining, or external UI assets needed.
The source video and height-corrected/smoothed 3D skeleton are shown separately:
world landmarks are not pixel coordinates and must not be overlaid as if they were.
"""
import argparse
import json
import os
import webbrowser
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULT_ROOT = ROOT / "results" / "mlp_preprocessing"
VARIANTS = {
    "target": ("Height correction", "target", "data/dataset"),
    "refined": ("Adaptive smoothing", "refined", "data/dataset_refined"),
    "stabilized": ("Foot stabilization", "stabilized", "data/dataset_stabilized"),
    "joint_angles": ("Joint angles", "refined", "data/dataset_joint_angles"),
    "joint_angles_dropout": ("Joint angles + dropout 0.2", "refined", "data/dataset_joint_angles"),
}
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19),
    (15, 21), (17, 19), (12, 14), (14, 16), (16, 18), (16, 20),
    (16, 22), (18, 20), (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]


def build_data(variant, output):
    title, motion_kind, dataset_rel = VARIANTS[variant]
    dataset = ROOT / dataset_rel
    folder = RESULT_ROOT / variant
    required = [folder / "test_clip_predictions.csv", folder / "test_window_predictions.csv",
                folder / "test_summary.json", dataset / "labels.json",
                dataset / "split_manifest.csv"]
    for p in required:
        if not p.is_file():
            raise FileNotFoundError(f"Missing {p.relative_to(ROOT)}. Complete the selected model's final test first.")
    labels = json.loads((dataset / "labels.json").read_text(encoding="utf-8-sig"))
    names = [name for name, _ in sorted(labels.items(), key=lambda item: item[1])]
    clips = pd.read_csv(folder / "test_clip_predictions.csv", encoding="utf-8-sig", keep_default_na=False)
    windows = pd.read_csv(folder / "test_window_predictions.csv", encoding="utf-8-sig", keep_default_na=False)
    manifest = pd.read_csv(dataset / "split_manifest.csv", encoding="utf-8-sig", keep_default_na=False)
    summary = json.loads((folder / "test_summary.json").read_text(encoding="utf-8-sig"))
    if clips.empty or windows.empty or clips["clip_id"].duplicated().any():
        raise ValueError("Test prediction files are empty or contain duplicate clip IDs.")
    manifest = manifest.loc[manifest["split"] == "test"].set_index("clip_id")
    if set(clips["clip_id"]) != set(manifest.index) or set(windows["clip_id"]) != set(manifest.index):
        raise ValueError("Prediction files do not match the independent test split.")

    def probabilities(row):
        p = [float(row[f"probability_{name}"]) for name in names]
        if not np.isfinite(p).all() or any(x < 0 or x > 1 for x in p) or abs(sum(p)-1) > 1e-4:
            raise ValueError("Invalid prediction probability vector.")
        return p

    records = []
    for _, row in clips.iterrows():
        clip_id = str(row["clip_id"])
        meta = manifest.loc[clip_id]
        video = ROOT / str(meta["clip_path"])
        if not video.is_file():
            raise FileNotFoundError(f"Missing cropped video: {video.relative_to(ROOT)}")
        fps = float(meta["source_fps"])
        pose = np.load(ROOT / "data" / "processed" / f"{clip_id}_{motion_kind}.npy", allow_pickle=False)
        frame_ids = np.load(ROOT / "data" / "processed" / f"{clip_id}_frame_ids.npy", allow_pickle=False)
        if (pose.ndim != 3 or pose.shape[1:] != (33, 3) or not len(pose)
                or len(frame_ids) != len(pose) or not np.isfinite(pose).all()
                or not np.isfinite(fps) or fps <= 0 or np.any(np.diff(frame_ids) <= 0)):
            raise ValueError(f"Invalid synchronized motion data: {clip_id}")
        by_clip = windows[windows["clip_id"] == clip_id].sort_values("start_sec")
        preds = []
        for _, w in by_clip.iterrows():
            preds.append({"start": float(w["start_sec"]), "end": float(w["end_sec_inclusive"]),
                          "pred": str(w["predicted_class"]), "p": probabilities(w)})
        if len(preds) != int(row["windows"]):
            raise ValueError(f"Window count differs: {clip_id}")
        gt = str(row["ground_truth"])
        pred = str(row["predicted_class"])
        if gt != str(meta["main_class"]) or gt not in names or pred not in names:
            raise ValueError(f"Prediction label differs from manifest: {clip_id}")
        p = probabilities(row)
        if pred != names[int(np.argmax(p))] or not np.allclose(p, np.mean([w["p"] for w in preds], axis=0), atol=1e-5):
            raise ValueError(f"Clip prediction inconsistent with Window predictions: {clip_id}")
        relative = os.path.relpath(video, output.parent).replace(os.sep, "/")
        records.append({
            "id": clip_id, "gt": gt, "pred": pred, "subgroup": str(row["subgroup_ground_truth"]),
            "p": p, "correct": gt == pred, "windows": preds,
            "video": quote(relative, safe="/"), "source_url": str(meta.get("source_url", "")),
            "fps": fps, "frame_ids": frame_ids.astype(int).tolist(), "pose": np.round(pose, 5).tolist(),
        })
    correct_clips = sum(x["correct"] for x in records)
    n_windows = sum(len(c["windows"]) for c in records)
    correct_windows = sum(w["pred"] == c["gt"] for c in records for w in c["windows"])
    if (not np.isclose(correct_clips / len(records), float(summary["test_clip_accuracy"]))
            or not np.isclose(correct_windows / n_windows, float(summary["test_window_accuracy"]))):
        raise ValueError("Test prediction CSVs disagree with test_summary.json.")
    return {"variant": variant, "model": title, "names": names, "clips": records,
            "correct_clips": correct_clips, "correct_windows": correct_windows,
            "n_windows": n_windows, "summary": summary, "connections": CONNECTIONS,
            "motion_kind": motion_kind}


HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ballet Motion Lab | Test Review</title>
<style>
:root{color-scheme:dark;--bg:#14141a;--panel:#1d1e26;--panel2:#23242d;--line:#343642;--muted:#a5a5b8;--text:#f3f1f8;--accent:#c7b9f3;--green:#79d9b6;--red:#ff998f;--gold:#f0c99b;--pl:#c7b9f3;--pb:#81c7bd;--dv:#e7ba90}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,"Segoe UI",sans-serif;font-size:14px}button,select,a{font:inherit}button,select{background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:9px;cursor:pointer}button:hover,select:hover{border-color:var(--accent)}button:focus-visible,select:focus-visible,a:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
main{max-width:1570px;margin:auto;padding:26px 34px 24px}.top{display:flex;justify-content:space-between;align-items:center;gap:18px;margin-bottom:24px}.brand{display:flex;align-items:center;gap:12px}.mark{height:44px;width:44px;display:grid;place-items:center;border:1px solid #565069;border-radius:13px;color:var(--accent);font-weight:700;font-size:19px;letter-spacing:-.08em}h1,h2,p{margin:0}h1{font-size:25px;font-weight:650;letter-spacing:-.04em}.sub{color:var(--muted);font-size:13px;margin-top:4px}.model{border:1px solid var(--line);padding:9px 14px;border-radius:10px;color:var(--muted);font-size:12px;text-align:right}.model strong{display:block;color:var(--accent);font-size:14px;margin-top:3px}
.stats{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-bottom:24px}.stat{background:var(--panel);border:1px solid var(--line);padding:15px 17px;border-radius:12px}.stat .lab{font-size:12px;color:var(--muted);display:block}.stat strong{font-size:26px;margin:3px 0;display:inline-block;letter-spacing:-.05em;font-variant-numeric:tabular-nums}.stat small{color:var(--muted);font-size:12px;margin-left:10px}
.section-label{font-weight:600;font-size:13px;color:var(--muted);margin-bottom:9px}.clips{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-bottom:18px}.clip{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:14px 15px;text-align:left;background:var(--panel);min-width:0}.clip.active{border:1px solid var(--accent);background:#302b40;box-shadow:0 0 0 1px #c7b9f338}.clip .id{color:var(--muted);font-size:11px;font-variant-numeric:tabular-nums}.clip .name{font-size:16px;font-weight:650;display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin:3px 0}.cliptexts{min-width:0}.tag{font-size:11px;font-weight:650;padding:5px 9px;border-radius:99px;white-space:nowrap}.correct{color:var(--green);background:#274238}.incorrect{color:var(--red);background:#4d2e34}
.workspace{display:grid;grid-template-columns:minmax(0,2fr) minmax(290px,1fr);gap:15px;align-items:stretch}.card{border:1px solid var(--line);background:var(--panel);border-radius:14px;min-width:0;overflow:hidden}.card-head{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:14px 17px;border-bottom:1px solid var(--line)}.card-head h2{font-size:15px;font-weight:650}.card-head small{color:var(--muted);font-size:12px}
.visuals{display:grid;grid-template-columns:1fr .93fr;gap:1px;background:var(--line)}.view{min-width:0;background:#14151c}.view-caption{display:flex;align-items:center;justify-content:space-between;min-height:42px;padding:8px 12px;background:#23242d;color:var(--muted);font-size:12px}.view-caption select{font-size:11px;padding:5px 7px}video,canvas{display:block;width:100%;height:355px;object-fit:contain;background:#111217}video{outline:0}canvas{height:355px}.play-controls{padding:13px 16px;display:flex;align-items:center;gap:9px;flex-wrap:wrap}.play-controls button,.play-controls select{padding:7px 11px}.play-controls .time{color:var(--muted);font-size:12px;font-variant-numeric:tabular-nums}.play-controls input{accent-color:var(--accent);flex:1;min-width:85px}.timeline-wrap{padding:0 16px 15px}.timeline-label{font-size:11px;color:var(--muted);display:flex;justify-content:space-between;margin-bottom:6px}.timeline{height:14px;display:flex;gap:2px;position:relative;background:#393845;border-radius:5px;overflow:hidden}.timeline button{height:100%;padding:0;border:0;border-radius:0;opacity:.85;flex:1;min-width:0}.timeline button:hover{opacity:1}.legend{display:flex;gap:13px;flex-wrap:wrap;margin-top:8px}.legend span{font-size:11px;color:var(--muted);display:flex;align-items:center;gap:5px}.dot{display:inline-block;border-radius:50%;width:8px;height:8px}
.inspector{padding:17px 19px}.switch{display:flex;gap:5px;background:#13141b;padding:4px;border:1px solid var(--line);border-radius:10px;margin-bottom:17px}.switch button{flex:1;background:transparent;color:var(--muted);border:0;padding:9px 6px;font-size:12px}.switch button.active{background:#393347;color:var(--accent)}.label{font-size:11px;font-weight:600;color:var(--muted);margin-bottom:5px}.resulttop{display:flex;align-items:center;justify-content:space-between;gap:8px}.pred{font-size:26px;font-weight:680;line-height:1.15;letter-spacing:-.04em;color:var(--accent);overflow-wrap:anywhere}.prob-summary{font-size:13px;color:var(--muted);margin-top:8px;font-variant-numeric:tabular-nums}.divider{border-top:1px solid var(--line);margin:19px 0}.truth{font-size:17px;font-weight:650}.subgroup{font-size:12px;color:var(--muted);margin-top:4px;line-height:1.4}.prob-row{display:flex;justify-content:space-between;align-items:center;font-size:13px;margin:13px 0 7px}.prob-row strong{font-size:13px;font-variant-numeric:tabular-nums}.bar{height:7px;background:#363744;border-radius:99px;overflow:hidden}.fill{height:100%;border-radius:99px;transition:width .12s ease}.note{font-size:11px;line-height:1.5;color:var(--muted);margin-top:16px}.source{display:inline-block;color:var(--accent);text-decoration:none;margin-top:12px;font-size:12px}.source:hover{text-decoration:underline}.foot{font-size:12px;color:var(--muted);margin-top:14px;line-height:1.5}.empty{color:var(--muted)}
@media(max-width:1050px){main{padding:18px}.workspace{grid-template-columns:minmax(0,1.5fr) minmax(270px,1fr)}video,canvas{height:325px}.visuals{grid-template-columns:1fr 1fr}.stat small{display:block;margin-left:0}.stats{gap:8px}}@media(max-width:760px){main{padding:13px}.top{align-items:flex-start}.model{display:none}.workspace{grid-template-columns:1fr}.clips{grid-template-columns:1fr}.stat strong{font-size:21px}.visuals{grid-template-columns:1fr 1fr}video,canvas{height:270px}.stat{padding:10px}.clip{padding:9px 12px}}
</style>
</head>
<body>
<main>
<header class="top"><div class="brand"><div class="mark">BM</div><div><h1>Ballet Motion Lab</h1><p class="sub">Independent test · Classical ballet motion classification</p></div></div><div class="model">Validation-selected model<strong id="model"></strong></div></header>
<section class="stats" aria-label="Test performance">
<div class="stat"><span class="lab">Clip accuracy</span><strong id="clipAcc"></strong><small id="clipCount"></small></div>
<div class="stat"><span class="lab">Window accuracy</span><strong id="windowAcc"></strong><small id="windowCount"></small></div>
<div class="stat"><span class="lab">Clip macro F1</span><strong id="clipF1"></strong><small>3 main classes</small></div>
</section>
<div class="section-label">Test clips</div><nav id="clips" class="clips" aria-label="Select test clip"></nav>
<section class="workspace">
<div class="card">
<div class="card-head"><h2>Motion review</h2><small id="clipId"></small></div>
<div class="visuals">
<div class="view"><div class="view-caption"><span>Original cropped video</span><span id="videoFps"></span></div><video id="video" playsinline preload="metadata" muted></video></div>
<div class="view"><div class="view-caption"><span>Model input skeleton</span><select id="viewAngle" aria-label="Skeleton viewing angle"><option value="25">Oblique</option><option value="0">Front</option><option value="90">Side</option><option value="180">Rear</option></select></div><canvas id="skeleton" width="480" height="480"></canvas></div>
</div>
<div class="play-controls"><button id="play" aria-label="Play or pause">▶ Play</button><button id="restart" title="Return to beginning">↺</button><input type="range" id="seek" min="0" max="1000" value="0" aria-label="Video seek"><span class="time" id="time">0.00 / 0.00 s</span><select id="speed" aria-label="Playback speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="1.5">1.5×</option><option value="2">2×</option></select></div>
<div class="timeline-wrap"><div class="timeline-label"><span>Window predictions · ordered by time</span><span id="windowTotal"></span></div><div class="timeline" id="timeline"></div><div class="legend" id="legend"></div></div>
</div>
<aside class="card"><div class="card-head"><h2>Classification result</h2><small id="scopeLabel">Clip</small></div>
<div class="inspector">
<div class="switch"><button id="clipMode" class="active">Full clip</button><button id="windowMode">Current window</button></div>
<div class="label">Predicted main class</div><div class="resulttop"><div id="prediction" class="pred"></div><span id="correctness" class="tag"></span></div><div id="confidence" class="prob-summary"></div>
<div class="divider"></div><div class="label">Ground truth</div><div id="groundTruth" class="truth"></div><div id="subgroup" class="subgroup"></div>
<div class="divider"></div><div class="label">Class probabilities</div><div id="probabilities"></div>
<div id="scopeNote" class="note"></div><a id="source" class="source" target="_blank" rel="noopener noreferrer">Open original source ↗</a>
</div></aside>
</section>
<p class="foot">Probabilities come from the saved held-out test predictions, not simulated values. The 3D skeleton is displayed separately because world landmarks are not 2D image coordinates. Subtype is ground truth metadata, not a model prediction.</p>
</main>
<script id="payload" type="application/json">__DATA__</script>
<script>
'use strict';
const DATA=JSON.parse(document.getElementById('payload').textContent), $=id=>document.getElementById(id);
const colors=['#c7b9f3','#81c7bd','#e7ba90'], colorFor=name=>colors[DATA.names.indexOf(name)]||'#6a687d';
let selected=0, mode='clip', activeWindow=-2;
const video=$('video'), canvas=$('skeleton'), ctx=canvas.getContext('2d');
const pct=n=>(n*100).toFixed(2)+'%';
const clip=()=>DATA.clips[selected];
$('model').textContent=DATA.model;
$('clipAcc').textContent=pct(DATA.summary.test_clip_accuracy);
$('clipCount').textContent=DATA.correct_clips+'/'+DATA.clips.length+' correct';
$('windowAcc').textContent=pct(DATA.summary.test_window_accuracy);
$('windowCount').textContent=DATA.correct_windows+'/'+DATA.n_windows+' correct';
$('clipF1').textContent=pct(DATA.summary.test_clip_macro_f1);
for(const [i,name] of DATA.names.entries()){let span=document.createElement('span'),dot=document.createElement('i');dot.className='dot';dot.style.background=colors[i];span.append(dot,document.createTextNode(name));$('legend').append(span);}
DATA.clips.forEach((c,i)=>{
  let b=document.createElement('button');b.className='clip';b.type='button';
  let texts=document.createElement('span');texts.className='cliptexts';
  let id=document.createElement('span');id.className='id';id.textContent=c.id;
  let name=document.createElement('span');name.className='name';name.textContent=c.gt;
  texts.append(id,name);
  let badge=document.createElement('span');badge.className='tag '+(c.correct?'correct':'incorrect');badge.textContent=c.correct?'Correct':'Incorrect';
  b.append(texts,badge);b.addEventListener('click',()=>selectClip(i));$('clips').append(b);
});
function windowAt(t,c){
  let best=-1,d=Infinity;
  for(let i=0;i<c.windows.length;i++){const w=c.windows[i];if(t>=w.start-1e-6&&t<=w.end+1/30+1e-6){const dist=Math.abs(t-(w.start+w.end)/2);if(dist<d){best=i;d=dist;}}}
  return best;
}
function frameAt(t,c){
  let frame=Math.floor(t*c.fps+1e-5);
  let lo=0,hi=c.frame_ids.length-1;
  while(lo<=hi){const m=(lo+hi)>>1,id=c.frame_ids[m];if(id===frame)return m;if(id<frame)lo=m+1;else hi=m-1;}
  if(video.ended&&frame===c.frame_ids[c.frame_ids.length-1]+1)return c.frame_ids.length-1;
  return -1;
}
function inspector(index){
  const c=clip(), w=mode==='window'&&index>=0?c.windows[index]:null, missing=mode==='window'&&!w;
  const pred=missing?'Not evaluated':w?w.pred:c.pred, prob=missing?null:w?w.p:c.p;
  const correct=pred===c.gt;
  $('prediction').textContent=pred;
  $('prediction').style.color=missing?'var(--muted)':correct?'var(--green)':'var(--red)';
  $('correctness').className='tag '+(missing?'':correct?'correct':'incorrect');
  $('correctness').textContent=missing?'':correct?'Correct':'Incorrect';
  $('confidence').textContent=prob?'Model probability: '+pct(prob[DATA.names.indexOf(pred)]):'No complete window at this time';
  $('groundTruth').textContent=c.gt;$('subgroup').textContent='Ground truth subtype: '+(c.subgroup||'Not assigned');
  $('probabilities').replaceChildren();
  DATA.names.forEach((name,i)=>{
    let row=document.createElement('div');row.className='prob-row';
    let label=document.createElement('span');label.textContent=name;
    let value=document.createElement('strong');value.textContent=prob?pct(prob[i]):'—';row.append(label,value);
    let track=document.createElement('div');track.className='bar';let fill=document.createElement('div');fill.className='fill';fill.style.background=colorFor(name);fill.style.width=prob?(prob[i]*100)+'%':'0';track.append(fill);$('probabilities').append(row,track);
  });
  $('scopeLabel').textContent=mode==='clip'?'Clip average':'Window';
  $('scopeNote').textContent=mode==='clip'?'Mean softmax probability across '+c.windows.length+' overlapping windows.':w?'Window '+(index+1)+' of '+c.windows.length+' · '+w.start.toFixed(2)+'–'+w.end.toFixed(2)+' s (last sampled frame). When windows overlap, the nearest center is shown.':'No saved prediction covers this part of the video.';
}
function selectClip(i){
  video.pause();selected=i;activeWindow=-2;
  const c=clip();
  [...$('clips').children].forEach((b,j)=>{b.classList.toggle('active',i===j);b.setAttribute('aria-pressed',i===j?'true':'false');});
  $('clipId').textContent=c.id;$('videoFps').textContent=c.fps.toFixed(1)+' FPS';$('windowTotal').textContent=c.windows.length+' windows';
  $('source').hidden=!/^https?:\/\//i.test(c.source_url);$('source').href=$('source').hidden?'#':c.source_url;
  video.src=c.video;video.load();video.playbackRate=Number($('speed').value);
  $('seek').value=0;$('play').textContent='▶ Play';
  $('timeline').replaceChildren();
  c.windows.forEach((w,j)=>{let b=document.createElement('button');b.style.background=colorFor(w.pred);b.title='Window '+(j+1)+': '+w.pred+' ('+w.start.toFixed(2)+' s)';b.setAttribute('aria-label',b.title);b.onclick=()=>{video.currentTime=(w.start+w.end)/2;mode='window';refreshMode();};$('timeline').append(b);});
  lastFrame=-2;lastView='';inspector(windowAt(0,c));
}
function refreshMode(){
  $('clipMode').classList.toggle('active',mode==='clip');$('windowMode').classList.toggle('active',mode==='window');
  inspector(windowAt(video.currentTime||0,clip()));activeWindow=-2;
}
$('clipMode').onclick=()=>{mode='clip';refreshMode();};$('windowMode').onclick=()=>{mode='window';refreshMode();};
$('play').onclick=()=>{if(video.paused)video.play().catch(e=>alert('Cannot play video: '+e.message));else video.pause();};
video.addEventListener('play',()=>$('play').textContent='❚❚ Pause');video.addEventListener('pause',()=>$('play').textContent='▶ Play');
video.addEventListener('ended',()=>$('play').textContent='▶ Play');
$('restart').onclick=()=>{video.currentTime=0;};
$('speed').onchange=()=>video.playbackRate=Number($('speed').value);
$('seek').oninput=()=>{if(Number.isFinite(video.duration))video.currentTime=Number($('seek').value)/1000*video.duration;};
video.addEventListener('error',()=>{$('time').textContent='Video cannot be opened';});
let lastFrame=-2,lastView='';
function renderSkeleton(c,index){
  const width=canvas.clientWidth||480,height=canvas.clientHeight||355,dpr=window.devicePixelRatio||1;
  canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.fillStyle='#111217';ctx.fillRect(0,0,width,height);
  if(index<0){ctx.fillStyle='#a5a5b8';ctx.font='13px system-ui';ctx.textAlign='center';ctx.fillText('No detected landmarks at this frame',width/2,height/2);return;}
  const rad=Number($('viewAngle').value)*Math.PI/180,co=Math.cos(rad),si=Math.sin(rad);
  let minX=Infinity,maxX=-Infinity,maxY=0;
  for(const pose of c.pose)for(const j of pose){const x=co*j[0]+si*j[2];minX=Math.min(minX,x);maxX=Math.max(maxX,x);maxY=Math.max(maxY,j[1]);}
  const scale=Math.min((width-44)/Math.max(maxX-minX,0.25),(height-43)/Math.max(maxY,0.25));
  const cx=width/2-(minX+maxX)/2*scale, floor=height-26;
  function project(j){return [cx+(co*j[0]+si*j[2])*scale,floor-j[1]*scale];}
  ctx.strokeStyle='#333641';ctx.lineWidth=1;
  for(let j=0;j<5;j++){ctx.beginPath();ctx.moveTo(18,floor-j*7);ctx.lineTo(width-18,floor-j*7);ctx.stroke();}
  const points=c.pose[index].map(project);
  ctx.lineCap='round';ctx.lineJoin='round';
  for(const [a,b] of DATA.connections){ctx.beginPath();ctx.moveTo(...points[a]);ctx.lineTo(...points[b]);ctx.lineWidth=2.1;ctx.strokeStyle='#b4a6ea';ctx.stroke();}
  for(const [i,p] of points.entries()){ctx.beginPath();ctx.arc(p[0],p[1],i>=28?3.1:2.6,0,Math.PI*2);ctx.fillStyle=i>=28?'#81c7bd':'#efe9ff';ctx.fill();}
  ctx.fillStyle='#999aac';ctx.font='11px system-ui';ctx.textAlign='left';ctx.fillText('Frame '+c.frame_ids[index]+' · '+DATA.motion_kind,12,17);
}
function draw(){
  const c=clip(), t=video.currentTime||0, duration=video.duration;
  if(Number.isFinite(duration)&&duration>0){$('seek').value=Math.round(t/duration*1000);$('time').textContent=t.toFixed(2)+' / '+duration.toFixed(2)+' s';}
  const frame=frameAt(t,c), view=$('viewAngle').value+'|'+canvas.clientWidth+'|'+canvas.clientHeight;
  if(frame!==lastFrame||view!==lastView){renderSkeleton(c,frame);lastFrame=frame;lastView=view;}
  const wi=windowAt(t,c); if(mode==='window'&&wi!==activeWindow)inspector(wi);
  activeWindow=wi;
  requestAnimationFrame(draw);
}
selectClip(0);requestAnimationFrame(draw);
</script>
</body>
</html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=list(VARIANTS), default="joint_angles_dropout")
    parser.add_argument("--no-open", action="store_true", help="Generate HTML without opening a browser.")
    args = parser.parse_args()
    output = ROOT / "results" / f"classification_ui_{args.variant}.html"
    data = build_data(args.variant, output)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(HTML.replace("__DATA__", payload), encoding="utf-8")
    print(f"UI saved: {output.relative_to(ROOT)}")
    print(f"Test clips: {data['correct_clips']}/{len(data['clips'])} correct")
    print(f"Test windows: {data['correct_windows']}/{data['n_windows']} correct")
    if not args.no_open:
        webbrowser.open(output.resolve().as_uri())


if __name__ == "__main__":
    main()
