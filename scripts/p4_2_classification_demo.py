"""Ballet motion test demonstration: original video, 2D overlay and real model results.
Keep p4_classification_ui.py beside this file. No retraining or extra packages.
"""
from pathlib import Path
import argparse
import hashlib
import json
import webbrowser

import numpy as np
import pandas as pd
import p4_classification_ui as base

ROOT = base.ROOT
GROUPS = {
    "left": [(11,13),(13,15),(23,25),(25,27),(27,29),(29,31),(27,31)],
    "right": [(12,14),(14,16),(24,26),(26,28),(28,30),(30,32),(28,32)],
    "torso": [(11,12),(11,23),(12,24),(23,24)]
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def angle(a, b):
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cos = np.divide(np.sum(a*b, axis=1), norm,
                    out=np.full(len(norm), np.nan), where=norm > 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def motion_graph(clip, times):
    """Compute interpretable descriptive traces from the selected model's 3D poses."""
    p = np.asarray(clip["pose"], dtype=float)
    idx = np.asarray(clip["frame_ids"], dtype=int)
    if idx.min() < 0 or idx.max() >= len(times):
        raise ValueError(f'{clip["id"]}: world and image frame IDs differ.')
    if clip["gt"] == "Plié":
        vals = [angle(p[:,h]-p[:,k], p[:,a]-p[:,k])
                for h,k,a in [(23,25,27),(24,26,28)]]
        title, unit, bounds = "Knee angle", "°", [0., 180.]
    elif clip["gt"] == "Port de Bras":
        vals = [p[:,w,1]-p[:,s,1] for s,w in [(11,15),(12,16)]]
        title, unit = "Wrist height relative to shoulder", "m"
        all_vals = np.concatenate(vals)
        bounds = [float(min(-.1, np.min(all_vals))), float(max(.1, np.max(all_vals)))]
    else:
        # 0 degrees = hip-to-ankle vector down; 90 degrees = horizontal.
        down = np.tile([0.,-1.,0.], (len(p),1))
        vals = [angle(p[:,a]-p[:,h], down) for h,a in [(23,27),(24,28)]]
        title, unit, bounds = "Leg elevation from downward vertical", "°", [0., 180.]
    return {"title":title, "unit":unit, "bounds":bounds,
            "t": times[idx].tolist(),
            "series":[[round(float(x),5) if np.isfinite(x) else None for x in v] for v in vals]}


def build_demo_data(variant, output):
    data = base.build_data(variant, output)
    manifest = pd.read_csv(ROOT / "data/dataset/split_manifest.csv",
                           encoding="utf-8-sig", keep_default_na=False).set_index("clip_id")
    baseline_path = ROOT / "results/mlp_preprocessing/target/test_clip_predictions.csv"
    baseline = pd.read_csv(baseline_path, encoding="utf-8-sig").set_index("clip_id") if baseline_path.is_file() else None
    for c in data["clips"]:
        clip_id=c["id"]
        video=ROOT / str(manifest.loc[clip_id,"clip_path"])
        fpath=ROOT / "data/visualization_keypoints" / f"{clip_id}_2d.npz"
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing {fpath.relative_to(ROOT)}. Run p4_1_extract_visualization_keypoints.py first.")
        with np.load(fpath, allow_pickle=False) as f:
            pts=f["image_landmarks"]; times=f["times_sec"]; ids=f["frame_ids"]; found=f["detected"]
            if pts.ndim!=3 or pts.shape[1:]!=(33,3) or len(pts)==0 or times.shape!=(len(pts),) or found.shape!=(len(pts),):
                raise ValueError(f"Invalid 2D arrays: {clip_id}")
            if not np.array_equal(ids,np.arange(len(pts))) or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
                raise ValueError(f"Invalid image frame ordering: {clip_id}")
            if not np.isclose(float(f["fps"]),c["fps"],atol=.05):
                raise ValueError(f"2D and 3D source frame rates differ: {clip_id}")
            if str(f["video_sha256"].item()) != digest(video):
                raise ValueError(f"Source clip changed after 2D extraction: {clip_id}. Extract again.")
            c["width"]=int(f["width"]); c["height"]=int(f["height"])
            if c["width"]<=0 or c["height"]<=0: raise ValueError(f"Invalid video size: {clip_id}")
            c["times"]=times.tolist()
            # Only display trustworthy, on-screen joints; null retains missing pose gaps.
            good=np.isfinite(pts).all(axis=2) & (pts[:,:,2]>=.5) & (pts[:,:,:2]>=0).all(axis=2) & (pts[:,:,:2]<=1).all(axis=2) & found[:,None]
            c["image"]=[[np.round(p[:2],6).tolist() if ok else None for p,ok in zip(frame, valid)] for frame,valid in zip(pts,good)]
            c["coverage"]=float(found.mean())
        c["graph"]=motion_graph(c,times)
        del c["pose"],c["frame_ids"]
        if baseline is not None and clip_id in baseline.index:
            b=baseline.loc[clip_id]
            if str(b["ground_truth"])!=c["gt"]:
                raise ValueError(f"Baseline label mismatch: {clip_id}")
            c["baseline"]={"pred":str(b["predicted_class"]),"confidence":float(b["confidence"])}
        else:
            c["baseline"]=None
    data["groups"]=GROUPS
    return data


HTML=r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ballet Motion Lab — Test Demonstration</title>
<style>
:root{color-scheme:dark;--bg:#131318;--panel:#1c1d25;--sub:#23252e;--line:#383a49;--text:#f5f2f9;--muted:#aaa9ba;--lav:#c6b8ef;--mint:#8bd6c1;--rose:#f2a4a7;--gold:#e7bb83}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,"Segoe UI",sans-serif}
button,select,input{font:inherit}button,select{border:1px solid var(--line);background:var(--sub);color:var(--text);border-radius:7px;cursor:pointer;padding:8px 12px}button:hover,select:hover{border-color:var(--lav)}button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--lav);outline-offset:2px}
main{width:min(1500px,100%);margin:0 auto;padding:20px 28px 18px}header{display:flex;align-items:center;justify-content:space-between;gap:16px;padding-bottom:14px;border-bottom:1px solid var(--line)}h1{font-size:clamp(20px,2.1vw,30px);font-weight:650;margin:0;letter-spacing:-.035em}.header-sub{font-size:12px;color:var(--muted);margin-top:4px}.head-right{display:flex;gap:14px;align-items:center;text-align:right}.index{font-weight:700;color:var(--lav);font-variant-numeric:tabular-nums;letter-spacing:.06em}
.tabs{display:flex;gap:8px;flex-wrap:wrap;margin:13px 0}.tab{font-size:12px;color:var(--muted);display:flex;gap:8px;align-items:center}.tab.active{border-color:var(--lav);color:var(--text);background:#302b40}.dot{width:7px;height:7px;border-radius:50%;display:inline-block;background:var(--mint)}.dot.bad{background:var(--rose)}
.shell{display:grid;grid-template-columns:minmax(290px,39%) minmax(0,1fr);gap:16px;align-items:stretch}
.visual{background:var(--panel);border:1px solid var(--line);border-radius:12px;overflow:hidden;display:flex;flex-direction:column}
.stage{height:clamp(310px,63vh,760px);position:relative;flex:1;min-height:310px;background:#0c0c10;overflow:hidden}video,canvas#overlay{width:100%;height:100%;position:absolute;inset:0;object-fit:contain;display:block}canvas#overlay{pointer-events:none}.video-status{position:absolute;bottom:10px;left:10px;background:#131318cc;padding:5px 9px;color:#eee;font-size:11px;border-radius:5px;pointer-events:none}
.control{padding:12px 14px 10px}.seek{width:100%;accent-color:var(--lav);cursor:pointer;display:block;margin:4px 0 10px}.controls{display:flex;align-items:center;gap:9px;flex-wrap:wrap}.controls button{padding:6px 11px;font-size:12px}.controls select{font-size:12px;padding:5px 8px}.time{font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums;white-space:nowrap}.video-meta{display:flex;justify-content:space-between;color:var(--muted);font-size:11px;gap:8px;margin-top:12px}.switch{display:flex;align-items:center;gap:5px;font-size:11px;color:var(--muted);cursor:pointer}.switch input{accent-color:var(--lav)}.grow{flex:1}
.panel{border:1px solid var(--line);background:var(--panel);border-radius:12px;padding:clamp(17px,2.1vw,30px);display:flex;flex-direction:column;gap:18px;min-width:0}.headline{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr) auto;gap:12px;align-items:start}.label{font-size:12px;color:var(--muted);font-weight:600;letter-spacing:.035em}.decision{font-size:clamp(23px,3.1vw,42px);font-weight:700;letter-spacing:-.035em;margin-top:6px;line-height:1.12;overflow-wrap:anywhere}.decision.good{color:var(--mint)}.decision.bad{color:var(--rose)}.subgroup{font-size:13px;color:var(--muted);margin-top:7px;overflow-wrap:anywhere}.status{border:1px solid var(--mint);color:var(--mint);background:#17372f;padding:8px 10px;border-radius:7px;font-size:12px;font-weight:700;white-space:nowrap}.status.bad{border-color:var(--rose);color:var(--rose);background:#42292f}
.hr{border-top:1px solid var(--line);padding-top:16px}.section-head{display:flex;align-items:baseline;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:11px}.section-head strong{font-size:15px}.section-head span{font-size:11px;color:var(--muted)}.prob{display:grid;grid-template-columns:minmax(94px,27%) 1fr 68px;align-items:center;column-gap:10px;margin:13px 0;font-size:13px}.bar{height:9px;border-radius:10px;background:#383a47;overflow:hidden}.fill{height:100%;border-radius:10px;background:#81899d}.prob.pred.good .fill,.prob.truth .fill{background:var(--mint)}.prob.pred.bad .fill{background:var(--rose)}.prob.pred.good,.prob.truth{color:var(--mint)}.prob.pred.bad{color:var(--rose)}.percent{text-align:right;font-variant-numeric:tabular-nums;font-weight:650}
.base{background:#252630;border:1px solid var(--line);border-radius:8px;padding:10px 12px;display:flex;justify-content:space-between;gap:10px;align-items:center}.base strong{font-size:14px}.base .label{font-size:11px}.base-value{color:var(--text);text-align:right}
.graph-block{min-width:0;flex:1;display:flex;flex-direction:column}.legend{display:flex;gap:12px;color:var(--muted);font-size:11px}.legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}.trace{width:100%;height:clamp(132px,20vh,210px);display:block;background:#171820;border:1px solid #323441;border-radius:7px;cursor:crosshair}.motion-foot{display:flex;justify-content:space-between;font-size:11px;color:var(--muted);margin-top:8px;gap:8px}.window-text{font-size:12px;color:var(--muted);margin-top:10px}
footer{display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;font-size:12px;color:var(--muted);padding:13px 0 0}footer b{color:var(--text)}.error{color:var(--rose)}@media(max-width:850px){main{padding:12px}.shell{grid-template-columns:1fr}.stage{height:min(66vh,620px);flex:auto}.headline{grid-template-columns:1fr 1fr}.status{grid-column:1/-1;justify-self:start}.head-right{gap:8px}.panel{padding:18px}.decision{font-size:30px}}@media(max-width:440px){.prob{grid-template-columns:86px 1fr 58px}.header-sub{display:none}.head-right button{font-size:11px}.headline{gap:8px}}
</style>
</head>
<body><main id="app">
<header>
<div><h1>Ballet Motion Lab</h1><div class="header-sub">Three-class motion classification · Recorded test clips</div></div>
<div class="head-right"><div class="index" id="index"></div><button id="fullscreen" type="button">Full screen</button></div>
</header>
<nav class="tabs" id="tabs" aria-label="Test clips"></nav>
<div class="shell">
<section class="visual">
<div class="stage" id="stage"><video id="video" playsinline preload="metadata"></video><canvas id="overlay"></canvas><div class="video-status" id="vstatus">2D pose overlay</div></div>
<div class="control">
<input type="range" class="seek" id="seek" min="0" max="1000" step="1" value="0" aria-label="Seek video">
<div class="controls"><button id="prev">◀</button><button id="play">Play</button><button id="next">▶</button><span class="time" id="time">0.00 / 0.00 s</span><span class="grow"></span><select id="speed" aria-label="Playback speed"><option value="1">1×</option><option value=".75">0.75×</option><option value=".5">0.5×</option><option value=".33">0.33×</option></select></div>
<div class="video-meta"><label class="switch"><input type="checkbox" id="overlayOn" checked> Skeleton</label><label class="switch"><input type="checkbox" id="autoNext"> Play all</label><span id="clipMeta"></span></div>
</div>
</section>
<section class="panel">
<div class="headline">
<div><div class="label">MODEL PREDICTION</div><div class="decision" id="prediction"></div><div class="subgroup" id="model"></div></div>
<div><div class="label">GROUND TRUTH</div><div class="decision" id="truth"></div><div class="subgroup" id="subgroup"></div></div>
<div class="status" id="status"></div>
</div>
<div class="hr">
<div class="section-head"><strong>Class probabilities</strong><span>Mean of all recorded windows</span></div>
<div id="bars"></div>
<div class="window-text" id="windowInfo"></div>
</div>
<div class="base"><div><div class="label">BASELINE MODEL</div><strong>Height correction + MLP</strong></div><div class="base-value" id="baseline"></div></div>
<div class="graph-block hr">
<div class="section-head"><strong id="graphTitle"></strong><div class="legend"><span><i style="background:#8bd6c1"></i>Left</span><span><i style="background:#c6b8ef"></i>Right</span></div></div>
<canvas class="trace" id="graph" aria-label="Joint motion graph"></canvas>
<div class="motion-foot"><span id="graphLabel"></span><span id="graphTime"></span></div>
</div>
</section></div>
<footer><span id="totals"></span><span>Recorded predictions · 2D overlay for visualization only</span></footer>
</main>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
"use strict";
const D=JSON.parse(document.getElementById('payload').textContent);
const $=id=>document.getElementById(id), v=$('video'), overlay=$('overlay'), graph=$('graph');
let current=0, rendered=null, lastGraphFrame=-1, token=0, pausedReady=false;
const colors={left:'#8bd6c1',right:'#c6b8ef',torso:'#eeeaf5'};
const pad=n=>String(n).padStart(2,'0'), percent=x=>(100*x).toFixed(1)+'%';
const clip=()=>D.clips[current];
function set(id,txt){$(id).textContent=txt}
function nearestLE(t, arr){
  let lo=0,hi=arr.length;
  while(lo<hi){let mid=(lo+hi)>>1;if(arr[mid]<=t+0.0001)lo=mid+1;else hi=mid}
  return Math.max(0,lo-1);
}
function getWindow(c,t){
  let best=null,dist=Infinity;
  for(const w of c.windows){if(t>=w.start-1e-4&&t<=w.end+1/30+1e-4){
    const d=Math.abs(t-(w.start+w.end)/2);if(d<dist){dist=d;best=w}
  }}return best;
}
function canvasSize(el){const r=el.getBoundingClientRect(),dpr=window.devicePixelRatio||1;
 const w=Math.max(1,Math.round(r.width*dpr)),h=Math.max(1,Math.round(r.height*dpr));
 if(el.width!==w||el.height!==h){el.width=w;el.height=h}
 const ctx=el.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);return [ctx,r.width,r.height]
}
function drawOverlay(c,t){
 const [ctx,w,h]=canvasSize(overlay);ctx.clearRect(0,0,w,h);
 if(!$('overlayOn').checked||v.readyState<2||v.seeking||!v.videoWidth||!v.videoHeight)return;
 const i=nearestLE(t,c.times),pts=c.image[i];
 if(!pts)return;
 const scale=Math.min(w/v.videoWidth,h/v.videoHeight),vw=v.videoWidth*scale,vh=v.videoHeight*scale,ox=(w-vw)/2,oy=(h-vh)/2;
 function xy(p){return [ox+p[0]*vw,oy+p[1]*vh]}
 const thickness=Math.max(1.6,Math.min(vw,vh)/190);
 ctx.lineCap='round';ctx.lineJoin='round';
 const used=new Map();
 for(const [g,bones] of Object.entries(D.groups)){
   for(const [a,b] of bones){if(!pts[a]||!pts[b])continue;
     const A=xy(pts[a]),B=xy(pts[b]);ctx.beginPath();ctx.moveTo(...A);ctx.lineTo(...B);
     ctx.strokeStyle='#161621';ctx.lineWidth=thickness+2.4;ctx.stroke();
     ctx.strokeStyle=colors[g];ctx.lineWidth=thickness;ctx.stroke();
     if(!used.has(a)||g!=='torso')used.set(a,colors[g]);if(!used.has(b)||g!=='torso')used.set(b,colors[g]);
   }
 }
 for(const [j,color] of used){ctx.beginPath();ctx.arc(...xy(pts[j]),thickness+1,0,2*Math.PI);ctx.fillStyle='#17171f';ctx.fill();ctx.beginPath();ctx.arc(...xy(pts[j]),thickness,0,2*Math.PI);ctx.fillStyle=color;ctx.fill()}
}
function graphDraw(c,t){
 const [ctx,w,h]=canvasSize(graph);ctx.clearRect(0,0,w,h);
 const g=c.graph,L=43,R=12,T=14,B=25,ww=Math.max(1,w-L-R),hh=Math.max(1,h-T-B);
 const end=(Number.isFinite(v.duration)&&v.duration>0?v.duration:c.times[c.times.length-1]+1/c.fps);
 const [y0,y1]=g.bounds, X=x=>L+Math.min(1,Math.max(0,x/end))*ww,Y=y=>T+(1-(y-y0)/(y1-y0))*hh;
 ctx.font='10px system-ui';ctx.textBaseline='middle';ctx.strokeStyle='#393b49';ctx.fillStyle='#a9a9ba';ctx.lineWidth=1;
 for(let i=0;i<=4;i++){let y=y0+(y1-y0)*i/4,py=Y(y);ctx.beginPath();ctx.moveTo(L,py);ctx.lineTo(w-R,py);ctx.stroke();ctx.textAlign='right';ctx.fillText(g.unit==='°'?Math.round(y)+'°':y.toFixed(2),L-6,py)}
 ctx.textAlign='center';for(let i=0;i<=4;i++){let tt=end*i/4;ctx.fillText(tt.toFixed(1)+'s',X(tt),h-10)}
 const seriesColors=[colors.left,colors.right];ctx.save();ctx.beginPath();ctx.rect(L,T,ww,hh);ctx.clip();
 for(let j=0;j<g.series.length;j++){ctx.strokeStyle=seriesColors[j];ctx.lineWidth=1.8;ctx.beginPath();let open=false;
   g.series[j].forEach((y,i)=>{if(y===null||(i>0&&g.t[i]-g.t[i-1]>2.1/c.fps))open=false;if(y===null)return;const x=X(g.t[i]),py=Y(y);if(!open){ctx.moveTo(x,py);open=true}else ctx.lineTo(x,py)});ctx.stroke()
 }
 ctx.strokeStyle='#eeeaf5';ctx.lineWidth=1.2;ctx.beginPath();ctx.moveTo(X(t),T);ctx.lineTo(X(t),T+hh);ctx.stroke();ctx.restore();
}
function refresh(t){
 const c=clip();if(!c)return;const time=Number.isFinite(t)?t:0;
 drawOverlay(c,time);graphDraw(c,time);
 if(Number.isFinite(v.duration)&&v.duration>0){$('seek').value=Math.round(v.currentTime/v.duration*1000);set('time',v.currentTime.toFixed(2)+' / '+v.duration.toFixed(2)+' s')}
 set('graphTime',time.toFixed(2)+' s');
 const win=getWindow(c,time);
 set('windowInfo',win?'Current 1-second window: '+win.pred+' · '+percent(Math.max(...win.p)):'Current window: outside recorded window range');
}
function updateTabs(){
 $('tabs').replaceChildren();
 D.clips.forEach((c,i)=>{const b=document.createElement('button');b.type='button';b.className='tab'+(i===current?' active':'');b.setAttribute('aria-pressed',i===current?'true':'false');const dot=document.createElement('span');dot.className='dot'+(!c.correct?' bad':'');b.append(dot,document.createTextNode(pad(i+1)+'  '+c.gt));b.onclick=()=>selectClip(i,false);$('tabs').append(b)})
}
function selectClip(i,autoplay){
 current=(i+D.clips.length)%D.clips.length;const c=clip();v.pause();rendered=null;pausedReady=false;
 v.src=c.video;v.load();v.playbackRate=Number($('speed').value);updateTabs();
 set('index','TEST '+pad(current+1)+' / '+pad(D.clips.length));set('prediction',c.pred);set('truth',c.gt);
 $('prediction').className='decision '+(c.correct?'good':'bad');$('status').className='status'+(!c.correct?' bad':'');set('status',c.correct?'Correct':'Misclassified');
 set('model',D.model);set('subgroup',c.subgroup||'');set('clipMeta',c.id+' · '+c.fps.toFixed(2)+' FPS');
 set('baseline',c.baseline?c.baseline.pred+' · '+percent(c.baseline.confidence):'Not available');
 set('graphTitle',c.graph.title);set('graphLabel','3D pose · '+c.graph.unit+(D.motion_kind?' · '+D.motion_kind:''));
 set('vstatus','2D pose overlay · '+percent(c.coverage)+' coverage');set('play','Play');set('time','0.00 / 0.00 s');$('seek').value=0;
 $('bars').replaceChildren();D.names.forEach((n,j)=>{const row=document.createElement('div');row.className='prob'+(n===c.pred?' pred '+(c.correct?'good':'bad'):'')+(n===c.gt?' truth':'');const label=document.createElement('span');label.textContent=n;const bar=document.createElement('div');bar.className='bar';const fill=document.createElement('div');fill.className='fill';fill.style.width=(100*c.p[j])+'%';bar.append(fill);const val=document.createElement('span');val.className='percent';val.textContent=percent(c.p[j]);row.append(label,bar,val);$('bars').append(row)});
 refresh(0);
 if(autoplay)v.play().catch(()=>set('vstatus','Press Play to continue'));
}
v.addEventListener('loadedmetadata',()=>{if(v.videoWidth!==clip().width||v.videoHeight!==clip().height){$('overlayOn').checked=false;set('vstatus','Video size mismatch — overlay disabled')}refresh(v.currentTime)});
v.addEventListener('loadeddata',()=>{rendered=v.currentTime;refresh(rendered)});
v.addEventListener('play',()=>set('play','Pause'));v.addEventListener('pause',()=>{set('play','Play');refresh(v.currentTime)});
v.addEventListener('seeking',()=>{rendered=null;refresh(v.currentTime)});v.addEventListener('seeked',()=>{rendered=v.currentTime;refresh(rendered)});
v.addEventListener('error',()=>set('vstatus','Video unavailable — check the cropped MP4 path'));
v.addEventListener('ended',()=>{if($('autoNext').checked&&current<D.clips.length-1)selectClip(current+1,true);else refresh(v.currentTime)});
$('play').onclick=()=>{if(v.paused){if(v.ended)v.currentTime=0;v.play().catch(()=>set('vstatus','Could not start video'))}else v.pause()};
$('prev').onclick=()=>selectClip(current-1,false);$('next').onclick=()=>selectClip(current+1,false);$('speed').onchange=()=>v.playbackRate=Number($('speed').value);
$('seek').oninput=()=>{if(Number.isFinite(v.duration))v.currentTime=Number($('seek').value)/1000*v.duration};
graph.onclick=e=>{if(Number.isFinite(v.duration)&&v.duration>0){const rect=graph.getBoundingClientRect();v.currentTime=Math.max(0,Math.min(1,(e.clientX-rect.left-43)/(rect.width-55)))*v.duration}}
$('overlayOn').onchange=()=>{if(v.videoWidth&&v.videoHeight&&(v.videoWidth!==clip().width||v.videoHeight!==clip().height)){$('overlayOn').checked=false;return}refresh(v.currentTime)};
$('fullscreen').onclick=()=>{if(document.fullscreenElement)document.exitFullscreen();else if(document.documentElement.requestFullscreen)document.documentElement.requestFullscreen().catch(()=>{})};
document.addEventListener('fullscreenchange',()=>{set('fullscreen',document.fullscreenElement?'Exit full screen':'Full screen');refresh(v.currentTime)});
window.addEventListener('resize',()=>refresh(v.currentTime));
if(typeof v.requestVideoFrameCallback==='function'){
 const nextFrame=(now,meta)=>{rendered=meta.mediaTime;refresh(rendered);v.requestVideoFrameCallback(nextFrame)};v.requestVideoFrameCallback(nextFrame)
}else{
 const tick=()=>{if(!v.paused)refresh(v.currentTime);requestAnimationFrame(tick)};requestAnimationFrame(tick)
}
set('totals','Test clips: '+D.correct_clips+'/'+D.clips.length+' correct ('+percent(D.correct_clips/D.clips.length)+')  ·  Windows: '+D.correct_windows+'/'+D.n_windows+' ('+percent(D.correct_windows/D.n_windows)+')');
selectClip(0,false);
</script></body></html>'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant",choices=list(base.VARIANTS),default="joint_angles_dropout")
    parser.add_argument("--no-open",action="store_true")
    args=parser.parse_args()
    output=ROOT / "results" / f"ballet_demo_{args.variant}.html"
    data=build_demo_data(args.variant,output)
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("</","<\\/")
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(HTML.replace("__PAYLOAD__",payload),encoding="utf-8")
    print(f"Demo saved: {output.relative_to(ROOT)}")
    print(f"Test clips: {data['correct_clips']}/{len(data['clips'])} correct")
    print(f"Test windows: {data['correct_windows']}/{data['n_windows']} correct")
    if not args.no_open: webbrowser.open(output.resolve().as_uri())


if __name__=="__main__":
    main()
