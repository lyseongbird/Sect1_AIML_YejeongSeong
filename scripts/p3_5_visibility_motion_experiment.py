"""Experiment 6: anatomical motion descriptors, with/without visibility weighting.

Uses existing refined XYZ windows and their saved visibility values. Same video
split, 30-frame windows, optimizer and MLP hidden layers. No pose re-extraction.
The previously inspected test videos are evaluated only as a diagnostic comparison,
not as a fresh independent test. No manual correction to predicted labels.
"""
from pathlib import Path
import argparse
import json
import os
import webbrowser

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "dataset_refined"
RESULTS = ROOT / "results" / "mlp_preprocessing"
MODELS = ROOT / "checkpoints"
VARIANTS = ("body_motion", "body_visibility")
THRESHOLD = .5


def norm(v):
    return np.linalg.norm(v, axis=-1)


def cosine_angle(a,b):
    d=norm(a)*norm(b)
    cos=np.divide(np.sum(a*b,axis=-1),d,out=np.full_like(d,np.nan),where=d>1e-8)
    return np.arccos(np.clip(cos,-1.,1.))/np.pi


def frame_signals(X, visibility):
    """Dimensionless anatomical signals. Left/right symmetry is handled in summary."""
    p=np.asarray(X,dtype=np.float64).reshape(-1,30,33,3)
    v=np.asarray(visibility,dtype=np.float64)
    hip=(p[:,:,23]+p[:,:,24])/2
    shoulder=(p[:,:,11]+p[:,:,12])/2
    size=np.median(norm(shoulder-hip),axis=1)[:,None]
    if np.any(size<1e-6):
        raise ValueError("Invalid torso scale; inspect source coordinates.")
    down=np.zeros_like(hip);down[:,:,1]=-1
    signals={}
    def put(name,values,weights):
        signals[name]=(np.stack(values,axis=-1),np.stack(weights,axis=-1))
    def confidence(*j):
        return np.min(v[:,:,list(j)],axis=2)
    for name, fn in [
        ("knee_bend", lambda s,e,w,h,k,a: (1-cosine_angle(p[:,:,h]-p[:,:,k],p[:,:,a]-p[:,:,k]),confidence(h,k,a))),
        ("leg_elevation", lambda s,e,w,h,k,a: (cosine_angle(p[:,:,a]-p[:,:,h],down),confidence(h,a))),
        ("thigh_elevation", lambda s,e,w,h,k,a: (cosine_angle(p[:,:,k]-p[:,:,h],down),confidence(h,k))),
        ("ankle_relative_height", lambda s,e,w,h,k,a: ((p[:,:,a,1]-p[:,:,h,1])/size,confidence(h,a))),
        ("elbow_bend", lambda s,e,w,h,k,a: (1-cosine_angle(p[:,:,s]-p[:,:,e],p[:,:,w]-p[:,:,e]),confidence(s,e,w))),
        ("upper_arm_elevation", lambda s,e,w,h,k,a: (cosine_angle(p[:,:,e]-p[:,:,s],down),confidence(s,e))),
        ("wrist_relative_height", lambda s,e,w,h,k,a: ((p[:,:,w,1]-p[:,:,s,1])/size,confidence(s,w))),
        ("wrist_reach", lambda s,e,w,h,k,a: (norm(p[:,:,w]-p[:,:,s])/size,confidence(s,w))),
    ]:
        results=[fn(*j) for j in [(11,13,15,23,25,27),(12,14,16,24,26,28)]]
        put(name,[x[0] for x in results],[x[1] for x in results])
    # Bilateral differences give evidence of one raised leg vs. both feet grounded.
    put("ankle_height_difference",[np.abs(p[:,:,27,1]-p[:,:,28,1])/size],[confidence(27,28)])
    bend1=signals["knee_bend"][0][:,:,0]
    bend2=signals["knee_bend"][0][:,:,1]
    put("bilateral_knee_bend",[np.minimum(bend1,bend2)],[confidence(23,24,25,26,27,28)])
    # Distinguish the motion itself from static pose or apparent world translation.
    for name, joints in [("wrist_motion",[(15,11),(16,12)]),
                         ("ankle_motion",[(27,23),(28,24)])]:
        values=[];weights=[]
        for j,root in joints:
            vec=(p[:,:,j]-p[:,:,root])/size[:,:,None]
            velocity=norm(np.diff(vec,axis=1))*30.
            q=confidence(j,root)
            q=np.minimum(q[:,1:],q[:,:-1])
            values.append(np.concatenate([velocity[:,:1],velocity],axis=1))
            weights.append(np.concatenate([q[:,:1],q],axis=1))
        put(name,values,weights)
    return signals


def weighted_stats(x,w):
    valid=np.isfinite(x)&np.isfinite(w)&(w>0)
    if not valid.any(): return np.full(4,np.nan),0.
    a=x[valid];q=w[valid]
    order=np.argsort(a);a=a[order];q=q[order]
    cum=(np.cumsum(q)-.5*q)/q.sum()
    low,high=np.interp([.10,.90],cum,a)
    return np.array([np.average(a,weights=q),low,high,high-low]),float(q.sum()/len(x))


def describe(X,V,use_visibility):
    signals=frame_signals(X,V)
    values=[];reliability=[];names=[]
    for signal,(arr,weight) in signals.items():
        # Low-confidence observations are excluded, not interpreted as zero movement.
        weights=np.where(weight>=THRESHOLD,np.clip(weight,0,1),0.) if use_visibility else np.ones_like(weight)
        per=np.empty((len(arr),arr.shape[-1],4));rel=np.empty((len(arr),arr.shape[-1]))
        for n in range(len(arr)):
            for side in range(arr.shape[-1]):
                per[n,side],rel[n,side]=weighted_stats(arr[n,:,side],weights[n,:,side])
        # Symmetric descriptor order: smaller/larger valid side. Missing side stays
        # missing; its features are later imputed from training statistics only.
        for stat,sname in enumerate(("mean","q10","q90","range")):
            for rank in range(arr.shape[-1]):
                idx=np.argsort(np.where(np.isfinite(per[:,:,stat]),per[:,:,stat],np.inf),axis=1)[:,rank]
                row=np.arange(len(arr)); val=per[row,idx,stat]; q=rel[row,idx]
                values.append(val);reliability.append(q)
                names.append(f"{signal}_{sname}_{rank+1}")
    return np.stack(values,axis=1),np.stack(reliability,axis=1),names


def load_visibility(info):
    manifest=pd.read_csv(DATA/"split_manifest.csv",encoding="utf-8-sig").set_index("clip_id")
    all_vis=np.empty((len(info),30,33),dtype=np.float32)
    for cid,group in info.groupby("clip_id",sort=False):
        fps=float(manifest.loc[cid,"source_fps"])
        path=ROOT/"data"/"processed"/f"{cid}_refined.csv"
        frame_ids=np.load(ROOT/"data"/"processed"/f"{cid}_frame_ids.npy",allow_pickle=False)
        df=pd.read_csv(path,usecols=["frame","landmark","visibility"]).sort_values(["frame","landmark"])
        expected=np.arange(len(frame_ids))
        if len(df)!=len(frame_ids)*33 or not np.array_equal(df["frame"].to_numpy(),np.repeat(expected,33)) or not np.array_equal(df["landmark"].to_numpy(),np.tile(np.arange(33),len(frame_ids))):
            raise ValueError(f"{cid}: refined CSV frame/landmark layout differs from stored 3D sequence.")
        vis=df["visibility"].to_numpy(dtype=float).reshape(-1,33)
        if not np.isfinite(vis).all(): raise ValueError(f"{cid}: non-finite visibility.")
        vis=np.clip(vis,0.,1.)
        times=frame_ids/fps
        requested=group["start_sec"].to_numpy()[:,None]+np.arange(30)[None,:]/30.
        if requested.min()<times[0]-1e-4 or requested.max()>times[-1]+1e-4:
            raise ValueError(f"{cid}: visibility timeline does not match windows.")
        sampled=np.stack([np.interp(requested.ravel(),times,vis[:,j]) for j in range(33)],axis=-1)
        all_vis[group.index.to_numpy()]=sampled.reshape(-1,30,33)
    return all_vis


def report_quality(V,info,split):
    rows=[]
    upper=[11,12,13,14,15,16];lower=[23,24,25,26,27,28,29,30,31,32]
    for cid,group in info.groupby("clip_id",sort=False):
        v=V[group.index.to_numpy()]
        rec={"clip_id":cid,"split":split,"label":group["main_class"].iloc[0],
             "upper_visibility_mean":float(v[:,:,upper].mean()),
             "lower_visibility_mean":float(v[:,:,lower].mean()),
             "upper_below_0_5_pct":float(100*(v[:,:,upper]<THRESHOLD).mean()),
             "lower_below_0_5_pct":float(100*(v[:,:,lower]<THRESHOLD).mean()),
             "left_leg_below_0_5_pct":float(100*(v[:,:,[23,25,27,29,31]]<THRESHOLD).mean()),
             "right_leg_below_0_5_pct":float(100*(v[:,:,[24,26,28,30,32]]<THRESHOLD).mean())}
        rows.append(rec)
    return rows


def fit_scaler(A):
    # No Validation or Test statistics enter the feature scaler.
    mu=np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0. for c in A.T])
    filled=np.where(np.isfinite(A),A,mu)
    sd=filled.std(axis=0);sd=np.where(sd>1e-6,sd,1.)
    return mu,sd


def transform(A,Q,mu,sd,weighted):
    filled=np.where(np.isfinite(A),A,mu)
    out=np.clip((filled-mu)/sd,-5.,5.)
    if weighted:
        # Partial reliability shrinks toward training median; no invented pose.
        out*=Q
    if not np.isfinite(out).all():raise ValueError("Invalid normalized descriptors.")
    return out.astype(np.float32)


def train_one(base,device,names,variant,loaded):
    torch,nn=base.torch,base.nn
    weighted=variant=="body_visibility"
    xa,ya,ia,va=loaded["train"];xb,yb,ib,vb=loaded["val"]
    A,Q,features=describe(xa,va,weighted);B,R,_=describe(xb,vb,weighted)
    mu,sd=fit_scaler(A)
    X=transform(A,Q,mu,sd,weighted);Z=transform(B,R,mu,sd,weighted)
    folder=RESULTS/variant; folder.mkdir(parents=True,exist_ok=True)
    ck=MODELS/variant/"best_mlp.pth"; ck.parent.mkdir(parents=True,exist_ok=True)
    config={"variant":variant,"feature_names":features,"input_size":X.shape[1],
            "reliability_weighting":weighted,"visibility_threshold":THRESHOLD,
            "median":mu.tolist(),"std":sd.tolist(),"parent":"refined",
            "evaluation_note":"Previously inspected test set is diagnostic only."}
    (folder/"feature_config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    np.save(folder/"X_train_features.npy",X);np.save(folder/"X_val_features.npy",Z)
    print(f"\n{variant} | train {X.shape} | val {Z.shape}")
    torch.manual_seed(base.SEED)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(base.SEED)
    model=base.ActionMLP(input_size=X.shape[1],num_classes=len(names)).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=base.LEARNING_RATE)
    criterion=nn.CrossEntropyLoss()
    train=base.make_loader(X,ya,shuffle=True);val=base.make_loader(Z,yb)
    best=(-1.,-float("inf"));best_epoch=0;hist=[]
    for ep in range(1,base.EPOCHS+1):
        model.train();loss_total=0.;correct=0
        for x,y in train:
            x,y=x.to(device),y.to(device);optimizer.zero_grad()
            logits=model(x);loss=criterion(logits,y);loss.backward();optimizer.step()
            loss_total+=loss.item()*len(y);correct+=int((logits.argmax(1)==y).sum().item())
        wm,cm,_,_=base.evaluate(model,val,yb,ib,criterion,device,names)
        row={"epoch":ep,"train_loss":loss_total/len(ya),"train_window_accuracy":correct/len(ya),
             "val_window_loss":wm["loss"],"val_window_accuracy":wm["accuracy"],"val_window_macro_f1":wm["macro_f1"],
             "val_clip_accuracy":cm["accuracy"],"val_clip_macro_f1":cm["macro_f1"],"val_clip_nll":cm["nll"]}
        hist.append(row)
        score=(cm["accuracy"],-cm["nll"])
        if score>best:best,best_epoch=score,ep;torch.save(model.state_dict(),ck)
        if ep==1 or ep%5==0:print(f"Epoch {ep:02d}/{base.EPOCHS} | Train {row['train_window_accuracy']:.3f} | Val Window {wm['accuracy']:.3f} | Val Clip {cm['accuracy']:.3f}")
    model.load_state_dict(torch.load(ck,map_location=device,weights_only=True))
    wm,cm,tab,probs=base.evaluate(model,val,yb,ib,criterion,device,names)
    df=pd.DataFrame(hist);df.to_csv(folder/"training_history.csv",index=False)
    base.save_curves(df,folder/"training_curves.png",variant)
    base.save_predictions(folder,"val",ib,yb,probs,names,wm,cm,tab)
    print(tab[["clip_id","ground_truth","predicted_class","confidence"]].to_string(index=False))
    summary={"variant":variant,"best_epoch":best_epoch,"val_window_accuracy":wm["accuracy"],
             "val_window_macro_f1":wm["macro_f1"],"val_clip_accuracy":cm["accuracy"],"val_clip_macro_f1":cm["macro_f1"],
             "val_clip_nll":cm["nll"],"val_clips":len(tab),"checkpoint":ck.relative_to(ROOT).as_posix()}
    (folder/"validation_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return summary


def diagnostic(base,device,names,variant,loaded):
    torch,nn=base.torch,base.nn
    folder=RESULTS/variant
    config=json.loads((folder/"feature_config.json").read_text(encoding="utf-8"))
    X,y,info,V=loaded["test"]
    weighted=config["reliability_weighting"]
    A,Q,features=describe(X,V,weighted)
    if features!=config["feature_names"]:raise ValueError("Feature order differs from checkpoint.")
    X=transform(A,Q,np.asarray(config["median"]),np.asarray(config["std"]),weighted)
    model=base.ActionMLP(input_size=X.shape[1],num_classes=len(names)).to(device)
    model.load_state_dict(torch.load(MODELS/variant/"best_mlp.pth",map_location=device,weights_only=True))
    wm,cm,tab,prob=base.evaluate(model,base.make_loader(X,y),y,info,nn.CrossEntropyLoss(),device,names)
    # Standard filenames to allow the existing review dashboard to read them;
    # the summary explicitly marks the results as a post-hoc diagnostic.
    base.save_predictions(folder,"test",info,y,prob,names,wm,cm,tab)
    result={"variant":variant,"evaluation":"diagnostic_on_previously_inspected_test",
            "test_window_accuracy":wm["accuracy"],"test_window_macro_f1":wm["macro_f1"],
            "test_clip_accuracy":cm["accuracy"],"test_clip_macro_f1":cm["macro_f1"],"test_clips":len(tab)}
    (folder/"test_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(f"\nDIAGNOSTIC ONLY: {variant}\n"+json.dumps(result,indent=2))
    print(tab.to_string(index=False))
    return result


def demo(variant,no_open=False):
    import p4_2_classification_demo as ui
    ui.base.VARIANTS[variant]=(("Anatomical motion + visibility" if variant=="body_visibility" else "Anatomical motion descriptors"),"refined","data/dataset_refined")
    output=ROOT/"results"/f"ballet_demo_{variant}_diagnostic.html"
    data=ui.build_demo_data(variant,output)
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("</","<\\/")
    html=ui.HTML.replace("__PAYLOAD__",payload).replace("Recorded test clips","Previously inspected clips · diagnostic review").replace("TEST '+pad","REVIEW '+pad").replace("'Test clips: '","'Diagnostic clips: '")
    output.write_text(html,encoding="utf-8")
    print(f"Demo saved: {output.relative_to(ROOT)}")
    if not no_open:webbrowser.open(output.resolve().as_uri())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo",choices=VARIANTS,help="Open the diagnostic UI for a completed experiment.")
    parser.add_argument("--no-open",action="store_true")
    args=parser.parse_args()
    if args.demo: demo(args.demo,args.no_open);return
    import p3_train_mlp as base
    torch=base.torch;device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type=="cpu":torch.set_num_threads(min(4,os.cpu_count() or 1))
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    names=base.validate_comparison()
    loaded={};quality=[]
    print(f"Device: {device}\nExperiment 6: anatomical motion descriptors, with and without visibility")
    for split in ("train","val"):
        X,y,info=base.load_split(DATA,split);V=load_visibility(info)
        loaded[split]=(X,y,info,V);quality.extend(report_quality(V,info,split))
    summary=[train_one(base,device,names,v,loaded) for v in VARIANTS]
    winner=sorted(summary,key=lambda s:(-s["val_clip_accuracy"],s["val_clip_nll"]))[0]
    print(f"Validation-selected NEW candidate: {winner['variant']}")
    (RESULTS/"body_motion_validation_candidate.json").write_text(json.dumps(winner,indent=2),encoding="utf-8")
    previous_path=RESULTS/"comparison_with_normalization.csv"
    prior=pd.read_csv(previous_path) if previous_path.is_file() else pd.DataFrame()
    comparison=pd.concat([prior,pd.DataFrame(summary)],ignore_index=True)
    comparison.to_csv(RESULTS/"comparison_with_body_motion.csv",index=False,encoding="utf-8-sig")
    print("\nVALIDATION COMPARISON\n"+comparison.drop(columns=["checkpoint"],errors="ignore").to_string(index=False))
    X,y,info=base.load_split(DATA,"test");V=load_visibility(info)
    loaded["test"]=(X,y,info,V);quality.extend(report_quality(V,info,"test"))
    df=pd.DataFrame(quality)
    df.to_csv(RESULTS/"body_motion_visibility_by_clip.csv",index=False,encoding="utf-8-sig")
    print("\nVISIBILITY: ORIGINAL TEST CLIPS (overlapping window observations)\n"+df[df.split=="test"].to_string(index=False))
    pd.DataFrame([diagnostic(base,device,names,v,loaded) for v in VARIANTS]).to_csv(
        RESULTS/"body_motion_diagnostic_comparison.csv",index=False,encoding="utf-8-sig")
    print("Complete. The old test split has been inspected; these are NOT fresh independent test results.")


if __name__=="__main__":main()
