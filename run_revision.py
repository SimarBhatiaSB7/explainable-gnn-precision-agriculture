"""Run the fixed exploratory V2 search without overwriting V1."""
import argparse,json,time,hashlib,os
from pathlib import Path
import joblib,numpy as np,pandas as pd
import torch
torch.set_num_threads(2)
from sklearn.metrics import f1_score
from soilcrop.data import load
from soilcrop.revision import FAMILIES,RobustPrep,ReferenceGraph,build_revision,RevisionNeural,aligned,select_calibration,calibration_apply,acceptance_rule
from soilcrop.metrics import metrics

def main():
    p=argparse.ArgumentParser();p.add_argument('--protocols',nargs='+',default=['exact','cluster','random']);p.add_argument('--models',nargs='+',default=FAMILIES);p.add_argument('--folds',nargs='+',type=int,default=[0,1,2,3]);args=p.parse_args()
    out=Path('results_v2');out.mkdir(exist_ok=True);df,y,classes=load('data/crops.csv');groups=pd.read_csv('results/audit/groups.csv');splits=json.load(open('results/splits.json'))
    # Fingerprint source, protocol and raw data to prevent stale checkpoint reuse.
    fp=hashlib.sha256(b''.join(Path(s).read_bytes() for s in ['soilcrop/revision.py','REVISION_PROTOCOL.md','data/crops.csv'])).hexdigest();stamp=out/'revision_config.json'
    if stamp.exists() and json.load(open(stamp))['fingerprint']!=fp:raise RuntimeError('Revision changed; use a new results directory.')
    stamp.write_text(json.dumps(dict(fingerprint=fp,classes=classes,seeds=[42,43,44],trials=4,date='2026-10-28',exploratory=True),indent=2))
    for split in splits:
        protocol,fold=split['protocol'],split['fold']
        if protocol not in args.protocols or fold not in args.folds:continue
        tr,va,te=[np.array(split[k]) for k in ['train','val','test']];prep=RobustPrep().fit(df.iloc[tr]);x,xv,xt=[prep.transform(df.iloc[r]) for r in [tr,va,te]]
        prior=np.bincount(y[tr],minlength=12)/len(tr);vg=groups['cluster' if protocol=='cluster' else 'exact'].to_numpy()[va]
        support=ReferenceGraph(x,dict(k=5,climate_weight=.25));_,dv=support.query(xv);_,dt=support.query(xt);dv=dv.mean(1).numpy();dt=dt.mean(1).numpy()
        for name in args.models:
            first=out/'runs'/f'{protocol}_{fold}'/f'{name}_42';first.mkdir(exist_ok=True,parents=True)
            if not (first/'complete.json').exists():
                trials=[];best=-1;start=time.perf_counter()
                for trial in range(4):
                    model=build_revision(name,12,trial,42)
                    if isinstance(model,RevisionNeural):model.fit(x,y[tr],xv,y[va])
                    else:model.fit(x,y[tr])
                    pv=aligned(model,xv,12);score=f1_score(y[va],pv.argmax(1),labels=np.arange(12),average='macro',zero_division=0);trials.append(dict(trial=trial,validation_macro_f1=float(score),validation_accuracy=float((pv.argmax(1)==y[va]).mean()),epochs=getattr(model,'best_epoch',None)))
                    if score>best:best=score;chosen=model;chosen_trial=trial
                    print(protocol,fold,name,'candidate',trial,'validation F1',round(score,3),flush=True)
                save(chosen,prep,classes,prior,chosen_trial,trials,xv,xt,y[va],y[te],va,te,tr,vg,dv,dt,first,protocol,fold,42,time.perf_counter()-start)
            record=json.load(open(first/'complete.json'));trial=record['chosen_trial']
            for seed in [43,44]:
                folder=out/'runs'/f'{protocol}_{fold}'/f'{name}_{seed}';folder.mkdir(exist_ok=True,parents=True)
                if (folder/'complete.json').exists():continue
                start=time.perf_counter();model=build_revision(name,12,trial,seed)
                if isinstance(model,RevisionNeural):model.fit(x,y[tr],xv,y[va])
                else:model.fit(x,y[tr])
                save(model,prep,classes,prior,trial,[],xv,xt,y[va],y[te],va,te,tr,vg,dv,dt,folder,protocol,fold,seed,time.perf_counter()-start)
    print('Revision requested fits complete',flush=True)

def save(model,prep,classes,prior,trial,trials,xv,xt,yv,yt,va,te,tr,vg,dv,dt,folder,protocol,fold,seed,seconds):
    pv=aligned(model,xv,12);pt=aligned(model,xt,12);cal=select_calibration(pv,yv,vg,prior);pvc=calibration_apply(pv,cal['method'],prior,cal['temperature']);pc=calibration_apply(pt,cal['method'],prior,cal['temperature']);rule=acceptance_rule(pvc,yv,dv)
    accepted=np.zeros(len(yt),bool) if rule['confidence_threshold'] is None else (pc.max(1)>=rule['confidence_threshold'])&(dt<=rule['distance_threshold'])
    np.savez_compressed(folder/'predictions.npz',test_rows=te,val_rows=va,y_test=yt,y_val=yv,p_test=pt,p_val=pv,p_calibrated=pc,distance_test=dt,distance_val=dv)
    joblib.dump(dict(version=2,model=model,preprocessor=prep,classes=classes,prior=prior,calibration=cal,acceptance_rule=rule,train_rows=tr,support_model=ReferenceGraph(model.x.numpy() if isinstance(model,RevisionNeural) else prep.transform(__import__('pandas').read_csv('data/crops.csv').iloc[tr]),dict(k=5,climate_weight=.25))),folder/'model.joblib',compress=3)
    r=dict(protocol=protocol,fold=fold,seed=seed,model=folder.name.rsplit('_',1)[0],chosen_trial=trial,trials=trials,epochs=getattr(model,'best_epoch',None),seconds=seconds,torch_threads=torch.get_num_threads(),calibration=cal,acceptance_rule=rule,raw=metrics(yt,pt),calibrated=metrics(yt,pc),test_coverage=float(accepted.mean()),test_retained_risk=float((pc[accepted].argmax(1)!=yt[accepted]).mean()) if accepted.any() else None)
    (folder/'complete.json').write_text(json.dumps(r,indent=2));print(protocol,fold,seed,r['model'],'test F1',round(r['raw']['macro_f1'],3),'accuracy',round(r['raw']['accuracy'],3),flush=True)

if __name__=='__main__':main()
