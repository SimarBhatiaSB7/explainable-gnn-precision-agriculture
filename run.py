"""Run audit and resumable experiments. See README.md for commands."""
import argparse, json, time, os, platform, hashlib, warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import f1_score
from soilcrop.data import audit,make_splits,Prep
from soilcrop.models import NAMES,build,Neural,proba,Graph
from soilcrop.metrics import metrics,temperature,scale,risk_curve
from soilcrop.explain import evaluate

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='config.json');parser.add_argument('--audit-only',action='store_true');parser.add_argument('--models',nargs='+');parser.add_argument('--protocols',nargs='+');parser.add_argument('--limit-splits',type=int);args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text());out=Path(cfg['output']);out.mkdir(exist_ok=True,parents=True)
    df,y,classes,exact,cluster,info=audit(cfg['data'],out/'audit',cfg)
    print('Audit:',info['status'],len(df),'rows',len(np.unique(exact)),'groups',flush=True)
    if args.audit_only:return
    if info['status'].startswith('NO_GO'):raise RuntimeError(info['status'])
    cfg_hash=hashlib.sha256((json.dumps(cfg,sort_keys=True)+info['sha256']).encode()).hexdigest()
    stamp=out/'run_config.json'
    if stamp.exists() and json.loads(stamp.read_text())['fingerprint']!=cfg_hash:raise RuntimeError('Configuration changed: use a new output directory.')
    stamp.write_text(json.dumps(dict(fingerprint=cfg_hash,config=cfg,classes=classes,hardware=dict(platform=platform.platform(),processor=platform.processor(),logical_cpus=os.cpu_count(),ram_gb=psutil.virtual_memory().total/2**30)),indent=2))
    splits=make_splits(y,exact,cluster,cfg);coverage=[]
    for s in splits:
        for role in ['train','val','test']:
            counts=np.bincount(y[s[role]],minlength=len(classes))
            coverage.extend([dict(protocol=s['protocol'],fold=s['fold'],role=role,label=c,count=int(n)) for c,n in zip(classes,counts)])
    pd.DataFrame(coverage).to_csv(out/'split_class_coverage.csv',index=False)
    (out/'splits.json').write_text(json.dumps([{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in s.items()} for s in splits]))
    if args.protocols:splits=[s for s in splits if s['protocol'] in args.protocols]
    if args.limit_splits:splits=splits[:args.limit_splits]
    for s in splits:
        protocol,fold=s['protocol'],s['fold'];tr,va,te=[s[k] for k in ['train','val','test']]
        prep=Prep().fit(df.iloc[tr]);x,xv,xt=[prep.transform(df.iloc[ids]) for ids in [tr,va,te]]
        for seed in cfg['seeds']:
            for name in args.models or NAMES:
                folder=out/'runs'/f'{protocol}_{fold}'/f'{name}_{seed}';folder.mkdir(parents=True,exist_ok=True)
                if (folder/'complete.json').exists():continue
                start=time.perf_counter();best=-1;history=[]
                for trial in range(1 if name=='Majority' else cfg['trials']):
                    model=build(name,len(classes),cfg,trial,seed)
                    with warnings.catch_warnings(record=True) as caught:
                        if isinstance(model,Neural):model.fit(x,y[tr],xv,y[va])
                        else:model.fit(x,y[tr])
                    pv=proba(model,xv,len(classes));score=f1_score(y[va],pv.argmax(1),labels=np.arange(len(classes)),average='macro',zero_division=0)
                    history.append(dict(trial=trial,val_macro_f1=score,warnings=[str(w.message) for w in caught]))
                    if score>best:best=score;chosen=model;chosen_trial=trial
                elapsed=time.perf_counter()-start
                pv=proba(chosen,xv,len(classes));t=temperature(pv,y[va]);tick=time.perf_counter();pt=proba(chosen,xt,len(classes));predict_seconds=time.perf_counter()-tick
                calibrated=scale(pt,t)
                reference=Graph(x,'combined',5,cfg['split_seed']);_,dv=reference.query(xv);_,dt=reference.query(xt)
                signals_val={'max_probability':scale(pv,t).max(1),'negative_entropy':(scale(pv,t)*np.log(np.clip(scale(pv,t),1e-12,1))).sum(1),'negative_distance':-dv}
                signals_test={'max_probability':calibrated.max(1),'negative_entropy':(calibrated*np.log(np.clip(calibrated,1e-12,1))).sum(1),'negative_distance':-dt}
                selective=[]
                for signal,sv in signals_val.items():
                    threshold=float(np.quantile(sv,.2));mask=signals_test[signal]>=threshold
                    curve,risk=risk_curve(y[te],calibrated,signals_test[signal])
                    selective.append(dict(signal=signal,threshold=threshold,coverage=float(mask.mean()),risk=float((calibrated[mask].argmax(1)!=y[te][mask]).mean()) if mask.any() else None,aurc=float(risk.mean())))
                    if seed==cfg['seeds'][0] and name=='GAT_combined':pd.DataFrame({'coverage':curve,'risk':risk}).to_csv(folder/f'risk_{signal}.csv',index=False)
                    pd.DataFrame([dict(label=c,total=int((y[te]==j).sum()),retained=int(((y[te]==j)&mask).sum())) for j,c in enumerate(classes)]).to_csv(folder/f'coverage_{signal}.csv',index=False)
                np.savez_compressed(folder/'predictions.npz',test_rows=te,val_rows=va,y_test=y[te],y_val=y[va],p_test=pt,p_val=pv,p_calibrated=calibrated,distance_test=dt,distance_val=dv,groups_test=exact[te] if protocol!='cluster' else cluster[te])
                bundle=dict(model=chosen,preprocessor=prep,classes=classes,temperature=t,train_rows=tr,config=cfg)
                # Save every grouped fit for reproducibility and inference, avoid random duplicates.
                if protocol!='random':joblib.dump(bundle,folder/'model.joblib',compress=3)
                if protocol!='random' and seed==cfg['seeds'][0] and name=='GAT_combined':
                    explanation=evaluate(chosen,xt,prep,te,exact[te] if protocol=='exact' else cluster[te],cfg,seed+fold)
                    pd.DataFrame(explanation).to_csv(folder/'explanations.csv',index=False)
                result=dict(protocol=protocol,fold=fold,seed=seed,model=name,train_n=len(tr),val_n=len(va),test_n=len(te),best_trial=chosen_trial,history=history,temperature=t,train_tune_seconds=elapsed,predict_seconds=predict_seconds,process_peak_working_set_mb=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss)/2**20,epochs=getattr(chosen,'best_epoch',None),raw=metrics(y[te],pt),calibrated=metrics(y[te],calibrated),selective=selective)
                temp=folder/'complete.tmp';temp.write_text(json.dumps(result,indent=2));temp.replace(folder/'complete.json')
                print(f'{protocol} fold={fold} seed={seed} {name}: F1={result["raw"]["macro_f1"]:.3f} ({elapsed:.1f}s)',flush=True)
    print('Finished requested experiments. Run python analyze.py next.',flush=True)

if __name__=='__main__':main()
