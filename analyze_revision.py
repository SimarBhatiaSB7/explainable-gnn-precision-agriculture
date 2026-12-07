"""Traceable V1/V2 comparisons and validation-only export selection."""
import json,shutil
from pathlib import Path
import numpy as np,pandas as pd,joblib,torch
torch.set_num_threads(2)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from soilcrop.metrics import metrics,group_bootstrap,risk_curve
from soilcrop.revision import FAMILIES,calibration_apply,select_calibration,acceptance_rule
from soilcrop.data import load

ROOT=Path('results_v2');FIG=ROOT/'figures';FIG.mkdir(parents=True,exist_ok=True)
def normal(p):p=p.astype(float);return p/p.sum(1,keepdims=True)

def main():
    records=[];paths={};classes=json.load(open(ROOT/'revision_config.json'))['classes'];groups=pd.read_csv('results/audit/groups.csv');df,y,_=load('data/crops.csv')
    for path in (ROOT/'runs').glob('*/*/complete.json'):
        r=json.load(open(path));d=np.load(path.parent/'predictions.npz');paths[(r['protocol'],r['fold'],r['seed'],r['model'])]=path.parent
        records.append(dict(protocol=r['protocol'],fold=r['fold'],seed=r['seed'],model=r['model'],epochs=r['epochs'],seconds=r['seconds'],chosen_trial=r['chosen_trial'],calibration=r['calibration']['method'],coverage=r['test_coverage'],retained_risk=r['test_retained_risk'],**{f'{stage}_{m}':v for stage,p in [('raw',d['p_test']),('calibrated',d['p_calibrated'])] for m,v in metrics(d['y_test'],normal(p)).items()}))
    assert len(records)==216,f'Expected 216 completed selected fits, found {len(records)}'
    runs=pd.DataFrame(records);runs.to_csv(ROOT/'metrics.csv',index=False)
    summary=runs.groupby(['protocol','model']).agg(accuracy=('raw_accuracy','mean'),macro_f1=('raw_macro_f1','mean'),calibrated_accuracy=('calibrated_accuracy','mean'),calibrated_macro_f1=('calibrated_macro_f1','mean'),nll=('raw_nll','mean'),calibrated_nll=('calibrated_nll','mean'),brier=('raw_brier','mean'),calibrated_brier=('calibrated_brier','mean'),ece=('calibrated_ece','mean'),seconds=('seconds','mean'),coverage=('coverage','mean')).reset_index();summary.to_csv(ROOT/'summary.csv',index=False)
    old=pd.read_csv('results/summary.csv');combined=pd.concat([old.assign(version='V1').rename(columns={'nll_calibrated':'calibrated_nll','brier_calibrated':'calibrated_brier'})[['protocol','model','accuracy','macro_f1','version']],summary.assign(version='V2')[['protocol','model','accuracy','macro_f1','version']]])
    combined.to_csv(ROOT/'comparison.csv',index=False)
    fig,ax=plt.subplots(figsize=(10,3.1));ax.axis('off')
    boxes=[(.13,.78,'Soil and climate inputs'),(.48,.78,'Training fitted robust transform'),(.83,.78,'Local feature encoder'),(.13,.23,'Training reference features'),(.48,.23,'Balanced kNN references'),(.83,.23,'Dynamic attention and gate')]
    for xx,yy,label in boxes:ax.text(xx,yy,label,ha='center',va='center',fontsize=9,bbox=dict(boxstyle='round,pad=.6',facecolor='#eef3f7',edgecolor='#36556a'))
    for start,end in [((.26,.78),(.32,.78)),((.65,.78),(.7,.78)),((.28,.23),(.34,.23)),((.62,.23),(.68,.23)),((.83,.64),(.83,.38))]:ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='->',color='#36556a'))
    ax.text(.99,.5,'Crop probabilities\nCalibration\nAbstention',ha='center',va='center',fontsize=8)
    fig.tight_layout();fig.savefig(FIG/'architecture.png',dpi=160);plt.close(fig)
    comparisons=[];oof={}
    for protocol in ['exact','cluster']:
        for name in FAMILIES+['OriginalGAT']:
            arrays=[]
            for seed in [42,43,44]:
                parts=[]
                for fold in range(4):
                    folder=Path('results/runs')/f'{protocol}_{fold}'/f'GAT_combined_{seed}' if name=='OriginalGAT' else paths[(protocol,fold,seed,name)]
                    parts.append(dict(np.load(folder/'predictions.npz')))
                order=np.argsort(np.concatenate([d['test_rows'] for d in parts]));arrays.append(normal(np.concatenate([d['p_test'] for d in parts])[order]))
            oof[(protocol,name)]=np.stack(arrays)
        g=groups['exact' if protocol=='exact' else 'cluster'].to_numpy()
        for cmp in ['OriginalGAT','LocalMLP','HistGBV2','RandomResidualGATv2','PlainGATv2']:
            result=group_bootstrap(y,oof[(protocol,'ResidualGATv2')],oof[(protocol,cmp)],g,2000,20261028);comparisons.append(dict(protocol=protocol,comparator=cmp,exploratory=True,**result))
    pd.DataFrame(comparisons).to_csv(ROOT/'paired_comparisons.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4.8));names=['GAT_combined','LocalMLP','ResidualGATv2','PlainGATv2','RandomResidualGATv2','HistGBV2','ExtraTreesV2']
    for ax,metric in zip(axes,['accuracy','macro_f1']):
        z=combined.query('protocol == "exact" and model in @names').set_index('model')[metric].reindex(names);ax.barh(z.index,z.values,color=['#a4a4a4']+['#335f7a']*6);ax.set_xlabel(metric.replace('_',' '));ax.invert_yaxis()
    fig.tight_layout();fig.savefig(FIG/'comparison.png',dpi=160);plt.close(fig)
    # Export a single fold bundle based exclusively on that fold's validation score.
    choices=[]
    for name in FAMILIES:
        folder=paths[('exact',0,42,name)];r=json.load(open(folder/'complete.json'));choices.append((max(t['validation_macro_f1'] for t in r['trials']),name,folder))
    score,name,folder=max(choices,key=lambda v:v[0]);deployment=ROOT/'deployment';deployment.mkdir(exist_ok=True);shutil.copy2(folder/'model.joblib',deployment/'model.joblib');(deployment/'selection.json').write_text(json.dumps(dict(model=name,source=str(folder),validation_macro_f1=score,selection='Best validation macro-F1 across families in exact fold 0 seed 42. No test score used. Fold model, not all-data model.'),indent=2))
    # Explanation audit for revised residual model using independent donors and fixed edges.
    ex=[]
    for fold in range(4):
        folder=paths[('exact',fold,42,'ResidualGATv2')];bundle=joblib.load(folder/'model.joblib');d=np.load(folder/'predictions.npz');rows=d['test_rows'];x=bundle['preprocessor'].transform(df.iloc[rows]);model=bundle['model'];model.net.eval();rng=np.random.default_rng(42+fold)
        original_ids=pd.read_csv(Path('results/runs')/f'exact_{fold}'/'GAT_combined_42/explanations.csv').row_id.unique()
        for i in [int(np.flatnonzero(rows==row)[0]) for row in original_ids]:
            q=torch.tensor(x[i:i+1],requires_grad=True);ids,dist=model.graph.query(q.detach().numpy());pred=model.net(q,model.x,ids,dist).softmax(1);target=int(pred.argmax(1));base=float(pred[0,target].detach());grad=torch.autograd.grad(pred[0,target],q)[0].detach().numpy()[0];blocks=bundle['preprocessor'].blocks
            rank=np.argsort(-np.array([abs((grad*x[i])[b].sum()) for b in blocks]));donors=model.x.numpy()[rng.integers(0,len(model.x),12)]
            for method,order in [('gradient_input',rank),('random',rng.permutation(len(blocks)))]:
                for fraction in [0,.25,.5,.75,1]:
                    cols=[v for b in order[:round(fraction*len(blocks))] for v in blocks[b]];deletion=np.repeat(x[i:i+1],12,axis=0);deletion[:,cols]=donors[:,cols];insertion=donors.copy();insertion[:,cols]=x[i,cols]
                    with torch.no_grad():
                        dp=model.net(torch.tensor(deletion),model.x,ids.expand(12,-1),dist.expand(12,-1)).softmax(1)[:,target].mean().item();ip=model.net(torch.tensor(insertion),model.x,ids.expand(12,-1),dist.expand(12,-1)).softmax(1)[:,target].mean().item()
                    ex.append(dict(fold=fold,row_id=int(rows[i]),method=method,fraction=fraction,comprehensiveness=base-dp,sufficiency_gap=base-ip))
    pd.DataFrame(ex).to_csv(ROOT/'explanations.csv',index=False)
    ensemble=[];curves=[]
    for protocol in ['exact','cluster']:
        for fold in range(4):
            folders=[paths[(protocol,fold,s,'ResidualGATv2')] for s in [42,43,44]];parts=[dict(np.load(f/'predictions.npz')) for f in folders];b=joblib.load(folders[0]/'model.joblib');pv=np.stack([normal(d['p_val']) for d in parts]);pt=np.stack([normal(d['p_test']) for d in parts]);vg=groups[protocol].to_numpy()[parts[0]['val_rows']];cal=select_calibration(pv.mean(0),parts[0]['y_val'],vg,b['prior']);pc=calibration_apply(pt.mean(0),cal['method'],b['prior'],cal['temperature'])
            ensemble.append(dict(protocol=protocol,fold=fold,calibration=cal['method'],**metrics(parts[0]['y_test'],normal(pc))))
            ent=lambda p:-(p*np.log(np.clip(p,1e-12,1))).sum(-1)
            signals=dict(probability=pc.max(1),entropy=-ent(pc),distance=-parts[0]['distance_test'],disagreement=-(ent(pt.mean(0))-ent(pt).mean(0)))
            for signal,score in signals.items():
                cv,risk=risk_curve(parts[0]['y_test'],pc,score)
                for level in np.linspace(.05,1,40):curves.append(dict(protocol=protocol,fold=fold,signal=signal,coverage=level,risk=float(risk[min(len(risk)-1,int(np.ceil(level*len(risk)))-1)])))
    pd.DataFrame(ensemble).to_csv(ROOT/'ensemble_metrics.csv',index=False);curves=pd.DataFrame(curves);curves.to_csv(ROOT/'risk_coverage.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,protocol in zip(axes,['exact','cluster']):
        for signal,s in curves[curves.protocol==protocol].groupby('signal'):
            z=s.groupby('coverage').risk.mean();ax.plot(z.index,z,label=signal)
        ax.set_title(protocol);ax.set_xlabel('Coverage');ax.set_ylim(0,1)
    axes[0].set_ylabel('Retained error');axes[1].legend();fig.tight_layout();fig.savefig(FIG/'risk_coverage.png',dpi=160);plt.close(fig)
    diagnosis=pd.read_csv(ROOT/'diagnostics.csv').groupby('protocol').mean(numeric_only=True);diagnosis.to_csv(ROOT/'diagnostic_summary.csv')
    print(summary.to_string(index=False));print(pd.DataFrame(comparisons).to_string(index=False));print('Validation-selected export:',name)

if __name__=='__main__':main()
