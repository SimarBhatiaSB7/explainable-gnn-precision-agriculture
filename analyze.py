"""Aggregate raw outputs, bootstrap paired comparisons, create report figures."""
import json
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,f1_score
from soilcrop.metrics import metrics,group_bootstrap,temperature,scale,risk_curve

ROOT=Path('results');FIG=ROOT/'figures';FIG.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})

def main():
    cfg=json.loads((ROOT/'run_config.json').read_text());classes=cfg['classes'];config=cfg['config']
    records=[];paths={}
    for path in sorted((ROOT/'runs').glob('*/*/complete.json')):
        r=json.loads(path.read_text());records.append({k:v for k,v in r.items() if k not in ['raw','calibrated','history','selective']}|{f'{stage}_{m}':v for stage in ['raw','calibrated'] for m,v in r[stage].items()})
        paths[(r['protocol'],r['fold'],r['seed'],r['model'])]=path.parent
    runs=pd.DataFrame(records);runs.to_csv(ROOT/'metrics_all_runs.csv',index=False)
    # An auditable workflow figure, independent of prediction scores.
    fig,ax=plt.subplots(figsize=(9,3));ax.axis('off')
    labels=['Data and group audit','Train only preprocessing','Tabular and graph models','Held out group evaluation','Explanations and calibration','Results and limitations']
    points=[(.15,.72),(.5,.72),(.85,.72),(.85,.2),(.5,.2),(.15,.2)]
    for label,(xx,yy) in zip(labels,points):ax.text(xx,yy,label,ha='center',va='center',wrap=True,bbox=dict(boxstyle='round,pad=.6',facecolor='#edf2f5',edgecolor='#496579'),fontsize=9)
    for (x1,y1),(x2,y2) in zip(points[:-1],points[1:]):ax.annotate('',xy=(x2-(.13 if x2>x1 else -.13 if x2<x1 else 0),y2+(.14 if y2<y1 else 0)),xytext=(x1+(.13 if x2>x1 else -.13 if x2<x1 else 0),y1-(.14 if y2<y1 else 0)),arrowprops=dict(arrowstyle='->',color='#496579'))
    fig.tight_layout();fig.savefig(FIG/'workflow.png');plt.close(fig)
    summary=runs.groupby(['protocol','model']).agg(macro_f1=('raw_macro_f1','mean'),f1_sd=('raw_macro_f1','std'),accuracy=('raw_accuracy','mean'),balanced_accuracy=('raw_balanced_accuracy','mean'),nll=('raw_nll','mean'),nll_calibrated=('calibrated_nll','mean'),brier=('raw_brier','mean'),brier_calibrated=('calibrated_brier','mean'),ece=('raw_ece','mean'),ece_calibrated=('calibrated_ece','mean'),train_seconds=('train_tune_seconds','mean'),inference_seconds=('predict_seconds','mean'),process_peak_mb=('process_peak_working_set_mb','max'),runs=('fold','count')).reset_index()
    summary.to_csv(ROOT/'summary.csv',index=False)
    # Class support table and chart.
    groups=pd.read_csv(ROOT/'audit/groups.csv');table=pd.crosstab(groups.exact,groups.label).reindex(columns=classes)
    fig,ax=plt.subplots(figsize=(9,4.5));im=ax.imshow(np.log1p(table),aspect='auto',cmap='Blues');ax.set_xticks(range(len(classes)),classes,rotation=45,ha='right');ax.set_yticks(range(len(table)),table.index);ax.set_ylabel('Exact climate signature group');fig.colorbar(im,ax=ax,label='log(1 + record count)');fig.tight_layout();fig.savefig(FIG/'group_crop.png');plt.close(fig)
    order=summary[summary.protocol=='exact'].sort_values('macro_f1').model
    fig,ax=plt.subplots(figsize=(9,5));z=summary.pivot(index='model',columns='protocol',values='macro_f1').reindex(order);z.plot.barh(ax=ax,width=.8,color=['#6f91b5','#234e70','#c89b52']);ax.set_xlabel('Macro F1 across all 12 labels');ax.set_ylabel('');ax.legend(title='Evaluation');fig.tight_layout();fig.savefig(FIG/'model_comparison.png');plt.close(fig)
    # Pooled OOF predictions have each row exactly once per grouping protocol.
    bootstrap=[];oof={};classrows=[];conditions=[]
    for protocol in ['exact','cluster']:
        for name in sorted(runs.model.unique()):
            ps=[];pcs=[]
            for seed in config['seeds']:
                parts=[]
                for fold in range(config['folds']):
                    key=(protocol,fold,seed,name)
                    if key not in paths:break
                    parts.append(dict(np.load(paths[key]/'predictions.npz')))
                if len(parts)!=config['folds']:continue
                ids=np.concatenate([p['test_rows'] for p in parts]);order=np.argsort(ids)
                assert np.array_equal(ids[order],np.arange(len(groups)))
                y=np.concatenate([p['y_test'] for p in parts])[order];g=np.concatenate([p['groups_test'] for p in parts])[order]
                ps.append(np.concatenate([p['p_test'] for p in parts])[order]);pcs.append(np.concatenate([p['p_calibrated'] for p in parts])[order])
            if len(ps)!=len(config['seeds']):continue
            oof[(protocol,name)]=(y,np.stack(ps),g,np.stack(pcs))
            avg=np.mean(ps,axis=0);pr,re,f,s=precision_recall_fscore_support(y,avg.argmax(1),labels=np.arange(len(classes)),zero_division=0)
            classrows.extend(dict(protocol=protocol,model=name,label=c,precision=p,recall=r,f1=ff,support=int(ss)) for c,p,r,ff,ss in zip(classes,pr,re,f,s))
        primary=oof[(protocol,'GAT_combined')]
        for comparator in ['HistGB','GAT_random','GAT_self','MLP','kNN']:
            if (protocol,comparator) not in oof:continue
            y,pa,g,_=primary;pb=oof[(protocol,comparator)][1]
            result=group_bootstrap(y,pa,pb,g,config['bootstrap_repetitions'],config['split_seed'])
            result.update(protocol=protocol,graph='GAT_combined',comparator=comparator,confirmatory=protocol=='exact' and comparator=='HistGB')
            result['statistical_improvement']=bool(result['ci_low']>0);result['practical_improvement']=bool(result['ci_low']>0 and result['difference']>=config['minimum_practical_gain'])
            bootstrap.append(result)
    pd.DataFrame(bootstrap).to_csv(ROOT/'bootstrap_comparisons.csv',index=False);pd.DataFrame(classrows).to_csv(ROOT/'per_class_metrics.csv',index=False)
    y,p,g,pc=oof[('exact','GAT_combined')];pred=p.mean(0).argmax(1);cm=confusion_matrix(y,pred,labels=np.arange(len(classes)),normalize='true')
    fig,ax=plt.subplots(figsize=(8,6));im=ax.imshow(cm,vmin=0,vmax=1,cmap='Blues');ax.set_xticks(range(len(classes)),classes,rotation=50,ha='right');ax.set_yticks(range(len(classes)),classes);ax.set_xlabel('Predicted crop');ax.set_ylabel('Recorded crop');fig.colorbar(im,ax=ax,label='Within-class proportion');fig.tight_layout();fig.savefig(FIG/'confusion.png');plt.close(fig)
    # Compare uncertainty signals on a separately calibrated across-seed ensemble per fold.
    selective=[];riskplots=[];coverage=[];calibration=[]
    training_support=pd.read_csv(ROOT/'split_class_coverage.csv')
    for protocol in ['exact','cluster']:
        for fold in range(config['folds']):
            parts=[dict(np.load(paths[(protocol,fold,seed,'GAT_combined')]/'predictions.npz')) for seed in config['seeds']]
            pv=np.stack([d['p_val'] for d in parts]);pt=np.stack([d['p_test'] for d in parts]);yv=parts[0]['y_val'];yt=parts[0]['y_test']
            t=temperature(pv.mean(0),yv);pvc=scale(pv.mean(0),t);ptc=scale(pt.mean(0),t)
            ent=lambda p:-(p*np.log(np.clip(p,1e-12,1))).sum(-1)
            vs={'max_probability':pvc.max(1),'negative_entropy':-ent(pvc),'negative_distance':-parts[0]['distance_val'],'negative_disagreement':-np.maximum(0,ent(pv.mean(0))-ent(pv).mean(0))}
            ts={'max_probability':ptc.max(1),'negative_entropy':-ent(ptc),'negative_distance':-parts[0]['distance_test'],'negative_disagreement':-np.maximum(0,ent(pt.mean(0))-ent(pt).mean(0))}
            calibration.append(dict(protocol=protocol,fold=fold,temperature=t,**{f'{k}_{m}':v for k,pp in [('raw',pt.mean(0)),('calibrated',ptc)] for m,v in metrics(yt,pp).items()}))
            for signal in vs:
                threshold=float(np.quantile(vs[signal],.2));accept=ts[signal]>=threshold;c,r=risk_curve(yt,ptc,ts[signal]);full=float((ptc.argmax(1)!=yt).mean())
                selective.append(dict(protocol=protocol,fold=fold,signal=signal,coverage=float(accept.mean()),risk=float((ptc.argmax(1)[accept]!=yt[accept]).mean()) if accept.any() else np.nan,full_risk=full,aurc=float(r.mean()),threshold=threshold))
                coverage.extend(dict(protocol=protocol,fold=fold,signal=signal,label=label,total=int((yt==j).sum()),retained=int(((yt==j)&accept).sum())) for j,label in enumerate(classes))
                for cv in np.linspace(.05,1,40):riskplots.append(dict(protocol=protocol,fold=fold,signal=signal,coverage=cv,risk=float(r[min(len(r)-1,int(np.ceil(cv*len(r)))-1)])))
            dist=parts[0]['distance_test'];err=ptc.argmax(1)!=yt
            support=training_support.query("protocol == @protocol and fold == @fold and role == 'train'").set_index('label')['count'].reindex(classes,fill_value=0).to_numpy()
            for group in np.unique(parts[0]['groups_test']):
                mask=parts[0]['groups_test']==group
                conditions.append(dict(protocol=protocol,fold=fold,group=int(group),size=int(mask.sum()),mean_neighbour_distance=float(dist[mask].mean()),mean_training_label_support=float(support[yt[mask]].mean()),error_rate=float(err[mask].mean())))
    pd.DataFrame(selective).to_csv(ROOT/'selective_ensemble.csv',index=False);pd.DataFrame(coverage).to_csv(ROOT/'selective_per_class.csv',index=False);pd.DataFrame(calibration).to_csv(ROOT/'ensemble_calibration.csv',index=False);pd.DataFrame(conditions).to_csv(ROOT/'group_conditions.csv',index=False)
    curves=pd.DataFrame(riskplots);fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,protocol in zip(axes,['exact','cluster']):
        for signal,sub in curves[curves.protocol==protocol].groupby('signal'):
            zz=sub.groupby('coverage').risk.mean();ax.plot(zz.index,zz.values,label=signal.replace('negative_',''))
        ax.set_title(protocol.capitalize()+' groups');ax.set_xlabel('Coverage');ax.set_ylim(0,1)
    axes[0].set_ylabel('Classification error among retained predictions');axes[1].legend(fontsize=8);fig.tight_layout();fig.savefig(FIG/'risk_coverage.png');plt.close(fig)
    # Reliability: calibrated OOF probabilities from independently fitted fold temperatures.
    fig,ax=plt.subplots(figsize=(6,4))
    for title,probs in [('Raw',p.mean(0)),('Scaled',pc.mean(0))]:
        conf=probs.max(1);correct=probs.argmax(1)==y;xx=[];yy=[]
        for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
            mask=(conf>lo)&(conf<=hi)
            if mask.any():xx.append(conf[mask].mean());yy.append(correct[mask].mean())
        ax.plot(xx,yy,'o-',label=title)
    ax.plot([0,1],[0,1],'--',color='gray');ax.set_xlabel('Mean predicted confidence');ax.set_ylabel('Observed accuracy');ax.legend();fig.tight_layout();fig.savefig(FIG/'reliability.png');plt.close(fig)
    exps=[pd.read_csv(path) for path in (ROOT/'runs').glob('*/*/explanations.csv')];ex=pd.concat(exps,keys=[p.parent.parent.name for p in (ROOT/'runs').glob('*/*/explanations.csv')],names=['partition']).reset_index(level=0)
    ex.to_csv(ROOT/'explanations_all.csv',index=False)
    exs=ex.groupby(['kind','method','fraction'])[['comprehensiveness','sufficiency_gap','deletion_probability','insertion_probability']].mean().reset_index();exs.to_csv(ROOT/'explanation_summary.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for row,kind in enumerate(['feature','edge']):
        for method,sub in exs[exs.kind==kind].groupby('method'):
            axes[row,0].plot(sub.fraction,sub.deletion_probability,'o-',label=method);axes[row,1].plot(sub.fraction,sub.insertion_probability,'o-',label=method)
        for col,title in enumerate(['Deletion','Insertion']):axes[row,col].set_title(f'{kind.capitalize()} {title.lower()}');axes[row,col].set_xlabel('Fraction of ranked blocks');axes[row,col].set_ylabel('Original target probability');axes[row,col].legend(fontsize=8)
    fig.tight_layout();fig.savefig(FIG/'explanation_curves.png');plt.close(fig)
    print(summary[['protocol','model','macro_f1','accuracy']].to_string(index=False));print(pd.DataFrame(bootstrap).to_string(index=False))
if __name__=='__main__':main()
