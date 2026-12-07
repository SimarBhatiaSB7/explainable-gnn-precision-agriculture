"""Post-hoc V1 diagnostics; no model or split mutation."""
import json
from pathlib import Path
import numpy as np,pandas as pd,joblib,torch
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import accuracy_score,f1_score
from soilcrop.data import load,Prep
from soilcrop.models import Graph

out=Path('results_v2');out.mkdir(exist_ok=True)
df,y,classes=load('data/crops.csv');groups=pd.read_csv('results/audit/groups.csv');splits=json.load(open('results/splits.json'));rows=[]
for s in splits:
    tr,va,te=[np.array(s[k]) for k in ['train','val','test']];prep=Prep().fit(df.iloc[tr]);x=prep.transform(df.iloc[tr]);xt=prep.transform(df.iloc[te]);prior=np.bincount(y[tr],minlength=12)/len(tr)
    record=dict(protocol=s['protocol'],fold=s['fold'],train_n=len(tr),val_n=len(va),test_n=len(te),label_js_train_test=float(jensenshannon(prior,np.bincount(y[te],minlength=12)/len(te))),fraction_test_values_outside_train_range=float(((xt<x.min(0))|(xt>x.max(0))).mean()))
    for kind in ['soil','climate','combined']:
        graph=Graph(x,kind,5,42);src,dst=graph.src.numpy(),graph.dst.numpy();m=src!=dst
        record[kind+'_edge_homophily']=float((y[tr][src[m]]==y[tr][dst[m]]).mean())
        record[kind+'_same_climate_fraction']=float((groups.exact.to_numpy()[tr][src[m]]==groups.exact.to_numpy()[tr][dst[m]]).mean())
        record[kind+'_chance_homophily']=float(np.square(prior).sum())
    if s['protocol']!='random':
        b=joblib.load(Path('results/runs')/f'{s["protocol"]}_{s["fold"]}'/'GAT_combined_42/model.joblib');net=b['model'].net;net.eval();model=b['model'];
        with torch.no_grad():
            p=net(model.x,model.g).softmax(1).numpy();idx=model.g.nn.kneighbors(x[:,model.g.cols],n_neighbors=model.g.k+1,return_distance=False);idx=np.stack([[j for j in row if j!=i][:model.g.k] for i,row in enumerate(idx)]);q=net.query(model.x,model.x,torch.tensor(idx),model.g.degree).softmax(1).numpy()
        record.update(symmetric_training_accuracy=float(accuracy_score(y[tr],p.argmax(1))),fixed_k_training_accuracy=float(accuracy_score(y[tr],q.argmax(1))),operator_probability_l1=float(np.abs(p-q).sum(1).mean()))
    rows.append(record)
pd.DataFrame(rows).to_csv(out/'diagnostics.csv',index=False)
amb=df.groupby(list(df.columns[:-1]),dropna=False).label.nunique()
summary=dict(identical_feature_vectors_with_conflicting_labels=int((amb>1).sum()),records=len(df),exact_climate_groups=int(groups.exact.nunique()),interpretation='Diagnostics are post hoc and do not prove causal reasons for GAT failure.')
(out/'diagnosis.json').write_text(json.dumps(summary,indent=2));print(pd.DataFrame(rows).groupby('protocol').mean(numeric_only=True).to_string())
