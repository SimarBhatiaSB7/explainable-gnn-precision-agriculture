"""Predict a CSV using a saved fold model. Never treats labels as features."""
import argparse,json
from pathlib import Path
import joblib,numpy as np,pandas as pd
from soilcrop.models import proba
from soilcrop.metrics import scale

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--input',required=True);p.add_argument('--output',default='predictions.csv');a=p.parse_args()
    b=joblib.load(a.model);df=pd.read_csv(a.input);x=b['preprocessor'].transform(df);pr=scale(proba(b['model'],x,len(b['classes'])),b['temperature'])
    top=np.argsort(-pr,axis=1)[:,:3];out=pd.DataFrame({'prediction':[b['classes'][i] for i in top[:,0]],'confidence':pr.max(1),'entropy':-(pr*np.log(np.clip(pr,1e-12,1))).sum(1)})
    for j in range(3):out[f'top{j+1}']=[b['classes'][i] for i in top[:,j]];out[f'p{j+1}']=pr[np.arange(len(pr)),top[:,j]]
    meta_path=Path(a.model).parent/'complete.json'
    if meta_path.exists():
        meta=json.loads(meta_path.read_text());threshold=next(v['threshold'] for v in meta['selective'] if v['signal']=='max_probability')
        out['accepted_at_validation_threshold']=out.confidence>=threshold
    # Lightweight marginal explanation, never a causal recommendation.
    if hasattr(b['model'],'x'):
        rng=np.random.default_rng(42);donors=b['model'].x.numpy();donors=donors[rng.integers(0,len(donors),12)]
        rationales=[]
        for row,original in enumerate(x):
            effects=[];target=int(top[row,0])
            for name,block in zip(b['preprocessor'].block_names,b['preprocessor'].blocks):
                z=np.repeat(original[None],len(donors),axis=0);z[:,block]=donors[:,block]
                effects.append((name,float(pr[row,target]-scale(proba(b['model'],z,len(b['classes'])),b['temperature'])[:,target].mean())))
            rationales.append(json.dumps(sorted(effects,key=lambda a:abs(a[1]),reverse=True)[:3]))
        out['top_marginal_feature_effects']=rationales
    out.to_csv(a.output,index=False);print(a.output)
if __name__=='__main__':main()
