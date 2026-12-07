"""Recompute the fixed explanation experiment with independent ranking/evaluation donors."""
import json
from pathlib import Path
import joblib,numpy as np,pandas as pd
from soilcrop.data import load
from soilcrop.explain import evaluate

def main():
    cfg=json.loads(Path('config.json').read_text());out=Path(cfg['output']);df,y,classes=load(cfg['data']);groups=pd.read_csv(out/'audit/groups.csv')
    for protocol in ['exact','cluster']:
        for fold in range(cfg['folds']):
            folder=out/'runs'/f'{protocol}_{fold}'/'GAT_combined_42';b=joblib.load(folder/'model.joblib');d=np.load(folder/'predictions.npz');ids=d['test_rows'];x=b['preprocessor'].transform(df.iloc[ids])
            rows=evaluate(b['model'],x,b['preprocessor'],ids,groups[protocol].to_numpy()[ids],cfg,42+fold)
            pd.DataFrame(rows).to_csv(folder/'explanations.csv',index=False)
            print(protocol,fold,len(rows),'interventions',flush=True)
if __name__=='__main__':main()
