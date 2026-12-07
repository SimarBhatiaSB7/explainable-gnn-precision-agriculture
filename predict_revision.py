"""V2 probabilities and explicit abstention using validation-selected bundles."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd,joblib
import torch
torch.set_num_threads(2)
from soilcrop.revision import aligned,calibration_apply

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',default='results_v2/deployment/model.joblib');p.add_argument('--input',default='examples/prediction_input.csv');p.add_argument('--output',default='output/v2/predictions.csv');p.add_argument('--explain',action='store_true');a=p.parse_args();bundle=joblib.load(a.model)
    x=bundle['preprocessor'].transform(pd.read_csv(a.input));prior=bundle['prior'];cal=bundle['calibration'];probs=calibration_apply(aligned(bundle['model'],x,len(bundle['classes'])),cal['method'],prior,cal['temperature']);probs=probs/probs.sum(1,keepdims=True);_,dist=bundle['support_model'].query(x);dist=dist.mean(1).numpy();rule=bundle['acceptance_rule'];threshold=rule['confidence_threshold']
    accepted=np.zeros(len(x),bool) if threshold is None else (probs.max(1)>=threshold)&(dist<=rule['distance_threshold']);rank=np.argsort(-probs,axis=1)[:,:3]
    out=pd.DataFrame(dict(prediction=[bundle['classes'][i] for i in rank[:,0]],confidence=probs.max(1),entropy=-(probs*np.log(np.clip(probs,1e-12,1))).sum(1),accepted=accepted,reference_distance=dist,calibration_method=cal['method']))
    out['status']=['accepted_by_validation_heuristic' if v else ('abstain_insufficient_validation_reliability' if threshold is None else 'abstain_uncertain_or_outside_reference_support') for v in accepted]
    for j in range(3):out[f'top{j+1}']=[bundle['classes'][i] for i in rank[:,j]];out[f'p{j+1}']=probs[np.arange(len(x)),rank[:,j]]
    if a.explain and hasattr(bundle['model'],'x'):
        model=bundle['model'];model.net.eval();rng=np.random.default_rng(42);donors=model.x.numpy()[rng.integers(0,len(model.x),12)];explanations=[]
        for i,row in enumerate(x):
            ids,dd=model.graph.query(row[None]);effects=[]
            for name,block in zip(bundle['preprocessor'].block_names,bundle['preprocessor'].blocks):
                z=np.repeat(row[None],12,axis=0);z[:,block]=donors[:,block]
                with torch.no_grad():pp=model.net(torch.tensor(z),model.x,ids.expand(12,-1),dd.expand(12,-1)).softmax(1).numpy()
                pp=calibration_apply(pp,cal['method'],prior,cal['temperature']);effects.append((name,float(probs[i,rank[i,0]]-pp[:,rank[i,0]].mean())))
            explanations.append(json.dumps(sorted(effects,key=lambda pair:abs(pair[1]),reverse=True)[:3]))
        out['top_marginal_feature_effects_fixed_graph']=explanations
    out['warning']='Research prediction of recorded labels; not a validated planting recommendation.';Path(a.output).parent.mkdir(exist_ok=True,parents=True);out.to_csv(a.output,index=False);print(out.to_string(index=False));print('Saved',a.output)
if __name__=='__main__':main()
