"""Exploratory revision: consistent neighbours, residual dynamic attention and cautious calibration."""
import copy
import numpy as np
import torch
from torch import nn
from scipy.special import softmax
from scipy.optimize import minimize_scalar
from sklearn.preprocessing import RobustScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from soilcrop.data import Prep,SOIL,CLIMATE
from soilcrop.metrics import metrics,scale

FAMILIES=['LocalMLP','ResidualGATv2','PlainGATv2','RandomResidualGATv2','ExtraTreesV2','HistGBV2']
CANDIDATES=[dict(k=5,climate_weight=0.,loss_power=0.,lr=.003,dropout=.15),dict(k=10,climate_weight=.25,loss_power=0.,lr=.001,dropout=.2),dict(k=5,climate_weight=.25,loss_power=.25,lr=.003,dropout=.15),dict(k=10,climate_weight=1.,loss_power=.25,lr=.001,dropout=.2)]

class RobustPrep(Prep):
    def numeric(self,df):
        z=df[SOIL+CLIMATE].to_numpy(dtype=float).copy();z[:,1:6]=np.sign(z[:,1:6])*np.log1p(np.abs(z[:,1:6]));return z
    def fit(self,df):
        super().fit(df);self.scaler=RobustScaler(quantile_range=(10,90)).fit(self.imputer.fit_transform(self.numeric(df)));return self
    def transform(self,df):
        z=self.imputer.transform(self.numeric(df));num=np.clip(self.scaler.transform(z),-8,8)
        return np.concatenate([num,self.encoder.transform(df[['Soilcolor']].map(__import__('soilcrop.data',fromlist=['colour']).colour))],axis=1).astype('float32')

class ReferenceGraph:
    def __init__(self,x,candidate,random=False,seed=42):
        self.x=x;self.k=min(candidate['k'],len(x)-1);self.random=random;self.seed=seed
        self.weights=np.ones(x.shape[1],dtype='float32');self.weights[6:27]=candidate['climate_weight']/np.sqrt(21);soil=list(range(6))+list(range(27,x.shape[1]));self.weights[soil]=1/np.sqrt(len(soil))
        self.nn=NearestNeighbors().fit(x*self.weights)
        self.ids,self.distance=self.query(x,training=True)
    def query(self,x,training=False):
        if self.random:
            # Per-observation stable randomness makes batched and single queries identical.
            import hashlib
            ids=[]
            for i,row in enumerate(x):
                code=int.from_bytes(hashlib.sha256(row.tobytes()).digest()[:4],'little')^self.seed;rng=np.random.default_rng(code)
                pool=np.delete(np.arange(len(self.x)),i) if training else np.arange(len(self.x));ids.append(rng.choice(pool,self.k,replace=False))
            ids=np.array(ids);dist=np.linalg.norm((self.x[ids]-x[:,None])*self.weights,axis=-1)
        else:
            dist,ids=self.nn.kneighbors(x*self.weights,n_neighbors=self.k+int(training))
            if training:
                pairs=[[(j,d) for j,d in zip(js,ds) if j!=i][:self.k] for i,(js,ds) in enumerate(zip(ids,dist))];ids=np.array([[p[0] for p in row] for row in pairs]);dist=np.array([[p[1] for p in row] for row in pairs])
        return torch.tensor(ids),torch.tensor(dist,dtype=torch.float32)

class ResidualAttention(nn.Module):
    def __init__(self,d,c,mode,dropout):
        super().__init__();self.mode=mode;self.h=48;self.heads=4;self.head_dim=12
        self.encoder=nn.Sequential(nn.Linear(d,48),nn.LayerNorm(48),nn.GELU(),nn.Dropout(dropout),nn.Linear(48,48),nn.GELU())
        self.q=nn.Linear(48,48,bias=False);self.k=nn.Linear(48,48,bias=False);self.v=nn.Linear(48,48,bias=False);self.a=nn.Parameter(torch.empty(4,12));nn.init.xavier_uniform_(self.a)
        self.gate=nn.Linear(97,1);nn.init.zeros_(self.gate.weight);nn.init.constant_(self.gate.bias,-2)
        self.norm=nn.LayerNorm(48);self.head=nn.Sequential(nn.Dropout(dropout),nn.Linear(48,c))
    def forward(self,q,reference,ids,dist,edge_mask=None):
        local=self.encoder(q)
        if self.mode=='LocalMLP':return self.head(self.norm(local))
        keys=self.encoder(reference);qk=self.q(local).reshape(-1,4,12);kk=self.k(keys)[ids].reshape(len(q),ids.shape[1],4,12)
        score=(torch.nn.functional.leaky_relu(qk[:,None]+kk,.2)*self.a).sum(-1)
        score=score-dist[:,:,None] # distance penalty in balanced transformed space
        if edge_mask is not None:score=score+torch.log(edge_mask.clamp_min(1e-12))[:,:,None]
        att=score.softmax(1);value=self.v(keys)[ids].reshape(len(q),ids.shape[1],4,12);msg=(att[:,:,:,None]*value).sum(1).flatten(1)
        if self.mode=='PlainGATv2':h=msg
        else:h=local+torch.sigmoid(self.gate(torch.cat([local,msg,dist.mean(1,keepdim=True)],1)))*msg
        return self.head(self.norm(h))

class RevisionNeural:
    def __init__(self,name,c,candidate,seed,epochs=160):self.name=name;self.c=c;self.candidate=candidate;self.seed=seed;self.epochs=epochs
    def fit(self,x,y,xv,yv):
        torch.manual_seed(self.seed);np.random.seed(self.seed);self.x=torch.tensor(x)
        self.graph=ReferenceGraph(x,self.candidate,random=self.name=='RandomResidualGATv2')
        self.net=ResidualAttention(x.shape[1],self.c,self.name,self.candidate['dropout']);opt=torch.optim.AdamW(self.net.parameters(),lr=self.candidate['lr'],weight_decay=.002)
        counts=np.bincount(y,minlength=self.c);w=np.maximum(counts,1.)**(-self.candidate['loss_power']);w=w/w.mean();loss=nn.CrossEntropyLoss(weight=torch.tensor(w,dtype=torch.float32));yt=torch.tensor(y);best=-1;wait=0;self.trace=[]
        ids,dist=self.graph.ids,self.graph.distance
        for ep in range(self.epochs):
            self.net.train();opt.zero_grad();z=self.net(self.x,self.x,ids,dist);l=loss(z,yt);l.backward();torch.nn.utils.clip_grad_norm_(self.net.parameters(),5);opt.step()
            if (ep+1)%5==0:
                p=self.predict_proba(xv);f=f1_score(yv,p.argmax(1),labels=np.arange(self.c),average='macro',zero_division=0);self.trace.append(dict(epoch=ep+1,loss=float(l.detach()),validation_f1=float(f)))
                if ep+1>=20:
                    if f>best+1e-5:best=f;state=copy.deepcopy(self.net.state_dict());self.best_epoch=ep+1;wait=0
                    else:wait+=5
                    if wait>=30:break
        self.net.load_state_dict(state);self.net.eval();return self
    def predict_proba(self,x):
        self.net.eval();ids,dist=self.graph.query(x)
        with torch.no_grad():p=self.net(torch.tensor(x),self.x,ids,dist).softmax(1).numpy()
        return p

def build_revision(name,c,trial,seed):
    if name=='ExtraTreesV2':return ExtraTreesClassifier(n_estimators=240,min_samples_leaf=[1,2,3,5][trial],max_features=[1.,.7,1.,.7][trial],class_weight=None if trial<2 else 'balanced',n_jobs=2,random_state=seed)
    if name=='HistGBV2':return HistGradientBoostingClassifier(max_iter=[160,240,160,240][trial],max_leaf_nodes=[7,15,15,31][trial],min_samples_leaf=[15,25,30,40][trial],learning_rate=.05,l2_regularization=[2,5,10,20][trial],early_stopping=False,random_state=seed)
    return RevisionNeural(name,c,CANDIDATES[trial],seed)

def aligned(model,x,c):
    p=model.predict_proba(x)
    if isinstance(model,RevisionNeural):return p
    out=np.zeros((len(x),c));out[:,model.classes_.astype(int)]=p;return out

def calibration_apply(p,method,prior,t=1.):
    if method=='temperature':return scale(p,t)
    if method=='prior_mix':return .9*p+.1*prior[None]
    return p

def fit_temperature(p,y):
    from sklearn.metrics import log_loss
    r=minimize_scalar(lambda v:log_loss(y,scale(p,np.exp(v)),labels=np.arange(p.shape[1])),bounds=(0,np.log(8)),method='bounded');return float(np.exp(r.x))

def select_calibration(p,y,groups,prior):
    scores={k:[] for k in ['identity','temperature','prior_mix']}
    unique=np.unique(groups)
    for g in unique:
        fit=groups!=g;test=~fit
        if not fit.any():continue
        t=fit_temperature(p[fit],y[fit])
        for method in scores:scores[method].append(metrics(y[test],calibration_apply(p[test],method,prior,t)))
    if len(unique)<2:return dict(method='identity',temperature=1.,selection_scores={})
    avg={k:{m:float(np.mean([s[m] for s in ss])) for m in ['nll','brier']} for k,ss in scores.items()}
    allowed=[k for k in avg if avg[k]['nll']<=avg['identity']['nll']-.01 and avg[k]['brier']<=avg['identity']['brier']+.01]
    method=min(allowed,key=lambda k:avg[k]['nll']) if allowed else 'identity'
    return dict(method=method,temperature=fit_temperature(p,y) if method=='temperature' else 1.,selection_scores=avg)

def acceptance_rule(p,y,distances,target=.25):
    best=None;z=1.96
    for threshold in np.linspace(0.1,.99,90):
        m=p.max(1)>=threshold;n=int(m.sum())
        if n<30:continue
        error=float((p[m].argmax(1)!=y[m]).mean());bound=(error+z*z/(2*n)+z*np.sqrt(error*(1-error)/n+z*z/(4*n*n)))/(1+z*z/n)
        if bound<=target and (best is None or n>best['validation_accepted']):best=dict(threshold=float(threshold),validation_accepted=n,validation_error=error,wilson_upper=float(bound))
    return dict(confidence_threshold=None if best is None else best['threshold'],distance_threshold=float(np.quantile(distances,.95)),validation_evidence=best,target_error=target,guarantee=False)
