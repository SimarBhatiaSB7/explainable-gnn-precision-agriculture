"""CPU PyTorch graph models with frozen-reference inductive inference.

One message-passing layer avoids query-to-query communication. Training graphs
are symmetric, with self loops. GCN uses symmetric degree normalization; a new
query uses its own degree and frozen training reference degrees.
"""
import copy, time
import numpy as np
import networkx as nx
import torch
from torch import nn
from sklearn.neighbors import NearestNeighbors
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.semi_supervised import LabelSpreading
from sklearn.metrics import f1_score

torch.set_num_threads(2)

def feature_indices(kind,d):
    if kind=='soil': return list(range(6))+list(range(27,d))
    if kind=='climate': return list(range(6,27))
    return list(range(d))

class Graph:
    def __init__(self,x,kind,k,seed):
        self.x=x; self.kind=kind; self.k=min(k,len(x)-1); self.seed=seed
        self.cols=feature_indices(kind,x.shape[1])
        if kind=='self':
            self.k=0;self.src=torch.arange(len(x));self.dst=torch.arange(len(x));self.degree=torch.ones(len(x));self.edges=0
            return
        self.nn=NearestNeighbors(n_neighbors=self.k+1).fit(x[:,self.cols])
        ids=self.nn.kneighbors(x[:,self.cols],return_distance=False)
        edges=set()
        for i, row in enumerate(ids):
            row=[int(j) for j in row if j!=i][:self.k]
            for j in row: edges.add((min(i,j),max(i,j)))
        g=nx.Graph(); g.add_nodes_from(range(len(x))); g.add_edges_from(edges)
        if kind=='random':
            # Degree-preserving double-edge swaps use no target labels.
            nx.double_edge_swap(g,nswap=g.number_of_edges(),max_tries=50*g.number_of_edges(),seed=seed)
        src=[];dst=[]
        for i,j in g.edges(): src.extend([j,i]);dst.extend([i,j])
        src.extend(range(len(x)));dst.extend(range(len(x)))
        self.src=torch.tensor(src);self.dst=torch.tensor(dst)
        self.degree=torch.bincount(self.dst,minlength=len(x)).float()
        self.edges=g.number_of_edges()
    def query(self,x):
        if self.kind=='self':return torch.empty((len(x),0),dtype=torch.long),np.zeros(len(x))
        if self.kind=='random':
            rng=np.random.default_rng(self.seed+713)
            ids=np.stack([rng.choice(len(self.x),self.k,replace=False) for _ in x])
            dist=np.linalg.norm(self.x[ids][:,:,self.cols]-x[:,None,self.cols],axis=2)
        else:
            dist,ids=self.nn.kneighbors(x[:,self.cols],n_neighbors=self.k)
        return torch.tensor(ids),dist.mean(axis=1)

class Net(nn.Module):
    def __init__(self,d,c,mode,hidden=32,dropout=0.15):
        super().__init__();self.mode=mode;self.h=hidden;self.heads=4
        self.linear=nn.Linear(d,hidden,bias=False)
        self.att_src=nn.Parameter(torch.empty(self.heads,hidden//self.heads));self.att_dst=nn.Parameter(torch.empty(self.heads,hidden//self.heads))
        nn.init.xavier_uniform_(self.att_src);nn.init.xavier_uniform_(self.att_dst)
        self.local=nn.Linear(d,hidden)
        self.out=nn.Sequential(nn.ELU(),nn.Dropout(dropout),nn.Linear(hidden*(2 if mode=='hybrid' else 1),c))
    def attend(self,values,target,mask=None):
        # values B x neighbours x heads x channels, target B x heads x channels
        e=torch.nn.functional.leaky_relu((values*self.att_src).sum(-1)+(target[:,None]*self.att_dst).sum(-1),0.2)
        if mask is not None: e=e+torch.log(mask.clamp_min(1e-12))[:,:,None]
        a=torch.softmax(e,dim=1)
        return (values*a[:,:,:,None]).sum(1).flatten(1)
    def forward(self,x,g):
        if self.mode=='MLP': return self.out(self.local(x))
        z=self.linear(x)
        if self.mode=='GCN':
            weights=(g.degree[g.src]*g.degree[g.dst]).rsqrt()
            h=torch.zeros_like(z).index_add(0,g.dst,z[g.src]*weights[:,None])
        else:
            zz=z.view(-1,self.heads,self.h//self.heads)
            e=torch.nn.functional.leaky_relu((zz[g.src]*self.att_src).sum(-1)+(zz[g.dst]*self.att_dst).sum(-1),0.2)
            idx=g.dst[:,None].expand(-1,self.heads)
            mx=torch.full((len(x),self.heads),-torch.inf,device=x.device).scatter_reduce(0,idx,e,reduce='amax',include_self=True)
            ex=torch.exp(e-mx[g.dst]);den=torch.zeros_like(mx).scatter_add(0,idx,ex)
            a=ex/den[g.dst]
            h=torch.zeros_like(zz).index_add(0,g.dst,zz[g.src]*a[:,:,None]).flatten(1)
        if self.mode=='hybrid': h=torch.cat([h,self.local(x)],1)
        return self.out(h)
    def query(self,q,train,ids,degree,edge_mask=None):
        if self.mode=='MLP': return self.out(self.local(q))
        zq=self.linear(q);zt=self.linear(train)
        if self.mode=='GCN':
            dq=ids.shape[1]+1
            w=(degree[ids]*dq).rsqrt()
            if edge_mask is not None: w=w*edge_mask
            h=(zt[ids]*w[:,:,None]).sum(1)+zq/dq
        else:
            vals=torch.cat([zt[ids],zq[:,None]],1).view(len(q),ids.shape[1]+1,self.heads,self.h//self.heads)
            mask=None if edge_mask is None else torch.cat([edge_mask,torch.ones((len(q),1))],1)
            h=self.attend(vals,zq.view(-1,self.heads,self.h//self.heads),mask)
        if self.mode=='hybrid':h=torch.cat([h,self.local(q)],1)
        return self.out(h)

class Neural:
    def __init__(self,name,c,cfg,trial,seed):self.name=name;self.c=c;self.cfg=cfg;self.trial=trial;self.seed=seed
    def fit(self,x,y,xv,yv):
        torch.manual_seed(self.seed);np.random.seed(self.seed)
        mode='MLP' if self.name=='MLP' else ('GCN' if self.name.startswith('GCN') else ('hybrid' if self.name.startswith('Hybrid') else 'GAT'))
        kind=self.name.split('_')[-1] if '_' in self.name else 'combined'
        self.g=Graph(x,kind,5 if self.trial==0 else 10,self.cfg['split_seed']) if mode!='MLP' else None
        self.x=torch.from_numpy(x);self.net=Net(x.shape[1],self.c,mode,self.cfg['hidden'])
        opt=torch.optim.AdamW(self.net.parameters(),lr=0.01 if self.trial==0 else 0.003,weight_decay=1e-3)
        yt=torch.tensor(y);best=-1;wait=0
        # Same loss across neural architectures; inverse-sqrt class weights use training only.
        counts=np.bincount(y,minlength=self.c);w=1/np.sqrt(np.maximum(counts,1));w[counts==0]=0
        loss=nn.CrossEntropyLoss(weight=torch.tensor(w/w[w>0].mean(),dtype=torch.float32))
        for epoch in range(self.cfg['epochs']):
            self.net.train();opt.zero_grad();l=loss(self.net(self.x,self.g),yt);l.backward();opt.step()
            if epoch%2==0:
                pred=self.predict_proba(xv).argmax(1);score=f1_score(yv,pred,labels=np.arange(self.c),average='macro',zero_division=0)
                if score>best+1e-6:best=score;state=copy.deepcopy(self.net.state_dict());wait=0;self.best_epoch=epoch+1
                else:wait+=2
                if wait>=self.cfg['patience']:break
        self.net.load_state_dict(state);self.net.eval();return self
    def logits(self,x):
        self.net.eval()
        with torch.no_grad():
            if self.g is None:return self.net(torch.tensor(x),None).numpy()
            ids,_=self.g.query(x)
            return self.net.query(torch.tensor(x),self.x,ids,self.g.degree).numpy()
    def predict_proba(self,x):
        z=self.logits(x);z-=z.max(1,keepdims=True);p=np.exp(z);return p/p.sum(1,keepdims=True)

NAMES=['Majority','Logistic','RandomForest','HistGB','kNN','LabelPropagation','MLP','GCN_combined','GAT_soil','GAT_climate','GAT_combined','GAT_random','GAT_self','Hybrid_combined']

def build(name,c,cfg,trial,seed):
    if name=='Majority':return DummyClassifier(strategy='prior')
    if name=='Logistic':return LogisticRegression(C=0.1 if trial==0 else 1.0,max_iter=600,class_weight='balanced',random_state=seed)
    if name=='RandomForest':return RandomForestClassifier(n_estimators=160,max_features='sqrt',min_samples_leaf=1 if trial==0 else 3,class_weight='balanced_subsample',n_jobs=2,random_state=seed)
    if name=='HistGB':return HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15 if trial==0 else 31,learning_rate=0.08,l2_regularization=1,early_stopping=False,random_state=seed)
    if name=='kNN':return KNeighborsClassifier(n_neighbors=5 if trial==0 else 10,weights='distance',n_jobs=2)
    if name=='LabelPropagation':return LabelSpreading(kernel='knn',n_neighbors=5 if trial==0 else 10,alpha=0.2,max_iter=100,n_jobs=2)
    return Neural(name,c,cfg,trial,seed)

def proba(model,x,c):
    p=model.predict_proba(x)
    if isinstance(model,Neural):return p
    out=np.zeros((len(x),c));out[:,model.classes_.astype(int)]=p
    # LabelSpreading's kNN out-of-sample kernel can return an empty neighbourhood.
    empty=out.sum(1)<=0
    if empty.any():out[empty]=1/c
    return out/np.maximum(out.sum(1,keepdims=True),1e-12)
