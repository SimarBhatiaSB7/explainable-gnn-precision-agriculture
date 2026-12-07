import numpy as np
import pandas as pd
import torch
from soilcrop.data import load,grouping,make_splits,Prep
from soilcrop.models import Graph,Net
from soilcrop.metrics import temperature,scale,metrics
from soilcrop.metrics import group_bootstrap
from sklearn.metrics import f1_score
import json

def test_split_isolation_and_matched_sizes():
    cfg=json.load(open('config.json'));df,y,_=load(cfg['data']);g,h,_=grouping(df,8,cfg['split_seed']);splits=make_splits(y,g,h,cfg)
    for s in splits:
        a,b,c=[s[k] for k in ['train','val','test']]
        assert not(set(a)&set(b) or set(a)&set(c) or set(b)&set(c))
        assert len(a)+len(b)+len(c)==len(df)
        if s['protocol']!='random':
            group=g if s['protocol']=='exact' else h
            assert not(set(group[a])&set(group[b]) or set(group[a])&set(group[c]) or set(group[b])&set(group[c]))
    for fold in range(4):
        exact=next(s for s in splits if s['protocol']=='exact' and s['fold']==fold)
        random=next(s for s in splits if s['protocol']=='random' and s['fold']==fold)
        assert [len(exact[k]) for k in ['train','val','test']]==[len(random[k]) for k in ['train','val','test']]

def test_preprocessing_uses_training_statistics_only():
    cfg=json.load(open('config.json'));df,_,_=load(cfg['data']);prep=Prep().fit(df.iloc[:100]);mean=prep.scaler.mean_.copy()
    extreme=df.iloc[100:102].copy();extreme['N']=999999;prep.transform(extreme)
    np.testing.assert_array_equal(mean,prep.scaler.mean_)

def test_random_graph_preserves_node_degrees():
    x=np.random.default_rng(5).normal(size=(80,30)).astype('float32')
    a=Graph(x,'combined',5,42);b=Graph(x,'random',5,42)
    torch.testing.assert_close(a.degree,b.degree)
    assert a.edges==b.edges

def test_inductive_queries_are_independent_and_attention_mask_is_effective():
    torch.manual_seed(1);x=np.random.default_rng(1).normal(size=(40,30)).astype('float32');g=Graph(x,'combined',5,42)
    for mode in ['GAT','GCN','hybrid']:
        net=Net(30,3,mode);net.eval();q=torch.tensor(x[:3]);idx,_=g.query(q.numpy());t=torch.tensor(x)
        a=net.query(q,t,idx,g.degree)
        b=torch.cat([net.query(q[i:i+1],t,idx[i:i+1],g.degree) for i in range(3)])
        torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
        masked=net.query(q,t,idx,g.degree,torch.zeros((3,5)))
        assert not torch.allclose(masked,a)
        assert torch.isfinite(masked).all()

def test_calibration_is_normalized_and_fitted_on_validation():
    p=np.array([[.99,.01],[.99,.01],[.01,.99],[.01,.99]]);y=np.array([0,1,1,0]);t=temperature(p,y)
    after=scale(p,t)
    np.testing.assert_allclose(after.sum(1),1)
    assert metrics(y,after)['nll']<=metrics(y,p)['nll']

def test_group_bootstrap_matches_direct_metric():
    rng=np.random.default_rng(8);y=rng.integers(0,3,60);g=np.repeat(np.arange(6),10)
    a=rng.dirichlet([1,1,1],size=(3,60));b=rng.dirichlet([1,1,1],size=(3,60))
    result=group_bootstrap(y,a,b,g,100,42)
    expected=np.mean([f1_score(y,p.argmax(1),labels=np.arange(3),average='macro')-f1_score(y,q.argmax(1),labels=np.arange(3),average='macro') for p,q in zip(a,b)])
    assert abs(result['difference']-expected)<1e-12
    assert result['ci_low']<=result['ci_high']
