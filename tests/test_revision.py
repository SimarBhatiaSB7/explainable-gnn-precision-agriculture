import numpy as np,torch,pandas as pd
from soilcrop.revision import ReferenceGraph,ResidualAttention,RobustPrep,acceptance_rule,select_calibration,calibration_apply
from soilcrop.data import load

def test_revision_train_neighbours_exclude_self():
    x=np.random.default_rng(1).normal(size=(50,34)).astype('float32')
    for random in [False,True]:
        g=ReferenceGraph(x,dict(k=5,climate_weight=.25),random=random)
        assert g.ids.shape==(50,5)
        assert not (g.ids.numpy()==np.arange(50)[:,None]).any()

def test_revision_query_independence_and_probabilities():
    torch.manual_seed(42);x=np.random.default_rng(2).normal(size=(40,34)).astype('float32');q=x[:3]+.1
    for random in [False,True]:
        g=ReferenceGraph(x,dict(k=5,climate_weight=.25),random=random);net=ResidualAttention(34,12,'ResidualGATv2',.1);net.eval()
        ids,dist=g.query(q)
        with torch.no_grad():
            a=net(torch.tensor(q),torch.tensor(x),ids,dist).softmax(1)
            singles=[]
            for row in q:
                ii,dd=g.query(row[None]);singles.append(net(torch.tensor(row[None]),torch.tensor(x),ii,dd).softmax(1))
        torch.testing.assert_close(a,torch.cat(singles),atol=1e-6,rtol=1e-5);torch.testing.assert_close(a.sum(1),torch.ones(3))

def test_local_ablation_ignores_neighbours():
    torch.manual_seed(3);net=ResidualAttention(34,12,'LocalMLP',.1);net.eval();q=torch.randn(3,34);ref=torch.randn(20,34)
    a=net(q,ref,torch.zeros((3,5),dtype=torch.long),torch.ones(3,5));b=net(q,ref*100,torch.ones((3,5),dtype=torch.long),torch.zeros(3,5));torch.testing.assert_close(a,b)

def test_robust_transform_is_train_only_and_finite():
    df,_,_=load('data/crops.csv');prep=RobustPrep().fit(df.iloc[:100]);center=prep.scaler.center_.copy();z=df.iloc[100:103].copy();z['K']=1e12;x=prep.transform(z)
    assert np.isfinite(x).all();np.testing.assert_array_equal(center,prep.scaler.center_)

def test_unreliable_validation_results_accept_none():
    p=np.ones((100,12))/12;y=np.tile(np.arange(12),9)[:100];rule=acceptance_rule(p,y,np.arange(100))
    assert rule['confidence_threshold'] is None

def test_calibration_can_keep_identity_and_never_requires_sharpening():
    p=np.ones((100,3))/3;y=np.tile(np.arange(3),34)[:100];g=np.repeat(np.arange(4),25);prior=np.bincount(y,minlength=3)/100
    cal=select_calibration(p,y,g,prior);q=calibration_apply(p,cal['method'],prior,cal['temperature'])
    assert cal['temperature']>=1;np.testing.assert_allclose(q.sum(1),1,atol=1e-6)
