"""Feature/edge deletion-insertion tests with training-marginal donors."""
import numpy as np
import torch

def evaluate(model,x,prep,row_ids,groups,cfg,seed):
    rng=np.random.default_rng(seed);net=model.net;net.eval();train=model.x
    # Balanced selection over held-out groups, not only over the largest group.
    order=[]
    for g in rng.permutation(np.unique(groups)):
        order.append(int(rng.choice(np.flatnonzero(groups==g))))
    remaining=np.setdiff1d(np.arange(len(x)),order)
    if len(order)<cfg['explanation_samples_per_fold']:
        order+=rng.choice(remaining,min(len(remaining),cfg['explanation_samples_per_fold']-len(order)),replace=False).tolist()
    order=order[:cfg['explanation_samples_per_fold']];rows=[];r=cfg['explanation_replacements']
    for pos in order:
        q=torch.tensor(x[pos:pos+1],requires_grad=True);ids,_=model.g.query(q.detach().numpy())
        edge=torch.ones((1,ids.shape[1]),requires_grad=True)
        logits=net.query(q,train,ids,model.g.degree,edge);target=int(logits.argmax(1));p=logits.softmax(1)[0,target]
        gx,ge=torch.autograd.grad(p,[q,edge]);base=float(p.detach())
        gi=np.array([abs((gx.detach().numpy()*q.detach().numpy())[0,b].sum()) for b in prep.blocks])
        ranking_donors=train[rng.integers(0,len(train),size=r)].numpy()
        donors=train[rng.integers(0,len(train),size=r)].numpy();q0=q.detach().numpy()
        def predict(z,mask=None):
            with torch.no_grad():
                t=torch.tensor(z,dtype=torch.float32);ii=ids.expand(len(z),-1)
                m=None if mask is None else torch.tensor(mask,dtype=torch.float32)
                return net.query(t,train,ii,model.g.degree,m).softmax(1)[:,target].numpy()
        loo=[]
        for block in prep.blocks:
            z=np.repeat(q0,r,axis=0);z[:,block]=ranking_donors[:,block]
            loo.append(base-float(predict(z).mean()))
        for method,rank in [('gradient_input',np.argsort(-gi)),('marginal_loo',np.argsort(-np.array(loo))),('random',rng.permutation(len(prep.blocks)))]:
            for fraction in [0,.25,.5,.75,1]:
                count=int(round(fraction*len(rank)));cols=[v for b in rank[:count] for v in prep.blocks[b]]
                deletion=np.repeat(q0,r,axis=0);deletion[:,cols]=donors[:,cols]
                insertion=donors.copy();insertion[:,cols]=q0[:,cols]
                pd=float(predict(deletion).mean());pi=float(predict(insertion).mean())
                rows.append(dict(row_id=int(row_ids[pos]),target=target,kind='feature',method=method,fraction=fraction,original_probability=base,deletion_probability=pd,insertion_probability=pi,comprehensiveness=base-pd,sufficiency_gap=base-pi))
        egrad=np.abs(ge.detach().numpy()[0]);elo=[];k=ids.shape[1]
        for j in range(k):
            mask=np.ones((1,k));mask[0,j]=0
            elo.append(base-float(predict(q0,mask)[0]))
        for method,rank in [('gradient_mask',np.argsort(-egrad)),('edge_loo',np.argsort(-np.array(elo))),('random',rng.permutation(k))]:
            for fraction in [0,.25,.5,.75,1]:
                count=int(round(fraction*k));md=np.ones((1,k));mi=np.zeros((1,k));md[:,rank[:count]]=0;mi[:,rank[:count]]=1
                pd=float(predict(q0,md)[0]);pi=float(predict(q0,mi)[0])
                rows.append(dict(row_id=int(row_ids[pos]),target=target,kind='edge',method=method,fraction=fraction,original_probability=base,deletion_probability=pd,insertion_probability=pi,comprehensiveness=base-pd,sufficiency_gap=base-pi))
    return rows
