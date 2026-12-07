import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, log_loss, roc_auc_score

def scale(p,t):return softmax(np.log(np.clip(p,1e-9,1))/t,axis=1)
def temperature(p,y):
    f=lambda v:log_loss(y,scale(p,np.exp(v)),labels=np.arange(p.shape[1]))
    r=minimize_scalar(f,bounds=(-3,3),method='bounded')
    return float(np.exp(r.x))
def ece(p,y,bins=10):
    conf=p.max(1);correct=p.argmax(1)==y;res=0
    for a,b in zip(np.linspace(0,1,bins+1)[:-1],np.linspace(0,1,bins+1)[1:]):
        m=(conf>a)&(conf<=b)
        if m.any():res+=m.mean()*abs(correct[m].mean()-conf[m].mean())
    return float(res)
def metrics(y,p):
    labels=np.arange(p.shape[1]);pred=p.argmax(1)
    pr,re,f,s=precision_recall_fscore_support(y,pred,labels=labels,zero_division=0)
    present=s>0
    auc=[]
    for k in labels:
        if 0<(y==k).sum()<len(y):auc.append(roc_auc_score(y==k,p[:,k]))
    return dict(accuracy=float(accuracy_score(y,pred)),macro_f1=float(f.mean()),macro_precision=float(pr.mean()),macro_recall=float(re.mean()),balanced_accuracy=float(re[present].mean()),present_class_macro_f1=float(f[present].mean()),weighted_f1=float(np.average(f,weights=s)),nll=float(log_loss(y,p,labels=labels)),brier=float(np.square(p-np.eye(len(labels))[y]).sum(1).mean()),ece=ece(p,y),auc_present_classes=float(np.mean(auc)) if auc else None)
def risk_curve(y,p,score):
    order=np.argsort(-score,kind='stable');err=(p.argmax(1)!=y)[order]
    risks=np.cumsum(err)/np.arange(1,len(err)+1)
    return np.arange(1,len(err)+1)/len(err),risks
def group_bootstrap(y,pa,pb,groups,reps,seed):
    # pa/pb seeds x rows x classes. Seed scores are averaged, not treated as independent groups.
    rng=np.random.default_rng(seed);unique=np.unique(groups);c=pa.shape[-1]
    def matrices(probs):
        return np.array([[np.bincount(y[groups==g]*c+p[groups==g].argmax(1),minlength=c*c).reshape(c,c) for g in unique] for p in probs])
    a,b=matrices(pa),matrices(pb)
    def macro(cm):
        tp=np.diagonal(cm,axis1=-2,axis2=-1);den=cm.sum(-2)+cm.sum(-1)
        return np.divide(2*tp,den,out=np.zeros_like(tp,dtype=float),where=den>0).mean(-1)
    weights=np.array([np.bincount(rng.integers(0,len(unique),len(unique)),minlength=len(unique)) for _ in range(reps)])
    ac=np.einsum('rg,sgij->rsij',weights,a);bc=np.einsum('rg,sgij->rsij',weights,b)
    vals=(macro(ac)-macro(bc)).mean(1)
    difference=(macro(a.sum(1))-macro(b.sum(1))).mean()
    return dict(difference=float(difference),ci_low=float(np.quantile(vals,.025)),ci_high=float(np.quantile(vals,.975)),groups=len(unique),repetitions=reps)
