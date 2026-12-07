"""Data audit, frozen grouping and train-only transformations."""
from pathlib import Path
import hashlib, json, re
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split

SOIL = ['Ph', 'K', 'P', 'N', 'Zn', 'S']
CLIMATE = [f'{v}-{s}' for v in ['QV2M','T2M_MAX','T2M_MIN','PRECTOTCORR'] for s in ['W','Sp','Su','Au']] + ['WD10M','GWETTOP','CLOUD_AMT','WS2M_RANGE','PS']

def colour(s):
    s = re.sub(r'[^a-z ]', ' ', str(s).lower()).strip()
    s = s.replace('grey','gray').replace('redish','reddish').replace('reddis ','reddish ').replace('broown','brown').replace('darkbrown','dark brown')
    # Fixed lexical rules do not estimate any statistics from held-out records.
    if 'yellow' in s: return 'yellowish brown'
    if 'black' in s: return 'black'
    if 'red' in s and 'brown' in s: return 'reddish brown'
    if 'gray' in s and 'brown' in s: return 'grayish brown'
    if 'brown' in s and 'dark' in s: return 'dark brown'
    if 'brown' in s: return 'brown'
    if 'gray' in s: return 'gray'
    if 'red' in s: return 'red'
    return 'other'

def load(path):
    df = pd.read_csv(path)
    required = ['Soilcolor'] + SOIL + CLIMATE + ['label']
    if set(required) != set(df.columns): raise ValueError('Unexpected schema: '+str(df.columns.tolist()))
    df['label'] = df.label.astype(str).str.strip()
    for c in SOIL+CLIMATE: df[c] = pd.to_numeric(df[c], errors='raise')
    if np.isinf(df[SOIL+CLIMATE].to_numpy()).any(): raise ValueError('Infinite inputs')
    enc = LabelEncoder().fit(df.label)
    return df, enc.transform(df.label), enc.classes_.tolist()

def grouping(df, clusters, seed):
    exact = df.groupby(CLIMATE, dropna=False, sort=True).ngroup().to_numpy()
    signatures = df.assign(group=exact).groupby('group')[CLIMATE].first()
    # Full-unlabeled grouping is evaluation design only, never model preprocessing.
    z = StandardScaler().fit_transform(signatures)
    km = KMeans(n_clusters=clusters, n_init=30, random_state=seed).fit(z)
    return exact, km.labels_[exact], signatures

def audit(path, out, cfg):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    df,y,classes = load(path)
    exact,cluster,sig = grouping(df,cfg['cluster_groups'],cfg['split_seed'])
    counts = {}
    for name,g in [('exact',exact),('cluster',cluster)]:
        table = pd.crosstab(pd.Series(g,name='group'),df.label)
        table.to_csv(out/f'group_crop_{name}.csv')
        counts[name] = {'groups':int(len(table)), 'sizes':table.sum(axis=1).to_dict(), 'class_group_support':(table>0).sum().to_dict()}
    status = 'PROCEED_WITH_LIMITATIONS' if min(counts['exact']['class_group_support'].values())>=2 and len(sig)>=8 else 'NO_GO_REVISE_GROUP_DESIGN'
    result = dict(rows=len(df),columns=len(df.columns),classes=classes,class_counts=df.label.value_counts().to_dict(),missing=int(df.isna().sum().sum()),duplicates=int(df.duplicated().sum()),raw_colours=int(df.Soilcolor.nunique()),normalized_colours=int(df.Soilcolor.map(colour).nunique()),groups=counts,status=status,sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),limitations=['No coordinates, site identifiers, dates, yield, management outcomes or unit metadata in the supplied CSV.','Climate signatures are environmental proxies, not verified sites.','Fallow remains an undefined recorded label.','Clustering uses all unique unlabeled signatures to define evaluation groups.','Temporal forecast availability and provenance require author confirmation.'])
    (out/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    suspicious=df.Soilcolor.astype(str).str.contains('replacement|inaccessible|target',case=False,regex=True)
    df.loc[suspicious,['Soilcolor','label']].to_csv(out/'suspicious_colour_values.csv',index_label='row_id')
    pd.DataFrame({'row_id':np.arange(len(df)), 'exact':exact,'cluster':cluster,'label':df.label}).to_csv(out/'groups.csv',index=False)
    sig.to_csv(out/'climate_signatures.csv')
    df[SOIL+CLIMATE].describe().T.to_csv(out/'feature_summary.csv')
    return df,y,classes,exact,cluster,result

class Prep:
    def fit(self,df):
        self.imputer=SimpleImputer(strategy='median'); self.scaler=StandardScaler()
        self.scaler.fit(self.imputer.fit_transform(df[SOIL+CLIMATE]))
        self.encoder=OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float32).fit(df[['Soilcolor']].map(colour))
        self.names=SOIL+CLIMATE+self.encoder.get_feature_names_out(['Soilcolor']).tolist()
        self.blocks=[[i] for i in range(len(SOIL+CLIMATE))]+[list(range(len(SOIL+CLIMATE),len(self.names)))]
        self.block_names=SOIL+CLIMATE+['Soilcolor']
        return self
    def transform(self,df):
        return np.concatenate([self.scaler.transform(self.imputer.transform(df[SOIL+CLIMATE])),self.encoder.transform(df[['Soilcolor']].map(colour))],axis=1).astype(np.float32)

def make_splits(y,exact,cluster,cfg):
    splits=[]; n=len(y); base=cfg['split_seed']
    for protocol,g in [('exact',exact),('cluster',cluster)]:
        outer=GroupKFold(n_splits=cfg['folds'])
        for fold,(dev,test) in enumerate(outer.split(np.zeros(n),y,g)):
            a,b=next(GroupShuffleSplit(n_splits=1,test_size=0.25,random_state=base+fold).split(dev,groups=g[dev]))
            train,val=dev[a],dev[b]
            splits.append(dict(protocol=protocol,fold=fold,train=train,val=val,test=test))
            if protocol=='exact':
                # Exactly matched train/validation/test sizes, stratified only within random design.
                tr,rest=train_test_split(np.arange(n),train_size=len(train),stratify=y,random_state=base+fold)
                va,te=train_test_split(rest,train_size=len(val),stratify=y[rest],random_state=base+fold+100)
                splits.append(dict(protocol='random',fold=fold,train=tr,val=va,test=te))
    return splits
