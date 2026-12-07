"""Integrity checks for completed, measured experiment artifacts."""
from pathlib import Path
import json,joblib
import numpy as np,pandas as pd
from soilcrop.data import load
from soilcrop.models import NAMES,proba

cfg=json.loads(Path('config.json').read_text());out=Path(cfg['output']);df,y,classes=load(cfg['data'])
files=list((out/'runs').glob('*/*/complete.json'));assert len(files)==3*cfg['folds']*len(cfg['seeds'])*len(NAMES)
for path in files:
    r=json.loads(path.read_text());d=np.load(path.parent/'predictions.npz')
    assert np.array_equal(d['y_test'],y[d['test_rows']])
    assert not set(d['test_rows'])&set(d['val_rows'])
    for name in ['p_test','p_val','p_calibrated']:
        p=d[name];assert np.isfinite(p).all() and (p>=0).all();np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
    best=max(r['history'],key=lambda x:x['val_macro_f1']);assert best['trial']==r['best_trial']
bundle=joblib.load(out/'runs/exact_0/GAT_combined_42/model.joblib');saved=np.load(out/'runs/exact_0/GAT_combined_42/predictions.npz');x=bundle['preprocessor'].transform(df.iloc[saved['test_rows'][:5]])
np.testing.assert_allclose(proba(bundle['model'],x,len(classes)),saved['p_test'][:5],rtol=1e-5,atol=1e-6)
print(f'PASS: {len(files)} selected fits; valid probabilities and labels; validation-only selection; saved-model replay.')
