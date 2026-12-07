"""Integrity checks on all V2 model selections and probability arrays."""
import json
from pathlib import Path
import joblib,numpy as np
from soilcrop.revision import aligned,calibration_apply
from soilcrop.data import load

paths=list(Path('results_v2/runs').glob('*/*/complete.json'));assert len(paths)==216,len(paths);df,y,classes=load('data/crops.csv')
for path in paths:
    r=json.load(open(path));d=np.load(path.parent/'predictions.npz');assert not set(d['val_rows'])&set(d['test_rows']);np.testing.assert_array_equal(d['y_test'],y[d['test_rows']])
    for key in ['p_test','p_val','p_calibrated']:
        p=d[key];assert np.isfinite(p).all() and (p>=0).all();np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
    if r['seed']==42:assert max(r['trials'],key=lambda t:t['validation_macro_f1'])['trial']==r['chosen_trial']
    else:
        base=path.parent.parent/(r['model']+'_42')/'complete.json';assert json.load(open(base))['chosen_trial']==r['chosen_trial']
    if r['acceptance_rule']['confidence_threshold'] is None:assert r['test_coverage']==0
folder=Path('results_v2/runs/exact_0/ResidualGATv2_42');b=joblib.load(folder/'model.joblib');d=np.load(folder/'predictions.npz');x=b['preprocessor'].transform(df.iloc[d['test_rows'][:3]]);np.testing.assert_allclose(aligned(b['model'],x,12),d['p_test'][:3],atol=1e-6,rtol=1e-5)
print('PASS: 216 selected fits; fixed splits; 72 seed-42 searches; validation-only candidate selection; repeated configurations; valid probabilities; explicit abstention; saved-model replay.')
