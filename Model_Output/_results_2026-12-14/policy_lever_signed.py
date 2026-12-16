import json, joblib, numpy as np, pandas as pd
PM='Model_Output/production_models/'
ref=pd.read_csv(PM+'reference_rows.csv'); R=json.load(open(PM+'feature_ranges.json'))
for f in ['export_banned','mep_usd_per_tonne','export_duty_pct']:
    print(f,R[f])
    for h in (1,4,13,26):
        m=joblib.load(PM+f'onion_{h}w.joblib'); feats=list(m.feature_name_)
        X=ref[ref.crop=='onion'][feats].astype(float)
        lo,hi=X.copy(),X.copy(); lo[f]=R[f]['min']; hi[f]=R[f]['max']
        d=np.expm1(m.predict(hi)-m.predict(lo))*100
        sp=dict(zip(feats,m.booster_.feature_importance('split')))
        print(f'  h={h:2d} markets={len(X)} splits={sp[f]} mean={d.mean():+.2f}% min={d.min():+.2f} max={d.max():+.2f} moved={(np.abs(d)>1e-9).mean():.2f} mono={m.get_params().get("monotone_constraints") is not None}')
