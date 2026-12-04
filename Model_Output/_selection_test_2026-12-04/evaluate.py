import os, numpy as np, pandas as pd, glob
OUT = os.path.dirname(os.path.abspath(__file__))
KEYS = ['crop', 'fold', 'horizon_weeks', 'market_id', 'week_start']
lv = pd.read_parquet(os.path.join(os.environ['TEMP'], 'level_preds_m016.parquet'))
lv = lv[lv.variant.isin(['M0', 'M1', 'M6'])].copy()
lv['market_id'] = lv.market_id.astype(int); lv['pred_log'] = np.log1p(lv.y_pred); lv['variant'] = lv.variant.astype(str) + '_level'
lv = lv[KEYS + ['variant', 'pred_log']]
dl = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(OUT, 'delta_preds_*.parquet')))], ignore_index=True)
base = dl[dl.variant == 'M6_delta'][KEYS + ['last_log', 'y_log']]
allv = pd.concat([lv, dl[KEYS + ['variant', 'pred_log']]], ignore_index=True)
wide = allv.pivot_table(index=KEYS, columns='variant', values='pred_log', aggfunc='first').reset_index()
wide = wide.merge(base, on=KEYS, how='inner')
MODELS = ['M0_level', 'M1_level', 'M6_level', 'M0_delta', 'M1_delta', 'M6_delta']
wide = wide.dropna(subset=MODELS)          # only market-weeks scored by every variant
ALPHAS = [0.25, 0.5, 0.75, 1.0]
print('scored market-weeks:', len(wide), wide.groupby('crop').size().to_dict())
y = np.expm1(wide.y_log.values); last = np.expm1(wide.last_log.values)
rows = []
for (c, h, f), idx in wide.groupby(['crop', 'horizon_weeks', 'fold']).groups.items():
    ii = wide.index.get_indexer(idx)
    mae_nc = np.mean(np.abs(last[ii] - y[ii]))
    for m in MODELS:
        for a in ALPHAS:
            p = np.expm1(wide.last_log.values[ii] + a * (wide[m].values[ii] - wide.last_log.values[ii]))
            rows.append(dict(crop=c, h=h, fold=f, cand=f'{m}|{a}', skill=(1 - np.mean(np.abs(p - y[ii])) / mae_nc) * 100, n=len(ii)))
    rows.append(dict(crop=c, h=h, fold=f, cand='nochange|0', skill=0.0, n=len(ii)))
S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT, 'skill_by_candidate_fold.csv'), index=False)

def pick(sk, folds_for_choice, cands):
    mean = sk.loc[folds_for_choice, cands].mean(); return mean.idxmax()
res, chosen = [], []
for (c, h), g in S.groupby(['crop', 'h']):
    sk = g.pivot(index='fold', columns='cand', values='skill'); folds = list(sk.index)
    def strat(cands, causal=False):
        out = {}
        for f in folds:
            pool = [x for x in folds if (x < f if causal else x != f)]
            if not pool: continue
            ch = pick(sk, pool, cands); out[f] = (sk.loc[f, ch], ch)
        return out
    A = {f: sk.loc[f, 'M6_level|1.0'] for f in folds}
    sets = {
      'B_featureset_level': [f'{m}_level|1.0' for m in ['M0', 'M1', 'M6']],
      'C_M6_delta': None,
      'D_featureset_x_target': [f'{m}|1.0' for m in MODELS],
      'E_plus_shrink_nochange': [x for x in sk.columns],
    }
    rec = dict(crop=c, h=h, A_current=np.mean(list(A.values())))
    for name, cands in sets.items():
        if cands is None: r = {f: (sk.loc[f, 'M6_delta|1.0'], 'M6_delta|1.0') for f in folds}
        else: r = strat(cands)
        v = {f: x[0] for f, x in r.items()}
        rec[name] = np.mean(list(v.values()))
        rec[name + '_worse_folds'] = sum(v[f] < A[f] for f in v)
        for f, (s_, ch) in r.items(): chosen.append(dict(crop=c, h=h, strategy=name, test_fold=f, chosen=ch, test_skill=s_))
        if name == 'E_plus_shrink_nochange':
            r2 = strat(cands, causal=True); v2 = {f: x[0] for f, x in r2.items()}
            rec['E_causal_f345'] = np.mean(list(v2.values())); rec['A_f345'] = np.mean([A[f] for f in v2])
    res.append(rec)
R = pd.DataFrame(res); ch = pd.DataFrame(chosen)
ch.to_csv(os.path.join(OUT, 'nested_choices.csv'), index=False)
for n in ['B_featureset_level', 'C_M6_delta', 'D_featureset_x_target', 'E_plus_shrink_nochange']:
    R[n + '_adopt'] = ((R[n] - R.A_current >= 3) & (R[n + '_worse_folds'] <= 2))
R.round(1).to_csv(os.path.join(OUT, 'cell_results.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print(R[['crop', 'h', 'A_current', 'B_featureset_level', 'C_M6_delta', 'D_featureset_x_target', 'E_plus_shrink_nochange']].round(1).to_string(index=False))
print('\nmean over 12 cells:', R[['A_current', 'B_featureset_level', 'C_M6_delta', 'D_featureset_x_target', 'E_plus_shrink_nochange']].mean().round(1).to_dict())
print('\nworse-than-A fold counts (of 5):'); print(R[['crop', 'h'] + [c for c in R.columns if c.endswith('_worse_folds')]].to_string(index=False))
print('\nadopt per rule:'); print(R[['crop', 'h'] + [c for c in R.columns if c.endswith('_adopt')]].to_string(index=False))
print('\ncausal check folds 3-5 (E vs A):'); print(R[['crop', 'h', 'A_f345', 'E_causal_f345']].round(1).to_string(index=False))
