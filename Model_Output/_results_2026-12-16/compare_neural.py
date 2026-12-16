"""Scores the neural networks against LightGBM on identical rows (16 Dec 2026). No model is fitted.
Both use the change target; skill = 100 x (1 - MAE / MAE of the no-change forecast), computed per test year in price units, then averaged
(as in ../_results_2026-12-14/production_metrics.py). Rows: those present for LightGBM and network, M0 and M6.
Run: python compare_neural.py"""
import glob, os
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); M = os.path.dirname(HERE)
K = ['crop', 'fold', 'horizon_weeks', 'market_id', 'week_start']
n = pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(HERE, 'mlp_preds_*.parquet'))])
l = pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(M, '_selection_test_2026-12-04', 'delta_preds_*.parquet'))])
a = pd.concat([n, l]); a['week_start'] = pd.to_datetime(a['week_start'])
w = a.pivot_table(index=K + ['last_log', 'y_log'], columns='variant', values='pred_log').reset_index()
cols = ['M0_delta', 'M6_delta', 'M0_mlp', 'M6_mlp']
w = w.dropna(subset=cols)
y, p0 = np.expm1(w.y_log), np.expm1(w.last_log)
for c in cols: w['ae_' + c] = (np.expm1(w[c]) - y).abs()
w['ae_nc'] = (p0 - y).abs()
f = w.groupby(['crop', 'horizon_weeks', 'fold'])[[c for c in w if c.startswith('ae_')]].mean()
for c in cols: f['skill_' + c] = (1 - f['ae_' + c] / f.ae_nc) * 100
rows = []
for (c, h), t in f.groupby(level=[0, 1]):
    rows.append(dict(crop=c, horizon_weeks=h, **{k: t['skill_' + k].mean() for k in cols},
                     years_mlp_M6_beats_lgbm_M6=int((t.ae_M6_mlp < t.ae_M6_delta).sum()),
                     years_mlp_M6_beats_nochange=int((t.ae_M6_mlp < t.ae_nc).sum()), rows=int(w[(w.crop == c) & (w.horizon_weeks == h)].shape[0])))
r = pd.DataFrame(rows); r.round(2).to_csv(os.path.join(HERE, 'neural_vs_lgbm_cells.csv'), index=False)
f.reset_index().to_csv(os.path.join(HERE, 'neural_vs_lgbm_by_year.csv'), index=False)
pd.set_option('display.width', 200); print(r.round(1).to_string(index=False)); print(r[cols].mean().round(2))
