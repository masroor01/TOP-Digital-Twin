"""Scores zero-shot Chronos-Bolt against LightGBM (change target) and no change on identical rows (16 Dec 2026). No model is fitted.
Skill = 100 x (1 - MAE / MAE of no change), price units, per test year then averaged. Run: python compare_pretrained.py"""
import glob, os
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); M = os.path.dirname(HERE)
K = ['crop', 'fold', 'horizon_weeks', 'market_id', 'week_start']
a = pd.concat([pd.read_parquet(os.path.join(HERE, 'chronos_preds.parquet'))] + [pd.read_parquet(f) for f in glob.glob(os.path.join(M, '_selection_test_2026-12-04', 'delta_preds_*.parquet'))])
a['week_start'] = pd.to_datetime(a['week_start'])
w = a.pivot_table(index=K + ['last_log', 'y_log'], columns='variant', values='pred_log').reset_index().dropna(subset=['chronos', 'M0_delta', 'M6_delta'])
y, p0 = np.expm1(w.y_log), np.expm1(w.last_log)
cols = ['chronos', 'M0_delta', 'M6_delta']
for c in cols: w['ae_' + c] = (np.expm1(w[c]) - y).abs()
w['ae_nc'] = (p0 - y).abs()
f = w.groupby(['crop', 'horizon_weeks', 'fold'])[[c for c in w if c.startswith('ae_')]].mean()
for c in cols: f['skill_' + c] = (1 - f['ae_' + c] / f.ae_nc) * 100
rows = []
for (c, h), t in f.groupby(level=[0, 1]):
    rows.append(dict(crop=c, horizon_weeks=h, **{k: t['skill_' + k].mean() for k in cols},
                     years_chronos_beats_nochange=int((t.ae_chronos < t.ae_nc).sum()), years_chronos_beats_M0=int((t.ae_chronos < t.ae_M0_delta).sum()),
                     years_chronos_beats_M6=int((t.ae_chronos < t.ae_M6_delta).sum()), rows=int(((w.crop == c) & (w.horizon_weeks == h)).sum())))
r = pd.DataFrame(rows); r.round(2).to_csv(os.path.join(HERE, 'chronos_vs_lgbm_cells.csv'), index=False)
pd.set_option('display.width', 200); print(r.round(1).to_string(index=False)); print(r[cols].mean().round(2)); print(len(w), 'rows')
