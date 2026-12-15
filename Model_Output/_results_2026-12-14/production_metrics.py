"""Results-section metrics computed from saved out-of-sample predictions (14 Dec 2026). No model is fitted.

Inputs (local, not in the repository):
  ../ablation_market_predictions.parquet          level target, Script 15 run of 26 Nov
  ../_selection_test_2026-12-04/delta_preds_*.parquet   change target, run of 4 Dec
Production mix: change target everywhere except tomato 4/13/26 weeks (Script 23, target_modes.json of the 4 Dec decision).
Rows for the production mix are those present for M0, M1 and M6 under both targets (as in Script 95).
Run from anywhere: python Model_Output/_results_2026-12-14/production_metrics.py
"""
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.dirname(HERE)
K = ['crop', 'fold', 'horizon_weeks', 'market_id', 'week_start']


def norm(d):
    d['crop'] = d['crop'].astype(str)
    d['variant'] = d['variant'].astype(str)
    for c in ('fold', 'horizon_weeks', 'market_id'):
        d[c] = d[c].astype(int)
    d['week_start'] = pd.to_datetime(d['week_start'])
    return d


lv = norm(pd.read_parquet(os.path.join(M, 'ablation_market_predictions.parquet'), columns=K + ['variant', 'y_true', 'y_pred'],
                          filters=[('variant', 'in', ['B1_Naive', 'M0', 'M1', 'M6'])]))
dl = norm(pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(M, '_selection_test_2026-12-04', 'delta_preds_*.parquet'))], ignore_index=True))

# ---- production mix, one row per market-week with M0, M1, M6 forecasts
w = lv[lv.variant != 'B1_Naive'].pivot_table(index=K, columns='variant', values='y_pred').reset_index()
dw = dl.pivot_table(index=K + ['last_log', 'y_log'], columns='variant', values='pred_log').reset_index()
x = w.merge(dw, on=K).dropna(subset=['M0', 'M1', 'M6', 'M0_delta', 'M1_delta', 'M6_delta'])
x['y'], x['p0'] = np.expm1(x.y_log), np.expm1(x.last_log)
level = (x.crop == 'tomato') & (x.horizon_weeks > 1)
for v in ('M0', 'M1', 'M6'):
    x[v + '_prod'] = np.where(level, x[v], np.expm1(x[v + '_delta']))
for c in ['M0_prod', 'M1_prod', 'M6_prod', 'p0']:
    x['ae_' + c] = (x[c] - x.y).abs()
    x['se_' + c] = (x[c] - x.y) ** 2
x['ape_M6'] = x.ae_M6_prod / x.y
g = x.groupby(['crop', 'horizon_weeks', 'fold'])
f = g[[c for c in x.columns if c.startswith(('ae_', 'se_', 'ape_'))]].mean()
f['n'] = g.size()
for v in ('M0', 'M1', 'M6'):
    f['skill_' + v] = (1 - f[f'ae_{v}_prod'] / f.ae_p0) * 100
f.reset_index().to_csv(os.path.join(HERE, 'prod_by_year.csv'), index=False)

cells = []
for (c, h), t in f.groupby(level=[0, 1]):
    cells.append(dict(crop=c, horizon_weeks=h, M0=t.skill_M0.mean(), M1=t.skill_M1.mean(), M6=t.skill_M6.mean(),
                      years_M6_beats_nochange=int((t.ae_M6_prod < t.ae_p0).sum()),
                      years_M6_beats_M0=int((t.se_M6_prod < t.se_M0_prod).sum()),
                      years_M6_beats_M1=int((t.se_M6_prod < t.se_M1_prod).sum()),
                      mape_M6=t.ape_M6.mean() * 100, rows=int(t.n.sum())))
pd.DataFrame(cells).to_csv(os.path.join(HERE, 'prod_cells.csv'), index=False)

# ---- level target: years ahead of no change (matched rows)
nv = lv[lv.variant == 'B1_Naive'][K + ['y_pred']].rename(columns={'y_pred': 'nv'})
a = lv[lv.variant == 'M6'].merge(nv, on=K)
a['ae'], a['an'] = (a.y_true - a.y_pred).abs(), (a.y_true - a.nv).abs()
q = a.groupby(['crop', 'horizon_weeks', 'fold'])[['ae', 'an']].mean()
q['skill'] = (1 - q.ae / q.an) * 100
q.reset_index().to_csv(os.path.join(HERE, 'level_by_year.csv'), index=False)

# ---- markets ahead of no change, production mix (at least 100 test forecasts)
ms = x.groupby(['crop', 'horizon_weeks', 'market_id']).agg(n=('y', 'size'), ae=('ae_M6_prod', 'sum'), an=('ae_p0', 'sum')).reset_index()
ms = ms[(ms.n >= 100) & (ms.an > 0)]
ms['skill'] = (1 - ms.ae / ms.an) * 100
ms.groupby(['crop', 'horizon_weeks']).skill.agg(markets='size', share=lambda s: (s > 0).mean() * 100, median='median').reset_index() \
    .to_csv(os.path.join(HERE, 'prod_markets.csv'), index=False)

# ---- large rises (50 % or more over the horizon)
z = x.assign(act=x.y / x.p0 - 1, fc=x.M6_prod / x.p0 - 1)
z = z[z.act >= 0.5]
z.groupby(['crop', 'horizon_weeks']).agg(n=('act', 'size'), actual=('act', 'median'), forecast=('fc', 'median'),
                                         share_ge25=('fc', lambda s: (s >= 0.25).mean())).reset_index() \
    .to_csv(os.path.join(HERE, 'prod_large_rises.csv'), index=False)

# ---- crisis episodes on national (all-market mean) weekly series, by origin week and by target week
EPISODES = [('TOMATO_2023', 'tomato', '2023-06-01', '2023-09-15'), ('ONION_2023_24', 'onion', '2023-08-01', '2024-02-01'),
            ('POTATO_SPIKE_2024', 'potato', '2024-03-01', '2024-06-01'), ('POTATO_CRASH_2025', 'potato', '2024-12-01', '2025-03-01')]
weekly = lambda d, cols: d.groupby(['crop', 'horizon_weeks', 'week_start'])[cols].mean()
L6 = weekly(lv[lv.variant == 'M6'], ['y_true', 'y_pred'])
LN = weekly(lv[lv.variant == 'B1_Naive'], ['y_true', 'y_pred'])
PR = weekly(x.rename(columns={'y': 'yy'}), ['yy', 'M6_prod', 'p0'])
rows = []
for ep, c, s, e in EPISODES:
    for h in (1, 4, 13, 26):
        for window in ('origin', 'target'):
            def sel(t):
                t = t.loc[(c, h)]
                key = t.index + pd.Timedelta(weeks=h if window == 'target' else 0)
                return t[(key >= s) & (key <= e)]
            m, n, p = sel(L6), sel(LN), sel(PR)
            ape = lambda pred, true: float(((pred - true).abs() / true).mean() * 100)
            rows.append(dict(episode=ep, horizon_weeks=h, window=window, weeks=len(m),
                             level_M6=ape(m.y_pred, m.y_true), level_nochange=ape(n.y_pred, n.y_true),
                             level_beats=bool((m.y_pred - m.y_true).abs().mean() < (n.y_pred - n.y_true).abs().mean()),
                             prod_M6=ape(p.M6_prod, p.yy), prod_nochange=ape(p.p0, p.yy),
                             prod_beats=bool((p.M6_prod - p.yy).abs().mean() < (p.p0 - p.yy).abs().mean())))
pd.DataFrame(rows).to_csv(os.path.join(HERE, 'crisis_both_windows.csv'), index=False)

# series for the episode figure: forecasts placed at the week they are about
s = []
for c in ('tomato', 'onion'):
    for h in (1, 4, 13):
        t = PR.loc[(c, h)].copy()
        t.index = t.index + pd.Timedelta(weeks=h)
        s.append(t.reset_index().rename(columns={'week_start': 'target_week'}).assign(crop=c, horizon_weeks=h))
pd.concat(s).to_csv(os.path.join(HERE, 'episode_series.csv'), index=False)

# ---- checks
chk = pd.read_csv(os.path.join(M, 'table_crisis_backtests.csv'))
mine = pd.DataFrame(rows)
mm = chk.merge(mine[mine.window == 'origin'], on=['episode', 'horizon_weeks'])
print('crisis reproduction, largest MAPE gap (points):', round(float((mm.M6_MAPE - mm.level_M6).abs().max()), 2),
      round(float((mm.Naive_MAPE - mm.level_nochange).abs().max()), 2))
print(pd.DataFrame(cells).round(1).to_string(index=False))
print(mine.round(1).to_string(index=False))
