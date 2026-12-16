"""Diebold-Mariano and model-confidence-set tests repeated on the PRODUCTION targets (15 Dec 2026). No model is fitted.

Same protocol as Scripts 18 and 27: crop-level weekly series (mean over markets, log scale), folds concatenated by week,
squared-error loss, DM with Harvey-Leybourne-Newbold correction and lag h-1, MCS by Hansen-Lunde-Nason with a stationary
bootstrap (1,000 resamples, block length max(h, 2), seed as Script 27). The functions are taken from those scripts' source,
unchanged. Differences from the level-target tables: the production mix of targets, and a four-model set for the MCS
(no change, M0, M1, M6) because production forecasts exist only for these three variants.
Inputs (local, not in the repository): ../ablation_market_predictions.parquet, ../_selection_test_2026-12-04/delta_preds_*.parquet
Run: python Model_Output/_results_2026-12-15/production_dm_mcs.py
"""
import ast
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.dirname(HERE)
S = os.path.join(os.path.dirname(M), 'scripts')


def borrow(path, names, ns):
    src = open(path, encoding='utf-8').read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node], []), path, 'exec'), ns)


ns = dict(np=np, pd=pd, stats=stats, MCS_B=1000, MCS_SEED=20260730)
borrow(os.path.join(S, '18_Diebold_Mariano_Tests.py'), {'diebold_mariano_test'}, ns)
borrow(os.path.join(S, '27_Horizon_Skill_And_MCS.py'), {'stationary_bootstrap_index', 'mcs_elimination_path', 'mcs_membership'}, ns)
dm, path_fn, member = ns['diebold_mariano_test'], ns['mcs_elimination_path'], ns['mcs_membership']

K = ['crop', 'fold', 'horizon_weeks', 'market_id', 'week_start']


def norm(d):
    d['crop'] = d['crop'].astype(str); d['variant'] = d['variant'].astype(str)
    for c in ('fold', 'horizon_weeks', 'market_id'):
        d[c] = d[c].astype(int)
    d['week_start'] = pd.to_datetime(d['week_start'])
    return d


lv = norm(pd.read_parquet(os.path.join(M, 'ablation_market_predictions.parquet'), columns=K + ['variant', 'y_true', 'y_pred'],
                          filters=[('variant', 'in', ['M0', 'M1', 'M6'])]))
dl = norm(pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(M, '_selection_test_2026-12-04', 'delta_preds_*.parquet'))], ignore_index=True))
w = lv.pivot_table(index=K, columns='variant', values='y_pred').reset_index()
dw = dl.pivot_table(index=K + ['last_log', 'y_log'], columns='variant', values='pred_log').reset_index()
x = w.merge(dw, on=K).dropna(subset=['M0', 'M1', 'M6', 'M0_delta', 'M1_delta', 'M6_delta'])
level = (x.crop == 'tomato') & (x.horizon_weeks > 1)
for v in ('M0', 'M1', 'M6'):
    x[v + '_p'] = np.where(level, np.log1p(x[v]), x[v + '_delta'])   # log scale (level-target forecasts are saved in rupees)
x['NC_p'] = x.last_log
MODELS = ['NC', 'M0', 'M1', 'M6']
dmrows, mcsrows = [], []
for (c, h), t in x.groupby(['crop', 'horizon_weeks']):
    wk = t.groupby(['fold', 'week_start'])[['y_log'] + [m + '_p' for m in MODELS]].mean().reset_index()
    wk = wk.sort_values(['fold', 'week_start']).drop_duplicates('week_start').set_index('week_start')
    r = dm(wk.y_log.values, wk.M0_p.values, wk.M6_p.values, h)
    dmrows.append(dict(crop=c, horizon_weeks=h, comparison='M0 vs M6 (production targets)', **r,
                       better='M6' if r['mean_d'] > 0 else 'M0', significant_5pct=bool(r['p_value'] < 0.05)))
    loss = pd.DataFrame({m: (wk.y_log - wk[m + '_p']) ** 2 for m in MODELS})
    path = path_fn(loss, max(h, 2))
    m10, m25 = member(path, MODELS, 0.10), member(path, MODELS, 0.25)
    mcsrows.append(dict(crop=c, horizon_weeks=h, weeks=len(wk), mcs90=','.join(m10), mcs75=','.join(m25),
                        NC_in90='NC' in m10, M0_in90='M0' in m10, M6_in90='M6' in m10,
                        NC_in75='NC' in m25, M0_in75='M0' in m25, M6_in75='M6' in m25))
pd.DataFrame(dmrows).to_csv(os.path.join(HERE, 'prod_dm_M0_vs_M6.csv'), index=False)
pd.DataFrame(mcsrows).to_csv(os.path.join(HERE, 'prod_mcs.csv'), index=False)
print(pd.DataFrame(dmrows).to_string(index=False)); print(pd.DataFrame(mcsrows).to_string(index=False))
