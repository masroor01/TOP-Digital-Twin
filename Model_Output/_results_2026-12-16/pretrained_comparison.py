"""Zero-shot pre-trained time-series model on the study's folds (16 Dec 2026). No fitting or tuning of any kind.

Chronos-Bolt (small, 48 M parameters, amazon/chronos-bolt-small, Ansari et al. 2024 family) forecasts each market's own weekly log price
from its last 128 weeks (gaps left missing) up to the origin week, 26 steps ahead in one pass; step h is taken as the forecast for h weeks.
No other input is used, so the fair comparison is with the price-only LightGBM (M0) and the no-change forecast. Origins are exactly the
market-weeks of the change-target LightGBM test rows, so rows are identical. Context uses only prices up to the origin week.
Run: python pretrained_comparison.py     Writes chronos_preds.parquet (git-ignored) and chronos_vs_lgbm_cells.csv
"""
import glob, os
import numpy as np, pandas as pd, torch
from chronos import BaseChronosPipeline
HERE = os.path.dirname(os.path.abspath(__file__)); M = os.path.dirname(HERE); ROOT = os.path.dirname(M)
CTX = 128
pipe = BaseChronosPipeline.from_pretrained('amazon/chronos-bolt-small', device_map='cuda', torch_dtype=torch.float32)
l = pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(M, '_selection_test_2026-12-04', 'delta_preds_*.parquet'))])
l['week_start'] = pd.to_datetime(l['week_start'])
keys = l[l.variant == 'M0_delta'][['crop', 'fold', 'horizon_weeks', 'market_id', 'week_start', 'last_log', 'y_log']].reset_index(drop=True)
pan = pd.read_csv(os.path.join(ROOT, 'data', 'agmarknet_weekly', 'top_weekly_panel.csv'), parse_dates=['week_start'], usecols=['crop', 'market_id', 'week_start', 'modal_price_weighted'])
pan['lp'] = np.log1p(pan.modal_price_weighted)
orig = keys[['crop', 'market_id', 'week_start']].drop_duplicates().reset_index(drop=True)
W0 = pd.Timestamp('2016-01-04')
ctxs, kept = [], []
for (c, m), g in orig.groupby(['crop', 'market_id']):
    s = pan[(pan.crop == c) & (pan.market_id == m)]
    if s.empty: continue
    wi = ((s.week_start - W0).dt.days // 7).to_numpy()
    arr = np.full(wi.max() + 1, np.nan, dtype=np.float32); arr[wi] = s.lp.to_numpy()
    for idx, ws in zip(g.index, g.week_start):
        i = int((ws - W0).days // 7)
        if i >= len(arr) or np.isnan(arr[i]): continue
        x = arr[max(0, i - CTX + 1):i + 1]
        ctxs.append(np.concatenate([np.full(CTX - len(x), np.nan, np.float32), x])); kept.append(idx)
print('origins', len(kept), 'of', len(orig), flush=True)
X = torch.tensor(np.stack(ctxs)); out = np.empty((len(kept), 26), np.float32)
for i in range(0, len(X), 2048):
    with torch.no_grad():
        q, _ = pipe.predict_quantiles(X[i:i + 2048], prediction_length=26, quantile_levels=[0.5])
    out[i:i + 2048] = q[:, :, 0].cpu().numpy()
    if (i // 2048) % 20 == 0: print(i, flush=True)
o = orig.loc[kept].reset_index(drop=True); o[[f'h{h}' for h in range(1, 27)]] = out
k = keys.merge(o, on=['crop', 'market_id', 'week_start'])
k['pred_log'] = np.select([k.horizon_weeks == h for h in (1, 4, 13, 26)], [k[f'h{h}'] for h in (1, 4, 13, 26)])
k['variant'] = 'chronos'
k[['variant', 'crop', 'fold', 'horizon_weeks', 'market_id', 'week_start', 'last_log', 'y_log', 'pred_log']].to_parquet(os.path.join(HERE, 'chronos_preds.parquet'))
print('rows', len(k), 'of', len(keys))
