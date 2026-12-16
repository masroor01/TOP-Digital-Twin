"""Decision-value backtest (Script 70) repeated on the PRODUCTION forecasts (16 Dec 2026). No model is fitted.

Script 70 is imported unchanged; only its prediction loader and output folder are replaced. M0 and M6 are the production-mix
forecasts (change target everywhere except tomato 4/13/26 weeks, as in production_metrics.py). Script 70's seed ensembles and the
M9 diagnostic exist only for the level-target runs and are not part of this table. Rules, thresholds, bootstrap and the
standard for "adds decision value" are those frozen on 7 Oct 2026.
Inputs (local, not in the repository): ../ablation_market_predictions.parquet, ../_selection_test_2026-12-04/delta_preds_*.parquet
Run: python Model_Output/_results_2026-12-16/production_decision_value.py
"""
import glob, importlib.util, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); M = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location('s70', os.path.join(os.path.dirname(M), 'scripts', '70_Decision_Value_Backtest.py'))
s70 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s70)
K = ['crop', 'fold', 'horizon_weeks', 'market_id', 'week_start']


def norm(d):
    d['crop'] = d['crop'].astype(str); d['variant'] = d['variant'].astype(str)
    for c in ('fold', 'horizon_weeks', 'market_id'):
        d[c] = d[c].astype(int)
    d['week_start'] = pd.to_datetime(d['week_start'])
    return d


def load_production():
    lv = norm(pd.read_parquet(os.path.join(M, 'ablation_market_predictions.parquet'), columns=K + ['variant', 'y_true', 'y_pred'], filters=[('variant', 'in', ['M0', 'M1', 'M6'])]))
    dl = norm(pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(M, '_selection_test_2026-12-04', 'delta_preds_*.parquet'))], ignore_index=True))
    w = lv.pivot_table(index=K, columns='variant', values='y_pred').reset_index()
    dw = dl.pivot_table(index=K + ['last_log', 'y_log'], columns='variant', values='pred_log').reset_index()
    x = w.merge(dw, on=K).dropna(subset=['M0', 'M1', 'M6', 'M0_delta', 'M1_delta', 'M6_delta'])
    level = (x.crop == 'tomato') & (x.horizon_weeks > 1)
    x['y_true'] = np.expm1(x.y_log)
    kc = ['crop', 'horizon_weeks', 'market_id', 'week_start']
    out = {v: pd.Series(np.where(level, x[v], np.expm1(x[v + '_delta'])), index=pd.MultiIndex.from_frame(x[kc])) for v in ('M0', 'M6')}
    truth = x.set_index(kc)[['y_true', 'fold']]
    return out, truth


s70.load_predictions = load_production
s70.OUT = HERE
s70.main()
