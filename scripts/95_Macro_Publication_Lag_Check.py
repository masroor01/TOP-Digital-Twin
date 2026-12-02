# -*- coding: utf-8 -*-
"""
Script 95 -- Does the same-month macro join flatter the layered models? (audit 2026-11-10)
=========================================================================================
The macro layer is joined on the forecast week's own calendar month (panel_layers.join_macro), so a week sees values that
were published later (WPI about two weeks after the month, IIP and trade data later still). This script trains M0, M2 and
M6 twice with Script 15's folds, seeds and parameters -- once with the original join and once with each series shifted by
its approximate release lag (TWIN_MACRO_LAG=release, lags in panel_layers.MACRO_RELEASE_LAG_MONTHS) -- and compares skill
against no-change (fold-averaged, as in Script 94).

Usage (from the repository root):
  python scripts/95_Macro_Publication_Lag_Check.py run       two Script 15 passes into Model_Output/_macro_lag_runs/ (~45 min, CPU)
  python scripts/95_Macro_Publication_Lag_Check.py compare [panel.csv]
                                                             writes Model_Output/table_macro_publication_lag_check.csv; the
                                                             no-change price is read from the panel the runs used
                                                             (default data/agmarknet_weekly/top_weekly_panel.csv)
"""
import os, sys, subprocess
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(BASE, 'Model_Output', '_macro_lag_runs')
TABLE = os.path.join(BASE, 'Model_Output', 'table_macro_publication_lag_check.csv')
S15 = os.path.join(BASE, 'scripts', '15_Ablation_Study_M0_M4.py')
MODES = ('none', 'release')


def run_one(out):
    """Script 15 with OUT_DIR redirected, per-market output, and variants M0, M2, M6 only (published tables untouched)."""
    src = open(S15, encoding='utf-8').read()
    reps = [("OUT_DIR  = os.path.join(BASE, 'Model_Output')", f"OUT_DIR  = {out!r}"),
            ("MARKET_LEVEL_DIAGNOSTIC = False", "MARKET_LEVEL_DIAGNOSTIC = True"),
            ("    MODEL_FEATURE_SETS = {a: MODEL_FEATURE_SETS[a], b: MODEL_FEATURE_SETS[b]}",
             "    MODEL_FEATURE_SETS = {k: MODEL_FEATURE_SETS[k] for k in ('M0', 'M2', 'M6')}")]
    for a, b in reps:
        assert src.count(a) == 1, 'Script 15 changed; update this patch: ' + a
        src = src.replace(a, b)
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, os.path.dirname(S15)); sys.argv = [S15]
    exec(compile(src, S15, 'exec'), {'__name__': '__main__', '__file__': S15})


def run():
    env = dict(os.environ, TWIN_LGBM_DEVICE=os.environ.get('TWIN_LGBM_DEVICE', 'cpu'))
    procs = []
    for mode in MODES:
        out = os.path.join(RUNS, 'lag_' + mode); os.makedirs(out, exist_ok=True)
        log = open(os.path.join(RUNS, f'lag_{mode}.log'), 'w')
        procs.append(subprocess.Popen([sys.executable, __file__, '_one', out], env=dict(env, TWIN_MACRO_LAG=mode), stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    print('[95] runs finished, exit codes', codes)


def compare(panel_path):
    pan = pd.read_csv(panel_path, usecols=['crop', 'market_id', 'week_start', 'modal_price_weighted'], parse_dates=['week_start']).dropna(subset=['market_id'])
    pan['market_id'] = pan.market_id.astype(int)
    folds = {}
    for mode in MODES:
        p = pd.read_csv(os.path.join(RUNS, 'lag_' + mode, 'dm_market_level_predictions.csv'), parse_dates=['week_start'])
        p['market_id'] = p.market_id.astype(int)
        p = p.merge(pan, on=['crop', 'market_id', 'week_start'], how='left').dropna(subset=['modal_price_weighted'])
        p['ae'] = (p.y_true - p.y_pred).abs(); p['nae'] = (p.y_true - p.modal_price_weighted).abs()
        folds[mode] = p.groupby(['variant', 'crop', 'horizon_weeks', 'fold'])[['ae', 'nae']].mean()
    rows = []
    for mode, f in folds.items():
        sk = ((1 - f.ae / f.nae) * 100).groupby(level=[0, 1, 2]).mean().unstack(0)
        wins = (f.ae.unstack(0).M6 < f.ae.unstack(0).M0).groupby(level=[0, 1]).sum()
        rows.append(sk.add_prefix('skill_').assign(macro_join=mode, M6_minus_M0=sk.M6 - sk.M0, M2_minus_M0=sk.M2 - sk.M0, M6_beats_M0_folds=wins))
    t = pd.concat(rows).reset_index().round(2)
    t.to_csv(TABLE, index=False)
    w = t.pivot_table(index=['crop', 'horizon_weeks'], columns='macro_join', values='M6_minus_M0')
    w['change'] = w['release'] - w['none']
    print(w.round(1).to_string())
    print('[95] saved', TABLE)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == '_one':
        run_one(sys.argv[2])
    elif mode == 'run':
        run()
    elif mode == 'compare':
        compare(sys.argv[2] if len(sys.argv) > 2 else os.path.join(BASE, 'data', 'agmarknet_weekly', 'top_weekly_panel.csv'))
