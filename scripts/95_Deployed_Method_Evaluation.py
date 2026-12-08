"""
Script 95 -- dashboard performance figures for the method now deployed (2026-12-08).

Since 4 December 9 of the 12 production models predict the CHANGE from the origin-week price and 3 (tomato 4/13/26 weeks)
the price LEVEL (Script 23, target_modes.json). The dashboard's accuracy, direction, range-band and M1-vs-M6 figures still
came from level-only predictions. This script rebuilds them from saved out-of-sample predictions (no refit):
  level  : Model_Output/ablation_market_predictions.parquet            (Script 15, 26 Nov)
  change : Model_Output/_selection_test_2026-12-04/delta_preds_*.parquet
taking, per (crop, horizon), the target the production model uses. Same five test years. Actual and origin prices are the
ones of the 4 December run, and only market-weeks present for both targets and M0/M1/M6 are scored (as in that test).

Skill = (1 - MAE / MAE of carrying the origin price forward) x 100, averaged over the five folds.

Gate: the M6 skill must reproduce web/data/table_horizon_reliability.csv (the 4 December test), else nothing is written.
Caveat: the change target was chosen using these same folds, so figures for the nine change cells lean optimistic.

Both prediction inputs are local files (not in the repository); set TWIN_PRED_DIR to the Model_Output folder holding them.
Outputs go to Model_Output/deployed_method/ (research tables in Model_Output/ are left untouched).
With --apply the dashboard's copies under web/data/ and model_uncertainty.json are replaced as well.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED_DIR = os.environ.get('TWIN_PRED_DIR', os.path.join(BASE, 'Model_Output'))
OUT = os.path.join(BASE, 'Model_Output', 'deployed_method')
WEB = os.path.join(BASE, 'web', 'data')
PROD = os.path.join(BASE, 'Model_Output', 'production_models')
KEYS = ['crop', 'fold', 'horizon_weeks', 'market_id', 'week_start']
VARIANTS = ['M0', 'M1', 'M6']


def norm(d):
    d['crop'] = d['crop'].astype(str)
    for c in ('fold', 'horizon_weeks', 'market_id'):
        d[c] = d[c].astype(int)
    return d


def combined():
    modes = json.load(open(os.path.join(PROD, 'target_modes.json'), encoding='utf-8'))
    lv = pd.read_parquet(os.path.join(PRED_DIR, 'ablation_market_predictions.parquet'),
                         columns=KEYS + ['variant', 'y_pred'], filters=[('variant', 'in', VARIANTS)])
    lv = norm(lv)
    lv['col'] = lv['variant'].astype(str) + '_level'
    lv['pred_log'] = np.log1p(lv['y_pred'])
    files = sorted(glob.glob(os.path.join(PRED_DIR, '_selection_test_2026-12-04', 'delta_preds_*.parquet')))
    dl = norm(pd.concat([pd.read_parquet(f) for f in files], ignore_index=True))
    dl['col'] = dl['variant'].astype(str)
    wide = pd.concat([lv[KEYS + ['col', 'pred_log']], dl[KEYS + ['col', 'pred_log']]]).pivot_table(
        index=KEYS, columns='col', values='pred_log', aggfunc='first').reset_index()
    wide = wide.merge(dl[dl['col'] == 'M6_delta'][KEYS + ['last_log', 'y_log']], on=KEYS, how='inner')
    wide = wide.dropna(subset=[f'{v}_{t}' for v in VARIANTS for t in ('level', 'delta')])
    mode = np.array([modes[f'{c}_{h}w'] for c, h in zip(wide['crop'], wide['horizon_weeks'])])
    parts = []
    for v in VARIANTS:
        d = wide[KEYS].copy()
        d['variant'] = v
        d['y_true'] = np.expm1(wide['y_log'])
        d['origin_price'] = np.expm1(wide['last_log'])
        d['y_pred'] = np.expm1(np.where(mode == 'delta', wide[f'{v}_delta'], wide[f'{v}_level']))
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def skill_table(df):
    d = df.assign(err=(df['y_true'] - df['y_pred']).abs(), err_nc=(df['y_true'] - df['origin_price']).abs(),
                  sq=(df['y_true'] - df['y_pred']) ** 2)
    f = d.groupby(['variant', 'crop', 'horizon_weeks', 'fold']).agg(mae=('err', 'mean'), nc=('err_nc', 'mean'), mse=('sq', 'mean'))
    f['skill'] = (1 - f['mae'] / f['nc']) * 100
    f['rmse'] = np.sqrt(f['mse'])
    return f.groupby(level=['variant', 'crop', 'horizon_weeks'])[['skill', 'rmse']].mean()


def main():
    apply = '--apply' in sys.argv
    df = combined()
    print(f'scored market-weeks per variant: {len(df) // len(VARIANTS):,}')
    sk = skill_table(df)

    rel = pd.read_csv(os.path.join(WEB, 'table_horizon_reliability.csv'))
    got = np.array([sk.loc[('M6', r.crop, r.horizon_weeks), 'skill'] for r in rel.itertuples()])
    gap = np.abs(got - rel['skill_vs_no_change'].to_numpy())
    print(f'gate: largest difference from the 4 December table = {gap.max():.2f} skill points')
    if gap.max() > 0.15:
        sys.exit('GATE FAILED -- nothing written')

    os.makedirs(OUT, exist_ok=True)
    comp = sk['skill'].unstack('variant')[['M1', 'M6']].round(1).reset_index()
    comp = comp[['crop', 'horizon_weeks', 'M1', 'M6']]
    comp.to_csv(os.path.join(OUT, 'table_model_comparison.csv'), index=False)

    unc = {}
    m6 = df[df['variant'] == 'M6']
    for (c, h), g in m6.groupby(['crop', 'horizon_weeks']):
        unc[f'{c}_{h}w'] = {'rmse': round(float(sk.loc[('M6', c, h), 'rmse']), 1),
                            'wape': round(float(100 * (g['y_true'] - g['y_pred']).abs().sum() / g['y_true'].sum()), 1)}
    with open(os.path.join(OUT, 'model_uncertainty.json'), 'w', encoding='utf-8') as f:
        json.dump(unc, f, indent=2)

    with tempfile.TemporaryDirectory() as tmp:
        pred = os.path.join(tmp, 'deployed_predictions.csv')
        df.to_csv(pred, index=False)
        env = dict(os.environ, TWIN_EVAL_PRED=pred, TWIN_EVAL_OUT=OUT, PYTHONIOENCODING='utf-8')
        # Script 46 also reads the (unchanged) naive series from Model_Output/ablation_predictions.csv.
        # Feature importance explains the saved production models. For a change model it explains the predicted CHANGE.
        panel = os.path.join(tmp, 'top_weekly_panel.csv')
        pd.concat([pd.read_csv(os.path.join(BASE, 'data', 'agmarknet_weekly', f'{c}_weekly_panel.csv'))
                   for c in ('tomato', 'onion', 'potato')]).to_csv(panel, index=False)
        env['TWIN_EVAL_PANEL'] = panel
        for script in ('46_Directional_Accuracy_Test.py', '47_Market_Level_Accuracy.py', '88_Regime_Outcomes_and_Bands.py',
                       '25_Horizon_SHAP_Analysis.py'):
            r = subprocess.run([sys.executable, os.path.join(BASE, 'scripts', script)], env=env, capture_output=True, text=True, encoding='utf-8')
            with open(os.path.join(OUT, script.replace('.py', '.log')), 'w', encoding='utf-8') as f:
                f.write(r.stdout + r.stderr)
            if r.returncode:
                sys.exit(f'{script} failed:\n{r.stderr[-2000:]}')
            print(f'ran {script}')

    if apply:
        for name in ('table_model_comparison.csv', 'table_directional_accuracy.csv', 'table_market_level_accuracy.csv', 'regime_outcomes.json',
                     'table_shap_by_layer.csv', 'table_shap_top_features.csv'):
            shutil.copy(os.path.join(OUT, name), os.path.join(WEB, name))
        for dst in (os.path.join(PROD, 'model_uncertainty.json'), os.path.join(WEB, 'production_models', 'model_uncertainty.json')):
            shutil.copy(os.path.join(OUT, 'model_uncertainty.json'), dst)
        print('dashboard copies replaced')


if __name__ == '__main__':
    main()
