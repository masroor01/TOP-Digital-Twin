# -*- coding: utf-8 -*-
"""
Script 23 — Train Production Models (for the Simulation Dashboard)
========================================================================
Script 15 trains and discards models on every CV fold — none are ever
saved as a reusable artifact. This script trains ONE final, deployable
LightGBM model per (crop, horizon) — 3 crops x 4 horizons = 12 models —
using the M6 feature set (the full pipeline: price, arrivals, macro,
climate, satellite, infrastructure, policy) so the dashboard can let a
user toggle any of those inputs and see the price response.

Feature engineering is identical to Script 15's M6 variant (same lags,
rolling stats, seasonality, and all 6 data-layer joins) — duplicated here
rather than imported because Script 15 is a top-level script that runs
its whole ablation study on import.

Training procedure per (crop, horizon):
  1. Fit with early stopping on a held-out tail (last 26 weeks) to find
     the right number of trees (best_iteration).
  2. Refit on the FULL history (2017 through the latest available week)
     using that fixed tree count —
     standard "validate then refit on everything" practice for a
     production model, so the final model isn't wasting the most recent
     6 months of data on validation alone.

Outputs (Model_Output/production_models/):
  {crop}_{h}w.joblib        the trained LGBMRegressor
  feature_columns.json      exact feature list + dtype per model (dashboard
                             must build the input vector in this order)
  reference_rows.csv        latest available feature vector per (crop,
                             market) — dashboard's baseline "current state"
                             for the scenario simulator. Also carries
                             last_observed_price/date (the true last
                             non-imputed trade, separate from the possibly-
                             imputed "latest" row) and pct_imputed_last_52w
                             (data-sufficiency signal for thin-data markets)
  feature_ranges.json       observed min/median/max per raw input feature,
                             for setting sensible dashboard slider bounds
  model_uncertainty.json    validated M6 RMSE/MAPE per (crop, horizon) from
                             Script 15's CV results, for uncertainty bands

Run: python scripts/23_Train_Production_Models.py
"""

import io, os, sys, json, warnings
import pandas as pd
import numpy as np
import lightgbm as lgb
from gpu_utils import lgbm_gpu_params
import joblib
warnings.filterwarnings('ignore')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AGM_FILE = os.path.join(BASE, 'data', 'agmarknet_weekly', 'top_weekly_panel.csv')
CMIE_FILE= os.path.join(BASE, 'data', 'cmie_macro',      'cmie_macro_2017_2025.csv')
RBI_FILE = os.path.join(BASE, 'data', 'rbi_dbie',        'rbi_dbie_macro_2017_2025.csv')
PPAC_FILE= os.path.join(BASE, 'data', 'ppac_macro',      'ppac_diesel_lpg_2017_2025.csv')
SAT_FILE = os.path.join(BASE, 'data', 'satellite_climate', 'crop_weekly_features.csv')
WAGE_FILE  = os.path.join(BASE, 'data', 'labour_wages',   'wage_agri_state_monthly.csv')
COLD_FILE  = os.path.join(BASE, 'data', 'infrastructure', 'cold_storage_by_state.csv')
ROAD_FILE  = os.path.join(BASE, 'data', 'infrastructure', 'road_density_state_annual.csv')
POLICY_FILE= os.path.join(BASE, 'data', 'policy_trade',   'policy_weekly_features.csv')
OUT_DIR  = os.path.join(BASE, 'Model_Output', 'production_models')
os.makedirs(OUT_DIR, exist_ok=True)

CROPS    = ['tomato', 'onion', 'potato']
HORIZONS = [1, 4, 13, 26]
SEED     = 42
VAL_WEEKS = 26   # held-out tail for early-stopping tree-count selection
HISTORY_WEEKS = 104   # 2 years of actual price kept per market, for the dashboard's line chart

# CHANGE-TARGET MODELS. These (crop, horizon) pairs predict the log CHANGE from the origin-week price
# (target - log_price) instead of the level. Mode of every model is saved to target_modes.json and consumers add
# log_price back via scripts/prod_target.py.
#   2026-12-03: potato 13/26 and onion 13/26. With the level target their early stopping on the 26-week validation
#     tail kept 1-10 trees (the tail is a level regime shift: potato prices fell, onion rose; trees cannot extrapolate
#     a level); a 5-fold rolling-origin test gave level -73.6 / -33.7 / +1.2 / +15.7 vs change +2.8 / +17.4 / +7.9 / +25.1
#     (Model_Output/_delta_target_test_2026-12-03/).
#   2026-12-04: onion 1/4, potato 1/4, tomato 1. Pre-registered selection test (Model_Output/_selection_test_2026-12-04/):
#     the change target beat the level target by >= 3 skill points and was worse in <= 2 of 5 folds in these cells
#     (onion 1w -30.3 -> -3.9, 4w -14.5 -> -7.8; potato 1w -41.0 -> -30.6, 4w -32.6 -> -18.5; tomato 1w -11.1 -> -0.3).
#     Still at or below a no-change guess in all five, which the dashboard flags (web/data/table_horizon_reliability.csv).
#   Left on the level target: tomato 4/13/26 (change target worse: 12.1 -> 9.2, 33.5 -> 18.6, 34.0 -> 28.5).
DELTA_MODELS = {('potato', 1), ('potato', 4), ('potato', 13), ('potato', 26),
                ('onion', 1), ('onion', 4), ('onion', 13), ('onion', 26),
                ('tomato', 1)}

LGBM_PARAMS = dict(
    objective='regression', metric='rmse', n_estimators=1000,
    learning_rate=0.05, num_leaves=127, max_depth=-1,
    min_child_samples=20, feature_fraction=0.8, bagging_fraction=0.8,
    bagging_freq=5, reg_alpha=0.1, reg_lambda=0.1, n_jobs=-1,
    random_state=SEED, verbose=-1,
)
LGBM_PARAMS.update(lgbm_gpu_params())

# See scripts/15_Ablation_Study_M0_M4.py for the full rationale: Script 30's
# stress test found the unconstrained model predicts the WRONG SIGN for
# onion export-duty/ban scenarios (price up, when the real 2023-24 episode
# crashed -46%), traced to Script 29's finding that these policy features
# are set REACTIVELY to already-elevated prices. Domain knowledge (export
# restriction -> price does not rise) is imposed directly rather than left
# for the model to infer from that confounded signal.
POLICY_MONOTONE = {'export_banned': -1, 'export_duty_pct': -1, 'mep_usd_per_tonne': -1}


def build_monotone(fcols):
    if not any(c in POLICY_MONOTONE for c in fcols):
        return None
    return [POLICY_MONOTONE.get(c, 0) for c in fcols]


# Oversampling -- TRIED AND REVERTED. See scripts/15_Ablation_Study_M0_M4.py
# for the full account: neither 10x/basic nor 50x/intermediate recovered a
# meaningful counterfactual magnitude (an identification problem -- duty,
# MEP, and the ban only ever moved together in one episode -- not a
# training-signal problem), and both cost real accuracy. Reverted to
# constraint-only. The policy counterfactual magnitude is now estimated
# directly from the 2023-24 episode via Synthetic Difference-in-Differences
# (Script 31), not asked of this forecasting model.
OVERSAMPLE_FACTOR = 1


def build_sample_weight(X, mono):
    return None

LAG_WEEKS = [1, 2, 3, 4, 8, 13, 26, 52]
ROLL_WINS = [4, 8, 13]

print('=' * 65)
print('SCRIPT 23: TRAIN PRODUCTION MODELS (M6, for dashboard)')
print('=' * 65)

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD + JOIN ALL LAYERS (identical to Script 15)
# ─────────────────────────────────────────────────────────────────────────────
print('\n[1] Loading panel + all layers ...')
df = pd.read_csv(AGM_FILE, parse_dates=['week_start'])
# BUG FOUND 2026-08-14 (full-layer audit): this upper bound was a hardcoded
# copy-paste leftover, same failure shape as the earlier 2025-12-31 cap
# (see git history) -- it silently discarded every row from the 2026-08-03/
# 2026-08-10 merge (Script 09e) BEFORE any feature engineering, so a full
# retrain that appeared to succeed was actually training and building
# reference_rows.csv from the exact same stale 2026-07-27 cutoff as before.
# Caught because two brand-new markets whose ONLY real rows are 2026-08-03/
# 08-10 (Alwal,RBZ / Goraya APMC) were silently absent from reference_rows.csv
# entirely, not just flagged sufficient_history=False. This is a PRODUCTION
# script, not a fixed-evaluation-window study like Script 15 -- it should
# never need a manually-maintained upper date bound at all; the panel's own
# real max date is the only limit that should apply. Left a generous bound
# here (not removed outright) only as a sanity guard against a corrupted
# future-dated row, matching Scripts 09/15/17's convention.
df = df[(df['week_start'] >= '2017-01-01') & (df['week_start'] <= '2030-12-31')]
df = df.sort_values(['crop', 'market', 'week_start']).reset_index(drop=True)
df['year']  = df['week_start'].dt.year
df['month'] = df['week_start'].dt.month

macro_dfs = [pd.read_csv(f) for f in [CMIE_FILE, RBI_FILE, PPAC_FILE] if os.path.exists(f)]
macro = macro_dfs[0]
for m in macro_dfs[1:]:
    macro = macro.merge(m, on=['year', 'month'], how='outer', suffixes=('', '_dup'))
    macro = macro[[c for c in macro.columns if not c.endswith('_dup')]]
macro = macro.drop(columns=[c for c in ['date', 'date_x', 'date_y'] if c in macro.columns])
MACRO_COLS = [c for c in macro.columns if c not in ('date', 'year', 'month')]
df = df.merge(macro, on=['year', 'month'], how='left')

sat = pd.read_csv(SAT_FILE, parse_dates=['week_start'])
ERA5_COLS   = ['era5_tmax', 'era5_tmin', 'era5_tmean', 'era5_dtr', 'era5_heat_35', 'era5_heat_38']
CHIRPS_COLS = ['chirps_rain_mm', 'chirps_rain_max', 'chirps_excess']
S2_COLS     = ['s2_ndvi', 's2_evi', 's2_valid_frac', 's2_ndvi_anom']
MODIS_COLS  = ['modis_ndvi', 'modis_evi', 'modis_lst_mean', 'modis_lst_max', 'modis_lst_frac35']
roll_specs = [
    ('era5_heat_35', 'sum', [4, 8]), ('chirps_rain_mm', 'sum', [4, 8]),
    ('s2_ndvi', 'mean', [4]), ('s2_ndvi_anom', 'mean', [4]), ('modis_lst_mean', 'mean', [4]),
]
roll_cols = []
for col, func, windows in roll_specs:
    if col not in sat.columns:
        continue
    for w in windows:
        new_col = f'{col}_roll{w}'
        agg = 'sum' if func == 'sum' else 'mean'
        sat[new_col] = (sat.groupby('crop')[col]
                           .transform(lambda x: x.shift(1).rolling(w, min_periods=2).agg(agg)))
        roll_cols.append(new_col)
CLIMATE_FEATS = [c for c in ERA5_COLS + CHIRPS_COLS if c in sat.columns]
CLIMATE_FEATS += [c for c in roll_cols if any(s in c for s in ['era5_heat', 'chirps_rain'])]
SAT_FEATS = [c for c in S2_COLS + MODIS_COLS if c in sat.columns]
SAT_FEATS += [c for c in roll_cols if any(s in c for s in ['s2_', 'modis_'])]
df = df.merge(sat[['week_start', 'crop'] + CLIMATE_FEATS + SAT_FEATS], on=['crop', 'week_start'], how='left')

INFRA_FEATS, POLICY_FEATS = [], []
if os.path.exists(WAGE_FILE):
    wages = pd.read_csv(WAGE_FILE)[['state', 'year', 'month', 'wage_agri_men', 'wage_agri_women']]
    df = df.merge(wages, on=['state', 'year', 'month'], how='left')
    INFRA_FEATS += ['wage_agri_men', 'wage_agri_women']
if os.path.exists(COLD_FILE):
    cold = pd.read_csv(COLD_FILE)[['state', 'n_facilities', 'capacity_mt']]
    cold = cold.rename(columns={'n_facilities': 'cold_storage_n_facilities', 'capacity_mt': 'cold_storage_capacity_mt'})
    df = df.merge(cold, on=['state'], how='left')
    INFRA_FEATS += ['cold_storage_n_facilities', 'cold_storage_capacity_mt']
if os.path.exists(ROAD_FILE):
    road = pd.read_csv(ROAD_FILE)[['state', 'year', 'road_density_per_100_sqkm']]
    df = df.merge(road, on=['state', 'year'], how='left')
    INFRA_FEATS += ['road_density_per_100_sqkm']
if os.path.exists(POLICY_FILE):
    policy_cols = ['export_banned', 'mep_usd_per_tonne', 'export_duty_pct',
                   'market_intervention_flag', 'operation_greens_active']
    policy = pd.read_csv(POLICY_FILE, parse_dates=['week_start'])[['crop', 'week_start'] + policy_cols]
    df = df.merge(policy, on=['crop', 'week_start'], how='left')
    POLICY_FEATS += policy_cols

print(f'  Panel joined: {len(df):,} rows x {df.shape[1]} columns')


# ─────────────────────────────────────────────────────────────────────────────
# 2. FEATURE ENGINEERING (identical to Script 15)
# ─────────────────────────────────────────────────────────────────────────────
print('\n[2] Engineering features ...')

def build_features(df_in):
    # FIXED 2026-08-14 (full-layer audit, part 2): every groupby/sort in this
    # function used to key on 'market' NAME, not market_id. A few market
    # names repeat across different states (e.g. "Fatehabad APMC" in both
    # Haryana and Uttar Pradesh) -- grouping by name silently interleaves
    # TWO physically different markets' price series into one shift/rolling
    # computation, corrupting every lag/rolling feature (price_lag_*,
    # price_roll_*, arr_lag_*, arr_roll_*, price_yoy) for BOTH markets, for
    # their entire history, not just the latest row. This is a deeper bug
    # than the reference-row grouping fixed earlier today -- that fix only
    # stopped one of the two markets from being silently dropped; this fix
    # is needed for either market's features to be computed correctly at
    # all. Found by the user reporting an unexpected "insufficient history"
    # warning for Fatehabad APMC despite it having 9 years of real data --
    # traced to price_lag_1 being NaN due to this exact interleaving.
    out = {}
    for crop in CROPS:
        sub = df_in[df_in['crop'] == crop].copy()
        sub = sub.sort_values(['market_id', 'week_start'])
        sub['log_price'] = np.log1p(sub['modal_price_weighted'])
        for lag in LAG_WEEKS:
            sub[f'price_lag_{lag}'] = sub.groupby('market_id')['log_price'].shift(lag)
        for w in ROLL_WINS:
            g = sub.groupby('market_id')['log_price']
            sub[f'price_roll_mean_{w}'] = g.transform(lambda x: x.shift(1).rolling(w, min_periods=2).mean())
            sub[f'price_roll_std_{w}']  = g.transform(lambda x: x.shift(1).rolling(w, min_periods=2).std())
        if 'arrivals_tonnes_week' in sub.columns:
            sub['log_arr'] = np.log1p(sub['arrivals_tonnes_week'].clip(lower=0))
            for lag in [1, 2, 4]:
                sub[f'arr_lag_{lag}'] = sub.groupby('market_id')['log_arr'].shift(lag)
            for w in [4, 8]:
                sub[f'arr_roll_mean_{w}'] = sub.groupby('market_id')['log_arr'].transform(
                    lambda x: x.shift(1).rolling(w, min_periods=2).mean())
        sub['price_yoy'] = sub.groupby('market_id')['log_price'].shift(52)
        sub['week_num'] = sub['week_start'].dt.isocalendar().week.astype(int)
        sub['sin_week'] = np.sin(2 * np.pi * sub['week_num'] / 52)
        sub['cos_week'] = np.cos(2 * np.pi * sub['week_num'] / 52)
        sub['sin2_week'] = np.sin(4 * np.pi * sub['week_num'] / 52)
        sub['cos2_week'] = np.cos(4 * np.pi * sub['week_num'] / 52)
        m = sub['week_start'].dt.month
        if crop == 'tomato':
            sub['season_peak_arrival'] = m.isin([11, 12, 1, 2]).astype(int)
            sub['season_lean']         = m.isin([5, 6, 7]).astype(int)
            sub['season_kharif']       = m.isin([8, 9, 10]).astype(int)
        elif crop == 'onion':
            sub['season_rabi_arrival'] = m.isin([2, 3, 4, 5]).astype(int)
            sub['season_lean']         = m.isin([9, 10, 11]).astype(int)
            sub['season_kharif']       = m.isin([8, 9]).astype(int)
        elif crop == 'potato':
            sub['season_harvest']      = m.isin([2, 3, 4]).astype(int)
            sub['season_storage']      = m.isin([5, 6, 7, 8, 9]).astype(int)
            sub['season_lean']         = m.isin([10, 11]).astype(int)
        # market_enc used to be pd.Categorical(sub['market']).codes -- two
        # same-named markets in different states would get the IDENTICAL
        # code, making this feature unable to distinguish them at all.
        # Categorical on market_id instead (still a compact, model-friendly
        # integer code, just keyed on the actual unique identifier).
        if 'market_id' in sub.columns:
            sub['market_enc'] = pd.Categorical(sub['market_id']).codes
        for col in ['state']:
            if col in sub.columns:
                sub[f'{col}_enc'] = pd.Categorical(sub[col]).codes
        sub['year_trend'] = sub['week_start'].dt.year - 2017
        out[crop] = sub
    return out

feat = build_features(df)

# ORIGIN-WEEK PRICE ADDED 2026-10-27 (Script 80/81 finding): the feature sets used to hold price lags starting at
# t-1 and never the origin-week price p(t) itself, so an "h-week" forecast saw prices only up to t-1 while the
# persistence baseline used p(t). 'log_price' (= log1p of the origin week's price) is now a price feature.
PRICE_FEATS = (
    ['log_price'] +
    [f'price_lag_{lag}' for lag in LAG_WEEKS] +
    [f'price_roll_mean_{w}' for w in ROLL_WINS] +
    [f'price_roll_std_{w}' for w in ROLL_WINS] +
    ['price_yoy', 'sin_week', 'cos_week', 'sin2_week', 'cos2_week',
     'week_num', 'year_trend', 'market_enc', 'state_enc',
     'season_peak_arrival', 'season_lean', 'season_kharif',
     'season_rabi_arrival', 'season_harvest', 'season_storage']
)
ARR_FEATS = (
    ['log_arr'] + [f'arr_lag_{lag}' for lag in [1, 2, 4]] +
    [f'arr_roll_mean_{w}' for w in [4, 8]]
)
M6_FEATS = PRICE_FEATS + ARR_FEATS + MACRO_COLS + CLIMATE_FEATS + SAT_FEATS + INFRA_FEATS + POLICY_FEATS

print(f'  M6 feature list: {len(M6_FEATS)} candidate columns')


# ─────────────────────────────────────────────────────────────────────────────
# 3. TRAIN + SAVE ONE MODEL PER (crop, horizon)
# ─────────────────────────────────────────────────────────────────────────────
print('\n[3] Training production models (M6, full history) ...\n')

feature_columns = {}
target_modes = {}
reference_rows = []
history_rows = []
staleness = {}

for crop in CROPS:
    df_crop = feat[crop]
    fcols = [c for c in M6_FEATS if c in df_crop.columns]

    for h in HORIZONS:
        df_h = df_crop.copy()
        df_h['target'] = df_h.groupby('market_id')['log_price'].shift(-h)
        required = ['target', 'price_lag_1']
        delta_mode = (crop, h) in DELTA_MODELS
        if delta_mode:
            # change target needs the origin-week price on every training row
            required.append('log_price')
        df_h = df_h.dropna(subset=[c for c in required if c in df_h.columns])
        if delta_mode:
            df_h['target'] = df_h['target'] - df_h['log_price']

        max_date = df_h['week_start'].max()
        val_cutoff = max_date - pd.Timedelta(weeks=VAL_WEEKS)

        # Train filtered on TARGET date (week_start + h weeks), not just
        # origin week -- filtering only on week_start <= val_cutoff let
        # training rows near val_cutoff carry targets landing past
        # val_cutoff, inside the validation window, leaking val-window
        # information into the fit that eval_set (X_va/y_va) is then scored
        # against for early stopping (which picks best_iter, the tree count
        # used below for the final full-data refit). Identical fix/rationale
        # as Script 12.
        train = df_h[df_h['week_start'] + pd.Timedelta(weeks=h) <= val_cutoff]
        val   = df_h[df_h['week_start'] > val_cutoff]

        X_tr, y_tr = train[fcols].fillna(0), train['target']
        X_va, y_va = val[fcols].fillna(0), val['target']

        mono = build_monotone(fcols)
        fit_params = dict(LGBM_PARAMS)
        if mono is not None:
            fit_params['monotone_constraints'] = mono
        sw_tr = build_sample_weight(X_tr, mono)

        model = lgb.LGBMRegressor(**fit_params)
        model.fit(X_tr, y_tr, sample_weight=sw_tr, eval_set=[(X_va, y_va)],
                  callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
        best_iter = model.best_iteration_ or LGBM_PARAMS['n_estimators']

        # Refit on ALL data (train + val) using the tree count found above
        final_params = dict(fit_params)
        final_params['n_estimators'] = best_iter
        final_model = lgb.LGBMRegressor(**final_params)
        X_all, y_all = df_h[fcols].fillna(0), df_h['target']
        sw_all = build_sample_weight(X_all, mono)
        final_model.fit(X_all, y_all, sample_weight=sw_all)

        model_path = os.path.join(OUT_DIR, f'{crop}_{h}w.joblib')
        joblib.dump(final_model, model_path)
        feature_columns[f'{crop}_{h}w'] = fcols
        target_modes[f'{crop}_{h}w'] = 'delta' if delta_mode else 'level'

        print(f'  {crop:7s} h={h:>2}w [{"delta" if delta_mode else "level":5s}] | trees={best_iter:>4} (from val) | '
              f'refit on {len(df_h):,} rows | saved {os.path.basename(model_path)}')

    # Reference rows: latest available feature vector per market, for the
    # dashboard's baseline "current state" (built once per crop, reused
    # across all 4 horizon models since features are the same up to target)
    #
    # FIXED 2026-08-14 (full-layer audit): grouping used to be by 'market'
    # NAME, not market_id. A handful of market names repeat across
    # different states (e.g. "Fatehabad APMC" exists in both Haryana and
    # Uttar Pradesh) -- groupby('market') silently collapsed each such
    # pair into ONE row, so one of the two real, independently-tracked
    # markets got no reference row at all (not even flagged, just absent).
    # market_id is the panel's actual unique key; grouping by it gives
    # every physical market its own row.
    latest_idx = df_crop.sort_values('week_start').groupby('market_id').tail(1).index
    latest = df_crop.loc[latest_idx].copy()
    latest['crop'] = crop

    # Forward-fill macro/climate/policy columns for the dashboard's baseline
    # row only (NOT the training data above, which already saw whatever was
    # really available at each week). Found 2026-07-27: macro (CMIE/RBI/PPAC),
    # some climate (ERA5/CHIRPS), and policy (export ban/MEP/duty) sources all
    # lag behind the market panel's own latest week -- policy worst of all,
    # stuck at 2025-12-29, ~30 weeks behind. Since these columns are joined at
    # (crop, year/month) or (crop, week_start), not per-market, EVERY market's
    # baseline row was landing on a calendar gap and getting NaN, silently
    # disabling the corresponding "what-if" sliders for the whole dashboard
    # (first found with macro/climate; the export-price/duty sliders turned
    # out to have the exact same bug via the policy layer, missed in the
    # first pass since export_banned/market_intervention_flag are checkboxes
    # and don't visibly break the same way NaN does on a slider).
    # These values are identical across markets for a given crop/week (crop-
    # level joins), so forward-filling once per crop is exact, not an
    # approximation across markets.
    # SAT_FEATS added 2026-07-28: found modis_ndvi NaN at the reference row
    # for the newly-relocated potato zones -- Script 14 only forward-fills
    # MODIS 3 weeks, one week short of the grid's actual end date. Same root
    # cause as the macro/climate case above, just not visible before since
    # s2_ndvi (4-week ffill) always covered the gap for the original zones.
    stale_cols = [c for c in (MACRO_COLS + CLIMATE_FEATS + SAT_FEATS + POLICY_FEATS) if c in df_crop.columns]
    weekly = (df_crop[['week_start'] + stale_cols]
              .drop_duplicates(subset=['week_start'])
              .sort_values('week_start'))
    last_real = {c: weekly.loc[weekly[c].notna(), 'week_start'].max() for c in stale_cols}
    weekly[stale_cols] = weekly[stale_cols].ffill()
    grid_end_date = latest['week_start'].max()

    staleness[crop] = {}
    for c in stale_cols:
        d = last_real[c]
        if pd.notna(d) and d < grid_end_date:
            staleness[crop][c] = {'as_of': str(d.date()),
                                   'weeks_stale': int((grid_end_date - d).days // 7)}

    latest = latest.drop(columns=stale_cols).merge(weekly, on='week_start', how='left')

    # M5 wages (wage_agri_men/women) need the SAME forward-fill treatment as
    # the block above, but couldn't just be added to stale_cols: they're a
    # (state, year, month) join, not (crop, week_start) like every column
    # above, so a single per-week value isn't correct across different
    # states. Found 2026-09-21 (dashboard audit): wage_agri_men/women were
    # NaN for 100% of reference rows -- not a join bug (the historical
    # panel has real values), but this reference-row step never
    # forward-filled them at all, so every market's baseline silently had
    # no wage data and the dashboard's wage sliders could never render for
    # ANY market. Fixed with a per-state ffill, mirroring the crop-level
    # one above but grouped by state instead.
    wage_cols = [c for c in ['wage_agri_men', 'wage_agri_women'] if c in df_crop.columns]
    if wage_cols:
        wage_weekly = (df_crop[['state', 'week_start'] + wage_cols]
                       .drop_duplicates(subset=['state', 'week_start'])
                       .sort_values(['state', 'week_start']))
        last_real_wage = {c: (wage_weekly.loc[wage_weekly[c].notna(), 'week_start'].max())
                           for c in wage_cols}
        wage_weekly[wage_cols] = wage_weekly.groupby('state')[wage_cols].ffill()
        for c in wage_cols:
            d = last_real_wage[c]
            if pd.notna(d) and d < grid_end_date:
                staleness[crop][c] = {'as_of': str(d.date()),
                                       'weeks_stale': int((grid_end_date - d).days // 7)}
        latest = latest.drop(columns=wage_cols).merge(
            wage_weekly, on=['state', 'week_start'], how='left')

    # The panel imputes weeks with no real trading (see 'imputed' column) —
    # found in review that 58.6% of markets' LATEST row is imputed, which
    # would silently mislabel an estimated value as "last observed price"
    # in the dashboard. Attach the true last genuinely-observed (non-
    # imputed) price + its date per market, so the dashboard can be honest
    # about staleness instead of implying every row is a real trade.
    observed = df_crop[df_crop['imputed'] == 0].sort_values('week_start')
    last_observed = (observed.groupby('market_id')
                      .agg(last_observed_price=('modal_price_weighted', 'last'),
                           last_observed_date=('week_start', 'last')))
    latest = latest.merge(last_observed, on='market_id', how='left')

    # Data-sufficiency signal: % of the last 52 weeks that were imputed
    # (not a real trade) for this market — lets the dashboard flag thin-
    # data markets instead of presenting every prediction with equal
    # confidence regardless of how much real data backs it.
    recent = df_crop.sort_values('week_start').groupby('market_id').tail(52)
    pct_imputed = recent.groupby('market_id')['imputed'].mean().mul(100).rename('pct_imputed_last_52w')
    latest = latest.merge(pct_imputed, on='market_id', how='left')

    # Sufficient-history flag: markets that would NOT have qualified for
    # training (dropna(['target','price_lag_1']) above excludes any row
    # with no real week-before-last price -- i.e. brand-new/very sparse
    # markets) still get a reference row here, since this block builds one
    # per market unconditionally. That mismatch was found 2026-08-12 via a
    # live 1-week-ahead validation against fresh real data: a cluster of
    # onion markets with pct_imputed_last_52w == 0.0% (looks perfectly
    # clean by that metric) turned out to have exactly ONE week of history
    # ever -- their own first appearance in the panel -- so price_lag_1 and
    # every rolling/lag feature was genuinely NaN, and LightGBM's missing-
    # value split produced a confident-looking but ungrounded forecast
    # (~75%+ error vs the real outcome). pct_imputed_last_52w cannot catch
    # this because tail(52) silently returns fewer than 52 rows for a new
    # market, so a 1-real-week market scores 0% imputed by construction.
    # This flag instead asks the exact question training itself asks:
    # does this market have a real price one week before the reference
    # week at all. Downstream (dashboard, any validation) should suppress
    # or clearly caveat forecasts where this is False, the same way
    # pct_imputed_last_52w already gates the thin-data warning.
    latest['sufficient_history'] = latest['price_lag_1'].notna()
    n_insufficient = (~latest['sufficient_history']).sum()
    if n_insufficient:
        print(f'  {crop}: {n_insufficient} / {len(latest)} reference-row markets have '
              f'insufficient price history for a grounded forecast (price_lag_1 is NaN) '
              f'-- flagged via sufficient_history=False, not excluded from the file.')

    # Stale-reference flag: the market HAS real price history (sufficient_history
    # above can be True) but its most recent REAL trade is weeks old relative to
    # the reference week -- the cutoff row itself is carrying a long-gap fallback
    # value (imputed_method 'seasonal_median', a climatological average, not a
    # recent-momentum estimate) rather than anything connected to where the
    # market actually is right now. Found 2026-08-13 via live tomato validation:
    # a market showed 3 straight weeks of the IDENTICAL imputed price (the
    # seasonal-median fallback), so both the model's forecast and the naive
    # baseline were anchored on a stale climatological guess -- both missed the
    # real outcome badly, through no fault of either method. A single ordinary
    # 1-week imputed gap is normal and NOT flagged; only a real multi-week
    # reporting gap is, since that's what breaks the "recent price" assumption
    # both the model and the dashboard's naive comparison depend on.
    STALE_REFERENCE_WEEKS = 3
    days_since_real = (latest['week_start'] - latest['last_observed_date']).dt.days
    latest['stale_reference'] = (days_since_real >= STALE_REFERENCE_WEEKS * 7) | latest['last_observed_date'].isna()
    n_stale_ref = latest['stale_reference'].sum()
    if n_stale_ref:
        print(f'  {crop}: {n_stale_ref} / {len(latest)} reference-row markets have not had a '
              f'real trade in >={STALE_REFERENCE_WEEKS} weeks -- flagged via '
              f'stale_reference=True, not excluded from the file.')

    reference_rows.append(latest)

    # Price history (last 2 years per market): for the dashboard's
    # historical-context line chart, so forecasts plot against real actual
    # prices instead of a single disconnected baseline point.
    # Grouped by market_id (not name) for the same reason as latest_idx
    # above -- otherwise two same-named markets in different states would
    # have their histories silently blended together downstream.
    hist = df_crop.sort_values('week_start').groupby('market_id').tail(HISTORY_WEEKS).copy()
    hist['crop'] = crop
    history_rows.append(hist[['crop', 'market_id', 'market', 'state', 'week_start', 'modal_price_weighted']])


# ─────────────────────────────────────────────────────────────────────────────
# 4. SAVE METADATA FOR THE DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
print('\n[4] Saving dashboard metadata ...')

fcols_path = os.path.join(OUT_DIR, 'feature_columns.json')
with open(fcols_path, 'w', encoding='utf-8') as f:
    json.dump(feature_columns, f, indent=2)
print(f'  Saved: {fcols_path}')

modes_path = os.path.join(OUT_DIR, 'target_modes.json')
with open(modes_path, 'w', encoding='utf-8') as f:
    json.dump(target_modes, f, indent=2)
print(f'  Saved: {modes_path}')

ref_df = pd.concat(reference_rows, ignore_index=True)
# log_price isn't an M6 feature (it's the target's source column) but the
# dashboard needs it — include explicitly. NOTE: this is the LATEST row's
# price (per market), which may itself be imputed (see 'imputed' column) —
# it is NOT guaranteed to be a real observed trade. When a genuinely
# non-imputed "last real trade" value is needed, use last_observed_price /
# last_observed_date instead (built above specifically to avoid this).
keep_cols = (['crop', 'market_id', 'market', 'state', 'week_start', 'log_price',
              'imputed', 'last_observed_price', 'last_observed_date',
              'pct_imputed_last_52w', 'sufficient_history', 'stale_reference'] +
             sorted(set(M6_FEATS) & set(ref_df.columns)))
ref_df = ref_df[keep_cols]
ref_path = os.path.join(OUT_DIR, 'reference_rows.csv')
ref_df.to_csv(ref_path, index=False, encoding='utf-8')
print(f'  Saved: {ref_path}  ({len(ref_df):,} market baselines)')

hist_df = pd.concat(history_rows, ignore_index=True)
hist_path = os.path.join(OUT_DIR, 'price_history.csv')
hist_df.to_csv(hist_path, index=False, encoding='utf-8')
print(f'  Saved: {hist_path}  ({len(hist_df):,} rows, up to {HISTORY_WEEKS} weeks/market)')

# Slider bounds: min/median/max for the "what-if" input variables.
# IMPORTANT: computed from the FULL historical panel (df, all weeks
# 2017-2025), not from ref_df (latest week only) — found in dashboard
# testing that national-level macro variables (diesel, repo rate, USD/INR)
# are identical across all markets within any single week, so their
# cross-sectional range in ref_df is degenerate (min==max), which crashes
# st.slider(). The full time series has real historical variation.
#
# 2026-09-21: expanded from a hand-picked subset (3 macro, 3 climate/sat)
# to EVERY raw M2-M6 layer column the model actually trains on -- found via
# a dashboard audit that most of MACRO_COLS (5 WPI series, bank credit,
# crude oil, LPG, etc.), most climate/satellite columns, all of M5
# infrastructure, and operation_greens_active had zero presence in the
# dashboard despite being real model inputs. Deliberately still excludes
# the *_roll4/_roll8 rolling-derived versions in CLIMATE_FEATS/SAT_FEATS --
# those are feature engineering on top of the raw column already listed
# here, not a separate data layer, same boundary price_roll_mean_* /
# arr_roll_mean_* have always been outside SIMULATABLE.
SIMULATABLE = (
    MACRO_COLS +
    ERA5_COLS + CHIRPS_COLS +
    # 's2_evi' re-included 2026-09-21: was excluded 2026-09-21(sic, see
    # git history) after ~50% of its values in crop_weekly_features.csv
    # were found wildly implausible (up to ~1.2 billion; EVI should be
    # roughly [-1, 1]) -- root cause was a divide-by-near-zero blowup in
    # the raw per-pixel EVI formula in scripts/gee/gee_03_S2_NDVI_*.js
    # (Script 14 only ingests the already-computed GEE composite, it
    # doesn't compute EVI itself). Fixed at both layers: the GEE JS now
    # masks near-zero-denominator pixels and clamps EVI to [-1,1] before
    # averaging (takes effect on the next GEE re-export); Script 14 now
    # also invalidates (NaN, forward-filled like a cloudy composite) any
    # already-corrupted composite outside |EVI|>1.5 at ingestion, so the
    # current crop_weekly_features.csv is already clean (verified range
    # roughly [-1.4, 1.5], no billion-scale outliers) without needing a
    # fresh GEE export first.
    S2_COLS + MODIS_COLS +
    ['wage_agri_men', 'wage_agri_women',
     'cold_storage_n_facilities', 'cold_storage_capacity_mt',
     'road_density_per_100_sqkm'] +
    ['export_banned', 'mep_usd_per_tonne', 'export_duty_pct',
     'market_intervention_flag', 'operation_greens_active']
)
ranges = {}
for col in SIMULATABLE:
    if col in df.columns:
        s = df[col].dropna()
        if len(s) > 0:
            ranges[col] = {'min': float(s.min()), 'median': float(s.median()), 'max': float(s.max())}
ranges_path = os.path.join(OUT_DIR, 'feature_ranges.json')
with open(ranges_path, 'w', encoding='utf-8') as f:
    json.dump(ranges, f, indent=2)
print(f'  Saved: {ranges_path}  ({len(ranges)} simulatable features)')

# Staleness of forward-filled macro/climate baseline values (see the
# reference-row construction above) -- lets the dashboard flag which
# sliders are showing a carried-forward value rather than this exact week's
# real data, instead of silently presenting it as current.
stale_path = os.path.join(OUT_DIR, 'macro_climate_staleness.json')
with open(stale_path, 'w', encoding='utf-8') as f:
    json.dump(staleness, f, indent=2)
n_stale = sum(len(v) for v in staleness.values())
print(f'  Saved: {stale_path}  ({n_stale} crop x feature entries forward-filled)')

# Validated M6 error rates per (crop, horizon) — lets the dashboard show
# real, validated uncertainty (e.g. "±RMSE") instead of a bare point
# estimate with no sense of how reliable it typically is.
#
# SWITCHED FROM MAPE TO WAPE (2026-09-02, user-requested after an empirical
# comparison -- see scripts/50_MAPE_vs_WAPE_Comparison.py). Plain MAPE
# (mean of per-row percentage errors) is distorted by any row with an
# unusually low true price -- a handful of near-zero-price rows can produce
# 1000%+ individual errors that get averaged in at full weight. WAPE
# (sum(|err|)/sum(actual)) uses the same errors weighted by each row's own
# actual value instead, which is both more robust to that failure mode and
# a more economically meaningful aggregate. Computed from
# dm_market_level_predictions.csv's M6 rows (pooled across every fold,
# market, and week for that crop+horizon -- the same granular predictions
# Script 47's market/state accuracy already uses), NOT from
# ablation_raw_results.csv's fold-level MAPE averages, since WAPE needs the
# raw per-row errors to sum, not a pre-aggregated scalar per fold. RMSE
# stays sourced from ablation_raw_results.csv (that metric isn't affected
# by this issue -- it's already sum-of-squares based, not row-averaged
# percentages -- so no reason to change its source).
ablation_path = os.path.join(BASE, 'Model_Output', 'ablation_raw_results.csv')
# 2026-12-08: the figures below come from LEVEL-target predictions only. Once Script 95 has written the figures for the
# deployed method (change target in most cells), keep those instead of overwriting them.
_deployed = os.path.join(BASE, 'Model_Output', 'deployed_method', 'model_uncertainty.json')
# 2026-10-27: M6 RMSE now comes from the SAME diagnostic run as the per-market predictions (Script 15 with
# MARKET_LEVEL_DIAGNOSTIC=True, which includes the origin-week price feature). ablation_raw_results.csv (full M0-M9 run)
# predates that feature until the full run is repeated, so it is only the fallback.
_dm_raw = os.path.join(BASE, 'Model_Output', 'dm_market_level_raw_results.csv')
if os.path.exists(_dm_raw):
    ablation_path = _dm_raw
dm_pred_path = os.path.join(BASE, 'Model_Output', 'dm_market_level_predictions.csv')
if os.path.exists(_deployed):
    import shutil
    shutil.copy(_deployed, os.path.join(OUT_DIR, 'model_uncertainty.json'))
    print('  model_uncertainty.json taken from Model_Output/deployed_method/ (Script 95)')
elif os.path.exists(ablation_path) and os.path.exists(dm_pred_path):
    ablation = pd.read_csv(ablation_path)
    rmse_by_cell = (ablation[ablation['variant'] == 'M6']
                    .groupby(['crop', 'horizon_weeks'])['RMSE']
                    .mean().round(1).reset_index())

    dm_pred = pd.read_csv(dm_pred_path, usecols=['variant', 'crop', 'horizon_weeks', 'y_true', 'y_pred'])
    dm_pred = dm_pred[dm_pred['variant'] == 'M6'].copy()
    dm_pred = dm_pred[(dm_pred['y_true'] > 0) & np.isfinite(dm_pred['y_true']) & np.isfinite(dm_pred['y_pred'])]
    dm_pred['abs_err'] = (dm_pred['y_true'] - dm_pred['y_pred']).abs()
    wape_by_cell = (dm_pred.groupby(['crop', 'horizon_weeks'])
                    .agg(_abs_err=('abs_err', 'sum'), _y_true=('y_true', 'sum'))
                    .reset_index())
    wape_by_cell['WAPE'] = (100 * wape_by_cell['_abs_err'] / wape_by_cell['_y_true']).round(1)

    m6_errors = rmse_by_cell.merge(wape_by_cell[['crop', 'horizon_weeks', 'WAPE']],
                                    on=['crop', 'horizon_weeks'], how='inner')
    uncertainty = {
        f"{r['crop']}_{int(r['horizon_weeks'])}w": {'rmse': r['RMSE'], 'wape': r['WAPE']}
        for _, r in m6_errors.iterrows()
    }
    uncertainty_path = os.path.join(OUT_DIR, 'model_uncertainty.json')
    with open(uncertainty_path, 'w', encoding='utf-8') as f:
        json.dump(uncertainty, f, indent=2)
    print(f'  Saved: {uncertainty_path}  ({len(uncertainty)} crop x horizon error rates, WAPE-based)')
elif not os.path.exists(ablation_path):
    print(f'  WARNING: {ablation_path} not found — dashboard will have no uncertainty bands')
else:
    print(f'  WARNING: {dm_pred_path} not found (needs Script 15 run with MARKET_LEVEL_DIAGNOSTIC=True) '
          f'— dashboard will have no uncertainty bands')

print('\n' + '=' * 65)
print('Script 23 complete. 12 production models saved to')
print(f'  {OUT_DIR}')
print('\nNext: scripts/24_Simulation_Dashboard.py (Streamlit app)')
