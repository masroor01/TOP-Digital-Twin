"""Layer attribution run, fitting step. Specification: docs/LAYER_ATTRIBUTION_PROTOCOL.md (merged 16 Dec 2026, before this run).
14 variants x 3 seeds per crop x horizon x fold; change target; settings as in _selection_test_2026-12-04/fit_delta_variants.py.
Usage: python fit_variants.py <crop> [<crop> ...]     Resumable: one parquet per crop x horizon in ./preds/ (git-ignored).
"""
import hashlib, os, sys, time, json
ROOT = r"C:\Users\masro\Documents\TOP_Digital_Twin"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
src = open(os.path.join(ROOT, "scripts", "23_Train_Production_Models.py"), encoding="utf-8").read()
head = src.split("# 3. TRAIN + SAVE ONE MODEL PER")[0]
head = head.replace("sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')", "")
head = head.replace("LGBM_PARAMS.update(lgbm_gpu_params())", "")
g = {"__file__": os.path.join(ROOT, "scripts", "23_Train_Production_Models.py"), "__name__": "x"}
exec(compile(head, "s23head", "exec"), g)
pd, np, lgb, feat = g["pd"], g["np"], g["lgb"], g["feat"]
BASE = g["PRICE_FEATS"]
LAYERS = {"arrivals": g["ARR_FEATS"], "macro": g["MACRO_COLS"], "climate": g["CLIMATE_FEATS"], "satellite": g["SAT_FEATS"],
          "infrastructure": g["INFRA_FEATS"], "policy": g["POLICY_FEATS"]}
VARIANTS = {"M0": list(BASE), "M6": list(BASE) + [c for L in LAYERS.values() for c in L]}
for k, v in LAYERS.items():
    VARIANTS["single_" + k] = list(BASE) + list(v)
    VARIANTS["loo_" + k] = list(BASE) + [c for k2, v2 in LAYERS.items() if k2 != k for c in v2]
assert len(VARIANTS) == 14 and len(VARIANTS["M6"]) == 89
FOLDS = [("2021-06-30","2021-07-01","2021-12-31","2022-01-01","2022-12-31"), ("2022-06-30","2022-07-01","2022-12-31","2023-01-01","2023-12-31"),
         ("2023-06-30","2023-07-01","2023-12-31","2024-01-01","2024-12-31"), ("2024-06-30","2024-07-01","2024-12-31","2025-01-01","2025-12-31"),
         ("2025-06-30","2025-07-01","2025-12-31","2026-01-01","2026-12-31")]
SEEDS = [42, 43, 44]
OUT = os.path.dirname(os.path.abspath(__file__)); os.makedirs(os.path.join(OUT, "preds"), exist_ok=True)
if not os.path.exists(os.path.join(OUT, "input_checksums.json")):
    files = ["data/agmarknet_weekly/top_weekly_panel.csv", "data/satellite_climate/crop_weekly_features.csv", "data/satellite_climate/zone_weekly_features.csv",
             "data/cmie_macro/cmie_macro_2017_2025.csv", "data/rbi_dbie/rbi_dbie_macro_2017_2025.csv", "data/ppac_macro/ppac_diesel_lpg_2017_2025.csv"]
    json.dump({f: hashlib.sha256(open(os.path.join(ROOT, f), "rb").read()).hexdigest() for f in files}, open(os.path.join(OUT, "input_checksums.json"), "w"), indent=1)
    json.dump({k: v for k, v in VARIANTS.items()}, open(os.path.join(OUT, "variant_columns.json"), "w"), indent=1)
for crop in (sys.argv[1:] or ["potato", "onion", "tomato"]):
    dfc = feat[crop]
    for h in [1, 4, 13, 26]:
        path = os.path.join(OUT, "preds", f"{crop}_h{h}.parquet")
        if os.path.exists(path): print("skip", crop, h, flush=True); continue
        d = dfc.copy(); d["target"] = d.groupby("market_id")["log_price"].shift(-h)
        d = d.dropna(subset=["target", "price_lag_1", "log_price"]); rows = []
        for fi, (te_, vs, ve, ts, tee) in enumerate(FOLDS, 1):
            te_, vs, ve, ts, tee = map(pd.Timestamp, (te_, vs, ve, ts, tee))
            tr = d[d.week_start + pd.Timedelta(weeks=h) <= te_]
            va = d[(d.week_start + pd.Timedelta(weeks=h)).between(vs, ve)]
            te = d[(d.week_start >= ts) & (d.week_start <= tee)]
            if len(tr) < 100 or len(te) < 10: continue
            base = pd.DataFrame(dict(crop=crop, fold=fi, horizon_weeks=h, market_id=te.market_id.astype(int).values, week_start=te.week_start.values,
                                     last_log=te.log_price.values.astype("float32"), y_log=te.target.values.astype("float32")))
            ytr, yva = tr.target.values - tr.log_price.values, va.target.values - va.log_price.values
            for vname, fl in VARIANTS.items():
                fcols = [c for c in fl if c in dfc.columns]; mono = g["build_monotone"](fcols); t0 = time.time(); ps = []
                for s in SEEDS:
                    p = dict(g["LGBM_PARAMS"]); p["n_jobs"] = 4; p["random_state"] = s
                    if mono: p["monotone_constraints"] = mono
                    m = lgb.LGBMRegressor(**p)
                    m.fit(tr[fcols].fillna(0), ytr, eval_set=[(va[fcols].fillna(0), yva)], callbacks=[lgb.early_stopping(50, verbose=False)])
                    ps.append(m.predict(te[fcols].fillna(0)))
                base[vname] = (np.mean(ps, axis=0) + te.log_price.values).astype("float32")
                print(crop, h, fi, vname, len(fcols), f"{time.time()-t0:.0f}s", flush=True)
            rows.append(base)
        pd.concat(rows, ignore_index=True).to_parquet(path); print("saved", path, flush=True)
