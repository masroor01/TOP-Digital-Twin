import sys, os, io, time
ROOT = r"C:\Users\masro\Documents\TOP_Digital_Twin"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
src = open(os.path.join(ROOT, "scripts", "23_Train_Production_Models.py"), encoding="utf-8").read()
head = src.split("# 3. TRAIN + SAVE ONE MODEL PER")[0]
head = head.replace("sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')", "")
head = head.replace("LGBM_PARAMS.update(lgbm_gpu_params())", "")
g = {"__file__": os.path.join(ROOT, "scripts", "23_Train_Production_Models.py"), "__name__": "x"}
exec(compile(head, "s23head", "exec"), g)
pd, np, lgb = g["pd"], g["np"], g["lgb"]
feat = g["feat"]
SETS = {"M0": g["PRICE_FEATS"], "M1": g["PRICE_FEATS"] + g["ARR_FEATS"], "M6": g["M6_FEATS"]}
FOLDS = [("2021-06-30","2021-07-01","2021-12-31","2022-01-01","2022-12-31"),
 ("2022-06-30","2022-07-01","2022-12-31","2023-01-01","2023-12-31"),
 ("2023-06-30","2023-07-01","2023-12-31","2024-01-01","2024-12-31"),
 ("2024-06-30","2024-07-01","2024-12-31","2025-01-01","2025-12-31"),
 ("2025-06-30","2025-07-01","2025-12-31","2026-01-01","2026-12-31")]
OUT = os.path.dirname(os.path.abspath(__file__))
crops = sys.argv[1:] or ["potato", "onion", "tomato"]
for crop in crops:
    path = os.path.join(OUT, f"delta_preds_{crop}.parquet")
    if os.path.exists(path):
        print("skip", crop, flush=True); continue
    dfc = feat[crop]; allrows = []
    for h in [1, 4, 13, 26]:
        d = dfc.copy(); d["target"] = d.groupby("market_id")["log_price"].shift(-h)
        d = d.dropna(subset=["target", "price_lag_1", "log_price"])
        for fi, (te_, vs, ve, ts, tee) in enumerate(FOLDS, 1):
            te_, vs, ve, ts, tee = map(pd.Timestamp, (te_, vs, ve, ts, tee))
            tr = d[d.week_start + pd.Timedelta(weeks=h) <= te_]
            va = d[(d.week_start + pd.Timedelta(weeks=h)).between(vs, ve)]
            te = d[(d.week_start >= ts) & (d.week_start <= tee)]
            if len(tr) < 100 or len(te) < 10: continue
            for vname, fl in SETS.items():
                fcols = [c for c in fl if c in dfc.columns]
                p = dict(g["LGBM_PARAMS"]); p["n_jobs"] = 4
                mono = g["build_monotone"](fcols)
                if mono: p["monotone_constraints"] = mono
                t0 = time.time()
                m = lgb.LGBMRegressor(**p)
                m.fit(tr[fcols].fillna(0), tr.target.values - tr.log_price.values,
                      eval_set=[(va[fcols].fillna(0), va.target.values - va.log_price.values)],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
                pred = m.predict(te[fcols].fillna(0)) + te.log_price.values
                allrows.append(pd.DataFrame(dict(variant=vname + "_delta", crop=crop, fold=fi, horizon_weeks=h,
                    market_id=te.market_id.astype(int).values, week_start=te.week_start.values,
                    last_log=te.log_price.values, y_log=te.target.values, pred_log=pred)))
                print(crop, h, fi, vname, "trees", m.best_iteration_, f"{time.time()-t0:.0f}s", flush=True)
    pd.concat(allrows, ignore_index=True).to_parquet(path)
    print("saved", path, flush=True)
