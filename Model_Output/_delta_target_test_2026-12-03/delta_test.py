import sys, os, re, io
ROOT = r"C:\Users\masro\Documents\TOP_Digital_Twin"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
src = open(os.path.join(ROOT, "scripts", "23_Train_Production_Models.py"), encoding="utf-8").read()
head = src.split("# 3. TRAIN + SAVE ONE MODEL PER")[0]
head = head.replace("sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')", "")
head = head.replace("LGBM_PARAMS.update(lgbm_gpu_params())", "")
g = {"__file__": os.path.join(ROOT, "scripts", "23_Train_Production_Models.py"), "__name__": "x"}
exec(compile(head, "s23head", "exec"), g)

pd = g["pd"]; np = g["np"]; lgb = g["lgb"]
feat, M6 = g["feat"], g["M6_FEATS"]
FOLDS = [("2021-06-30","2021-07-01","2021-12-31","2022-01-01","2022-12-31"),
 ("2022-06-30","2022-07-01","2022-12-31","2023-01-01","2023-12-31"),
 ("2023-06-30","2023-07-01","2023-12-31","2024-01-01","2024-12-31"),
 ("2024-06-30","2024-07-01","2024-12-31","2025-01-01","2025-12-31"),
 ("2025-06-30","2025-07-01","2025-12-31","2026-01-01","2026-12-31")]
rows = []
for crop in ["potato","onion"]:
    dfc = feat[crop]; fcols = [c for c in M6 if c in dfc.columns]
    for h in [1,4,13,26]:
        d = dfc.copy(); d["target"] = d.groupby("market_id")["log_price"].shift(-h)
        d = d.dropna(subset=["target","price_lag_1","log_price"])
        for fi,(te_,vs,ve,ts,tee) in enumerate(FOLDS,1):
            te_,vs,ve,ts,tee = map(pd.Timestamp,(te_,vs,ve,ts,tee))
            tr = d[d.week_start+pd.Timedelta(weeks=h) <= te_]
            va = d[(d.week_start+pd.Timedelta(weeks=h)).between(vs,ve)]
            te = d[(d.week_start>=ts)&(d.week_start<=tee)]
            if len(tr)<100 or len(te)<10: continue
            p = dict(g["LGBM_PARAMS"]); p["n_jobs"]=12
            mono = g["build_monotone"](fcols)
            if mono: p["monotone_constraints"]=mono
            nv_mae = np.mean(np.abs(np.expm1(te.target)-np.expm1(te.log_price)))
            res = {}
            for var in ["level","delta"]:
                off = (lambda x: 0) if var=="level" else (lambda x: x.log_price.values)
                m = lgb.LGBMRegressor(**p)
                m.fit(tr[fcols].fillna(0), tr.target.values-off(tr), eval_set=[(va[fcols].fillna(0), va.target.values-off(va))],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
                pred = m.predict(te[fcols].fillna(0)) + off(te)
                mae = np.mean(np.abs(np.expm1(te.target.values)-np.expm1(pred)))
                res[var] = (1-mae/nv_mae)*100, m.best_iteration_
            rows.append(dict(crop=crop,h=h,fold=fi,skill_level=res["level"][0],trees_level=res["level"][1],skill_delta=res["delta"][0],trees_delta=res["delta"][1]))
            print(rows[-1], flush=True)
r = pd.DataFrame(rows); r.to_csv("delta_test.csv", index=False)
print(r.groupby(["crop","h"])[["skill_level","skill_delta","trees_level","trees_delta"]].mean().round(1))
