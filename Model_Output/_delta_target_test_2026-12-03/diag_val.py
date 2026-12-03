import sys, os, re, io
ROOT = r"C:\Users\masro\Documents\TOP_Digital_Twin"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
src = open(os.path.join(ROOT, "scripts", "23_Train_Production_Models.py"), encoding="utf-8").read()
head = src.split("# 3. TRAIN + SAVE ONE MODEL PER")[0]
head = head.replace("sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')", "")
head = head.replace("LGBM_PARAMS.update(lgbm_gpu_params())", "")
g = {"__file__": os.path.join(ROOT, "scripts", "23_Train_Production_Models.py"), "__name__": "x"}
exec(compile(head, "s23head", "exec"), g)
import pickle
pd = g["pd"]; np = g["np"]; lgb = g["lgb"]
feat, M6 = g["feat"], g["M6_FEATS"]
out = {}
for crop in ["potato", "onion"]:
    dfc = feat[crop]; fcols = [c for c in M6 if c in dfc.columns]
    for h in [13, 26]:
        d = dfc.copy(); d["target"] = d.groupby("market_id")["log_price"].shift(-h)
        d = d.dropna(subset=["target", "price_lag_1"])
        mx = d.week_start.max(); vc = mx - pd.Timedelta(weeks=26)
        tr = d[d.week_start + pd.Timedelta(weeks=h) <= vc]; va = d[d.week_start > vc]
        p = dict(g["LGBM_PARAMS"]); p["n_jobs"] = 8
        mono = g["build_monotone"](fcols)
        if mono: p["monotone_constraints"] = mono
        m = lgb.LGBMRegressor(**p)
        ev = {}
        m.fit(tr[fcols].fillna(0), tr["target"], eval_set=[(tr[fcols].fillna(0), tr["target"]), (va[fcols].fillna(0), va["target"])],
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.record_evaluation(ev)])
        k = sorted(ev)[-1]; v = ev[k]["rmse"]; t = ev["training"]["rmse"] if "training" in ev else ev["valid_0"]["rmse"]
        naive = np.sqrt(np.mean((va["target"] - va["log_price"]) ** 2))
        print(crop, h, "ntr", len(tr), "nva", len(va), "best", m.best_iteration_, "val_rmse@1,best,end", round(v[0],3), round(min(v),3), round(v[-1],3),
              "train_rmse@best", round(t[m.best_iteration_-1],3), "naive_val_rmse", round(naive,3),
              "mean y_tr", round(tr.target.mean(),2), "mean y_va", round(va.target.mean(),2), "mean dy tr", round((tr.target-tr.log_price).mean(),3), "dy va", round((va.target-va.log_price).mean(),3))
