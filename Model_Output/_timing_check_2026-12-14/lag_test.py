"""Paired check of publication-timing look-ahead in M6. Reads the project, writes only next to this file.
Lagged: monthly macro and wages taken from origin month minus 2; satellite composites from 2 weeks earlier."""
import os, sys, time

ROOT = r"C:\Users\masro\Documents\TOP_Digital_Twin"
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
src = open(os.path.join(ROOT, "scripts", "23_Train_Production_Models.py"), encoding="utf-8").read()
head = src.split("# 3. TRAIN + SAVE ONE MODEL PER")[0]
head = head.replace("sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')", "")
head = head.replace("LGBM_PARAMS.update(lgbm_gpu_params())", "")
g = {"__file__": os.path.join(ROOT, "scripts", "23_Train_Production_Models.py"), "__name__": "x"}
exec(compile(head, "s23head", "exec"), g)
pd, np, lgb = g["pd"], g["np"], g["lgb"]
feat, M6 = g["feat"], g["M6_FEATS"]
WAGE = [c for c in g["INFRA_FEATS"] if c.startswith("wage")]
MACRO = g["MACRO_COLS"]
SAT = g["SAT_FEATS"]
CUT = pd.Timestamp("2026-10-26")


def lag_months(d, cols, keys):
    m = d["week_start"].dt.year * 12 + d["week_start"].dt.month
    d = d.assign(_m=m)
    tab = d[keys + ["_m"] + cols].drop_duplicates(keys + ["_m"]).copy()
    tab["_m"] += 2
    return d.drop(columns=cols).merge(tab, on=keys + ["_m"], how="left").drop(columns="_m")


def lag_weeks(d, cols, weeks):
    tab = d[["week_start"] + cols].drop_duplicates("week_start").copy()
    tab["week_start"] += pd.Timedelta(weeks=weeks)
    return d.drop(columns=cols).merge(tab, on="week_start", how="left")


FOLDS = [("2021-06-30", "2021-07-01", "2021-12-31", "2022-01-01", "2022-12-31"),
         ("2022-06-30", "2022-07-01", "2022-12-31", "2023-01-01", "2023-12-31"),
         ("2023-06-30", "2023-07-01", "2023-12-31", "2024-01-01", "2024-12-31"),
         ("2024-06-30", "2024-07-01", "2024-12-31", "2025-01-01", "2025-12-31"),
         ("2025-06-30", "2025-07-01", "2025-12-31", "2026-01-01", "2026-12-31")]
LEVEL_PRODUCTION = {("tomato", 4), ("tomato", 13), ("tomato", 26)}

for crop in ["potato", "onion", "tomato"]:
    path = os.path.join(OUT, f"lag_preds_{crop}.parquet")
    if os.path.exists(path):
        continue
    dfc = feat[crop]
    dfc = dfc[dfc["week_start"] <= CUT].copy()
    n = len(dfc)
    wage = [c for c in WAGE if c in dfc.columns]
    before = dfc[["market_id", "week_start", "log_price"]].sort_values(["market_id", "week_start"]).reset_index(drop=True)
    dfc = lag_months(dfc, [c for c in MACRO if c in dfc.columns], [])
    if wage:
        dfc = lag_months(dfc, wage, ["state"])
    dfc = lag_weeks(dfc, [c for c in SAT if c in dfc.columns], 2)
    dfc = dfc.sort_values(["market_id", "week_start"]).reset_index(drop=True)
    assert len(dfc) == n and np.allclose(dfc["log_price"].fillna(-1), before["log_price"].fillna(-1))
    fcols = [c for c in M6 if c in dfc.columns]
    print(crop, "rows", n, "features", len(fcols), "lagged: macro", len(MACRO), "wages", len(wage), "satellite", len(SAT), flush=True)
    rows = []
    for h in [1, 4, 13, 26]:
        d = dfc.copy()
        d["target"] = d.groupby("market_id")["log_price"].shift(-h)
        d = d.dropna(subset=["target", "price_lag_1", "log_price"])
        for fi, f in enumerate(FOLDS, 1):
            te_, vs, ve, ts, tee = map(pd.Timestamp, f)
            tr = d[d.week_start + pd.Timedelta(weeks=h) <= te_]
            va = d[(d.week_start + pd.Timedelta(weeks=h)).between(vs, ve)]
            te = d[(d.week_start >= ts) & (d.week_start <= tee)]
            modes = ["level"] + ([] if (crop, h) in LEVEL_PRODUCTION else ["delta"])
            for mode in modes:
                base = (lambda x: x.log_price.values) if mode == "delta" else (lambda x: 0.0)
                p = dict(g["LGBM_PARAMS"]); p["n_jobs"] = 8
                mono = g["build_monotone"](fcols)
                if mono:
                    p["monotone_constraints"] = mono
                t0 = time.time()
                m = lgb.LGBMRegressor(**p)
                m.fit(tr[fcols].fillna(0), tr.target.values - base(tr), eval_set=[(va[fcols].fillna(0), va.target.values - base(va))],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
                pred = m.predict(te[fcols].fillna(0)) + base(te)
                rows.append(pd.DataFrame(dict(mode=mode, crop=crop, fold=fi, horizon_weeks=h, market_id=te.market_id.astype(int).values,
                                              week_start=te.week_start.values, last_log=te.log_price.values, y_log=te.target.values, pred_log=pred)))
                print(crop, h, fi, mode, "trees", m.best_iteration_, f"{time.time() - t0:.0f}s", flush=True)
    pd.concat(rows, ignore_index=True).to_parquet(path)
    print("saved", path, flush=True)
print("DONE", flush=True)
