import glob, os
import numpy as np, pandas as pd

ROOT = r"C:\Users\masro\Documents\TOP_Digital_Twin\Model_Output"
HERE = os.path.dirname(os.path.abspath(__file__))
K = ["crop", "fold", "horizon_weeks", "market_id", "week_start"]


def norm(d):
    for c in ("crop", "variant", "mode"):
        if c in d:
            d[c] = d[c].astype(str)
    for c in ("fold", "horizon_weeks", "market_id"):
        d[c] = d[c].astype(int)
    d["week_start"] = pd.to_datetime(d["week_start"])
    return d


lag = norm(pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(HERE, "lag_preds_*.parquet"))], ignore_index=True))
lv = norm(pd.read_parquet(os.path.join(ROOT, "ablation_market_predictions.parquet"), columns=K + ["variant", "y_true", "y_pred"],
                          filters=[("variant", "in", ["M1", "M6"])]))
dl = norm(pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(ROOT, "_selection_test_2026-12-04", "delta_preds_*.parquet"))], ignore_index=True))
dl = dl[dl.variant == "M6_delta"]

res = []
for (c, h), x in lag.groupby(["crop", "horizon_weeks"]):
    a = lv[(lv.crop == c) & (lv.horizon_weeks == h)]
    m6, m1 = a[a.variant == "M6"], a[a.variant == "M1"]
    base = x[x["mode"] == "level"][K + ["y_log", "last_log", "pred_log"]].rename(columns={"pred_log": "lag_level"})
    d = base.merge(m6[K + ["y_true", "y_pred"]].rename(columns={"y_pred": "cur_level"}), on=K)
    d = d.merge(m1[K + ["y_pred"]].rename(columns={"y_pred": "m1_level"}), on=K)
    d["y"], d["p0"] = np.expm1(d.y_log), np.expm1(d.last_log)
    d["lag_level"] = np.expm1(d.lag_level)
    mismatch = float((np.abs(d.y - d.y_true) > 1).mean())
    deployed = "level" if (c == "tomato" and h > 1) else "delta"
    if deployed == "delta":
        z = dl[(dl.crop == c) & (dl.horizon_weeks == h)][K + ["pred_log"]].rename(columns={"pred_log": "cur_delta"})
        w = x[x["mode"] == "delta"][K + ["pred_log"]].rename(columns={"pred_log": "lag_delta"})
        d = d.merge(z, on=K).merge(w, on=K)
        d["cur_dep"], d["lag_dep"] = np.expm1(d.cur_delta), np.expm1(d.lag_delta)
    else:
        d["cur_dep"], d["lag_dep"] = d.cur_level, d.lag_level
    cols = ["cur_dep", "lag_dep", "cur_level", "lag_level", "m1_level"]
    f = pd.DataFrame({k: (d[k] - d.y).abs() for k in cols + ["p0"]}).assign(fold=d.fold).groupby("fold").mean()
    sk = {k: float(((1 - f[k] / f.p0) * 100).mean()) for k in cols}
    mse = pd.DataFrame({k: (d[k] - d.y) ** 2 for k in cols}).assign(fold=d.fold).groupby("fold").mean()
    res.append(dict(crop=c, h=h, target=deployed, rows=len(d), price_mismatch_share=round(mismatch, 4),
                    deployed_current=round(sk["cur_dep"], 1), deployed_lagged=round(sk["lag_dep"], 1),
                    level_M1=round(sk["m1_level"], 1), level_M6_current=round(sk["cur_level"], 1), level_M6_lagged=round(sk["lag_level"], 1),
                    folds_M6_beats_M1_current=int((mse.cur_level < mse.m1_level).sum()), folds_M6_beats_M1_lagged=int((mse.lag_level < mse.m1_level).sum())))
r = pd.DataFrame(res).sort_values(["crop", "h"])
r.to_csv(os.path.join(HERE, "lag_compare.csv"), index=False)
pd.set_option("display.width", 250)
print(r.to_string(index=False))
