"""Neural comparison under the study's own folds, rows and change target (16 Dec 2026).

A feed-forward network (3 layers, 256-128-64, ReLU, dropout 0.1, AdamW, early stopping on the same validation weeks) is fitted in
place of LightGBM in the loop of _selection_test_2026-12-04/fit_delta_variants.py: same feature matrices (price-only M0 and full M6, from
Script 23), same five folds, same pooled-over-markets rows, same change target. One network per crop x horizon x fold x feature set, three seeds averaged.
Usage: python neural_comparison.py [crop ...]   Writes mlp_preds_<crop>.parquet here; compare.py scores them. Needs a GPU (CPU works, slower).
"""
import os, sys, time
import numpy as np
import torch, torch.nn as nn
ROOT = r"C:\Users\masro\Documents\TOP_Digital_Twin"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
src = open(os.path.join(ROOT, "scripts", "23_Train_Production_Models.py"), encoding="utf-8").read()
head = src.split("# 3. TRAIN + SAVE ONE MODEL PER")[0]
head = head.replace("sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')", "")
head = head.replace("LGBM_PARAMS.update(lgbm_gpu_params())", "")
g = {"__file__": os.path.join(ROOT, "scripts", "23_Train_Production_Models.py"), "__name__": "x"}
exec(compile(head, "s23head", "exec"), g)
pd = g["pd"]; feat = g["feat"]
SETS = {"M0": g["PRICE_FEATS"], "M6": g["M6_FEATS"]}
FOLDS = [("2021-06-30","2021-07-01","2021-12-31","2022-01-01","2022-12-31"), ("2022-06-30","2022-07-01","2022-12-31","2023-01-01","2023-12-31"),
         ("2023-06-30","2023-07-01","2023-12-31","2024-01-01","2024-12-31"), ("2024-06-30","2024-07-01","2024-12-31","2025-01-01","2025-12-31"),
         ("2025-06-30","2025-07-01","2025-12-31","2026-01-01","2026-12-31")]
OUT = os.path.dirname(os.path.abspath(__file__))
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
SEEDS = [1, 2, 3]


def fit_predict(Xtr, ytr, Xva, yva, Xte, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-6] = 1.0
    f = lambda a: torch.tensor(np.clip((a - mu) / sd, -8, 8), dtype=torch.float32, device=DEV)
    Xtr_, Xva_, Xte_ = f(Xtr), f(Xva), f(Xte)
    ytr_, yva_ = (torch.tensor(v, dtype=torch.float32, device=DEV) for v in (ytr, yva))
    net = nn.Sequential(nn.Linear(Xtr.shape[1], 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1),
                        nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4); lossf = nn.MSELoss()
    best, bstate, bad = 1e9, None, 0
    for ep in range(60):
        net.train(); perm = torch.randperm(len(Xtr_), device=DEV)
        for i in range(0, len(perm), 4096):
            b = perm[i:i + 4096]; opt.zero_grad(); lossf(net(Xtr_[b]).squeeze(1), ytr_[b]).backward(); opt.step()
        net.eval()
        with torch.no_grad(): v = lossf(net(Xva_).squeeze(1), yva_).item()
        if v < best - 1e-7: best, bstate, bad = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 6: break
    net.load_state_dict(bstate); net.eval()
    with torch.no_grad(): return net(Xte_).squeeze(1).cpu().numpy()


if __name__ == '__main__':
    crops = sys.argv[1:] or ["potato", "onion", "tomato"]
    for crop in crops:
        path = os.path.join(OUT, f"mlp_preds_{crop}.parquet")
        if os.path.exists(path): print("skip", crop, flush=True); continue
        dfc = feat[crop]; rows = []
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
                    fc = [c for c in fl if c in dfc.columns]; t0 = time.time()
                    A = lambda x: x[fc].fillna(0).to_numpy(dtype=np.float64)
                    ytr, yva = (tr.target - tr.log_price).to_numpy(), (va.target - va.log_price).to_numpy()
                    p = np.mean([fit_predict(A(tr), ytr, A(va), yva, A(te), s) for s in SEEDS], axis=0) + te.log_price.to_numpy()
                    rows.append(pd.DataFrame(dict(variant=vname + "_mlp", crop=crop, fold=fi, horizon_weeks=h, market_id=te.market_id.astype(int).values,
                                                  week_start=te.week_start.values, last_log=te.log_price.values, y_log=te.target.values, pred_log=p)))
                    print(crop, h, fi, vname, f"{time.time()-t0:.0f}s", flush=True)
        pd.concat(rows, ignore_index=True).to_parquet(path); print("saved", path, flush=True)
