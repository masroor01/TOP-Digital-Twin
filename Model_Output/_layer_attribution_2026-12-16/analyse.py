"""Layer attribution run, analysis step. Rules: docs/LAYER_ATTRIBUTION_PROTOCOL.md sections 5 and 6 (frozen before fitting). No model is fitted.
Run: python analyse.py   -> effects_by_cell.csv, effects_by_year.csv, certified.csv, summary.txt"""
import glob, os
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
LAYERS = ['arrivals', 'macro', 'climate', 'satellite', 'infrastructure', 'policy']
B, BLOCK, SEED, FLOOR, YEARS, FDR = 2000, 13, 20261216, 1.0, 4, 0.10
d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(HERE, 'preds', '*.parquet')))], ignore_index=True)
V = ['M0', 'M6'] + ['single_' + l for l in LAYERS] + ['loo_' + l for l in LAYERS]
assert all(v in d for v in V)
y, p0 = np.expm1(d.y_log.astype('float64')), np.expm1(d.last_log.astype('float64'))
AE = {'nc': (p0 - y).abs()}
for v in V: AE[v] = (np.expm1(d[v].astype('float64')) - y).abs()
cols = ['nc'] + V
A = pd.DataFrame(AE); A[['crop', 'horizon_weeks', 'fold', 'week_start']] = d[['crop', 'horizon_weeks', 'fold', 'week_start']]
A['n'] = 1.0
wk = A.groupby(['crop', 'horizon_weeks', 'fold', 'week_start'])[cols + ['n']].sum().reset_index()
rng = np.random.default_rng(SEED)
pairs = [('A', l, 'single_' + l, 'M0', +1) for l in LAYERS] + [('B', l, 'M6', 'loo_' + l, +1) for l in LAYERS]   # effect = skill(a) - skill(b)
rows, yrows = [], []
for (c, h), cell in wk.groupby(['crop', 'horizon_weeks']):
    folds = {f: g.sort_values('week_start') for f, g in cell.groupby('fold')}
    def skills(sums):      # sums: dict fold -> array (..., len(cols)+1) ; returns mean-over-folds skill per variant, shape (..., len(cols)-1)
        out = []
        for f, s in sums.items():
            mae = s[..., 1:len(cols)] / s[..., -1:]; nc = s[..., :1] / s[..., -1:]
            out.append((1 - mae / nc) * 100)
        return np.mean(out, axis=0)
    mat = {f: g[cols + ['n']].to_numpy() for f, g in folds.items()}
    # NB: column 0 = nc; skills() uses s[...,:1] for nc and s[...,1:len(cols)] for variants
    obs = skills({f: m.sum(axis=0) for f, m in mat.items()})
    boots = []
    idx = {}
    for f, m in mat.items():
        W = len(m); nb = int(np.ceil(W / BLOCK)); st = rng.integers(0, W, size=(B, nb)); ix = ((st[:, :, None] + np.arange(BLOCK)) % W).reshape(B, -1)[:, :W]
        idx[f] = m[ix].sum(axis=1)
    bs = skills(idx)
    vi = {v: i for i, v in enumerate(V)}
    for f, m in mat.items():
        mae = m.sum(axis=0); yrows.append(dict(crop=c, horizon_weeks=h, fold=f, **{v: (1 - mae[1 + vi[v]] / mae[0]) * 100 for v in V}, nc_mae=mae[0] / mae[-1]))
    for design, l, a, b, _ in pairs:
        eff = obs[vi[a]] - obs[vi[b]]; be = bs[:, vi[a]] - bs[:, vi[b]]
        yrs = sum(1 for f, m in mat.items() if m.sum(axis=0)[1 + vi[a]] < m.sum(axis=0)[1 + vi[b]])
        p = max(2 * min((be <= 0).mean(), (be >= 0).mean()), 1 / (B + 1))
        rows.append(dict(design=design, layer=l, crop=c, horizon_weeks=h, effect=eff, ci90_lo=np.percentile(be, 5), ci90_hi=np.percentile(be, 95), years_helps=yrs, p=p,
                         skill_a=obs[vi[a]], skill_b=obs[vi[b]]))
R = pd.DataFrame(rows)
def bh(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); q = np.empty(m); r = p[o] * m / (np.arange(m) + 1)
    q[o] = np.minimum.accumulate(r[::-1])[::-1]; return np.minimum(q, 1)
R['q'] = R.groupby('design').p.transform(lambda s: pd.Series(bh(s.values), index=s.index))
R['helps'] = (R.effect >= FLOOR) & (R.years_helps >= YEARS) & (R.q <= FDR)
R.round(4).to_csv(os.path.join(HERE, 'effects_by_cell.csv'), index=False)
pd.DataFrame(yrows).round(3).to_csv(os.path.join(HERE, 'effects_by_year.csv'), index=False)
P = R.pivot_table(index=['layer', 'crop', 'horizon_weeks'], columns='design', values='helps', aggfunc='first').reset_index()
P['certified'] = P.A & P.B
cert = P.groupby('layer').agg(cells_A=('A', 'sum'), cells_B=('B', 'sum'), cells_certified=('certified', 'sum'),
                              crops_certified=('crop', lambda s: s[P.loc[s.index, 'certified']].nunique())).reset_index()
cert['verdict'] = np.where((cert.cells_certified >= 4) & (cert.crops_certified >= 2), 'supported in general',
                  np.where(cert.cells_certified >= 1, 'cell-level lead', 'not supported on these data'))
cert.to_csv(os.path.join(HERE, 'certified.csv'), index=False); P[P.certified].to_csv(os.path.join(HERE, 'certified_cells.csv'), index=False)
pd.set_option('display.width', 220)
with open(os.path.join(HERE, 'summary.txt'), 'w') as fh:
    fh.write(cert.to_string(index=False) + '\n\nOnion 26 weeks, effect of each layer (skill points):\n')
    fh.write(R[(R.crop == 'onion') & (R.horizon_weeks == 26)][['design', 'layer', 'effect', 'ci90_lo', 'ci90_hi', 'years_helps', 'q', 'helps']].round(2).to_string(index=False))
    fh.write('\n\nCertified cells:\n' + P[P.certified].to_string(index=False))
print(open(os.path.join(HERE, 'summary.txt')).read())
