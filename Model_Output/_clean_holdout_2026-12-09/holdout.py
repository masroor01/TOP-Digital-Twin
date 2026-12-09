import pandas as pd, numpy as np, os
D=os.path.dirname(os.path.abspath(__file__))
S=pd.read_csv(os.path.join(D,'skill_by_candidate_fold.csv'))
S=S[S.cand.isin(['M6_level|1.0','M6_delta|1.0'])]
P=S.pivot_table(index=['crop','h','fold'],columns='cand',values='skill').reset_index().rename(columns={'M6_level|1.0':'L','M6_delta|1.0':'D'})
rows=[]
for (c,h),g in P.groupby(['crop','h']):
    g=g.set_index('fold'); sel=g.loc[[1,2,3]]
    gain=(sel.D-sel.L).mean(); worse=int((sel.D<sel.L).sum())
    pick='delta' if (gain>=3 and worse<=1) else 'level'
    r=dict(crop=c,h=h,sel_gain=gain,sel_worse=worse,pick=pick)
    for f in [4,5]:
        r[f'L{f}']=g.loc[f,'L']; r[f'D{f}']=g.loc[f,'D']; r[f'R{f}']=g.loc[f,'D'] if pick=='delta' else g.loc[f,'L']
    rows.append(r)
R=pd.DataFrame(rows)
R['L']=R[['L4','L5']].mean(axis=1); R['D']=R[['D4','D5']].mean(axis=1); R['R']=R[['R4','R5']].mean(axis=1)
dep={('onion',1),('onion',4),('onion',13),('onion',26),('potato',1),('potato',4),('potato',13),('potato',26),('tomato',1)}
R['deployed']=[ 'delta' if (c,h) in dep else 'level' for c,h in zip(R.crop,R.h)]
pd.set_option('display.width',250)
print(R.round(1).to_string(index=False))
print('\nHoldout mean skill over 12 cells (2025-26):'); print(R[['L','D','R']].mean().round(1).to_dict())
for f in [4,5]: print('fold',f,{k:round(R[f'{k}{f}'].mean(),1) for k in 'LDR'})
print('cells where R > no-change (skill>0):',int((R.R>0).sum()),'of 12;  L:',int((R.L>0).sum()),' D:',int((R.D>0).sum()))
print('R better than L in',int((R.R>R.L+1e-9).sum()),'cells, worse in',int((R.R<R.L-1e-9).sum()))
print('rule picks == deployed in',int((R.pick==R.deployed).sum()),'of 12')
R.round(2).to_csv(os.path.join(D,'holdout_cells.csv'),index=False)
