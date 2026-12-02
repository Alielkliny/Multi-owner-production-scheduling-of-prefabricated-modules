"""Summary of the joint sensitivity analysis (s13_rd_gsa.py) as declared in results/s13_rd_extra_plan.json."""
import json, numpy as np, pandas as pd
from scipy.stats import spearmanr
R = '../results/'
D = pd.concat([pd.read_csv(R + f's13_rd_gsa_{k}.csv') for k in 'abc'])
G = D.groupby('point').sum(numeric_only=True)
X = D.groupby('point')[[f'x{j}' for j in range(13)]].first()
red_sa = 1 - G.proposed / G.sa; red_pr = 1 - G.proposed / G.grouped_edd; red_w = 1 - G.proposed_worst / G.grouped_edd_worst
names = [f'pt_{t}_{s}' for t in ('it_pod', 'power_skid', 'cooling') for s in ('fabrication', 'integration', 'testing')] + ['changeover', 'module_mw', 'window', 'utilization']
out = dict(points=int(len(G)), books_per_point=int(D.groupby('point').size().max()),
           share_sa_ge_10=float((red_sa >= 0.10).mean()), share_sa_pos=float((red_sa > 0).mean()),
           share_practice_ge_10=float((red_pr >= 0.10).mean()), share_practice_pos=float((red_pr > 0).mean()),
           share_worst_le_practice=float((G.proposed_worst <= G.grouped_edd_worst + 1e-6).mean()),
           red_sa_min=float(red_sa.min()), red_sa_median=float(red_sa.median()), red_sa_max=float(red_sa.max()),
           red_practice_min=float(red_pr.min()), red_practice_median=float(red_pr.median()), red_practice_max=float(red_pr.max()),
           red_worst_min=float(red_w.min()), red_worst_median=float(red_w.median()))
rho = {}
for j, n in enumerate(names):
    r, p = spearmanr(X[f'x{j}'], red_sa); rho[n] = dict(rho=float(r), p=float(p))
out['spearman_vs_sa'] = rho
top = max(rho, key=lambda k: abs(rho[k]['rho'])); out['strongest_driver'] = top
low = red_sa < 0.10
out['below10_points'] = int(low.sum())
out['below10_changeover_mean'] = float(X.loc[low, 'x9'].mean()) if low.any() else None
out['changeover_mean_all'] = float(X['x9'].mean())
json.dump(out, open(R + 's13_rd_gsa_summary.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
