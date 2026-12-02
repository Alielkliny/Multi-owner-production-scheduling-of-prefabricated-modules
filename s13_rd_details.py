"""Details of the fresh-campus confirmation for the Results: order-book sizes, reductions by utilization, per-book spread."""
import json, numpy as np, pandas as pd
R = '../results/'
D = pd.concat([pd.read_csv(R + f's13_rd_fresh_{u}.csv') for u in ['085', '090', '095']])
A = D.groupby(['u', 'inst', 'method'])[['mw_days_delay', 'worst_client_delay_days']].mean()
T = A.mw_days_delay.unstack(); W = A.worst_client_delay_days.unstack()
sz = D[D.method == 'grouped_edd'].groupby(['u', 'inst'])[['jobs', 'buildings', 'clients']].first()
comp = ['fifo', 'grouped_edd', 'atc', 'sa', 'ga', 'ig', 'cpsat', 'efficiency_only', 'ablation_no_interleave']
out = {'books': int(len(T)), 'modules_mean': float(sz.jobs.mean()), 'modules_min': int(sz.jobs.min()), 'modules_max': int(sz.jobs.max()),
       'buildings_mean': float(sz.buildings.mean()), 'mean': {m: float(T[m].mean()) for m in comp + ['proposed']},
       'worst_mean': {m: float(W[m].mean()) for m in comp + ['proposed']}}
out['by_u'] = {str(u): {m: float(1 - T.loc[u].proposed.sum() / T.loc[u][m].sum()) for m in comp} for u in T.index.get_level_values(0).unique()}
out['worst_by_u'] = {str(u): {m: float(1 - W.loc[u].proposed.sum() / W.loc[u][m].sum()) for m in comp} for u in W.index.get_level_values(0).unique()}
pos = T.grouped_edd > 0
r = 1 - T.proposed[pos] / T.grouped_edd[pos]
out['per_book_vs_practice'] = dict(median=float(r.median()), min=float(r.min()), max=float(r.max()), books_with_practice_delay=int(pos.sum()),
                                   books_zero_delay_proposed=int((T.proposed[pos] <= 1e-6).sum()), books_zero_delay_practice=int((~pos).sum()))
out['gain_mw_days_vs_practice'] = float((T.grouped_edd - T.proposed).mean())
out['gain_mw_months_vs_practice'] = out['gain_mw_days_vs_practice'] / (365.25 / 12)
out['sa_within_practice'] = float(1 - T.sa.mean() / T.grouped_edd.mean())
out['search_methods_vs_practice'] = {m: float(1 - T[m].mean() / T.grouped_edd.mean()) for m in ['sa', 'ga', 'ig', 'cpsat']}
P = D[D.method == 'proposed'].groupby(['u', 'inst']).clients_worse_than_practice.max()
E = D[D.method == 'efficiency_only'].groupby(['u', 'inst']).clients_worse_than_practice.max()
out['books_client_worse_than_practice'] = {'proposed': int((P > 0).sum()), 'efficiency_only': int((E > 0).sum())}
wr = W.proposed / W.grouped_edd.where(W.grouped_edd > 0)
out['worst_ratio_vs_practice_max'] = float(wr.max())
out['books_worst_above_practice'] = {'proposed': int((W.proposed > W.grouped_edd + 1e-6).sum()), 'efficiency_only': int((W.efficiency_only > W.grouped_edd + 1e-6).sum())}
json.dump(out, open(R + 's13_rd_fresh_details.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
