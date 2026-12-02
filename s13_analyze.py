"""Sealed test analysis for S13: per-instance means over seeds, Wilcoxon signed-rank tests of every comparator against the
proposed scheduler with Holm correction per metric, relative reductions and win counts. Writes results/s13_test_summary.json
and results/s13_test_table.csv; appends test rows to comparison_scores.csv."""
import json, csv, numpy as np, pandas as pd
from scipy.stats import wilcoxon
D = pd.concat([pd.read_csv(f'../results/s13_test_{u}.csv') for u in ['0.85', '0.90', '0.95']])
A = D.groupby(['u', 'inst', 'method'])[['mw_days_delay', 'worst_client_delay_days']].mean().reset_index()
NAMES = {'fifo': 'First-in first-out', 'grouped_edd': 'Grouped earliest due date', 'atc': 'Apparent tardiness cost', 'sa': 'Simulated annealing', 'ga': 'Genetic algorithm',
         'ig': 'Iterated greedy', 'cpsat': 'CP-SAT (60 s)', 'ablation_no_interleave': 'Without type interleaving', 'proposed': 'Proposed scheduler'}
summary = {'instances': int(A[['u', 'inst']].drop_duplicates().shape[0]), 'modules_mean': float(D.groupby(['u', 'inst']).jobs.first().mean()),
           'modules_min': int(D.jobs.min()), 'modules_max': int(D.jobs.max()), 'buildings_mean': float(D.groupby(['u', 'inst']).buildings.first().mean()), 'metrics': {}}
rows = []; cs = []
for metric in ['mw_days_delay', 'worst_client_delay_days']:
    P = A.pivot_table(index=['u', 'inst'], columns='method', values=metric)
    comps = [c for c in P.columns if c != 'proposed']
    ps = {c: (wilcoxon(P[c] - P.proposed).pvalue if (P[c] - P.proposed).abs().sum() > 0 else 1.0) for c in comps}
    order = sorted(ps, key=ps.get); m = len(order); holm = {}; run = 0
    for i, c in enumerate(order): run = max(run, min(1.0, (m - i) * ps[c])); holm[c] = run
    res = {}
    for c in comps:
        red = 1 - P.proposed.sum() / P[c].sum()
        per = ((P[c] - P.proposed) / P[c].where(P[c] > 0)).median()
        res[c] = dict(mean=float(P[c].mean()), reduction=float(red), median_instance_reduction=float(per), wins=int((P[c] > P.proposed).sum()),
                      ties=int((P[c] == P.proposed).sum()), losses=int((P[c] < P.proposed).sum()), p=float(ps[c]), p_holm=float(holm[c]))
        rows.append(dict(metric=metric, method=NAMES[c], mean=P[c].mean(), sd=P[c].std(), reduction_by_proposed=red, wins=res[c]['wins'], ties=res[c]['ties'], losses=res[c]['losses'], p_holm=holm[c]))
        cs.append(['S13', 'test', 'test30', c, metric, round(P[c].mean(), 3), f'{holm[c]:.6f}'])
    res['proposed'] = dict(mean=float(P.proposed.mean()), sd=float(P.proposed.std()))
    rows.append(dict(metric=metric, method=NAMES['proposed'], mean=P.proposed.mean(), sd=P.proposed.std()))
    cs.append(['S13', 'test', 'test30', 'proposed', metric, round(P.proposed.mean(), 3), ''])
    by_u = {str(u): {c: float(1 - g.proposed.sum() / g[c].sum()) for c in comps} for u, g in P.groupby(level=0)}
    summary['metrics'][metric] = dict(methods=res, reduction_by_utilization=by_u)
json.dump(summary, open('../results/s13_test_summary.json', 'w'), indent=1)
T = pd.DataFrame(rows); T.to_csv('../results/s13_test_table.csv', index=False)
S = pd.read_csv('../comparison_scores.csv'); S = S[~((S.idea == 'S13') & (S.stage == 'test'))]; S.to_csv('../comparison_scores.csv', index=False)
with open('../comparison_scores.csv', 'a', newline='') as f: csv.writer(f).writerows(cs)
pd.set_option('display.width', 200); print(T.round(4).to_string())
print(json.dumps({k: v['reduction_by_utilization'] for k, v in summary['metrics'].items()}, indent=1)[:1500])
