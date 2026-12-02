"""Selection rules on the fresh-campus fairness front against the built-in client bound (s13_rd_front.py output).
Rules: efficiency only (lambda = 0), max-min (lowest worst-client delay), entropy-weighted TOPSIS on (total, worst-client),
Nash bargaining (clients as players, practice as disagreement point; product of client delay reductions over individually
rational plans, else largest minimum reduction), and the proposed scheduler with the bound built into its search."""
import sys, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
import mcdm
F = pd.concat([pd.read_csv(f) for f in sys.argv[1:]])
ncl = len([c for c in F.columns if c.startswith('client')])
rows = []
for inst, g in F.groupby('inst'):
    g = g.reset_index(drop=True)
    cl = g[[f'client{c}' for c in range(ncl)]].values; ref = g[[f'ref{c}' for c in range(ncl)]].values[0]; mw = g[[f'mw{c}' for c in range(ncl)]].values[0]
    ref_total, ref_worst = ref.sum(), float((ref / mw).max())
    front = g[g.plan != 'proposed'].index.values
    u = ref[None, :] - cl; ir = (u >= -1e-6).all(1)
    cand = [i for i in front if ir[i]]
    nash = max(cand, key=lambda i: np.prod(np.maximum(u[i], 1e-6))) if cand else max(front, key=lambda i: u[i].min())
    M = g.loc[front, ['total', 'worst']].values; dirs = np.array([-1, -1.0]); Mp = M - M.min(0) + 1e-6
    topsis = front[int(np.argmax(mcdm.topsis(Mp, dirs, mcdm.entropy_weights(Mp, dirs))))]
    sel = {'efficiency_only': int(g.index[g.plan == 'lam0.0'][0]), 'max_min': int(front[np.argmin(g.loc[front, 'worst'].values)]),
           'entropy_topsis': int(topsis), 'nash_bargaining': int(nash), 'proposed_bound': int(g.index[g.plan == 'proposed'][0])}
    for k, i in sel.items():
        rows.append(dict(inst=inst, rule=k, plan=g.plan[i], total=g.total[i], worst=g.worst[i], ref_total=ref_total, ref_worst=ref_worst,
                         clients_no_worse=int((u[i] >= -1e-6).sum()), clients=ncl, individually_rational=bool(ir[i])))
R = pd.DataFrame(rows); R.to_csv('../results/s13_rd_bargaining.csv', index=False)
out = {}
for k, d in R.groupby('rule'):
    out[k] = dict(total_reduction_vs_practice=float(1 - d.total.sum() / d.ref_total.sum()), worst_reduction_vs_practice=float(1 - d.worst.sum() / d.ref_worst.sum()),
                  total=float(d.total.mean()), worst=float(d.worst.mean()), books=int(len(d)), books_better_on_both=int(((d.total <= d.ref_total + 1e-6) & (d.worst <= d.ref_worst + 1e-6)).sum()),
                  books_all_clients_no_worse=int(d.individually_rational.sum()),
                  books_strictly_better_on_both=int(((d.total < d.ref_total - 1e-6) & (d.worst < d.ref_worst - 1e-6)).sum()),
                  books_zero_delay_all=int(((d.total <= 1e-6) & (d.ref_total <= 1e-6)).sum()), p_total=float(wilcoxon(d.ref_total - d.total).pvalue), p_worst=float(wilcoxon(d.ref_worst - d.worst).pvalue))
P = R.pivot(index='inst', columns='rule', values=['total', 'worst'])
for k in ['efficiency_only', 'entropy_topsis', 'nash_bargaining', 'max_min']:
    for m in ['total', 'worst']:
        d = P[m][k] - P[m]['proposed_bound']
        out['proposed_bound'][f'vs_{k}_{m}'] = dict(reduction=float(1 - P[m]['proposed_bound'].sum() / P[m][k].sum()), wins=int((d > 1e-6).sum()), losses=int((d < -1e-6).sum()),
                                                     p=float(wilcoxon(d).pvalue) if (d.abs() > 1e-6).any() else 1.0)
from statsmodels.stats.multitest import multipletests
keys = [k for k in out['proposed_bound'] if k.startswith('vs_')]
adj = multipletests([out['proposed_bound'][k]['p'] for k in keys], method='holm')[1]
for k, h in zip(keys, adj):
    out['proposed_bound'][k]['p_holm'] = float(h)
Fp = F[F.plan != 'proposed']; ew = []
for inst, g in Fp.groupby('inst'):
    M = g[['total', 'worst']].values; Mp = M - M.min(0) + 1e-6; ew.append(mcdm.entropy_weights(Mp, np.array([-1, -1.0])))
ew = np.array(ew)
out['entropy_weights'] = dict(books_equal=int((np.abs(ew[:, 0] - 0.5) < 1e-3).sum()), books_total_favored=int((ew[:, 0] > 0.5 + 1e-3).sum()),
                              books_worst_favored=int((ew[:, 1] > 0.5 + 1e-3).sum()))
fs = []
for inst, g in Fp.groupby('inst'):
    g = g.set_index('plan'); t0, w0, t1, w1 = g.loc['lam0.0', 'total'], g.loc['lam0.0', 'worst'], g.loc['lam0.25', 'total'], g.loc['lam0.25', 'worst']
    if t0 > 0 and w0 > 0: fs.append((t1 / t0 - 1, 1 - w1 / w0))
fs = np.array(fs); steep = fs[fs[:, 1] >= 0.3]
out['front_first_step'] = dict(fronts_with_delay=int(len(fs)), fronts_steep=int(len(steep)), steep_worst_cut_min=float(steep[:, 1].min()),
                               steep_worst_cut_max=float(steep[:, 1].max()), steep_total_rise_min=float(steep[:, 0].min()), steep_total_rise_max=float(steep[:, 0].max()))
json.dump(out, open('../results/s13_rd_bargaining_summary.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
