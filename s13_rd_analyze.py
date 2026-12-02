"""Apply the frozen selection rule of s13_redesign_plan.json to a set of redesign result files.
Usage: python s13_rd_analyze.py out.json file1.csv [file2.csv ...]"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

D = pd.concat([pd.read_csv(f) for f in sys.argv[2:]])
COMP = [m for m in ['fifo', 'grouped_edd', 'atc', 'sa', 'ga', 'ig', 'cpsat'] if m in D.method.unique()]
VARIANTS = [m for m in ['rational_ir', 'rational_cap', 'proposed'] if m in D.method.unique()]
OTHER = [m for m in ['efficiency_only', 'ablation_no_interleave'] if m in D.method.unique()]
out = {'books': int(D.groupby(['u', 'inst']).ngroups), 'variants': {}}
for v in VARIANTS + (['efficiency_only'] if 'efficiency_only' in OTHER else []):
    res = {}
    for metric in ['mw_days_delay', 'worst_client_delay_days']:
        P = D.pivot_table(index=['u', 'inst'], columns='method', values=metric)
        refs = [c for c in COMP + OTHER if c != v]
        ps, rows = [], {}
        for c in refs:
            d = P[c] - P[v]
            p = float(wilcoxon(d).pvalue) if (d != 0).any() else 1.0
            ps.append(p)
            rows[c] = dict(mean=float(P[c].mean()), reduction=float(1 - P[v].mean() / P[c].mean()), wins=int((d > 1e-6).sum()),
                           ties=int((d.abs() <= 1e-6).sum()), losses=int((d < -1e-6).sum()), p=p)
        holm = multipletests(ps, method='holm')[1]
        for c, h in zip(refs, holm):
            rows[c]['p_holm'] = float(h)
        res[metric] = dict(mean=float(P[v].mean()), vs=rows)
    sub = D[D.method == v]
    res['books_with_a_client_worse_than_practice'] = int((sub.groupby(['u', 'inst']).clients_worse_than_practice.max() > 0).sum())
    res['runs_with_a_client_worse_than_practice'] = f"{int((sub.clients_worse_than_practice > 0).sum())} of {len(sub)}"
    ok_total = all(res['mw_days_delay']['vs'][c]['reduction'] >= 0.10 and res['mw_days_delay']['vs'][c]['p_holm'] < 0.05 for c in COMP)
    ok_worst = all(res['worst_client_delay_days']['vs'][c]['reduction'] >= -0.05 for c in COMP)
    strongest = min(COMP, key=lambda c: res['mw_days_delay']['vs'][c]['mean'])
    res.update(qualifies=bool(ok_total and ok_worst), total_ok=bool(ok_total), worst_ok=bool(ok_worst), strongest=strongest,
               reduction_vs_strongest=res['mw_days_delay']['vs'][strongest]['reduction'])
    out['variants'][v] = res
    print(f"\n{v}: qualifies={res['qualifies']} (total {ok_total}, worst {ok_worst}); books with a client worse than practice "
          f"{res['books_with_a_client_worse_than_practice']}/{out['books']}")
    for metric in ['mw_days_delay', 'worst_client_delay_days']:
        print(f"  {metric} mean {res[metric]['mean']:.1f}")
        for c, r in res[metric]['vs'].items():
            print(f"    vs {c:24s} {r['reduction']:+.3f}  W/T/L {r['wins']}/{r['ties']}/{r['losses']}  Holm p {r['p_holm']:.2g}")
json.dump(out, open(sys.argv[1], 'w'), indent=1)
