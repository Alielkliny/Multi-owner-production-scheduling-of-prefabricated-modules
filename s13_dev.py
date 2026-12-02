"""S13 development comparison on instances built from the development half of the campuses (equal evaluation budgets)."""
import json, sys, time, numpy as np, pandas as pd
from scipy.stats import wilcoxon
import s13_core as S
BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
C = pd.read_csv('../data/campuses.csv'); E = pd.read_csv('../data/building_events.csv').merge(C[['dc', 'it_mw_per_bld']], on='dc')
camps = sorted(C[(C.built_obs >= 2) & C.first_op_months.notna()].dc)
perm = np.random.default_rng(13).permutation(len(camps)); dev = [camps[i] for i in perm[:len(camps) // 2]]; test = [camps[i] for i in perm[len(camps) // 2:]]
json.dump({'dev': dev, 'test': test}, open('../results/s13_split.json', 'w'), indent=1)
rows = []; t0 = time.time()
for u in [0.85, 0.90, 0.95]:
    for p in range(6):
        I0 = S.make_instance(np.random.default_rng(500 + p), dev, E, u)
        res = {'fifo': I0.f(S.fifo(I0)), 'grouped_edd': I0.f(S.grouped_edd(I0)), 'atc': I0.f(S.atc(I0))}
        start = min([S.grouped_edd(I0), S.atc(I0)], key=I0.f)
        order0 = list(np.argsort(I0.due_b, kind='stable'))
        for name, fn in [('sa', lambda I, r: S.sa(I, start, BUDGET, r)), ('ga', lambda I, r: S.ga(I, start, BUDGET, r)), ('ig', lambda I, r: S.ig(I, start, BUDGET, r)),
                         ('proposed_bbig', lambda I, r: S.bbig(I, order0, BUDGET, r)), ('ablation_no_blocks', lambda I, r: S.bbig(I, order0, BUDGET, r, use_blocks=False)),
                         ('ablation_no_interleave', lambda I, r: S.bbig(I, order0, BUDGET, r, use_interleave=False))]:
            vals = []
            for seed in range(2):
                I = S.make_instance(np.random.default_rng(500 + p), dev, E, u); vals.append(fn(I, np.random.default_rng(seed))[1])
            res[name] = float(np.mean(vals))
        rows.append(dict(u=u, inst=p, jobs=len(I0.typ), buildings=len(I0.mw_b), **res))
        print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in rows[-1].items()}, f'{time.time() - t0:.0f}s', flush=True)
R = pd.DataFrame(rows); R.to_csv('../results/s13_dev.csv', index=False)
M = ['fifo', 'grouped_edd', 'atc', 'sa', 'ga', 'ig', 'ablation_no_blocks', 'ablation_no_interleave']
print(R[M + ['proposed_bbig']].mean().round(1).to_string())
for m in M:
    d = R[m] - R.proposed_bbig; rel = 1 - R.proposed_bbig.sum() / R[m].sum()
    p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
    print(f'{m:24s} reduction {rel:+.3f}  wins {(d > 0).sum()}/{len(d)}  ties {(d == 0).sum()}  p {p:.3g}')
